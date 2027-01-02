"""Cosmos Reason 2 beside the cameras: describes alerts, answers questions.

It hears about an alert after the alarm has been raised and its snapshot
saved, and only ever adds AGENT_SCENE_* records, at INFO. It cannot create,
cancel, hold up or change an alarm: nothing in the alarm path waits for it or
reads what it says. The model runs in a child process (see scene_worker), one
request at a time; if it is missing, stuck or crashes, only this stops.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import queue
import re
import signal
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from backend.config import DATA_DIR, EVIDENCE_DIR, REPO_ROOT, SceneConfig
from backend.core.events import INFO

logger = logging.getLogger("backend.live.scene_ai")

LABEL = "NVIDIA Cosmos Reason 2, AI description, verify"
DESCRIPTION, ANSWER = "AGENT_SCENE_DESCRIPTION", "AGENT_SCENE_ANSWER"
SETUP_HINT = "Cosmos Reason 2 is not installed on this computer. Steps: MAC_SETUP.md, section 6."
OFF_HINT = "Scene AI is switched off."

_DRAWN = ("Coloured boxes, outlines, labels and banners were drawn on the picture by software: "
          "ignore them and do not repeat their text.")
DESCRIBE_PROMPT = ("Describe this security camera picture in one or two short sentences: who or what is there, "
                   f"where, and what they are doing. Say only what you can see. {_DRAWN}")
ASK_PROMPT = ("{question}\nAnswer in one or two short sentences, using only what is visible in this security camera "
              f"picture. If it cannot be seen, say so. {_DRAWN}")
_FRAME_ID = re.compile(r"[0-9a-f]{12}")


class SceneError(RuntimeError):
    """The model did not give an answer."""


class SceneUnavailable(SceneError):
    """Switched off, or not installed."""


class SceneBusy(SceneError):
    """Too many questions waiting."""


def label_for(model: Path) -> str:
    """Only NVIDIA's model may carry NVIDIA's name."""
    return LABEL if model.name.startswith("cosmos-reason2") else f"{model.name}, AI description, verify"


def first_sentences(text: str, count: int = 2) -> str:
    return " ".join(re.split(r"(?<=[.!?])\s+", text.strip())[:count])


def small_jpeg(jpeg: bytes, max_side: int) -> bytes:
    """The picture at a size the model handles quickly."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SceneError("the saved picture could not be read")
    scale = max_side / max(image.shape[:2])
    if scale >= 1:
        return jpeg
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tobytes()


class ModelProcess:
    """One running scene_worker. Any failure ends it; it is never reused.

    While it works it is let run for `share` of each BURST_SEC and paused for
    the rest, which is what keeps the cameras at full speed: a low priority
    alone did not."""

    BURST_SEC = 0.25

    def __init__(self, command: list[str], log_path: Path, share: float = 1.0):
        self.share = min(1.0, max(0.05, share)) if hasattr(signal, "SIGSTOP") else 1.0
        self._replies: queue.Queue[dict | None] = queue.Queue()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("wb") as log:
            # Its own process group, so Ctrl+C reaches the server first. Not
            # its own session: then the system would not wake and end it if
            # the server is killed while it is paused.
            self._process = subprocess.Popen(
                command, cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, encoding="utf-8", process_group=0)
        self.pid = self._process.pid
        threading.Thread(target=self._receive, name="scene-ai-replies", daemon=True).start()

    def _receive(self) -> None:
        try:
            for line in self._process.stdout:
                self._replies.put(json.loads(line))
        except ValueError:
            pass  # not our protocol, or the pipe was closed: either way it is over
        self._replies.put(None)

    def _reply(self, seconds: float) -> dict:
        deadline = time.monotonic() + seconds
        try:
            while True:
                left = max(0.0, deadline - time.monotonic())
                try:
                    reply = self._replies.get(timeout=min(left, self.BURST_SEC * self.share) if self.share < 1 else left)
                    break
                except queue.Empty:
                    if time.monotonic() >= deadline:
                        raise SceneError("The model took too long and was restarted.") from None
                self._signal("SIGSTOP")
                time.sleep(self.BURST_SEC * (1 - self.share))
                self._signal("SIGCONT")
        finally:
            self._signal("SIGCONT")
        if reply is None:
            raise SceneError("The model stopped unexpectedly and is being restarted.")
        return reply

    def _signal(self, name: str) -> None:
        if self.share < 1:
            self._process.send_signal(getattr(signal, name))  # does nothing once it has ended

    def wait_ready(self, seconds: float) -> None:
        self._reply(seconds)

    def ask(self, prompt: str, jpeg: bytes, max_tokens: int, seconds: float) -> dict:
        try:
            self._process.stdin.write(json.dumps({
                "id": "1", "prompt": prompt, "image": base64.b64encode(jpeg).decode(), "max_tokens": max_tokens,
            }) + "\n")
            self._process.stdin.flush()
        except (OSError, ValueError):
            raise SceneError("The model stopped unexpectedly and is being restarted.") from None
        return self._reply(seconds)

    @property
    def alive(self) -> bool:
        return self._process.poll() is None

    def end(self) -> None:
        if self.alive:
            self._process.kill()
        self._process.wait()
        try:
            self._process.stdin.close()
        except OSError:
            pass


@dataclass(eq=False)
class _Job:
    camera_id: str
    camera_name: str
    picture: Path
    data: dict  # recorded with the answer
    question: str | None = None  # None: describe an alert
    finished: threading.Event = field(default_factory=threading.Event)
    record: dict | None = None
    error: SceneError | None = None


class SceneAI:
    LONGEST_RETRY_SEC = 600.0
    FRAMES_KEPT = 50  # frozen pictures per camera, like evidence clips

    def __init__(self, config: SceneConfig, manager, evidence_root: Path = EVIDENCE_DIR,
                 settings_path: Path = DATA_DIR / "scene_ai.json", command: list[str] | None = None):
        self.config = config
        self.manager = manager
        self.evidence_root = Path(evidence_root)
        self.settings_path = Path(settings_path)
        self._given_command = command
        self.command = command or [str(config.python), str(Path(__file__).with_name("scene_worker.py")),
                                   str(config.model), config.device]
        self.label = LABEL if command else label_for(config.model)
        self._wake = threading.Condition()
        self._questions: deque[_Job] = deque()
        self._descriptions: deque[_Job] = deque()
        self._current: _Job | None = None
        self._process: ModelProcess | None = None
        self._ready = False
        self._retry_at = 0.0
        self._failures = 0  # in a row
        self._trouble: str | None = None
        self._thread: threading.Thread | None = None
        self._stopping = False
        self._enabled = self._load_setting()
        self._counts = {"done": 0, "failed": 0, "skipped": 0}
        self._last_seconds: float | None = None
        self._memory_gb: float | None = None
        self._running = 0
        self.most_at_once = 0

    # --- lifecycle and the switch --------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stopping = False
        self._thread = threading.Thread(target=self._work, name="scene-ai", daemon=True)
        self._thread.start()
        self.manager.subscribe(self.on_event)

    def stop(self) -> None:
        self.manager.unsubscribe(self.on_event)
        with self._wake:
            self._stopping = True
            self._drop_waiting("Drishti is shutting down.")
            self._wake.notify_all()
        self._end_process()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _load_setting(self) -> bool:
        try:
            return json.loads(self.settings_path.read_text(encoding="utf-8")).get("enabled") is True
        except (OSError, ValueError, AttributeError):
            return False

    @property
    def available(self) -> bool:
        return self._given_command is not None or (
            self.config.python.is_file() and (self.config.model / "config.json").is_file()
            and any(self.config.model.glob("*.safetensors")))

    @property
    def enabled(self) -> bool:
        return self._enabled and self.available

    def set_enabled(self, on: bool) -> None:
        if on and not self.available:
            raise SceneUnavailable(SETUP_HINT)
        with self._wake:
            self._enabled = on
            self._retry_at, self._failures, self._trouble = 0.0, 0, None
            if not on:
                self._drop_waiting(OFF_HINT)
            self._wake.notify_all()
        try:
            self.settings_path.write_text(json.dumps({"enabled": on}), encoding="utf-8")
        except OSError:
            logger.exception("could not remember the scene AI switch")
        if not on:
            self._end_process()  # gives its memory back at once

    def status(self) -> dict:
        with self._wake:
            pending = len(self._questions) + len(self._descriptions) + (self._current is not None)
            if not self.available:
                state, message = "missing", SETUP_HINT
            elif not self._enabled:
                state, message = "off", OFF_HINT
            elif self._trouble:
                state, message = "restarting", self._trouble
            elif not self._ready:
                state, message = "loading", "Loading the model."
            else:
                state, message = ("busy" if self._current else "ready"), None
            return {
                "enabled": self.enabled, "available": self.available, "state": state, "message": message,
                "label": self.label, "model": self.config.model.name, "pending": pending, **self._counts,
                "last_seconds": self._last_seconds, "memory_gb": self._memory_gb,
            }

    @property
    def process_id(self) -> int | None:
        process = self._process
        return process.pid if process is not None and process.alive else None

    # --- work coming in ------------------------------------------------------

    def on_event(self, event: dict) -> None:
        """Called for every event, on the thread that raised it, after the
        alarm is out. Takes a note and returns; no files, no waiting."""
        bundle = event.get("evidence_bundle")
        if not (event.get("alarm") and bundle and self.enabled):
            return
        job = _Job(
            camera_id=event["camera_id"], camera_name=event.get("camera_name") or event["camera_id"],
            picture=self.evidence_root / "live" / event["camera_id"] / bundle / "snapshot.jpg",
            data={"about_event_id": event.get("event_id"), "about_type": event.get("type"), "evidence_bundle": bundle},
        )
        with self._wake:
            if len(self._descriptions) >= self.config.max_descriptions:
                self._counts["skipped"] += 1
                return
            self._descriptions.append(job)
            self._wake.notify_all()

    def freeze(self, camera_id: str) -> str:
        """Keep the picture on screen now, so the question, the answer and the
        log are all about the same one. Returns its id."""
        session = self.manager.get(camera_id)
        jpeg = session.wait_for_frame(last_seq=-1)[0] if session is not None else None
        if jpeg is None:
            raise FileNotFoundError("camera has not produced a frame yet")
        folder = self.evidence_root / "scene" / camera_id
        folder.mkdir(parents=True, exist_ok=True)
        frame_id = uuid.uuid4().hex[:12]
        (folder / f"{frame_id}.jpg").write_bytes(jpeg)
        for old in sorted(folder.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)[self.FRAMES_KEPT:]:
            old.unlink(missing_ok=True)
        return frame_id

    def frame_path(self, camera_id: str, frame_id: str) -> Path:
        path = self.evidence_root / "scene" / Path(camera_id).name / f"{frame_id}.jpg"
        if not _FRAME_ID.fullmatch(frame_id) or not path.is_file():
            raise FileNotFoundError("that picture is no longer available")
        return path

    def _snapshot_path(self, camera_id: str, bundle_id: str) -> Path:
        path = self.evidence_root / "live" / Path(camera_id).name / Path(bundle_id).name / "snapshot.jpg"
        if Path(bundle_id).name != bundle_id or not path.is_file():
            raise FileNotFoundError("this alert has no saved picture")
        return path

    def ask(self, camera_id: str, question: str, *, asked_by: str, frame_id: str | None = None,
            bundle_id: str | None = None) -> dict:
        """Answer a question about one picture. Waits for the answer and
        returns the event-log record. Runs on a request thread."""
        session = self.manager.get(camera_id)
        if session is None:
            raise FileNotFoundError("camera not found")
        picture = self._snapshot_path(camera_id, bundle_id) if bundle_id else self.frame_path(camera_id, frame_id or "")
        if not self.enabled:
            raise SceneUnavailable(OFF_HINT if self.available else SETUP_HINT)
        about = {"evidence_bundle": bundle_id} if bundle_id else {"frame_id": frame_id}
        job = _Job(camera_id, session.camera.name, picture,
                   {"question": question, "asked_by": asked_by, **about}, question=question)
        with self._wake:
            if self._trouble and time.monotonic() < self._retry_at:
                raise SceneError(self._trouble)
            if len(self._questions) >= self.config.max_questions:
                raise SceneBusy("Other questions are waiting. Try again in a moment.")
            self._questions.append(job)
            self._wake.notify_all()
        # Long enough for the jobs ahead; each of them has its own timeout.
        limit = self.config.load_timeout_sec + self.config.timeout_sec * (self.config.max_questions + 2)
        if not job.finished.wait(limit):
            with self._wake:
                if job in self._questions:
                    self._questions.remove(job)
            raise SceneError("The model took too long.")
        if job.error is not None:
            raise job.error
        return job.record

    # --- the one worker thread -----------------------------------------------

    def _work(self) -> None:
        while True:
            with self._wake:
                while not self._stopping and not self._something_to_do():
                    wait = self._retry_at - time.monotonic()
                    self._wake.wait(wait if wait > 0 else None)
                if self._stopping:
                    return
                job = None
                if self._ready and self._process_ok():
                    job = (self._questions or self._descriptions).popleft()
                    self._current = job
            try:
                if job is None:
                    self._load_model()
                else:
                    self._answer(job)
            except SceneError as exc:
                self._failed(job, exc)
            except Exception as exc:
                logger.exception("scene AI failed")
                self._failed(job, SceneError(f"The model could not answer: {exc}"))
            finally:
                with self._wake:
                    self._current = None
                if job is not None:
                    job.finished.set()

    def _process_ok(self) -> bool:
        return self._process is not None and self._process.alive

    def _something_to_do(self) -> bool:
        if not self.enabled or time.monotonic() < self._retry_at:
            return False
        return bool(self._questions or self._descriptions) or not self._ready or not self._process_ok()

    def _load_model(self) -> None:
        self._end_process()
        process = ModelProcess(self.command, self.settings_path.with_name("scene_ai.log"), self.config.share)
        self._process = process
        if not self._enabled or self._stopping:  # switched off while it was starting
            self._end_process()
            return
        process.wait_ready(self.config.load_timeout_sec)
        with self._wake:
            self._ready, self._trouble = True, None

    def _answer(self, job: _Job) -> None:
        started = time.monotonic()
        try:
            jpeg = job.picture.read_bytes()
        except OSError:
            if job.question is None:
                return  # the camera had no picture to save: nothing to describe
            raise SceneError("that picture is no longer available") from None
        prompt = DESCRIBE_PROMPT if job.question is None else ASK_PROMPT.format(question=job.question)
        self._running += 1
        self.most_at_once = max(self.most_at_once, self._running)
        try:
            reply = self._process.ask(prompt, small_jpeg(jpeg, self.config.max_side), self.config.max_tokens,
                                      self.config.timeout_sec)
        finally:
            self._running -= 1
        self._failures = 0
        text = first_sentences(reply.get("text") or "")
        if not text:
            # Its process is fine, so there is nothing to restart.
            job.error = SceneError(reply.get("error") or "The model gave no answer.")
            self._counts["failed"] += 1
            logger.warning("scene AI gave no answer: %s", job.error)
            return
        if not self._enabled:
            raise SceneUnavailable(OFF_HINT)
        self._last_seconds = round(time.monotonic() - started, 1)
        self._memory_gb = reply.get("memory_gb")
        job.record = self._record(job, text, hashlib.sha256(jpeg).hexdigest())
        self._counts["done"] += 1

    def _record(self, job: _Job, text: str, sha256: str) -> dict:
        about = f'"{job.question}" - ' if job.question else ""
        event = {
            "type": ANSWER if job.question else DESCRIPTION,
            "data": {**job.data, "text": text, "label": self.label, "model": self.config.model.name,
                     "seconds": self._last_seconds, "frame_sha256": sha256},
        }
        return self.manager.record_note(event, job.camera_id, job.camera_name, f"{self.label}: {about}{text}")

    def _failed(self, job: _Job | None, error: SceneError) -> None:
        self._end_process()
        with self._wake:
            if not self._enabled or self._stopping:  # ended on purpose
                if job is not None:
                    job.error = SceneUnavailable(OFF_HINT)
                return
            if job is not None:
                job.error = error
                self._counts["failed"] += 1
            # Anyone waiting would otherwise wait for the restart as well.
            self._trouble = str(error)
            # Loading it again is heavy, so a model that keeps failing is
            # left alone for longer each time.
            self._retry_at = time.monotonic() + min(
                self.config.retry_after_sec * 2 ** min(self._failures, 10), self.LONGEST_RETRY_SEC)
            self._failures += 1
            self._drop_waiting(str(error))
        logger.warning("scene AI: %s (details in %s)", error, self.settings_path.with_name("scene_ai.log"))

    def _drop_waiting(self, why: str) -> None:
        for job in (*self._questions, *self._descriptions):
            job.error = SceneUnavailable(why)
            job.finished.set()
        self._questions.clear()
        self._descriptions.clear()

    def _end_process(self) -> None:
        self._ready = False
        process, self._process = self._process, None
        if process is not None:
            process.end()
