"""USB webcams on macOS, chosen by identity instead of by number.

A webcam's source is "webcam://<AVFoundation unique id>". The id stays the same
for a camera in the same USB port, while OpenCV's index moves whenever another
camera comes or goes. The camera itself is opened by a child process; see
mac_webcam_worker for why.

Nothing here runs on Windows or Linux, where webcams keep their plain index.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote, unquote

import cv2
import numpy as np

from backend.core.mac_webcam_worker import FPS, HEADER, MAGIC

WEBCAM_SCHEME = "webcam://"
_SOURCE = re.compile(r"webcam://[A-Za-z0-9._~%-]{1,200}")
_ROOT = Path(__file__).resolve().parents[2]
WORKER = [sys.executable, "-m", "backend.core.mac_webcam_worker"]

LIST_TIMEOUT_SEC = 15.0
OPEN_TIMEOUT_SEC = 15.0
# A webcam sends a frame every 30-100ms. Three silent seconds is an unplugged
# or stuck camera.
READ_TIMEOUT_SEC = 3.0

PERMISSION_STEPS = [
    "Open System Settings, then Privacy & Security, then Camera.",
    "Turn on the app you start Drishti from (usually Terminal).",
    "Quit that app completely with Cmd+Q and open it again.",
    "Start Drishti again and press Rescan.",
]


def is_mac() -> bool:
    return sys.platform == "darwin"


def source_for(unique_id: str) -> str:
    return WEBCAM_SCHEME + quote(unique_id, safe="")


def is_webcam_source(source: str) -> bool:
    return _SOURCE.fullmatch(source.strip()) is not None


def wanted_from(source: str) -> str:
    """What the worker should open: a unique id, or a bare index."""
    source = source.strip()
    return unquote(source[len(WEBCAM_SCHEME):]) if source.startswith(WEBCAM_SCHEME) else source


def list_cameras() -> dict:
    """{"permission": ..., "devices": [{"id", "name", "kind", "index"}]}"""
    done = subprocess.run(WORKER + ["list"], cwd=_ROOT, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, timeout=LIST_TIMEOUT_SEC)
    try:
        return json.loads(done.stdout)
    except ValueError:
        raise RuntimeError(f"could not list the cameras (helper exit code {done.returncode})") from None


def ask_permission() -> subprocess.Popen:
    """Have macOS show its camera question. Returns without waiting."""
    return subprocess.Popen(WORKER + ["authorize"], cwd=_ROOT, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, start_new_session=True)


class MacWebcam:
    """A webcam in a child process, with the parts of cv2.VideoCapture that
    LiveStreamReader uses. read() returns the newest frame, never a backlog."""

    def __init__(self, source: str, command: list[str] | None = None):
        self.error: str | None = None
        self.name: str | None = None
        self._width = self._height = 0
        self._frame: np.ndarray | None = None
        self._ended = False
        self._ready = threading.Condition()
        # Its own session, so Ctrl+C in Terminal stops the server first and the
        # server then closes its cameras.
        self._process = subprocess.Popen(
            command or WORKER + ["open", wanted_from(source)], cwd=_ROOT, bufsize=0,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True,
        )
        self._opened: bool | None = None
        threading.Thread(target=self._receive, name="mac-webcam", daemon=True).start()
        with self._ready:
            self._ready.wait_for(lambda: self._opened is not None, OPEN_TIMEOUT_SEC)
            if self._opened is None:
                self._opened = False
                self.error = "webcam did not answer"
        if not self._opened:
            self.release()

    def _read_exact(self, view: memoryview) -> bool:
        while view:
            count = self._process.stdout.readinto(view)
            if not count:
                return False
            view = view[count:]
        return True

    def _receive(self) -> None:
        try:
            hello = bytearray()
            byte = bytearray(1)
            while self._read_exact(memoryview(byte)) and byte != b"\n":
                hello += byte
            try:
                message = json.loads(bytes(hello))
            except ValueError:
                message = {"ok": False, "error": "webcam helper stopped unexpectedly"}
            with self._ready:
                if self._opened is None:
                    self._opened = bool(message.get("ok"))
                    self.error = message.get("error")
                    self.name = message.get("name")
                    self._width, self._height = message.get("width", 0), message.get("height", 0)
                    self._ready.notify_all()
            header = bytearray(HEADER.size)
            while self._opened and self._read_exact(memoryview(header)):
                magic, width, height = HEADER.unpack(header)
                if magic != MAGIC:
                    break
                frame = np.empty((height, width, 3), np.uint8)
                if not self._read_exact(memoryview(frame).cast("B")):
                    break
                with self._ready:
                    self._frame = frame
                    self._ready.notify_all()
        except (OSError, ValueError):
            pass  # the pipe was closed by release()
        finally:
            self._process.stdout.close()
            with self._ready:
                self._ended = True
                self._ready.notify_all()

    # --- cv2.VideoCapture surface -------------------------------------------

    def isOpened(self) -> bool:
        return bool(self._opened) and not self._ended

    def read(self):
        with self._ready:
            self._ready.wait_for(lambda: self._frame is not None or self._ended, READ_TIMEOUT_SEC)
            frame, self._frame = self._frame, None
        return frame is not None, frame

    def grab(self) -> bool:
        return self.read()[0]

    def set(self, *_) -> bool:
        return False  # size and rate are chosen by the worker

    def get(self, prop) -> float:
        return float({cv2.CAP_PROP_FRAME_WIDTH: self._width, cv2.CAP_PROP_FRAME_HEIGHT: self._height,
                      cv2.CAP_PROP_FPS: FPS}.get(prop, 0))

    def release(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait()
        try:
            self._process.stdin.close()
        except OSError:
            pass


def scan(in_use: dict[str, str], snapshot) -> dict:
    """The USB webcams, each with a picture, for the operator to choose from.

    `in_use` maps camera sources to the name of the camera already using them;
    `snapshot(capture)` returns (width, height, data URL) or None. Cameras that
    are not USB webcams are named, never opened.
    """
    listing = list_cameras()
    permission = listing["permission"]
    usb = [d for d in listing["devices"] if d["kind"] == "usb"]
    result = {
        "webcams": [],
        "permission": permission,
        "permission_steps": [],
        "ignored": [d["name"] for d in listing["devices"] if d["kind"] != "usb"],
    }
    if permission != "granted":
        if permission == "not_asked":
            ask_permission()
        result["permission_steps"] = PERMISSION_STEPS
        return result

    names: dict[str, int] = {}
    for device in usb:
        # Two webcams of the same model share a name; number them so they can
        # be told apart in a list, and let the picture do the rest.
        names[device["name"]] = names.get(device["name"], 0) + 1
        repeat = names[device["name"]]
        source = source_for(device["id"])
        entry = {
            "index": device["index"], "source": source,
            "name": device["name"] if repeat == 1 else f"{device['name']} ({repeat})",
            "width": 0, "height": 0, "snapshot": None, "virtual": False,
            "in_use_by": in_use.get(source) or in_use.get(str(device["index"])),
            "error": None,
        }
        if entry["in_use_by"] is None:
            cap = MacWebcam(source)
            try:
                picture = snapshot(cap) if cap.isOpened() else None
            finally:
                cap.release()
            if picture is None:
                entry["error"] = cap.error or "no picture"
            else:
                entry["width"], entry["height"], entry["snapshot"] = picture
        result["webcams"].append(entry)
    return result
