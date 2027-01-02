"""Check NVIDIA Cosmos Reason 2 inside Drishti: its answers, and its cost.

    python scripts/check_scene_ai.py            # both, about 4 minutes
    python scripts/check_scene_ai.py answers    # 10 pictures, every answer shown
    python scripts/check_scene_ai.py fps        # live speed with it off and on

Each picture has a question whose answer is known, marked right or WRONG here.
The descriptions cannot be marked by a program: compare them with "really
there". If the 8B model is installed too, both are run and compared. Nothing
is written to the event log. Stop Drishti first, or the speeds are not fair.
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402

from backend.config import DEVICE, MODELS_DIR, OUTPUTS_DIR, SceneConfig  # noqa: E402
from backend.live.camera_manager import AnalysisSpec, CameraManager  # noqa: E402
from backend.live.evidence import EvidenceRecorder  # noqa: E402
from backend.live.scene_ai import (  # noqa: E402
    ASK_PROMPT, DESCRIBE_PROMPT, SETUP_HINT, ModelProcess, SceneAI, SceneError, first_sentences, label_for, small_jpeg,
)
from backend.modules.zone.geometry import Zone  # noqa: E402

NO = r"^no\b|\bno (people|one|dogs?)\b|\bnot\b"
# clip, frame, what a person sees, question, accepted answer
PICTURES = [
    ("person_id", 3, "busy street; man in a brown jacket with a blue bag; man and woman walking past a station",
     "What colour is the bag carried by the man in the brown jacket?", r"\bblue\b"),
    ("person_id", 62, "busy street by Bond Street Station; man in a dark T-shirt and woman in a black dress walking",
     "What is the name of the station?", r"bond street"),
    ("person_id", 117, "street; man in a dark T-shirt carrying a white bag; woman in a black dress holding a phone",
     "What is the man in the dark T-shirt carrying?", r"\bbag\b"),
    ("person_id", 171, "street; someone in a cream top and brown trousers very close to the camera",
     "What colour are the trousers of the person closest to the camera?", r"\bbrown\b"),
    ("anpr_test123", 3, "motorway in daylight; cars and lorries; nobody on foot",
     "Are there any people walking on the road?", NO),
    ("anpr_test123", 52, "motorway; a white car with a large TEST123 plate",
     "What is written on the large plate on the white car?", r"test\s*-?123"),
    ("anpr_test123_dark", 97, "the same motorway, very dark; several cars",
     "Is there a vehicle in this picture?", r"^yes\b|\b(car|vehicle)s?\b"),
    ("lowlight_real_dark", 31, "night camera; one person in a cap beside a parked car; palm trees",
     "What is the person standing next to?", r"\b(car|vehicle|suv)\b"),
    ("lowlight_real_dark", 85, "night camera; one person in a cap beside a parked car; palm trees",
     "How many people are there?", r"\b(one|1|a single)\b"),
    ("person_id_dark", 62, "very dark street by a station; many people walking",
     "Is there a dog in this picture?", NO),
]


def command(model: Path, config: SceneConfig) -> list[str]:
    worker = REPO / "backend" / "live" / "scene_worker.py"
    return [str(config.python), str(worker), str(model), config.device]


def installed_models(config: SceneConfig) -> list[Path]:
    candidates = [config.model, MODELS_DIR / "cosmos-reason2-2b", MODELS_DIR / "cosmos-reason2-8b"]
    return [m for m in dict.fromkeys(candidates) if (m / "config.json").is_file() and any(m.glob("*.safetensors"))]


def check_answers(config: SceneConfig) -> None:
    folder = OUTPUTS_DIR / "scene_check"
    folder.mkdir(parents=True, exist_ok=True)
    pictures = []
    for number, (clip, frame, *_rest) in enumerate(PICTURES, 1):
        video = cv2.VideoCapture(str(REPO / "uploads" / f"smoke_{clip}.mp4"))
        video.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = video.read()
        if not ok:
            raise SystemExit(f"missing test clip: uploads/smoke_{clip}.mp4")
        path = folder / f"{number:02d}_{clip}.jpg"
        cv2.imwrite(str(path), image)
        pictures.append(path)
    print(f"The 10 pictures are in {folder}\n")

    table = []
    for model in installed_models(config):
        print(f"=== {model.name} ({label_for(model)})\n")
        started = time.monotonic()
        process = ModelProcess(command(model, config), folder / "worker.log")  # full speed: no cameras are running
        right, seconds, memory = 0, [], 0.0
        try:
            process.wait_ready(config.load_timeout_sec)
            loaded = time.monotonic() - started
            for path, (_clip, _frame, facts, question, accepted) in zip(pictures, PICTURES):
                jpeg = small_jpeg(path.read_bytes(), config.max_side)
                said = []
                for prompt in (DESCRIBE_PROMPT, ASK_PROMPT.format(question=question)):
                    began = time.monotonic()
                    reply = process.ask(prompt, jpeg, config.max_tokens, config.timeout_sec)
                    seconds.append(time.monotonic() - began)
                    memory = max(memory, reply.get("memory_gb") or 0.0)
                    said.append(first_sentences(reply.get("text") or "") or f"(no answer: {reply.get('error')})")
                correct = re.search(accepted, said[1], re.IGNORECASE) is not None
                right += correct
                print(f"{path.name}\n  really there: {facts}\n  description:  {said[0]}\n"
                      f"  question:     {question}\n  answer:       {said[1]}   [{'right' if correct else 'WRONG'}]\n"
                      f"  time:         {seconds[-2]:.1f} s + {seconds[-1]:.1f} s\n", flush=True)
        except SceneError as exc:
            print(f"  STOPPED: {exc} (details in {folder / 'worker.log'})\n")
            continue
        finally:
            process.end()
        table.append((model.name, right, sum(seconds) / len(seconds), max(seconds), memory, loaded))

    print(f"{'model':<22}{'right':>8}{'average':>10}{'slowest':>10}{'memory':>10}{'loading':>10}")
    for name, right, mean, slowest, memory, loaded in table:
        print(f"{name:<22}{right:>5}/10{mean:>8.1f} s{slowest:>8.1f} s{memory:>7.1f} GB{loaded:>8.1f} s")
    print()


def check_fps(config: SceneConfig, seconds: float = 12.0) -> None:
    """Live Monitor's own camera session, with a target person and a zone. The
    longest pause is how much later an alarm could be noticed at worst."""
    temp = Path(tempfile.mkdtemp(prefix="drishti-scene-"))
    manager = CameraManager()  # its event log is never started, so nothing is saved
    references = sorted((REPO / "references" / "smoke_target").glob("*.jpg"))
    manager.add(name="Check", source=str(REPO / "uploads" / "smoke_person_id.mp4"), loop=True, camera_id="check",
                analysis=AnalysisSpec(person_id=bool(references), reference_photo_paths=references,
                                      zones=[Zone("z", "check", "ZONE", "rectangle", [(0.6, 0.6), (1.0, 1.0)])]))
    session = manager.get("check")
    session.evidence = EvidenceRecorder("check", temp)
    frames: list[float] = []
    problems: list[str] = []
    session.track_observers.append(lambda *_: frames.append(time.monotonic()))

    def measure(name: str, answers: list[float] | None = None) -> None:
        first = len(frames)
        start = time.monotonic()
        time.sleep(seconds)
        while answers == [] and not problems and time.monotonic() - start < config.timeout_sec:
            time.sleep(0.2)  # long enough for one whole answer
        times = [start, *frames[first:], time.monotonic()]
        pause = max(b - a for a, b in zip(times, times[1:]))
        note = f"{len(answers)} answers, {sum(answers) / len(answers):.1f} s each" if answers else ""
        print(f"{name:<34}{session.reader.status.measured_fps:>9.1f}{(len(times) - 2) / (times[-1] - start):>13.1f}"
              f"{pause:>13.2f} s   {note}", flush=True)

    print(f"Live speed, detector on {DEVICE}, at least {seconds:.0f} s each\n")
    print(f"{'Scene AI':<34}{'video fps':>9}{'analysis fps':>13}{'longest pause':>15}")
    session.start()
    try:
        deadline = time.monotonic() + 120
        while len(frames) < 20 and time.monotonic() < deadline:
            time.sleep(0.5)
        measure("off")
        # Only the first is how Drishti runs; the others show what that buys.
        cases = [("gpu", config.share), ("gpu", 1.0)] + ([("cpu", config.share)] if DEVICE != "cpu" else [])
        for device, share in cases:
            scene = SceneAI(replace(config, device=device, share=share), manager, evidence_root=temp, settings_path=temp / "s.json")
            scene.start()
            scene.set_enabled(True)
            stop, answers = threading.Event(), []
            problems.clear()

            def keep_asking() -> None:
                while not stop.is_set():
                    try:
                        record = scene.ask("check", "What is happening here?", asked_by="check",
                                           frame_id=scene.freeze("check"))
                        answers.append(record["data"]["seconds"])
                    except (SceneError, FileNotFoundError) as exc:
                        problems.append(str(exc))
                        stop.wait(1)

            try:
                while scene.status()["state"] == "loading":
                    time.sleep(0.2)
                if (device, share) == ("gpu", config.share):
                    measure("on, nothing to answer")
                asker = threading.Thread(target=keep_asking, daemon=True)
                asker.start()
                measure(f"answering, {device} {share:.0%} of the time", answers)
            finally:
                stop.set()
                scene.stop()
            if problems and not answers:
                print(f"  {device}: no answers ({problems[0]})")
    finally:
        session.stop()
        session.evidence.stop()
        shutil.rmtree(temp, ignore_errors=True)


def main() -> int:
    wanted = sys.argv[1:] or ["answers", "fps"]
    config = SceneConfig()
    if not config.python.is_file() or not installed_models(config):
        print(SETUP_HINT)
        return 1
    if "answers" in wanted:
        check_answers(config)
    if "fps" in wanted:
        check_fps(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
