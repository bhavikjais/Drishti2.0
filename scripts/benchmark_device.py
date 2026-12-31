"""Which device should run the detector? OpenVINO INT8 and PyTorch on the CPU
against PyTorch on Apple's GPU ("mps"), on the same frames.

    python scripts/benchmark_device.py [--frames 40] [--seconds 10]

Three checks, for every option this machine has:

  speed       median and p95 ms per frame of the detector alone, after a
              warm-up; the GPU is synchronised before each timer stop
  agreement   boxes matched (same class, IoU >= 0.5) against yolo11n.pt on the
              CPU, both ways: "found" is the share of the CPU's boxes this
              option also has, "extra" the share of its own the CPU lacks
  two cameras two threads, each with its own ObjectTracker as live mode has,
              running for --seconds

Each option runs in its own process, so a hard crash in the GPU driver is
reported instead of ending the benchmark. Read-only: changes no settings. Act
on the result through MAC_DEFAULT_DEVICE in backend/config.py.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import (  # noqa: E402
    UPLOADS_DIR, YOLO_OPENVINO_MODEL_PATH, YOLO_PT_MODEL_PATH, TrackerConfig,
)

REFERENCE = "pt-cpu"
OPTIONS = {
    REFERENCE: (YOLO_PT_MODEL_PATH, "cpu"),
    "int8-cpu": (YOLO_OPENVINO_MODEL_PATH, "cpu"),
    "pt-mps": (YOLO_PT_MODEL_PATH, "mps"),
}
CLIPS = ("smoke_person_id.mp4", "smoke_anpr_test123.mp4", "smoke_lowlight_real_dark.mp4")
WARMUP = 10


def load_frames(per_clip: int) -> list[list]:
    """per_clip frames spread evenly over each clip, one list per clip."""
    clips = []
    for name in CLIPS:
        cap = cv2.VideoCapture(str(UPLOADS_DIR / name))
        step = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // per_clip)
        frames, i = [], 0
        while len(frames) < per_clip:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                frames.append(frame)
            i += 1
        cap.release()
        if frames:
            clips.append(frames)
    if not clips:
        sys.exit(f"no benchmark clips in {UPLOADS_DIR}")
    return clips


def synchronize(device: str) -> None:
    if device == "mps":
        import torch

        torch.mps.synchronize()


def measure(name: str, per_clip: int) -> dict:
    from ultralytics import YOLO

    model_path, device = OPTIONS[name]
    cfg = TrackerConfig()
    classes = [cfg.person_class_id, *cfg.vehicle_class_ids]
    model = YOLO(str(model_path), task="detect")

    def detect(frame):
        synchronize(device)
        start = time.perf_counter()
        boxes = model.predict(frame, conf=cfg.confidence, iou=cfg.iou, classes=classes,
                              device=device, verbose=False)[0].boxes
        synchronize(device)
        return (time.perf_counter() - start) * 1000, boxes

    times, found = [], []
    for frames in load_frames(per_clip):
        for i in range(WARMUP):  # per clip: a new frame shape is slow at first
            detect(frames[i % len(frames)])
        for frame in frames:
            ms, boxes = detect(frame)
            times.append(ms)
            found.append([[int(c), *map(float, b)] for c, b in zip(boxes.cls.cpu(), boxes.xyxy.cpu())])
    return {"times": times, "boxes": found}


def two_cameras(name: str, per_clip: int, seconds: float) -> dict:
    from backend.core.tracker import ObjectTracker

    model_path, device = OPTIONS[name]
    base = TrackerConfig()
    cfg = replace(base, model_path=model_path, device=device, detection_stride=1)
    clips = load_frames(per_clip)
    counts, errors = [0, 0], []
    ready = threading.Barrier(2)
    trackers = [ObjectTracker(cfg, class_ids=(base.person_class_id, *base.vehicle_class_ids)) for _ in range(2)]

    def camera(slot: int) -> None:
        try:
            frames = clips[slot % len(clips)]
            for i in range(WARMUP):
                trackers[slot].update(frames[i % len(frames)])
            ready.wait(timeout=120)
            end = time.perf_counter() + seconds
            while time.perf_counter() < end:
                trackers[slot].update(frames[counts[slot] % len(frames)])
                counts[slot] += 1
        except Exception as exc:
            errors.append(f"camera {slot + 1}: {type(exc).__name__}: {exc}")
            ready.abort()

    threads = [threading.Thread(target=camera, args=(slot,)) for slot in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return {"fps": [c / seconds for c in counts], "errors": errors}


def iou(a: list, b: list) -> float:
    w = min(a[3], b[3]) - max(a[1], b[1])
    h = min(a[4], b[4]) - max(a[2], b[2])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter)


def matched_share(wanted: list, have: list) -> float:
    """Share of the wanted boxes that have a same-class partner, one to one."""
    total = hits = 0
    for want, others in zip(wanted, have):
        free = list(others)
        total += len(want)
        for box in want:
            best = max((o for o in free if o[0] == box[0]), key=lambda o: iou(box, o), default=None)
            if best is not None and iou(box, best) >= 0.5:
                free.remove(best)
                hits += 1
    return hits / total if total else 1.0


def run_child(mode: str, name: str, args: argparse.Namespace) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        proc = subprocess.run(
            [sys.executable, __file__, "--child", mode, "--option", name, "--out", str(out),
             "--frames", str(args.frames), "--seconds", str(args.seconds)],
            capture_output=True, text=True, errors="replace",
        )
        if proc.returncode == 0 and out.is_file():
            return json.loads(out.read_text())
        tail = "\n    ".join(proc.stderr.strip().splitlines()[-4:])
        if "PYTORCH_ENABLE_MPS_FALLBACK" in proc.stderr:
            tail += "\n    -> an operation is missing on mps: PYTORCH_ENABLE_MPS_FALLBACK=1 is needed"
        return {"failed": f"exit code {proc.returncode}\n    {tail}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=40, help="frames per clip")
    ap.add_argument("--seconds", type=float, default=10, help="length of the two-camera run")
    ap.add_argument("--child", choices=("measure", "cameras"), help=argparse.SUPPRESS)
    ap.add_argument("--option", choices=OPTIONS, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        result = (measure(args.option, args.frames) if args.child == "measure"
                  else two_cameras(args.option, args.frames, args.seconds))
        args.out.write_text(json.dumps(result))
        return 0

    import torch

    names = [n for n, (_, device) in OPTIONS.items() if device != "mps" or torch.backends.mps.is_available()]
    if "pt-mps" not in names:
        print("mps is not available on this machine: measuring the cpu options only\n")
    single = {n: run_child("measure", n, args) for n in names}
    double = {n: run_child("cameras", n, args) for n in names}

    reference = single[REFERENCE].get("boxes")
    print(f"{'option':<10}{'median ms':>11}{'p95 ms':>9}{'found':>8}{'extra':>8}   two cameras, fps each")
    for n in names:
        r, d = single[n], double[n]
        if "failed" in r:
            row = f"{n:<10}  FAILED"
        else:
            p95 = statistics.quantiles(r["times"], n=20)[-1]
            row = f"{n:<10}{statistics.median(r['times']):>11.1f}{p95:>9.1f}"
            row += (f"{matched_share(reference, r['boxes']):>8.1%}{1 - matched_share(r['boxes'], reference):>8.1%}"
                    if reference is not None else f"{'-':>8}{'-':>8}")
        problem = d.get("failed") or "; ".join(d["errors"])
        print(row + "   " + ("FAILED" if problem else " + ".join(f"{f:.1f}" for f in d["fps"])))
        for text in filter(None, (r.get("failed"), problem)):
            print(f"    {text}")
    ok = [single[n] for n in names if "failed" not in single[n]]
    if ok:
        print(f"\n{len(ok[0]['times'])} frames from {len(CLIPS)} clips, {WARMUP} warm-up frames per clip discarded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
