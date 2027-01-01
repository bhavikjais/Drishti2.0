"""Download YOLO11n-seg, the detector variant that also outlines each object.

    python scripts/download_seg_model.py           # download (6 MB)
    python scripts/download_seg_model.py --check   # and prove it returns masks

Saved as models/yolo11n-seg.pt, which git ignores. Nothing in Drishti uses it
yet. The weights are Ultralytics', AGPL-3.0 like yolo11n.pt (see
THIRD_PARTY_NOTICES.md).
"""
from __future__ import annotations

import argparse
import hashlib
import statistics
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from backend.config import MODELS_DIR, UPLOADS_DIR  # noqa: E402

URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt"
SHA256 = "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152"
MODEL_PATH = MODELS_DIR / "yolo11n-seg.pt"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download() -> bool:
    if MODEL_PATH.is_file() and _sha256(MODEL_PATH) == SHA256:
        print(f"already present: {MODEL_PATH}")
        return True
    partial = MODEL_PATH.with_suffix(".part")
    print(f"downloading {URL} (6 MB)...")
    urllib.request.urlretrieve(URL, partial)
    if _sha256(partial) != SHA256:
        partial.unlink()
        print("the download does not match the expected checksum; nothing was saved")
        return False
    partial.replace(MODEL_PATH)
    print(f"saved {MODEL_PATH}")
    return True


def check() -> bool:
    import cv2
    import torch
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(UPLOADS_DIR / "smoke_person_id.mp4"))
    frames = [frame for ok, frame in (cap.read() for _ in range(30)) if ok]
    cap.release()
    if not frames:
        print(f"no test clip in {UPLOADS_DIR}")
        return False
    passed = True
    for device in ("cpu", "mps"):
        if device == "mps" and not torch.backends.mps.is_available():
            print("mps: not available on this machine")
            continue
        model = YOLO(str(MODEL_PATH))
        times, most = [], 0
        for i, frame in enumerate(frames):
            start = time.perf_counter()
            result = model.predict(frame, device=device, verbose=False)[0]
            masks = 0 if result.masks is None else int(result.masks.data.flatten(1).any(1).sum())
            if i >= 10:  # the first frames warm the model up
                times.append((time.perf_counter() - start) * 1000)
                most = max(most, masks)
        print(f"{device}: {most} mask(s) in one frame, median {statistics.median(times):.1f} ms per frame")
        passed = passed and most > 0
    return passed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="run it on a test clip, on cpu and mps")
    args = ap.parse_args()
    return 0 if download() and (not args.check or check()) else 1


if __name__ == "__main__":
    sys.exit(main())
