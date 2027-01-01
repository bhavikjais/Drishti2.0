"""Frames per second with outlines off (Box) and on (Outline), measured.

Runs the real pipeline over the demo clip as fast as it will go, with the
settings Live Monitor uses. Takes about a minute.

    python scripts/benchmark_outlines.py
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import DEVICE, OUTLINE_MODEL_MISSING, outlines_available  # noqa: E402
from backend.core.output import draw_outline  # noqa: E402
from backend.core.video import VideoReader  # noqa: E402
from backend.live.live_config import live_tracker_config  # noqa: E402
from backend.modules.zone.geometry import Zone  # noqa: E402
from backend.orchestrator import CombinedPipeline, OrchestratorRequest  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CLIP = REPO / "uploads" / "smoke_person_id.mp4"
REFERENCES = sorted((REPO / "references" / "smoke_target").glob("*.jpg"))
WARM_UP, FRAMES = 10, 60


def measure(overlay: str, **modules) -> tuple[float, float, float]:
    """(fps, ms to draw everyone on a frame, people per frame)"""
    stamps, drawing, people = [], [], []
    reader = VideoReader(CLIP)

    class FirstFrames:
        def __getattr__(self, name):
            return getattr(reader, name)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            reader.close()

        def __iter__(self):
            for frame in reader:
                if frame.index >= WARM_UP + FRAMES:
                    return
                self.image = frame.image
                yield frame

    source = FirstFrames()

    def draw(outlines):  # what Live Monitor does for each frame it shows
        started = time.perf_counter()
        for outline in outlines:
            draw_outline(source.image, outline)
        drawing.append((time.perf_counter() - started) * 1000)
        people.append(len(outlines))

    request = OrchestratorRequest(tracker_config=live_tracker_config(), overlay=overlay,
                                  outline_sink=draw if overlay == "outline" else None, **modules)
    CombinedPipeline(request).run(reader=source, write_output=False,
                                  frame_callback=lambda *_: stamps.append(time.perf_counter()))
    fps = (len(stamps) - WARM_UP) / (stamps[-1] - stamps[WARM_UP - 1])
    return fps, statistics.median(drawing) if drawing else 0.0, statistics.mean(people) if people else 0.0


def main() -> int:
    if not CLIP.is_file():
        print(f"missing demo clip: {CLIP}")
        return 1
    if not outlines_available():
        print(OUTLINE_MODEL_MISSING)
        return 1
    zone = {"zones": [Zone("z", "v", "ZONE", "rectangle", [(0.6, 0.6), (1.0, 1.0)])]}
    target = {"enable_person_id": True, "reference_photo_paths": REFERENCES}
    setups = [("Zone", zone)]
    if REFERENCES:
        setups.append(("Target person + zone", {**zone, **target}))
    print(f"device: {DEVICE}, {FRAMES} frames of {CLIP.name}\n")
    print(f"{'modules':<24}{'Box fps':>10}{'Outline fps':>14}{'drawing':>12}{'people':>9}")
    for name, modules in setups:
        box, _, _ = measure("box", **modules)
        outline, ms, people = measure("outline", **modules)
        print(f"{name:<24}{box:>10.1f}{outline:>14.1f}{ms:>9.1f} ms{people:>9.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
