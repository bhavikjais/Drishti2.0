"""Run two USB webcams together and check that an unplugged one comes back.

    python scripts/check_webcams.py --list
    python scripts/check_webcams.py                 5 minutes, then the unplug test
    python scripts/check_webcams.py --minutes 1 --skip-unplug

Mac only. Stop Drishti first: a webcam should have one user at a time. This
measures the cameras themselves, without detection, through the same reader
Live Mode uses. No pictures are saved.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.core import mac_webcam  # noqa: E402
from backend.core.video import LiveStreamReader  # noqa: E402

STALL_SEC = 3.0  # a feed silent for longer than this counts as an outage
UNPLUG_WAIT_SEC = 180.0


class Feed:
    """One webcam being read continuously in its own thread."""

    def __init__(self, name: str, source: str):
        self.name = name
        self.reader = LiveStreamReader(source)
        self.frames = 0
        self.last = time.monotonic()
        self.longest_gap = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        for _ in self.reader:
            now = time.monotonic()
            if self.frames:
                self.longest_gap = max(self.longest_gap, now - self.last)
            self.frames += 1
            self.last = now

    def stop(self) -> None:
        """Let the reading thread finish and close its own camera: ending
        Python while it is inside OpenCV aborts the process."""
        self._thread.join(timeout=20.0)

    @property
    def silent_for(self) -> float:
        return time.monotonic() - self.last

    @property
    def live(self) -> bool:
        return self.frames > 0 and self.silent_for < STALL_SEC


def run_together(feeds: list[Feed], seconds: float, every: float = 10.0) -> bool:
    start = time.monotonic()
    first = [f.frames for f in feeds]
    for f in feeds:
        f.longest_gap = 0.0
    slowest = [float("inf")] * len(feeds)
    previous, previous_at = list(first), start
    while (left := start + seconds - time.monotonic()) > 0:
        time.sleep(min(every, left))
        now = time.monotonic()
        rates = [(f.frames - p) / (now - previous_at) for f, p in zip(feeds, previous)]
        slowest = [min(a, b) for a, b in zip(slowest, rates)]
        previous, previous_at = [f.frames for f in feeds], now
        elapsed = int(now - start)
        print(f"{elapsed // 60}:{elapsed % 60:02d}  " + "   ".join(
            f"{f.name}: {r:4.1f} fps" + ("" if f.live else f" ({f.reader.status.error or 'no picture'})")
            for f, r in zip(feeds, rates)), flush=True)
    took = time.monotonic() - start
    passed = True
    for f, before, low in zip(feeds, first, slowest):
        gap = max(f.longest_gap, f.silent_for)
        ok = f.frames > before and gap < STALL_SEC
        passed &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {f.name}: average {(f.frames - before) / took:.1f} fps, "
              f"slowest stretch {low:.1f} fps, longest gap {gap:.1f} s, "
              f"{f.reader.status.width}x{f.reader.status.height} for analysis")
    return passed


def wait_until(condition, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.1)
    return False


def check_unplug(feeds: list[Feed]) -> bool:
    print("\nNow UNPLUG ONE webcam. Leave the other one alone.", flush=True)
    if not wait_until(lambda: any(not f.live for f in feeds), UNPLUG_WAIT_SEC):
        print("FAIL  no webcam was unplugged in time")
        return False
    lost = next(f for f in feeds if not f.live)
    others = [f for f in feeds if f is not lost]
    for f in others:
        f.longest_gap = 0.0
    print(f"{lost.name} is gone. Plug it back into the SAME USB port.", flush=True)
    lost_at, frames = lost.last, lost.frames
    if not wait_until(lambda: lost.frames > frames + 10 and lost.live, UNPLUG_WAIT_SEC):
        print(f"FAIL  {lost.name} did not come back: {lost.reader.status.error}")
        return False
    print(f"PASS  {lost.name} came back by itself, {time.monotonic() - lost_at:.0f} s after it was unplugged")
    passed = True
    for f in others:
        ok = f.live and f.longest_gap < STALL_SEC
        passed &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {f.name} kept running (longest gap {f.longest_gap:.1f} s)")
    print("Both together again for 20 seconds:")
    return run_together(feeds, 20.0) and passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="name the cameras and stop")
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--use", help="two numbers from --list, e.g. 1,3, if more than two USB webcams are connected")
    parser.add_argument("--skip-unplug", action="store_true")
    args = parser.parse_args()
    if not mac_webcam.is_mac():
        print("This check is for a Mac.")
        return 2

    listing = mac_webcam.list_cameras()
    usb = [d for d in listing["devices"] if d["kind"] == "usb"]
    for number, d in enumerate(usb, 1):
        print(f"USB webcam {number}: {d['name']}  [{d['id']}]")
    for d in listing["devices"]:
        if d["kind"] != "usb":
            print(f"Not used: {d['name']} ({d['kind']})")
    print(f"Camera permission: {listing['permission']}")
    if args.list:
        return 0

    if listing["permission"] == "not_asked":
        print("macOS is asking to use the camera. Press Allow.", flush=True)
        mac_webcam.ask_permission().wait()
        listing = mac_webcam.list_cameras()
    if listing["permission"] != "granted":
        print("\nCamera permission is off. To turn it on:")
        for number, step in enumerate(mac_webcam.PERMISSION_STEPS[:3], 1):
            print(f"  {number}. {step}")
        print("  4. Run this command again.")
        return 1

    try:
        chosen = [usb[int(n) - 1] for n in args.use.split(",")] if args.use else usb
    except (ValueError, IndexError):
        parser.error("--use needs numbers from --list, e.g. 1,2")
    if len(chosen) != 2 or chosen[0] is chosen[1]:
        print(f"\nThis check needs exactly two USB webcams; {len(chosen)} selected.")
        return 1

    names = [d["name"] for d in chosen]
    if names[0] == names[1]:
        names = [f"{names[0]} ({n})" for n in (1, 2)]
    feeds = [Feed(n, mac_webcam.source_for(d["id"])) for n, d in zip(names, chosen)]
    try:
        print("\nStarting both webcams...", flush=True)
        if not wait_until(lambda: all(f.live for f in feeds), 40.0):
            for f in feeds:
                if not f.live:
                    print(f"FAIL  {f.name}: {f.reader.status.error or 'no picture'}")
            return 1
        passed = run_together(feeds, args.minutes * 60)
        if not args.skip_unplug:
            passed = check_unplug(feeds) and passed
        print("\nALL PASSED" if passed else "\nSOMETHING FAILED - see the FAIL lines above")
        return 0 if passed else 1
    finally:
        for f in feeds:
            f.reader.stop()
        for f in feeds:
            f.stop()


if __name__ == "__main__":
    sys.exit(main())
