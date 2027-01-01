"""The shape of a person: taken from a segmentation mask, moved with their box.

A shape is stored relative to the box it was found in. That is what lets an
outline follow someone on frames where detection is skipped: the tracker
predicts a new box, and the same shape is laid into it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

BBox = tuple[float, float, float, float]

# Masks come at a quarter to a half of the frame's resolution. Enlarging and
# smoothing them first turns the staircase edge into a line.
_UPSCALE = 2
# A separate piece smaller than this share of the largest one is a speck of
# background, not an arm seen past a pole.
_MIN_PIECE = 0.08
_MIN_AREA_PX = 12.0


@dataclass(frozen=True)
class PersonShape:
    contours: tuple[np.ndarray, ...]  # each (N, 2); 0..1 across the box it was found in
    foot: tuple[float, float]  # the lowest point, same units

    def points(self, bbox: BBox) -> list[np.ndarray]:
        """The outline in pixels, for the person in `bbox`."""
        x1, y1, x2, y2 = bbox
        scale, origin = np.array([x2 - x1, y2 - y1], np.float64), np.array([x1, y1], np.float64)
        return [c * scale + origin for c in self.contours]

    def lowest_point(self, bbox: BBox) -> tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return (float(x1 + self.foot[0] * (x2 - x1)), float(y1 + self.foot[1] * (y2 - y1)))


def shape_from_mask(mask: np.ndarray, bbox: BBox, frame_width: int, frame_height: int) -> PersonShape | None:
    """`mask` is one person's mask at the model's input size, which is the
    frame scaled to fit and centred between bars. None if it is empty."""
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    mask_h, mask_w = mask.shape
    gain = min(mask_w / frame_width, mask_h / frame_height)
    pad_x, pad_y = (mask_w - frame_width * gain) / 2, (mask_h - frame_height * gain) / 2

    # Only the part around the box: the rest of the mask is empty anyway.
    left, top = max(0, int(x1 * gain + pad_x) - 4), max(0, int(y1 * gain + pad_y) - 4)
    right, bottom = int(x2 * gain + pad_x) + 5, int(y2 * gain + pad_y) + 5
    crop = mask[top:bottom, left:right]
    if crop.size == 0 or not crop.any():
        return None
    crop = cv2.copyMakeBorder((crop > 0).astype(np.uint8) * 255, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    crop = cv2.resize(crop, None, fx=_UPSCALE, fy=_UPSCALE, interpolation=cv2.INTER_LINEAR)
    _, crop = cv2.threshold(cv2.GaussianBlur(crop, (5, 5), 0), 127, 255, cv2.THRESH_BINARY)

    found, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    areas = [cv2.contourArea(c) for c in found]
    if not areas or max(areas) < _MIN_AREA_PX:
        return None
    scale = np.array([x2 - x1, y2 - y1], np.float64)
    pieces = []
    for contour, area in zip(found, areas):
        if area < _MIN_PIECE * max(areas):
            continue
        points = cv2.approxPolyDP(contour, 0.7, True).reshape(-1, 2).astype(np.float64)
        # Back to frame pixels (from pixel centres), then to box units.
        points = (points + 0.5) / _UPSCALE - 1 + (left, top)
        pieces.append(((points - (pad_x, pad_y)) / gain - (x1, y1)) / scale)
    everything = np.concatenate(pieces)
    lowest = everything[:, 1].max()
    level = everything[everything[:, 1] >= lowest - 1.0 / max(1.0, (y2 - y1) * gain)]
    return PersonShape(tuple(pieces), (float(level[:, 0].mean()), float(lowest)))


def shapes_from_result(result, bboxes: list[BBox], class_ids: list[int], person_class_id: int = 0) -> list[PersonShape | None]:
    """One entry per detection in an Ultralytics result; None for anything
    that is not a person, or has no mask."""
    if getattr(result, "masks", None) is None:
        return [None] * len(bboxes)
    masks = result.masks.data.cpu().numpy()
    height, width = result.orig_shape
    return [
        shape_from_mask(mask, bbox, width, height) if cls == person_class_id else None
        for mask, bbox, cls in zip(masks, bboxes, class_ids)
    ]


class TrackMotion:
    """Where tracked people are between detections, from how fast they moved
    across the last few. Times are seconds, so it holds at any frame rate."""

    MAX_AHEAD_SEC = 0.5  # past this a guess is more likely wrong than right
    SMOOTHING = 0.5
    FORGET_SEC = 5.0

    def __init__(self):
        self._seen: dict[int, tuple[BBox, float, tuple[float, float]]] = {}

    def observe(self, track_id: int, bbox: BBox, timestamp_sec: float) -> None:
        """Record a real detection - never a predicted box, which would feed
        the guess back into itself."""
        velocity = (0.0, 0.0)
        previous = self._seen.get(track_id)
        if previous is not None:
            old, old_time, old_velocity = previous
            elapsed = timestamp_sec - old_time
            if elapsed <= 0:
                return
            if elapsed <= self.FORGET_SEC:
                measured = tuple((bbox[i] + bbox[i + 2] - old[i] - old[i + 2]) / 2 / elapsed for i in (0, 1))
                first = old_velocity == (0.0, 0.0)
                keep = 0.0 if first else self.SMOOTHING
                velocity = tuple(keep * o + (1 - keep) * m for o, m in zip(old_velocity, measured))
        self._seen[track_id] = (bbox, timestamp_sec, velocity)

    def velocity(self, track_id: int) -> tuple[float, float]:
        seen = self._seen.get(track_id)
        return seen[2] if seen else (0.0, 0.0)

    def box_at(self, track_id: int, timestamp_sec: float) -> BBox | None:
        seen = self._seen.get(track_id)
        if seen is None:
            return None
        return moved(seen[0], seen[2], timestamp_sec - seen[1])

    def prune(self, timestamp_sec: float) -> None:
        for tid in [t for t, s in self._seen.items() if timestamp_sec - s[1] > self.FORGET_SEC]:
            del self._seen[tid]


def moved(bbox: BBox, velocity: tuple[float, float], seconds: float) -> BBox:
    ahead = min(max(0.0, seconds), TrackMotion.MAX_AHEAD_SEC)
    dx, dy = velocity[0] * ahead, velocity[1] * ahead
    return (bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy)


@dataclass(frozen=True)
class Outline:
    """One person to draw. Kept as data, not pixels, because live view draws
    it again on every camera frame that arrives before the next analysis."""

    bbox: BBox
    label: str
    color: tuple[int, int, int]
    shape: PersonShape | None = None  # None: draw the box
    target: bool = False
    timestamp_sec: float = 0.0
    velocity: tuple[float, float] = field(default=(0.0, 0.0))  # pixels per second

    def bbox_at(self, at_sec: float | None) -> BBox:
        return self.bbox if at_sec is None else moved(self.bbox, self.velocity, at_sec - self.timestamp_sec)
