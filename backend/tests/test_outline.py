"""Outline mode: tracing a person's shape instead of boxing them.

Written before the code. Most use made-up masks so the geometry is exact; the
ones marked with the seg model run it on the bundled clip.
"""
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.api import live as live_api
from backend.app import app
from backend.config import UPLOADS_DIR, YOLO_SEG_MODEL_PATH, TrackerConfig, ZoneConfig
from backend.core import tracker as tracker_module
from backend.core.outline import Outline, PersonShape, TrackMotion, shape_from_mask
from backend.core.output import RED, draw_outline
from backend.core.tracker import ObjectTracker, Track
from backend.core.video import VideoReader
from backend.live.camera_manager import camera_manager
from backend.live.live_config import AnalysisSpec, Camera
from backend.live.live_session import LiveSession
from backend.modules.person_id import custom_tracker
from backend.modules.person_id.custom_tracker import PersonBotSortTracker
from backend.modules.zone.geometry import Zone, footpoint, ground_point
from backend.modules.zone.state import ZoneMonitor
from backend.orchestrator import CombinedPipeline, OrchestratorError, OrchestratorRequest
from backend.orchestrator_overlay import person_outlines

client = TestClient(app)
CLIP = UPLOADS_DIR / "smoke_person_id.mp4"
needs_model = pytest.mark.skipif(not YOLO_SEG_MODEL_PATH.is_file() or not CLIP.is_file(),
                                 reason="needs yolo11n-seg.pt and the demo clip")


def person_mask(w=200, h=200):
    """A 'person' inside box (50, 20, 150, 180): a body, and one leg reaching
    lower on the left. Returned as the model would for a 200x200 frame."""
    mask = np.zeros((h, w), np.uint8)
    mask[20:140, 70:130] = 1   # body
    mask[140:180, 70:90] = 1   # the leading leg, lowest at y=180
    mask[140:160, 110:130] = 1  # the other leg
    return mask


BOX = (50, 20, 150, 180)


def shape():
    return shape_from_mask(person_mask(), BOX, 200, 200)


# --- the shape ---------------------------------------------------------------

def test_shape_follows_the_mask_not_the_box():
    drawn = np.zeros((200, 200), np.uint8)
    cv2.fillPoly(drawn, [p.round().astype(int) for p in shape().points(BOX)], 1)
    mask = person_mask()
    overlap = (drawn & mask).sum() / (drawn | mask).sum()
    assert overlap > 0.93
    assert drawn[30, 55] == 0  # inside the box, outside the person


def test_shape_moves_and_scales_with_the_box():
    still = shape().points(BOX)[0]
    moved = shape().points((60, 25, 160, 185))[0]
    assert np.allclose(moved - still, (10, 5), atol=1e-3)
    bigger = shape().points((50, 20, 250, 340))[0]
    assert np.ptp(bigger[:, 0]) == pytest.approx(2 * np.ptp(still[:, 0]), rel=1e-3)


def test_letterboxed_mask_lands_in_the_right_place():
    """The model sees 1280x720 as 640x384 with 12px bars above and below."""
    mask = np.zeros((384, 640), np.uint8)
    mask[12 + 50:12 + 250, 100:150] = 1
    x, y, w, h = cv2.boundingRect(
        shape_from_mask(mask, (200, 100, 300, 500), 1280, 720).points((200, 100, 300, 500))[0].round().astype(np.int32))
    assert (x, y) == (pytest.approx(200, abs=4), pytest.approx(100, abs=4))
    assert (w, h) == (pytest.approx(100, abs=6), pytest.approx(400, abs=6))


def test_specks_are_dropped_and_an_empty_mask_gives_no_shape():
    mask = person_mask()
    mask[176:179, 140:143] = 1
    assert len(shape_from_mask(mask, BOX, 200, 200).contours) == 1
    assert shape_from_mask(np.zeros((200, 200), np.uint8), BOX, 200, 200) is None


def test_lowest_point_is_the_lowest_foot_and_moves_with_the_box():
    x, y = shape().lowest_point(BOX)
    assert 70 <= x <= 90 and y == pytest.approx(180, abs=2)
    mx, my = shape().lowest_point((60, 25, 160, 185))
    assert (mx - x, my - y) == (pytest.approx(10), pytest.approx(5))


# --- zone checks -------------------------------------------------------------

def test_zone_point_uses_the_mask_and_falls_back_to_the_box():
    with_mask = Track(1, BOX, 0, 0.9, shape=shape())
    without = Track(2, BOX, 0, 0.9)
    assert ground_point(with_mask) == shape().lowest_point(BOX)
    assert ground_point(without) == footpoint(BOX) == (100.0, 180)


def test_heading_is_measured_on_the_box_so_steps_are_not_a_change_of_direction():
    """The lowest foot swaps sides with every step. Used for direction, that
    would look like someone darting sideways towards a zone beside them."""
    zone = [(300, 0), (400, 0), (400, 400), (300, 400)]
    stepping, steady = ZoneMonitor("z"), ZoneMonitor("z")
    for i in range(20):
        foot = {1: (200 + (45 if (i // 5) % 2 else -45), 300.0)}
        body = {1: (200.0, 300.0)}
        stepping.update(foot, i, i * 0.1, zone)
        steady.update(foot, i, i * 0.1, zone, heading_points=body)
    assert [e.type for e in steady.events] == []
    assert any(e.type == "ZONE_APPROACH" for e in stepping.events)


# --- both trackers carry the shape -------------------------------------------

class FakeYolo:
    """One person moving right 10px per call, with a mask that matches."""
    with_masks = True

    def __init__(self, path=None, *_, **__):
        self.path = str(path)
        self.calls = 0

    def _result(self):
        dx = 10 * self.calls
        self.calls += 1
        mask = np.roll(person_mask(400, 200), dx, axis=1)
        box = torch.tensor([[50.0 + dx, 20, 150 + dx, 180]])

        class Boxes(SimpleNamespace):
            def cpu(self):
                return self

            def numpy(self):
                return SimpleNamespace(**{k: v.numpy() for k, v in vars(self).items()})

        boxes = Boxes(xyxy=box, conf=torch.tensor([0.9]), cls=torch.tensor([0.0]), id=torch.tensor([7.0]),
                      xywh=torch.tensor([[100.0 + dx, 100, 100, 160]]))
        masks = SimpleNamespace(data=torch.tensor(mask[None])) if self.with_masks else None
        return [SimpleNamespace(boxes=boxes, masks=masks, orig_shape=(200, 400))]

    def track(self, *_, **__):
        return self._result()

    predict = track


@pytest.fixture
def fake_yolo(monkeypatch):
    monkeypatch.setattr(tracker_module, "YOLO", FakeYolo)
    monkeypatch.setattr(custom_tracker, "YOLO", FakeYolo)
    monkeypatch.setattr(FakeYolo, "with_masks", True)
    return FakeYolo


FRAME = np.zeros((200, 400, 3), np.uint8)


def test_tracker_loads_the_seg_model_only_for_outlines_of_people(fake_yolo):
    def model(outlines, classes):
        return ObjectTracker(TrackerConfig(outlines=outlines), class_ids=classes)._model.path
    assert model(True, (0, 2)) == str(YOLO_SEG_MODEL_PATH)
    assert model(True, (2, 3)) == model(False, (0, 2)) == str(TrackerConfig().model_path)


def test_outline_moves_with_the_predicted_box_on_skipped_frames(fake_yolo):
    tracker = ObjectTracker(TrackerConfig(outlines=True, detection_stride=2), class_ids=(0,))
    frames = [tracker.update(FRAME)[0] for _ in range(4)]
    assert [t.propagated for t in frames] == [False, True, False, True]
    assert all(t.track_id == 7 and t.shape is not None for t in frames)
    detected, predicted = frames[2], frames[3]
    assert predicted.bbox[0] > detected.bbox[0]
    shift = predicted.shape.points(predicted.bbox)[0] - detected.shape.points(detected.bbox)[0]
    assert np.allclose(shift, (predicted.bbox[0] - detected.bbox[0], 0), atol=0.01)


def test_tracker_without_a_mask_still_tracks(fake_yolo, monkeypatch):
    monkeypatch.setattr(FakeYolo, "with_masks", False)
    track = ObjectTracker(TrackerConfig(outlines=True), class_ids=(0,)).update(FRAME)[0]
    assert track.track_id == 7 and track.shape is None


def test_person_tracker_carries_the_shape_and_says_when_it_looked(fake_yolo):
    reid = SimpleNamespace(embed_batch=lambda crops: [np.ones(8, np.float32) for _ in crops])
    tracker = PersonBotSortTracker("x.pt", reid, detection_stride=2)
    first = tracker.update(FRAME)
    assert tracker.detected and first[0].shape is not None
    tracker.update(FRAME)
    assert not tracker.detected


# --- motion between detections -----------------------------------------------

def test_motion_predicts_forward_and_stops_guessing():
    motion = TrackMotion()
    for i in range(5):
        motion.observe(1, (100 + 20 * i, 50, 200 + 20 * i, 250), i * 0.1)  # 200 px/s
    assert motion.box_at(1, 0.5)[0] == pytest.approx(200, abs=3)
    capped = motion.box_at(1, 0.4 + TrackMotion.MAX_AHEAD_SEC)
    assert motion.box_at(1, 60.0) == capped
    assert motion.box_at(99, 1.0) is None


# --- drawing -----------------------------------------------------------------

def changed(image, base):
    return cv2.absdiff(image, base).max(axis=2)


def drawn(target, **extra):
    base = np.full((240, 300, 3), 90, np.uint8)
    image = base.copy()
    draw_outline(image, Outline(bbox=BOX, label="", color=RED if target else (255, 170, 60),
                                shape=shape(), target=target, **extra))
    return image, base


def test_target_is_a_glowing_red_outline_with_a_light_fill():
    image, base = drawn(target=True)
    b, g, r = (int(v) for v in image[80, 100])  # the middle of the body
    assert r > b == g and 90 < r < 150  # tinted red, still see-through
    edge = image[80, 66:75].astype(int)
    assert (edge[:, 2] - edge[:, 0]).max() > 180  # solid red line
    glow = image[80, 60].astype(int)
    assert 5 < glow[2] - glow[0] < 180  # fading out beyond it
    assert np.array_equal(image[30, 20], base[30, 20])


def test_other_people_get_a_thinner_outline_without_a_fill():
    other, base = drawn(target=False)
    target, _ = drawn(target=True)
    assert np.array_equal(other[80, 100], base[80, 100])
    assert 0 < (changed(other, base) > 60).sum() < 0.6 * (changed(target, base) > 60).sum()


def test_no_mask_falls_back_to_the_box_and_labels_stay():
    base = np.zeros((240, 300, 3), np.uint8)
    boxed, labelled = base.copy(), base.copy()
    draw_outline(boxed, Outline(bbox=BOX, label="", color=RED, shape=None, target=True))
    assert boxed[100, 50, 2] == 255 and boxed[100, 150, 2] == 255
    draw_outline(labelled, Outline(bbox=(50, 60, 150, 220), label="TARGET", color=RED, shape=None, target=True))
    assert labelled[40:58, 55:110].max() == 255


def test_outline_is_drawn_where_the_person_has_got_to():
    image = np.zeros((240, 300, 3), np.uint8)
    outline = Outline(bbox=BOX, label="", color=RED, shape=shape(), target=True,
                      timestamp_sec=10.0, velocity=(100.0, 0.0))
    draw_outline(image, outline, at_sec=10.3)
    later = np.zeros_like(image)
    draw_outline(later, Outline(bbox=(80, 20, 180, 180), label="", color=RED, shape=shape(), target=True))
    assert np.abs(image.astype(int) - later).max() <= 2


def test_an_outline_off_the_edge_does_not_crash():
    image = np.zeros((100, 100, 3), np.uint8)
    for box in ((-60, -40, 40, 120), (90, 90, 190, 250), (500, 500, 600, 700)):
        draw_outline(image, Outline(bbox=box, label="X", color=RED, shape=shape(), target=True))


# --- who gets which outline --------------------------------------------------

def outlines_for(**kw):
    defaults = dict(people={}, vehicle_ids=(2,), track_class={}, zone_inside={}, behavior_until={}, frame_index=0,
                    timestamp_sec=1.0, motion=TrackMotion(), target=None, target_tid=None, candidates={})
    return person_outlines(**{**defaults, **kw})


def test_only_the_target_is_red_and_everyone_keeps_a_label():
    people = {i: Track(i, (i * 100, 0, i * 100 + 50, 100), 0, 0.9, shape=shape()) for i in (1, 2, 3, 4)}
    result = outlines_for(people=people, zone_inside={2: "INSIDE"}, behavior_until={3: 10},
                          target=(people[1].bbox, shape()), target_tid=1)
    assert [o.target for o in result].count(True) == 1
    assert result[-1].target and result[-1].label == "TARGET"  # drawn last, on top
    others = {o.label: o.color for o in result[:-1]}
    assert set(others) == {"PERSON #2", "PERSON #3", "PERSON #4"}
    assert RED not in others.values()
    assert len(set(others.values())) == 3  # in a zone, behaving oddly, neither


# --- live view ---------------------------------------------------------------

def test_live_view_leaves_no_ghost_of_where_the_person_was(monkeypatch):
    """Live pastes what the analysis drew onto newer camera frames. A
    see-through fill pasted that way would carry the old picture with it."""
    session = LiveSession(Camera("c", "C", "0", overlay="outline"))
    published = []
    monkeypatch.setattr(session, "_publish", published.append)
    old = np.full((240, 400, 3), 40, np.uint8)
    old[60:120, 80:120] = 250  # something bright on the person, then
    session._before_analysis(old)
    session._set_outlines([Outline(bbox=BOX, label="", color=RED, shape=shape(), target=True,
                                   timestamp_sec=1.0, velocity=(300.0, 0.0))])
    session._on_analysed_frame(old.copy(), [])
    new = np.full((240, 400, 3), 40, np.uint8)
    session._on_camera_frame(SimpleNamespace(image=new, timestamp_sec=1.4))  # 120px further on
    shown = published[-1]
    assert shown[90, 100].max() < 60  # nothing bright left behind
    assert shown[80, 220, 2] > shown[80, 220, 0]  # the fill is where the person is now
    assert new.max() == 40  # the camera's own frame was not drawn on


# --- the switch --------------------------------------------------------------

@pytest.fixture
def camera():
    created = client.post("/api/live/cameras", json={"name": "T", "source": "0", "start": False}).json()
    yield created
    client.delete(f"/api/live/cameras/{created['camera_id']}")


def test_switch_is_box_by_default_and_remembered_per_camera(camera, monkeypatch):
    monkeypatch.setattr(live_api, "outlines_available", lambda: True)
    url = f"/api/live/cameras/{camera['camera_id']}/overlay"
    assert camera["overlay"] == "box"
    assert client.post(url, json={"mode": "outline"}).json()["overlay"] == "outline"
    assert camera_manager.get(camera["camera_id"]).camera.overlay == "outline"
    assert client.post(url, json={"mode": "box"}).json()["overlay"] == "box"
    assert client.post(url, json={"mode": "hologram"}).status_code == 422


def test_switch_explains_a_missing_model(camera, monkeypatch):
    monkeypatch.setattr(live_api, "outlines_available", lambda: False)
    response = client.post(f"/api/live/cameras/{camera['camera_id']}/overlay", json={"mode": "outline"})
    assert response.status_code == 409
    assert "download_seg_model.py" in response.json()["detail"]
    assert camera_manager.get(camera["camera_id"]).camera.overlay == "box"


def test_outline_needs_no_other_module_live_but_an_empty_box_run_is_still_refused():
    assert LiveSession(Camera("c", "C", "0", overlay="outline"))._analysing_wanted
    assert not LiveSession(Camera("c", "C", "0"))._analysing_wanted
    with pytest.raises(OrchestratorError):
        CombinedPipeline(OrchestratorRequest()).run("x.mp4", "y.mp4")


def test_a_deliberate_restart_is_not_reported_as_an_outage(monkeypatch):
    """Pressing the switch sounded "possible sabotage": while the old capture
    wound down, the camera read as reconnecting."""
    session = LiveSession(Camera("c", "C", "0"))
    monkeypatch.setattr(LiveSession, "is_running", True)  # the thread has not exited yet
    session._last_health = "CAMERA_ONLINE"
    session.reader.status.state = "stopped"
    session._stopping = True
    assert session.check_health() is None
    session._stopping = False  # nobody asked: a real outage still counts
    assert session.check_health()["type"] == "CAMERA_OFFLINE"


# --- the real model ----------------------------------------------------------

class Clip:
    """The first frames of the demo clip, as a reader."""
    def __init__(self, frames):
        self._reader, self._left = VideoReader(CLIP), frames

    def __getattr__(self, name):
        return getattr(self._reader, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._reader.close()

    def __iter__(self):
        for frame in self._reader:
            if self._left <= 0:
                return
            self._left -= 1
            yield frame


def run_clip(overlay, frames=40, **kw):
    images, sinks, seen = [], [], []
    request = OrchestratorRequest(
        zones=[Zone("z", "v", "Z", "rectangle", [(0.0, 0.5), (1.0, 1.0)])], overlay=overlay,
        zone_config=ZoneConfig(approach_prediction_sec=0), observe_tracks=lambda _i, t: seen.append(t), **kw)
    result = CombinedPipeline(request).run(
        reader=Clip(frames), write_output=False, frame_callback=lambda image, ev: (images.append(image), sinks.extend(ev)))
    return result, images, sinks, seen


@needs_model
def test_real_clip_same_alerts_steady_ids_and_shapes_on_every_frame():
    _, _, box_events, _ = run_clip("box")
    outlines = []
    _, _, outline_events, seen = run_clip("outline", outline_sink=outlines.append)
    kinds = lambda events: {e["type"] for e in events}
    assert "ZONE_ENTRY" in kinds(box_events) and kinds(outline_events) >= {"ZONE_ENTRY"}
    assert len(outlines) == 40
    first = {t[0] for t in seen[1] if t[1] == 0}
    last = {t[0] for t in seen[-1] if t[1] == 0}
    assert len(first & last) >= len(first) * 0.5
    shapes = [o.shape is not None for frame in outlines for o in frame]
    assert shapes and np.mean(shapes) > 0.95


@needs_model
def test_real_clip_outline_video_is_drawn_and_box_mode_is_untouched():
    _, outlined, _, _ = run_clip("outline", frames=3)
    _, boxed, _, _ = run_clip("box", frames=3)
    assert outlined[-1].shape == boxed[-1].shape
    assert cv2.absdiff(outlined[-1], boxed[-1]).max() > 50


@needs_model
def test_outline_alone_tracks_people_without_feeding_other_alarms():
    outlines, seen = [], []
    CombinedPipeline(OrchestratorRequest(
        overlay="outline", outline_sink=outlines.append, observe_tracks=lambda _i, t: seen.extend(t),
    )).run(reader=Clip(6), write_output=False)
    assert any(outlines)
    assert seen == []
