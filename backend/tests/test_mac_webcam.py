"""USB webcams on a Mac: the right camera, a safe refusal, and recovery.

The camera helper is replaced by small scripts speaking the same protocol, so
these run anywhere. Only the last test touches macOS itself.
"""
import os
import sys
import time

import numpy as np
import pytest

from backend.api import webcam_routes
from backend.core import mac_webcam, mac_webcam_worker as worker, video
from backend.core.mac_webcam import MacWebcam, source_for
from backend.core.video import LiveStreamReader
from backend.live.live_config import _source_kind
from backend.live.source_policy import validate_camera_source

USB_A = {"id": "0x1420000046d0825", "name": "Brio 100", "kind": "usb"}
USB_B = {"id": "0x1430000046d0825", "name": "Brio 100", "kind": "usb"}
BUILT_IN = {"id": "47B4B64B-7067", "name": "MacBook Air Camera", "kind": "built-in"}
PHONE = {"id": "9F2C-IPHONE", "name": "My iPhone Camera", "kind": "iphone"}


def numbered(*devices):
    return [{**d, "index": i} for i, d in enumerate(sorted(devices, key=lambda d: d["id"]))]


def fake_worker(body: str) -> list[str]:
    return [sys.executable, "-c", f"""
import json, struct, sys, time
out = sys.stdout.buffer
def hello(**m): out.write(json.dumps(m).encode() + b"\\n"); out.flush()
def frame(v, w=8, h=4): out.write(struct.pack("<4sII", b"DWF1", w, h) + bytes([v]) * (w*h*3)); out.flush()
{body}
"""]


# --- which camera ------------------------------------------------------------

@pytest.mark.parametrize("name,model,device_type,transport,continuity,kind", [
    ("Brio 100", "UVC Camera VendorID_1133 ProductID_2372", "AVCaptureDeviceTypeExternal", "usb ", False, "usb"),
    ("USB Camera", "UVC Camera VendorID_3141 ProductID_25446", "AVCaptureDeviceTypeExternalUnknown", "", False, "usb"),
    ("MacBook Air Camera", "MacBook Air Camera", "AVCaptureDeviceTypeBuiltInWideAngleCamera", "bltn", False, "built-in"),
    ("FaceTime HD Camera", "UVC Camera VendorID_1452 ProductID_34068", "", "usb ", False, "built-in"),
    ("Someone's iPhone Camera", "iPhone16,1", "AVCaptureDeviceTypeContinuityCamera", "ccwd", True, "iphone"),
    ("iPhone", "iPhone14,2", "AVCaptureDeviceTypeExternal", "usb ", False, "iphone"),
    ("Desk View Camera", "iPhone16,1", "AVCaptureDeviceTypeDeskViewCamera", "", False, "iphone"),
    ("OBS Virtual Camera", "OBS Camera Extension", "AVCaptureDeviceTypeExternal", "virt", False, "virtual"),
    ("Mystery", "Mystery", "AVCaptureDeviceTypeExternal", "", False, "other"),
])
def test_only_a_usb_webcam_is_called_one(name, model, device_type, transport, continuity, kind):
    assert worker.classify(name, model, device_type, transport, continuity) == kind


def test_a_webcam_keeps_its_identity_when_the_numbers_move():
    alone, _ = worker.choose(numbered(USB_B, BUILT_IN), USB_B["id"])
    joined, _ = worker.choose(numbered(USB_A, USB_B, BUILT_IN), USB_B["id"])
    assert (alone["index"], joined["index"]) == (0, 1)
    assert alone["id"] == joined["id"] == USB_B["id"]


def test_an_unplugged_webcam_is_never_replaced_by_its_twin():
    device, problem = worker.choose(numbered(USB_B, BUILT_IN), USB_A["id"])
    assert device is None
    assert "not connected" in problem


@pytest.mark.parametrize("camera", [BUILT_IN, PHONE])
def test_built_in_and_phone_cameras_are_refused_by_id_and_by_number(camera):
    devices = numbered(USB_A, BUILT_IN, PHONE)
    index = next(d["index"] for d in devices if d["id"] == camera["id"])
    for wanted in (camera["id"], str(index)):
        device, problem = worker.choose(devices, wanted)
        assert device is None
        assert "not a USB webcam" in problem


def test_source_round_trip_and_policy():
    source = source_for("0x14:20 é/../x")
    assert mac_webcam.wanted_from(source) == "0x14:20 é/../x"
    assert validate_camera_source(source) == source
    assert _source_kind(source) == "webcam"
    for bad in ("webcam://", "webcam:///etc/passwd", "webcam://a b", "webcam://x?y=file:///etc"):
        with pytest.raises(ValueError):
            validate_camera_source(bad)


# --- the capture -------------------------------------------------------------

def test_frames_arrive_and_the_newest_one_wins():
    cap = MacWebcam("x", fake_worker('hello(ok=True, name="Brio", width=8, height=4)\n'
                                     'for v in range(1, 6): frame(v)\ntime.sleep(30)'))
    try:
        assert cap.isOpened() and cap.name == "Brio"
        time.sleep(0.5)
        ok, image = cap.read()
        assert ok and image.shape == (4, 8, 3) and np.all(image == 5)
    finally:
        cap.release()
    assert cap._process.poll() is not None
    assert cap.read() == (False, None)


def test_a_refusal_and_a_crash_both_say_why():
    refused = MacWebcam("x", fake_worker('hello(ok=False, error="camera permission is off")'))
    assert not refused.isOpened() and refused.error == "camera permission is off"
    crashed = MacWebcam("x", fake_worker("sys.exit(3)"))
    assert not crashed.isOpened() and "unexpectedly" in crashed.error


def test_a_silent_or_hung_camera_is_given_up_on(monkeypatch):
    monkeypatch.setattr(mac_webcam, "READ_TIMEOUT_SEC", 0.3)
    silent = MacWebcam("x", fake_worker('hello(ok=True, width=8, height=4)\ntime.sleep(30)'))
    try:
        assert silent.read() == (False, None)
    finally:
        silent.release()
    monkeypatch.setattr(mac_webcam, "OPEN_TIMEOUT_SEC", 0.3)
    hung = MacWebcam("x", fake_worker("time.sleep(30)"))
    assert not hung.isOpened() and hung.error == "webcam did not answer"
    assert hung._process.poll() is not None


def test_reader_recovers_after_an_unplug(monkeypatch):
    """Two frames, gone, one failed attempt while unplugged, then back."""
    attempts = iter([
        'hello(ok=True, width=8, height=4)\nframe(1); time.sleep(.3); frame(2); time.sleep(.3)',
        'hello(ok=False, error="webcam is not connected")',
        'hello(ok=True, width=8, height=4)\nframe(9); time.sleep(30)',
    ])
    errors = []
    real = MacWebcam

    def opened(source):
        cap = real(source, fake_worker(next(attempts)))
        errors.append(cap.error)
        return cap

    monkeypatch.setattr(video.mac_webcam, "MacWebcam", opened)
    reader = LiveStreamReader(source_for(USB_A["id"]))
    values = []
    for frame in reader:
        values.append(int(frame.image[0, 0, 0]))
        if values[-1] == 9:
            reader.stop()
    assert values[0] in (1, 2) and values[-1] == 9
    assert errors == [None, "webcam is not connected", None]
    assert reader.status.reconnect_count == 1


def test_offline_webcam_reports_the_reason(monkeypatch):
    monkeypatch.setattr(video.mac_webcam, "MacWebcam",
                        lambda source: MacWebcam(source, fake_worker('hello(ok=False, error="webcam is not connected")')))
    reader = LiveStreamReader(source_for(USB_A["id"]))
    with pytest.raises(video.VideoOpenError):
        reader.connect(timeout_sec=0)
    assert reader.status.error == "webcam is not connected"


def test_worker_sends_whole_frames_and_stops_when_the_camera_does():
    class Cap:
        frames = [np.full((4, 8, 3), 7, np.uint8)]

        def read(self):
            return (True, self.frames.pop()) if self.frames else (False, None)

    read_end, write_end = os.pipe()
    worker.stream(Cap(), np.full((4, 8, 3), 3, np.uint8), write_end)
    os.close(write_end)
    with os.fdopen(read_end, "rb") as pipe:
        data = pipe.read()
    size = worker.HEADER.size + 4 * 8 * 3
    assert len(data) == 2 * size
    assert worker.HEADER.unpack(data[:worker.HEADER.size]) == (b"DWF1", 8, 4)
    assert data[-1] == 7


# --- the scan ----------------------------------------------------------------

@pytest.fixture
def mac_scan(monkeypatch):
    opened = []

    class Cap:
        error = None

        def __init__(self, source):
            opened.append(source)

        def isOpened(self):
            return True

        def read(self):
            return True, np.full((72, 128, 3), 90, np.uint8)

        def release(self):
            pass

    def run(permission="granted", in_use=None, devices=(USB_A, USB_B, BUILT_IN, PHONE)):
        monkeypatch.setattr(mac_webcam, "list_cameras",
                            lambda: {"permission": permission, "devices": numbered(*devices)})
        return mac_webcam.scan(in_use or {}, webcam_routes._mac_snapshot)

    monkeypatch.setattr(mac_webcam, "MacWebcam", Cap)
    asked = []
    monkeypatch.setattr(mac_webcam, "ask_permission", lambda: asked.append(True))
    run.opened, run.asked = opened, asked
    return run


def test_scan_opens_only_usb_webcams_and_names_twins_apart(mac_scan):
    result = mac_scan()
    assert mac_scan.opened == [source_for(USB_A["id"]), source_for(USB_B["id"])]
    assert [w["name"] for w in result["webcams"]] == ["Brio 100", "Brio 100 (2)"]
    assert all(w["snapshot"].startswith("data:image/jpeg;base64,") for w in result["webcams"])
    assert set(result["ignored"]) == {BUILT_IN["name"], PHONE["name"]}


def test_scan_does_not_reopen_a_webcam_in_use(mac_scan):
    result = mac_scan(in_use={source_for(USB_A["id"]): "GATE"})
    assert mac_scan.opened == [source_for(USB_B["id"])]
    assert result["webcams"][0]["in_use_by"] == "GATE"


@pytest.mark.parametrize("permission,asks", [("denied", False), ("not_asked", True)])
def test_scan_without_permission_gives_steps_and_opens_nothing(mac_scan, permission, asks):
    result = mac_scan(permission=permission)
    assert result["webcams"] == [] and mac_scan.opened == []
    assert any("Privacy & Security" in step for step in result["permission_steps"])
    assert bool(mac_scan.asked) is asks


@pytest.mark.skipif(sys.platform != "darwin", reason="asks macOS for its camera list")
def test_macos_lists_its_cameras():
    """Opens no camera and needs no permission."""
    listing = mac_webcam.list_cameras()
    assert listing["permission"] in worker.PERMISSION.values()
    assert [d["index"] for d in listing["devices"]] == list(range(len(listing["devices"])))
    for device in listing["devices"]:
        assert device["id"] and device["name"]
        assert device["kind"] in {"usb", "built-in", "iphone", "virtual", "other"}


# --- opening, with AVFoundation and OpenCV stood in for ----------------------

class FakeAV:
    def __init__(self, *listings, permission="granted"):
        self._listings = list(listings)
        self._permission = permission

    def permission(self):
        return self._permission

    def devices(self):
        return self._listings.pop(0) if len(self._listings) > 1 else self._listings[0]


@pytest.fixture
def opened_indexes(monkeypatch):
    import cv2

    indexes = []

    class Cap:
        def __init__(self, index, backend):
            assert backend == cv2.CAP_AVFOUNDATION
            indexes.append(index)

        def isOpened(self):
            return True

        def set(self, *_):
            return True

        def read(self):
            return True, np.zeros((4, 8, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Cap)
    return indexes


def test_worker_opens_the_number_the_webcam_has_now(opened_indexes):
    _, frame, device = worker.open_camera(FakeAV(numbered(USB_A, USB_B, BUILT_IN)), USB_B["id"])
    assert opened_indexes == [1]
    assert device["id"] == USB_B["id"] and frame.shape == (4, 8, 3)


def test_worker_opens_nothing_it_should_not(opened_indexes):
    everything = numbered(USB_A, BUILT_IN, PHONE)
    for av, wanted in [(FakeAV(everything), BUILT_IN["id"]), (FakeAV(everything), PHONE["id"]),
                       (FakeAV(everything, permission="denied"), USB_A["id"])]:
        with pytest.raises(RuntimeError):
            worker.open_camera(av, wanted)
    assert opened_indexes == []


def test_worker_gives_up_if_the_numbers_moved_while_opening(opened_indexes):
    with pytest.raises(RuntimeError, match="changed"):
        worker.open_camera(FakeAV(numbered(USB_B), numbered(USB_A, USB_B)), USB_B["id"])
