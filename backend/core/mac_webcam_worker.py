"""Child process that talks to macOS cameras (AVFoundation) for Drishti.

    python -m backend.core.mac_webcam_worker list
    python -m backend.core.mac_webcam_worker authorize
    python -m backend.core.mac_webcam_worker open <unique id, or an index>

Why a separate process instead of cv2.VideoCapture(index) in the server:

  * OpenCV numbers cameras by sorting their AVFoundation unique ids, so
    plugging one in can renumber the rest. Here the ids are looked up and the
    number used at once, by a process that has only just read the list.
  * A long-running process without a main run loop may never see a camera that
    was unplugged and plugged back in. A new process always does.
  * OpenCV can only show the camera permission question from the main thread,
    and a camera that hangs in a driver call can be killed from outside.

Only USB webcams are ever opened. The built-in camera, an iPhone and virtual
cameras are refused here, at the last step, whatever the caller asked for.

`open` writes one JSON line, then frames: HEADER followed by raw BGR bytes.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import struct
import sys
import threading
import time

HEADER = struct.Struct("<4sII")  # magic, width, height
MAGIC = b"DWF1"

WIDTH, HEIGHT, FPS = 1280, 720, 30
FIRST_FRAME_SEC = 8.0
AUTHORIZE_WAIT_SEC = 90.0

PERMISSION = {0: "not_asked", 1: "restricted", 2: "denied", 3: "granted"}
APPLE_USB_VENDOR = 1452  # the built-in camera of older Intel MacBooks is USB


# --- what kind of camera is it ----------------------------------------------

def classify(name: str, model: str, device_type: str, transport: str, continuity: bool) -> str:
    """"usb", "built-in", "iphone", "virtual" or "other". Anything that is not
    clearly a USB webcam is not called one: the cost of a wrong "usb" is
    filming somebody with the laptop's own camera."""
    text = f"{name} {model}".lower()
    if (continuity or "iphone" in text or "ipad" in text
            or "Continuity" in device_type or "DeskView" in device_type):
        return "iphone"
    if transport == "bltn" or "BuiltIn" in device_type:
        return "built-in"
    if transport == "virt":
        return "virtual"
    vendor = re.search(r"VendorID_(\d+)", model)
    if vendor and int(vendor.group(1)) == APPLE_USB_VENDOR:
        return "built-in"
    if transport == "usb " or vendor:
        return "usb"
    return "other"


def choose(devices: list[dict], wanted: str) -> tuple[dict | None, str | None]:
    """The device `wanted` names, or (None, why not)."""
    if wanted.isdigit() and len(wanted) == 1:
        match = next((d for d in devices if d["index"] == int(wanted)), None)
    else:
        match = next((d for d in devices if d["id"] == wanted), None)
    if match is None:
        return None, "webcam is not connected - plug it back into the same USB port"
    if match["kind"] != "usb":
        return None, f"{match['name']} is not a USB webcam, so it is not used"
    return match, None


# --- AVFoundation, through the Objective-C runtime ---------------------------

class AVFoundation:
    """The few AVFoundation calls needed, without adding a dependency."""

    def __init__(self):
        self._objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        self._av = ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        self._objc.objc_getClass.restype = ctypes.c_void_p
        self._objc.objc_getClass.argtypes = [ctypes.c_char_p]
        self._objc.sel_registerName.restype = ctypes.c_void_p
        self._objc.sel_registerName.argtypes = [ctypes.c_char_p]
        self._objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
        self._objc.objc_autoreleasePoolPush()  # short-lived process: never popped
        self._device_class = self._objc.objc_getClass(b"AVCaptureDevice")

    def _selector(self, name: str):
        return self._objc.sel_registerName(name.encode())

    def _send(self, receiver, name: str, *args, returns=ctypes.c_void_p, takes=()):
        # objc_msgSend must be called with the exact types of the method.
        call = ctypes.CFUNCTYPE(returns, ctypes.c_void_p, ctypes.c_void_p, *takes)(
            ("objc_msgSend", self._objc))
        return call(receiver, self._selector(name), *args)

    def _has(self, receiver, name: str) -> bool:
        return self._send(receiver, "respondsToSelector:", self._selector(name),
                          returns=ctypes.c_bool, takes=(ctypes.c_void_p,))

    def _text(self, receiver, name: str) -> str:
        if not self._has(receiver, name):
            return ""
        value = self._send(receiver, name)
        raw = self._send(value, "UTF8String", returns=ctypes.c_char_p) if value else None
        return raw.decode("utf-8", "replace") if raw else ""

    def _media_type(self, name: str):
        return ctypes.c_void_p.in_dll(self._av, name).value

    def permission(self) -> str:
        status = self._send(self._device_class, "authorizationStatusForMediaType:",
                            self._media_type("AVMediaTypeVideo"),
                            returns=ctypes.c_long, takes=(ctypes.c_void_p,))
        return PERMISSION.get(status, "denied")

    def devices(self) -> list[dict]:
        """Every camera, numbered exactly as OpenCV's AVFoundation backend
        numbers them: video then muxed devices, sorted by unique id."""
        found = []
        for media_type in ("AVMediaTypeVideo", "AVMediaTypeMuxed"):
            array = self._send(self._device_class, "devicesWithMediaType:",
                               self._media_type(media_type), takes=(ctypes.c_void_p,))
            count = self._send(array, "count", returns=ctypes.c_ulong) if array else 0
            for i in range(count):
                device = self._send(array, "objectAtIndex:", i, takes=(ctypes.c_ulong,))
                found.append(self._describe(device))
        found.sort(key=lambda d: d["id"])
        for index, device in enumerate(found):
            device["index"] = index
        return found

    def _describe(self, device) -> dict:
        name = self._text(device, "localizedName")
        transport = ""
        if self._has(device, "transportType"):
            code = self._send(device, "transportType", returns=ctypes.c_uint32)
            transport = code.to_bytes(4, "big").decode("latin-1")
        continuity = self._has(device, "isContinuityCamera") and self._send(
            device, "isContinuityCamera", returns=ctypes.c_bool)
        return {
            "id": self._text(device, "uniqueID"),
            "name": name,
            "kind": classify(name, self._text(device, "modelID"), self._text(device, "deviceType"),
                             transport, bool(continuity)),
        }


# --- commands ---------------------------------------------------------------

def authorize(av) -> str:
    """Show the macOS camera question once and wait for the answer."""
    if av.permission() == "not_asked":
        import cv2

        # While permission is undecided OpenCV only asks for it; no camera is
        # opened. Stay alive until it is answered, or the question disappears.
        cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION).release()
        deadline = time.monotonic() + AUTHORIZE_WAIT_SEC
        while av.permission() == "not_asked" and time.monotonic() < deadline:
            time.sleep(0.5)
    return av.permission()


def write_all(fd: int, data) -> None:
    view = memoryview(data).cast("B")
    while view:
        view = view[os.write(fd, view):]


def say(fd: int, message: dict) -> None:
    write_all(fd, json.dumps(message).encode() + b"\n")


def open_camera(av, wanted: str):
    """(capture, first frame, device) for a USB webcam, or raises RuntimeError."""
    import cv2

    permission = av.permission()
    if permission != "granted":
        raise RuntimeError("camera permission is off - System Settings > Privacy & Security > Camera")
    before = av.devices()
    device, problem = choose(before, wanted)
    if device is None:
        raise RuntimeError(problem)
    cap = cv2.VideoCapture(device["index"], cv2.CAP_AVFOUNDATION)
    # A camera plugged in between the lookup and the open could have moved the
    # numbers, and the wrong camera must never be shown.
    if [d["id"] for d in av.devices()] != [d["id"] for d in before]:
        cap.release()
        raise RuntimeError("the connected cameras changed while opening; trying again")
    if not cap.isOpened():
        raise RuntimeError(f"{device['name']} did not open - is another app using it?")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    deadline = time.monotonic() + FIRST_FRAME_SEC
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap, frame, device
    cap.release()
    raise RuntimeError(f"{device['name']} opened but sent no picture")


def stream(cap, frame, fd: int) -> None:
    """Send frames until the camera stops answering."""
    while frame is not None:
        height, width = frame.shape[:2]
        write_all(fd, HEADER.pack(MAGIC, width, height))
        write_all(fd, frame if frame.flags.c_contiguous else frame.copy())
        # OpenCV gives up on a frame after one second; one late frame is not
        # an unplugged camera, two seconds of nothing is.
        for _ in range(2):
            ok, frame = cap.read()
            if ok:
                break
        else:
            return


def exit_with_parent() -> None:
    """Die when the server does, even if it was killed: a camera left open by
    an orphan would stay lit and unusable."""
    def wait():
        while os.read(0, 1024):
            pass
        os._exit(0)
    threading.Thread(target=wait, daemon=True).start()


def main(argv: list[str]) -> int:
    # Keep the real stdout for the protocol; anything a library prints goes to
    # stderr instead of into the middle of a frame.
    out = os.dup(1)
    os.dup2(2, 1)
    if sys.platform != "darwin":
        say(out, {"ok": False, "error": "this webcam can only be used on a Mac"})
        return 1
    av = AVFoundation()
    command = argv[0] if argv else ""
    if command == "list":
        say(out, {"ok": True, "permission": av.permission(), "devices": av.devices()})
        return 0
    if command == "authorize":
        say(out, {"ok": True, "permission": authorize(av)})
        return 0
    if command != "open" or len(argv) != 2:
        say(out, {"ok": False, "error": "usage: list | authorize | open <id>"})
        return 2
    exit_with_parent()
    try:
        cap, frame, device = open_camera(av, argv[1])
    except RuntimeError as exc:
        say(out, {"ok": False, "error": str(exc)})
        return 1
    say(out, {"ok": True, "name": device["name"], "width": frame.shape[1], "height": frame.shape[0]})
    try:
        stream(cap, frame, out)
    except BrokenPipeError:
        pass
    finally:
        cap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
