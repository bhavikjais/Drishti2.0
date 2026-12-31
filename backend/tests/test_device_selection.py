"""BORDERWATCH_DEVICE, the automatic choice, and that every detector uses it."""
import sys

import numpy as np
import pytest
import torch

from backend import config


def _hardware(monkeypatch, cuda=False, mps=False, platform="linux"):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(sys, "platform", platform)


@pytest.fixture(autouse=True)
def no_override(monkeypatch):
    monkeypatch.delenv("BORDERWATCH_DEVICE", raising=False)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_override_wins_when_the_device_exists(monkeypatch, device):
    _hardware(monkeypatch, cuda=True, mps=True, platform="darwin")
    monkeypatch.setenv("BORDERWATCH_DEVICE", f" {device.upper()} ")
    assert config.detect_device() == device


@pytest.mark.parametrize("device", ["mps", "cuda", "tpu"])
def test_unusable_override_falls_back_to_cpu_and_says_so(monkeypatch, caplog, device):
    _hardware(monkeypatch)
    monkeypatch.setenv("BORDERWATCH_DEVICE", device)
    assert config.detect_device() == "cpu"
    assert device in caplog.text


def test_windows_and_linux_choice_is_unchanged(monkeypatch):
    for platform in ("win32", "linux"):
        _hardware(monkeypatch, cuda=True, platform=platform)
        assert config.detect_device() == "cuda"
        _hardware(monkeypatch, platform=platform)
        assert config.detect_device() == "cpu"


@pytest.mark.parametrize("default", ["cpu", "mps"])
def test_mac_uses_the_mac_default(monkeypatch, default):
    _hardware(monkeypatch, mps=True, platform="darwin")
    monkeypatch.setattr(config, "MAC_DEFAULT_DEVICE", default)
    assert config.detect_device() == default


def test_mac_without_metal_uses_cpu(monkeypatch):
    _hardware(monkeypatch, platform="darwin")
    monkeypatch.setattr(config, "MAC_DEFAULT_DEVICE", "mps")
    assert config.detect_device() == "cpu"


def test_broken_torch_never_raises(monkeypatch):
    def boom():
        raise RuntimeError("driver")
    _hardware(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", boom)
    assert config.detect_device() == "cpu"


def test_gpu_devices_load_the_pytorch_weights(monkeypatch):
    monkeypatch.delenv("DRISHTI_YOLO_MODEL", raising=False)
    # The OpenVINO export runs on the CPU only.
    assert config.pick_yolo_model("mps") == config.YOLO_PT_MODEL_PATH
    assert config.pick_yolo_model("cuda") == config.YOLO_PT_MODEL_PATH


def test_mac_defaults_to_the_apple_gpu(monkeypatch):
    _hardware(monkeypatch, mps=True, platform="darwin")
    assert config.detect_device() == "mps"


@pytest.mark.parametrize("platform, expected", [
    ("darwin", config.YOLO_PT_MODEL_PATH),  # INT8 misses objects on Apple Silicon
    ("win32", config.YOLO_OPENVINO_MODEL_PATH),
    ("linux", config.YOLO_OPENVINO_MODEL_PATH),
])
def test_cpu_detector_per_platform(monkeypatch, platform, expected):
    pytest.importorskip("openvino")
    monkeypatch.delenv("DRISHTI_YOLO_MODEL", raising=False)
    monkeypatch.setattr(sys, "platform", platform)
    assert config.pick_yolo_model("cpu") == expected


class _FakeYolo:
    devices: list = []

    def __init__(self, *_args, **_kwargs):
        pass

    def predict(self, *_args, device=None, **_kwargs):
        self.devices.append(device)
        return []

    __call__ = predict


def test_sensor_check_and_warmup_use_the_configured_device(monkeypatch):
    import ultralytics

    from backend.live import sensors, warmup

    monkeypatch.setattr(_FakeYolo, "devices", [])
    monkeypatch.setattr(ultralytics, "YOLO", _FakeYolo)
    monkeypatch.setattr(warmup, "DEVICE", "mps")
    monkeypatch.setattr(warmup, "_ONNX", ())
    warmup._warm()
    sensors.YoloLook(device="mps")(np.zeros((64, 64, 3), np.uint8))
    assert _FakeYolo.devices == ["mps", "mps"]
    assert sensors.YoloLook().device == config.DEVICE
