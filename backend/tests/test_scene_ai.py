"""Cosmos Reason 2 beside the alarms: describing alerts, answering questions.

The model is replaced by a small program speaking the same protocol in a real
child process, so crashes, hangs and noise are real ones. What matters most
here is what must NOT happen: no alarm may be made, lost, changed or held up.
"""
import json
import sys
import textwrap
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api import scene_routes
from backend.api.auth import AUDITOR, OPERATOR, User, current_user
from backend.app import app
from backend.config import SceneConfig
from backend.core.events import INFO
from backend.live import scene_worker
from backend.live.camera_manager import CameraManager, camera_manager
from backend.live.evidence import EvidenceRecorder
from backend.live.scene_ai import (
    LABEL, SceneAI, SceneBusy, SceneError, SceneUnavailable, label_for,
)

FAKE = textwrap.dedent('''
    import base64, json, sys, time
    mode = sys.argv[1]
    if mode == "broken": sys.exit("no such model")
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        if mode == "crash": sys.exit(9)
        if mode == "hang": time.sleep(60)
        if mode == "slow": time.sleep(0.4)
        if mode == "busy":
            while time.process_time() < 0.6: pass
        if mode == "empty": text = ""
        elif "Describe" in job["prompt"]: text = "A man walks past a shop. He carries a bag. It is sunny."
        else: text = "Answer to: " + job["prompt"].splitlines()[0]
        assert base64.b64decode(job["image"])[:2] == b"\\xff\\xd8"
        print(json.dumps({"id": job["id"], "text": text}), flush=True)
''')


def jpeg(w=320, h=180):
    return cv2.imencode(".jpg", np.full((h, w, 3), 120, np.uint8))[1].tobytes()


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """scene(mode) -> (service, manager, session), cleaned up afterwards."""
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    made = []

    def make(mode="ok", on=True, **config):
        manager = CameraManager()
        recorded = []
        monkeypatch.setattr(manager.store, "record", recorded.append)
        camera = manager.add(name="Gate", source="0", camera_id="gate")
        session = manager.get(camera.camera_id)
        session.store = manager.store
        session.evidence = EvidenceRecorder("gate", tmp_path / "evidence" / "live")
        session.evidence.add_frame(jpeg())
        session._latest_jpeg = jpeg()
        service = SceneAI(
            SceneConfig(**{"timeout_sec": 5.0, "load_timeout_sec": 10.0, "retry_after_sec": 0.2, "share": 1.0, **config}),
            manager, evidence_root=tmp_path / "evidence", settings_path=tmp_path / "scene.json",
            command=[sys.executable, str(fake), mode],
        )
        service.recorded = recorded
        service.start()
        if on:
            service.set_enabled(True)
        made.append((service, session))
        return service, manager, session

    yield make
    for service, session in made:
        service.stop()
        session.evidence.stop()


ALARM = {"type": "ZONE_ENTRY", "track_id": 4, "data": {}}


def wait_for(condition, seconds=8.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def said(service):
    return [e for e in service.recorded if e["type"].startswith("AGENT_SCENE")]


# --- describing alerts -------------------------------------------------------

def test_an_alert_gets_a_short_labelled_description_in_the_event_log(scene):
    service, _, session = scene()
    alert = session.emit_event(ALARM)
    assert wait_for(lambda: said(service))
    record = said(service)[0]
    assert record["type"] == "AGENT_SCENE_DESCRIPTION"
    assert record["data"]["text"] == "A man walks past a shop. He carries a bag."  # two sentences, no more
    assert record["reason"] == f"{LABEL}: A man walks past a shop. He carries a bag."
    assert LABEL == "NVIDIA Cosmos Reason 2, AI description, verify"
    assert record["data"]["about_event_id"] == alert["event_id"]
    assert record["data"]["evidence_bundle"] == alert["evidence_bundle"]
    assert len(record["data"]["frame_sha256"]) == 64
    assert record in session.recent_events(10)  # so an open dashboard shows it


def test_only_alarms_with_a_saved_picture_are_described(scene):
    service, _, session = scene()
    session.emit_event({"type": "ZONE_EXIT", "track_id": 4})
    session.evidence._buffer.clear()
    session.emit_event(ALARM)  # an alarm, but there was no picture to save
    time.sleep(0.5)
    assert said(service) == []


def test_another_models_answers_are_never_labelled_cosmos():
    assert label_for(Path("models/cosmos-reason2-2b")) == label_for(Path("models/cosmos-reason2-8b")) == LABEL
    assert "Cosmos" not in label_for(Path("models/qwen")) and "verify" in label_for(Path("models/qwen"))


# --- it must never touch an alarm --------------------------------------------

@pytest.mark.parametrize("mode", ["ok", "hang", "crash", "broken"])
def test_alarms_are_identical_and_immediate_whatever_the_model_does(scene, mode):
    def raise_alarm(session):
        started = time.monotonic()
        event = session.emit_event(ALARM)
        return time.monotonic() - started, {k: v for k, v in event.items() if k not in
                                            ("event_id", "wall_time", "evidence_bundle")}

    off_service, _, off_session = scene(mode, on=False)
    service, _, session = scene(mode)
    _, expected = raise_alarm(off_session)
    took, event = raise_alarm(session)
    assert event == expected and event["alarm"] is True and event["severity"] == "CRITICAL"
    assert took < 0.25
    time.sleep(0.3)
    assert [e["type"] for e in service.recorded if not e["type"].startswith("AGENT_")] == ["ZONE_ENTRY"]


def test_what_the_model_says_is_never_an_alarm(scene):
    service, _, session = scene()
    heard = []
    session.subscribe(heard.append)
    service.ask("gate", "Is this an intruder?", frame_id=service.freeze("gate"), asked_by="op")
    record = said(service)[0]
    assert record["alarm"] is False and record["severity"] == INFO and "evidence_bundle" not in record
    assert session._alarm_gate == {}  # and it cannot use up a real alarm's siren
    assert all(not e["alarm"] for e in heard)


@pytest.mark.skipif(sys.platform == "win32", reason="pausing a process needs POSIX signals")
def test_the_model_works_in_short_bursts_so_the_cameras_keep_the_computer(scene):
    """Low priority was not enough: answering non-stop halved the analysis
    rate, so an alarm would have been noticed about a second later."""
    service, _, _ = scene("busy", share=0.2, timeout_sec=30)
    started = time.monotonic()
    service.ask("gate", "hello?", frame_id=service.freeze("gate"), asked_by="op")
    assert time.monotonic() - started > 1.5  # 0.6 s of work at a fifth of the time


@pytest.mark.skipif(sys.platform == "win32", reason="pausing a process needs POSIX signals")
def test_a_paused_model_is_not_left_behind_if_drishti_is_killed(tmp_path):
    """Force-quitting Drishti mid-answer must not leave gigabytes held by a
    paused program nobody can see."""
    import os
    import signal
    import subprocess

    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    server = tmp_path / "server.py"
    server.write_text(textwrap.dedent(f"""
        import sys
        from pathlib import Path
        from backend.live.scene_ai import ModelProcess
        model = ModelProcess([sys.executable, {str(fake)!r}, "hang"], Path({str(tmp_path / "log")!r}), share=0.01)
        model.wait_ready(20)
        print(model.pid, flush=True)
        model.ask("hi", b"x", 9, 60)
    """))
    root = Path(scene_worker.__file__).parents[2]
    parent = subprocess.Popen([sys.executable, str(server)], stdout=subprocess.PIPE, text=True, cwd=root,
                              env={**os.environ, "PYTHONPATH": str(root)}, start_new_session=True)
    child = int(parent.stdout.readline())
    time.sleep(0.6)
    parent.send_signal(signal.SIGKILL)
    parent.wait()

    def gone():
        try:
            state = subprocess.run(["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True).stdout
            return not state.strip() or state.strip().startswith("Z")
        except OSError:
            return False

    try:
        assert wait_for(gone)
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


# --- asking ------------------------------------------------------------------

def test_a_question_is_answered_about_the_frame_that_was_on_screen(scene):
    service, _, session = scene()
    frame_id = service.freeze("gate")
    frozen = service.frame_path("gate", frame_id).read_bytes()
    session._latest_jpeg = jpeg(64, 64)  # the camera moves on
    record = service.ask("gate", "How many people?", frame_id=frame_id, asked_by="asha")
    assert record["type"] == "AGENT_SCENE_ANSWER"
    assert record["data"]["text"] == "Answer to: How many people?"
    assert record["data"]["question"] == "How many people?" and record["data"]["asked_by"] == "asha"
    assert record["reason"].startswith(LABEL) and "How many people?" in record["reason"]
    assert service.frame_path("gate", frame_id).read_bytes() == frozen


def test_a_question_about_an_alert_uses_its_snapshot(scene):
    service, _, session = scene()
    alert = session.emit_event(ALARM)
    record = service.ask("gate", "Any vehicles?", bundle_id=alert["evidence_bundle"], asked_by="op")
    assert record["data"]["evidence_bundle"] == alert["evidence_bundle"]
    with pytest.raises(FileNotFoundError):
        service.ask("gate", "?", bundle_id="../../../etc", asked_by="op")
    with pytest.raises(FileNotFoundError):
        service.ask("gate", "?", frame_id="../gate/x", asked_by="op")


def test_one_at_a_time_with_a_queue_limit(scene):
    service, _, _ = scene("slow", max_questions=2)
    frame_id = service.freeze("gate")
    results = []

    def ask(i):
        try:
            results.append(service.ask("gate", f"q{i}", frame_id=frame_id, asked_by="op")["data"]["text"])
        except SceneBusy:
            results.append("busy")

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert 2 <= results.count("busy") <= 4
    assert len([r for r in results if r.startswith("Answer")]) == 6 - results.count("busy")
    assert service.most_at_once == 1


def test_a_burst_of_alerts_is_dropped_past_the_limit_not_piled_up(scene):
    service, _, session = scene("slow", max_descriptions=2)
    alert = session.emit_event(ALARM)
    for _ in range(20):
        service.on_event(alert)
    assert service.status()["pending"] <= 3
    assert service.status()["skipped"] >= 17


def test_a_question_goes_ahead_of_waiting_descriptions(scene):
    service, _, session = scene("slow", max_descriptions=5)
    alert = session.emit_event(ALARM)
    for _ in range(4):
        service.on_event(alert)
    service.ask("gate", "first please", frame_id=service.freeze("gate"), asked_by="op")
    assert [e["type"] for e in said(service)].index("AGENT_SCENE_ANSWER") <= 1


# --- when it goes wrong ------------------------------------------------------

def test_a_stuck_model_times_out_and_is_replaced(scene):
    service, _, _ = scene("hang", timeout_sec=0.5)
    frame_id = service.freeze("gate")
    started = time.monotonic()
    with pytest.raises(SceneError, match="too long"):
        service.ask("gate", "hello?", frame_id=frame_id, asked_by="op")
    assert time.monotonic() - started < 5
    assert service.process_id is None  # the stuck one was ended
    assert said(service) == []


def test_it_comes_back_by_itself_after_a_crash(scene):
    service, _, _ = scene("crash")
    frame_id = service.freeze("gate")
    with pytest.raises(SceneError, match="stopped"):
        service.ask("gate", "hello?", frame_id=frame_id, asked_by="op")
    service.command[-1] = "ok"
    assert wait_for(lambda: service.status()["state"] == "ready")
    assert service.ask("gate", "better?", frame_id=frame_id, asked_by="op")


def test_a_model_that_keeps_failing_is_tried_less_and_less_often(scene):
    """Loading gigabytes every few seconds, forever, would slow the cameras."""
    service, _, _ = scene("broken", retry_after_sec=0.05)
    waits = []
    for _ in range(4):
        before = service._retry_at
        assert wait_for(lambda: service._retry_at != before)
        waits.append(service._retry_at - time.monotonic())
    assert waits[-1] > 3 * waits[0]
    assert service.status()["state"] == "restarting"


def test_switching_off_during_an_answer_says_so(scene):
    """Not "stopped unexpectedly": the operator did it."""
    service, _, _ = scene("hang", timeout_sec=20)
    frame = service.freeze("gate")
    errors = []

    def ask():
        try:
            service.ask("gate", "hello?", frame_id=frame, asked_by="op")
        except SceneError as exc:
            errors.append(exc)

    asking = threading.Thread(target=ask)
    asking.start()
    assert wait_for(lambda: service.status()["state"] == "busy")
    service.set_enabled(False)
    asking.join(timeout=5)
    assert isinstance(errors[0], SceneUnavailable) and "switched off" in str(errors[0])
    assert service.status()["failed"] == 0


def test_an_empty_answer_is_an_error_not_a_blank_record(scene):
    service, _, _ = scene("empty")
    with pytest.raises(SceneError, match="no answer"):
        service.ask("gate", "hello?", frame_id=service.freeze("gate"), asked_by="op")
    assert said(service) == []


def test_missing_model_is_explained_and_harmless(tmp_path):
    manager = CameraManager()
    service = SceneAI(SceneConfig(model=tmp_path / "nothing", python=tmp_path / "nope"), manager,
                      evidence_root=tmp_path, settings_path=tmp_path / "s.json")
    service.start()
    try:
        assert service.status()["available"] is False and "MAC_SETUP.md" in service.status()["message"]
        with pytest.raises(SceneUnavailable):
            service.set_enabled(True)
        service.on_event({**ALARM, "alarm": True, "evidence_bundle": "x", "camera_id": "gate"})
        assert service.status()["pending"] == 0
    finally:
        service.stop()


# --- the switch --------------------------------------------------------------

def test_switch_frees_the_model_and_is_remembered(scene, tmp_path):
    service, manager, session = scene()
    assert wait_for(lambda: service.status()["state"] == "ready")
    service.set_enabled(False)
    assert wait_for(lambda: service.process_id is None)
    session.emit_event(ALARM)
    with pytest.raises(SceneUnavailable):
        service.ask("gate", "hello?", frame_id=service.freeze("gate"), asked_by="op")
    assert said(service) == [] and service.status()["state"] == "off"
    assert json.loads((tmp_path / "scene.json").read_text()) == {"enabled": False}


def test_it_is_off_until_someone_turns_it_on(scene):
    service, _, _ = scene(on=False)
    assert service.status()["enabled"] is False and service.process_id is None


# --- the API -----------------------------------------------------------------

def test_api_switch_freeze_ask_and_errors(scene, monkeypatch):
    service, manager, _ = scene()
    monkeypatch.setattr(scene_routes, "scene_ai", service)
    monkeypatch.setattr(scene_routes, "camera_manager", manager)
    role = [OPERATOR]
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: User(username="op", role=role[0]))
    client = TestClient(app)
    assert client.get("/api/live/scene").json()["label"] == LABEL
    frame = client.post("/api/live/cameras/gate/scene/frame").json()["frame_id"]
    assert client.get(f"/api/live/cameras/gate/scene/frame/{frame}").headers["content-type"] == "image/jpeg"
    answer = client.post("/api/live/cameras/gate/scene/ask", json={"question": " Who? ", "frame_id": frame})
    assert answer.status_code == 200
    assert answer.json()["text"] == "Answer to: Who?" and answer.json()["label"] == LABEL
    for body, code in (({"question": "  ", "frame_id": frame}, 422), ({"question": "x" * 301, "frame_id": frame}, 422),
                       ({"question": "x"}, 422), ({"question": "x", "frame_id": "0" * 12}, 404)):
        assert client.post("/api/live/cameras/gate/scene/ask", json=body).status_code == code
    role[0] = AUDITOR  # may read the record, not add to it
    assert client.post("/api/live/cameras/gate/scene/ask", json={"question": "x", "frame_id": frame}).status_code == 403
    role[0] = OPERATOR
    assert client.post("/api/live/cameras/none/scene/frame").status_code == 404
    assert client.put("/api/live/scene", json={"enabled": False}).json()["state"] == "off"
    assert client.post("/api/live/cameras/gate/scene/ask",
                       json={"question": "x", "frame_id": frame}).status_code == 503


def test_app_still_starts_and_reports_when_cosmos_is_not_installed():
    with TestClient(app) as client:
        status = client.get("/api/live/scene").json()
        assert status["enabled"] in (True, False) and status["state"]
        assert client.get("/api/live/cameras").status_code == 200


# --- the real worker program, with a stand-in for mlx_vlm --------------------

def test_worker_keeps_library_noise_out_of_its_answers_and_stays_offline(tmp_path):
    import base64
    import subprocess

    package = tmp_path / "mlx_vlm"
    package.mkdir()
    (package / "__init__.py").write_text(textwrap.dedent('''
        import os
        print("noise on import")
        class R:
            finish_reason = "stop"; peak_memory = 4.5
            def __init__(self, text): self.text = text
        class M: config = {}
        def load(path): print("loading", path); return M(), None
        def generate(model, processor, prompt, image=None, **kw):
            print("noise"); return R("<think>hm</think>" + prompt + " size=%sx%s offline=" % image[0].size + os.environ["HF_HUB_OFFLINE"])
    '''))
    (package / "prompt_utils.py").write_text("def apply_chat_template(p, c, prompt, num_images=0): return prompt\n")
    job = json.dumps({"id": "1", "prompt": "hi", "image": base64.b64encode(jpeg()).decode(), "max_tokens": 9})
    done = subprocess.run([sys.executable, scene_worker.__file__, str(tmp_path)], input=job + "\n", text=True,
                          capture_output=True, timeout=60, env={"PYTHONPATH": str(tmp_path), "PATH": ""})
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    assert lines[0]["ready"] is True
    assert lines[1]["text"] == "hi size=320x180 offline=1" and lines[1]["memory_gb"] == 4.5
    assert len(lines) == 2


@pytest.mark.parametrize("raw, limited, clean", [
    ("<think>long\nthought</think>\n\nA dog.", False, "A dog."),
    ("<answer>Two people.</answer>", False, "Two people."),
    ("A dog runs. The cat is on the", True, "A dog runs."),
    ("still thinking and no end", True, "still thinking and no end..."),
    ("<think>never finished", True, ""),
])
def test_worker_cleans_up_answers(raw, limited, clean):
    assert scene_worker.clean(raw, cut_short=limited) == clean
