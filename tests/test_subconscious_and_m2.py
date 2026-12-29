"""Milestone 2 integration boundaries. No desktop input or live inference."""
import ctypes
import io
import json
import os
import threading
import time
from unittest.mock import Mock

import httpx
import numpy as np
from PIL import Image
import pytest

from engine_v2.memory_engine import DeepBrief, MemoryEngine, bound_history
from engine_v2.orchestrator import SkyDiveEngineV2
from engine_v2.pdc_planner import PDC_SYSTEM_PROMPT
from engine_v2.perception_state import change_grid, roi_changed
from engine_v2.remote_client import RemoteClient
from engine_v2.safety_policy import classify
from engine_v2.screen_broker import FrameState
from engine_v2.screen_overlay import HudEvent, NativeWindow, ScreenOverlay, render_hud
from engine_v2.streaming_audio import EchoReference
from remote_linux import niri_agent as agent


def until(condition):
    deadline = time.monotonic()+3
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(.005)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.delenv("FAST_BRAIN_API_KEY", raising=False)
    e = SkyDiveEngineV2("", "", True, False, False, False, "http://deep", "dummy", "test")
    e.memory = MemoryEngine(tmp_path / "memory.db", delay=.01)
    e.executor.reset_tracking = Mock()
    e.executor.execute_op = Mock(return_value=(True, "ok"))
    e._foreground = Mock(return_value=12)
    yield e
    e.memory.close()
    e.router.close()
    e.vision.close()


def test_l1_bound():
    history = []
    for _ in range(100):
        history.extend([dict(role="user", content="u"*2100), dict(role="assistant", content="a"*2200)])
        bound_history(history)
        assert len(history) in (2, 4, 6, 8)
        assert sum(len(m["content"]) for m in history) <= 1800
        assert history[0]["role"] == "user"


def test_background_versions_and_clear(tmp_path):
    entered, release = threading.Event(), threading.Event()

    def summarize(data):
        text = data["turns"][0]["content"]
        if text == "old":
            entered.set()
            assert release.wait(2)
        return dict(summary=text, lessons="l"*300, predictions=["hint"*60]*5,
                    long_term_facts=[dict(key_topic=text, content=text)])

    memory = MemoryEngine(tmp_path/"db", summarize, .005)
    try:
        memory.schedule([dict(content="old")])
        assert entered.wait(1)
        memory.schedule([dict(content="current")])
        release.set()
        until(lambda: memory.vault.recall("current"))
        assert not memory.vault.recall("old")
        assert memory.brief.summary == "current"
        assert len(memory.brief.lessons) == 140
        assert len(memory.brief.predictions) == 3
        assert sum(map(len, memory.brief.predictions)) <= 180
        entered.clear()
        release.clear()
        memory.schedule([dict(content="old")])
        assert entered.wait(1)
        memory.clear()
        release.set()
        memory.schedule([dict(content="final")])
        until(lambda: memory.vault.recall("final"))
        assert len(memory.vault.recall()) == 1
    finally:
        release.set()
        memory.close()


def test_vault_reopen_dedup_and_latency(tmp_path):
    path = tmp_path/"long_term.db"
    memory = MemoryEngine(path)
    facts = [dict(category="habit", app_scope="code", key_topic=f"topic{i}", content=f"token{i}")
             for i in range(500)]
    memory.vault.save(DeepBrief("progress", "", ("check",), tuple(facts)))
    for value in ("旧字体", "喜欢等宽字体"):
        memory.vault.save(DeepBrief("progress", "", ("check",),
                                    (dict(app_scope="editor", key_topic="Font", content=value),)))
    memory.close()
    reopened = MemoryEngine(path)
    try:
        assert reopened.brief.summary == "progress"
        assert not reopened.vault.recall("旧字")
        rows = reopened.vault.recall("字体", "editor")
        assert len(rows) == 1 and rows[0]["hits"] == 2
        assert rows[0]["content"] == "喜欢等宽字体"
        start = time.perf_counter()
        for _ in range(100):
            assert reopened.vault.recall("token450")[0]["key_topic"] == "topic450"
        mean_ms = (time.perf_counter()-start)*10
        print(f"FTS5 mean recall {mean_ms:.3f} ms")
        assert mean_ms < 5
    finally:
        reopened.close()


def test_memory_command_and_planner_context(engine, capsys):
    engine.memory.schedule([dict(content="offline progress")])
    until(lambda: engine.memory.brief.summary)
    assert engine._command("/memory")
    assert "offline progress" in capsys.readouterr().out
    engine.broker.live.publish(0, "dialog ready")
    seen = []

    def respond(request):
        seen.extend(json.loads(request.content)["messages"])
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"{\\"op\\":\\"say\\",\\"text\\":\\"ok\\"}"}}]}\n\n')

    engine.planner._client.close()
    engine.planner._client = httpx.Client(transport=httpx.MockTransport(respond))
    engine._plan_turn("hello", 0, engine._turn_cancel)
    assert seen[0]["content"] == PDC_SYSTEM_PROMPT
    assert all(value in seen[-1]["content"] for value in ("[MEMORY_BRIEF]", "offline progress", "dialog ready"))
    assert engine._command("/memory clear")
    assert not engine.planner.history and not engine.memory.brief.summary


def test_memory_deep_http(engine):
    planner = engine.planner
    planner.reasoning_effort = "high"

    def respond(request):
        payload = json.loads(request.content)
        assert not payload["stream"] and payload["reasoning_effort"] == "high"
        data = dict(summary="saved", predictions=["open editor"], lessons="check path")
        return httpx.Response(200, json=dict(choices=[dict(message=dict(content=json.dumps(data)))]))

    planner._client.close()
    planner._client = httpx.Client(transport=httpx.MockTransport(respond))
    engine.memory.summarize = planner.summarize
    planner.commit("save", [{"result": "ok"}])
    engine._compress()
    until(lambda: engine.memory.brief.summary == "saved")
    assert engine.memory.brief.predictions == ("open editor",)


def test_hud_render_and_clear():
    hud = ScreenOverlay()
    for method, args in (("status", ("正在听",)), ("confirmation", ("等待确认",)),
                         ("target_ring", (30, 20, "target")), ("click_pulse", (30, 20)),
                         ("drag_path", (200, 200, 5, 5))):
        getattr(hud, method)(*args)
        event = hud.layers[0 if len(args) == 1 else 1].latest
        assert event.kind == method
        image, pos = render_hud(event, (800, 600))
        assert image.getbbox() and image.mode == "RGBA"
        if method == "status":
            assert abs(pos[0]+image.width/2-400) <= 1 and pos[1] < 30
    hud.clear()
    assert not any(layer.latest for layer in hud.layers)


@pytest.mark.skipif(os.name != "nt", reason="Win32 GDI")
def test_native_resource_reuse():
    process = ctypes.c_void_p(-1)
    count = lambda: ctypes.windll.user32.GetGuiResources(process, 0)
    window = NativeWindow()
    try:
        window.reserve(500, 120)
        initial = window.dc, window.bitmap, count()
        for _ in range(60):
            window.draw(HudEvent("click_pulse", points=(300, 200)), lambda show: False)
        assert (window.dc, window.bitmap, count()) == initial
        window.reserve(550, 120)
        assert window.dc == initial[0] and count() == initial[2]
    finally:
        window.close()
    assert count() <= initial[2]-2


def test_roi_readiness_and_live_state(engine):
    b = engine.broker
    image = Image.new("RGB", (640, 360))
    before = FrameState(frame_id=2, hwnd=9, capture_seq=3, grid=change_grid(image), screen_w=640, screen_h=360)
    image.paste("white", (20, 20, 30, 30))
    after = FrameState(frame_id=2, hwnd=9, capture_seq=4, grid=change_grid(image), screen_w=640, screen_h=360)
    assert after.grid.shape[:2] == (36, 64)
    assert roi_changed(before, after, 25, 25, 15)
    assert not roi_changed(before, after, 250, 250, 30)
    b.live.update(after, "dialog", ((2, 2),))
    assert b.live.scene_seq == 2 and b.live.capture_seq == 4 and b.live.changed_regions
    assert not b.live.publish(1, "stale")
    assert b.live.publish(2, "fresh")
    b.fresh_frame = Mock(side_effect=[after, after])
    start = time.monotonic()
    assert b.wait_for_roi_change(25, 25, cancel=threading.Event(), before=before) is after
    assert .04 < time.monotonic()-start < .45


@pytest.mark.parametrize("success", [False, True])
def test_recovery_once(engine, success):
    engine.broker.fresh_frame = Mock(return_value=FrameState(hwnd=9))
    engine.vision.ground_action = Mock(side_effect=[(None, {}), ({"op":"click"} if success else None, {})])
    _, ok, _ = engine._ground_once_more("icon", 0, engine._turn_cancel, "open")
    assert ok == success and engine.vision.ground_action.call_count == 2
    assert engine.executor.execute_op.call_count == int(success)


@pytest.mark.parametrize("text", ["rm -rf folder", "del file", "format D:", "shutdown /s",
                                  "发送邮件", "submit form", "delete this", "支付"])
def test_risk(text):
    assert classify(dict(op="type", text=text)) in ("high", "critical")
    assert classify(dict(op="key", key="left")) == "low"


@pytest.mark.parametrize("reply", ["确认", "y", "取消", "focus", "generation"])
def test_dispatch_gate(engine, reply):
    engine.overlay = Mock()
    action = dict(op="hotkey", keys=["shift", "delete"])
    worker = threading.Thread(target=engine._run_turn, args=("go", 0, 0, engine._turn_cancel))
    engine.planner.stream_plan = Mock(return_value=iter([(action, 0)]))
    worker.start()
    until(lambda: engine.overlay.confirmation.called)
    engine.executor.execute_op.assert_not_called()
    if reply == "focus":
        engine._foreground.return_value = 99
    elif reply == "generation":
        engine.trigger_interrupt("test")
    elif reply == "确认":
        engine._speech_start()
        engine._confirm_speech()
    engine.submit_utterance(reply if reply in ("y", "确认", "取消") else "y")
    worker.join(2)
    assert not worker.is_alive() and engine.gate.pending is None
    assert engine.executor.execute_op.call_count == int(reply in ("确认", "y"))
    if engine.executor.execute_op.called:
        assert engine.executor.execute_op.call_args.args[0]["foreground_id"] == 12


def test_remote_capture_boundary_and_workspace(monkeypatch):
    calls = []
    monkeypatch.setattr(agent, "action", lambda *args: calls.append(args))
    entered, release = threading.Event(), threading.Event()
    buf = io.BytesIO()
    Image.new("RGB", (12, 10)).save(buf, "JPEG")

    def capture():
        entered.set()
        assert release.wait(3)
        return dict(width=12, height=10, logical=dict(width=12, height=10)), buf.getvalue()

    server = agent.Server(("127.0.0.1", 0), "token", Mock(frame=capture), Mock())
    thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
    thread.start()
    client = RemoteClient(f"http://127.0.0.1:{server.server_port}", "token")
    old = []
    reader = threading.Thread(target=lambda: old.append(client.http.get("/frame")))
    try:
        reader.start()
        assert entered.wait(1)
        for op in (dict(op="focus_workspace", workspace=2), dict(op="focus_window", window_id=7),
                   dict(op="move_window_to_workspace", window_id=7, workspace="web")):
            assert client.execute(op, lambda: None)[0]
        assert not release.is_set() and reader.is_alive()
        assert calls == [("focus-workspace", "2"), ("focus-window", "--id", "7"),
                         ("move-window-to-workspace", "--id", "7", "web")]
        release.set()
        reader.join(1)
        seq = int(old[0].headers["X-Capture-Seq"])
        frame = client.frame(after_seq=seq)[0]
        assert frame.info["capture_seq"] > seq
        assert frame.info["captured_ns"] > int(old[0].headers["X-Captured-Ns"])
    finally:
        release.set()
        reader.join(2)
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(1)


def test_echo_vs_near_end():
    gate = EchoReference()
    gate.start(np.full(24000, .3, dtype=np.float32))
    assert not any(gate.allow(.07, .01, 480) for _ in range(20))
    assert [gate.allow(.24, .01, 480) for _ in range(3)] == [False, False, True]
    assert not gate.allow(.07, .01, 480)
    gate.reference = None
    assert gate.allow(.02, .01, 480)


def test_dynamic_effort_does_not_mutate_default(monkeypatch):
    monkeypatch.setenv("FAST_BRAIN_API_KEY", "dummy")
    monkeypatch.setenv("FAST_BRAIN_MODEL", "deepseek-chat")
    monkeypatch.setenv("DEEP_BRAIN_ESCALATE_MAX", "1")
    e = SkyDiveEngineV2("", "", False, False, False, False, "http://deep", "dummy", "test")
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"{\\"op\\":\\"say\\",\\"text\\":\\"ok\\"}"}}]}\n\n')

    try:
        for planner in (e.router.fast, e.router.deep):
            planner._client.close()
            planner._client = httpx.Client(transport=httpx.MockTransport(handle))
        for text in ("hi", "STUCK-ESCALATE", "explain"):
            list(e.router.stream_plan(text, "", e._turn_cancel))
        assert requests[0]["thinking"]["type"] == "disabled"
        assert [r["reasoning_effort"] for r in requests[1:]] == ["max", "high"]
    finally:
        e.router.close()
        e.vision.close()


def test_idle_summary_respects_live_gpu(engine, monkeypatch):
    broker = engine.broker
    broker.llama_url = "http://local"
    frame = FrameState(frame_id=7, jpeg_b64="frame")
    broker._latest_frame = frame
    broker.live.update(frame, "title", ())
    broker._last_change_ts = time.monotonic()-2
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, text='data: {"content":"dialog","stop":true}\n\n')

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    worker = threading.Thread(target=broker._prewarm_loop, daemon=True)
    worker.start()
    try:
        with broker.live_vision():
            broker._prewarm_trigger.set()
            until(lambda: not broker._prewarm_trigger.is_set())
            assert not requests
        broker._prewarm_trigger.set()
        until(lambda: broker.live.visual_summary == "dialog")
        broker._prewarm_trigger.set()
        until(lambda: not broker._prewarm_trigger.is_set())
        assert len(requests) == 1
    finally:
        broker.stop()
        worker.join(2)


def test_pipewire_discards_preboundary_sample():
    cap = agent.Capture.__new__(agent.Capture)
    cap.pipe = Mock()
    cap.pipe.get_clock.return_value.get_time.return_value = 100
    cap.pipe.get_base_time.return_value = 25
    samples = []
    for pts in (50, 80):
        sample = Mock()
        sample.get_segment.return_value.to_running_time.return_value = pts
        sample.get_caps.return_value.get_structure.return_value = dict(width=1, height=1)
        buf = sample.get_buffer.return_value
        buf.pts = pts
        buf.get_size.return_value = 3
        buf.extract_dup.return_value = bytes([pts]*3)
        samples.append(sample)
    cap.pipe.get_by_name.return_value.emit.side_effect = samples
    assert cap.image({}).getpixel((0, 0)) == (80, 80, 80)


def test_remote_hud_layers():
    from engine_v2.remote_client import RemoteOverlay
    server = agent.Server(("127.0.0.1", 0), "token", Mock(), Mock(), Mock())
    server.overlay.status.return_value = {"available": True}
    messages = []
    server.overlay.post.side_effect = messages.append
    http = Mock()
    http.post.side_effect = lambda url, json, timeout: server.display(json)
    overlay = RemoteOverlay(http)
    try:
        overlay.status("深脑思考")
        until(lambda: any(m.get("text") == "深脑思考" for m in messages))
        overlay.target_ring(960, 540)
        until(lambda: any(m["layer"] == "ring" and m["x"] == m["y"] == 500 for m in messages))
        overlay.confirmation("等待确认")
        until(lambda: any(m.get("confirmation") for m in messages))
    finally:
        overlay.stop()
        server.server_close()


def test_echo_vad_integration():
    from engine_v2.streaming_audio import StreamingAudioBridge
    started, confirmed = threading.Event(), threading.Event()
    bridge = StreamingAudioBridge("", started.set, Mock(), Mock(), Mock(), on_confirmed=confirmed.set)
    bridge.echo.start(np.full(24000, .3, dtype=np.float32))
    thread = threading.Thread(target=bridge._vad_loop, daemon=True)
    thread.start()
    try:
        for _ in range(12):
            bridge._audio_q.put(np.full(480, .07, dtype=np.float32))
        until(bridge._audio_q.empty)
        assert not started.is_set()
        for _ in range(5):
            bridge._audio_q.put(np.full(480, .28, dtype=np.float32))
        assert started.wait(1) and confirmed.wait(1)
    finally:
        bridge.stop()
        thread.join(1)


def test_busy_debounce_and_shutdown_checkpoint(tmp_path):
    path = tmp_path / "memory.db"
    summarize = Mock()
    memory = MemoryEngine(path, summarize, delay=0, busy=lambda: True)
    memory.schedule([dict(role="user", content="resume report"), dict(role="assistant", content="saved")])
    memory.close()
    summarize.assert_not_called()
    reopened = MemoryEngine(path)
    try:
        assert "resume report" in reopened.brief.summary
        assert "saved" in reopened.brief.summary
    finally:
        reopened.close()


def test_confirmation_mutation_and_explicit_override(engine):
    action = dict(op="type", text="shutdown /s")
    def mutate(summary):
        action["text"] = "shutdown /r"
        engine.gate.answer("y")

    assert engine.gate.request(0, action, engine._foreground, lambda: True, mutate) is None
    assert not engine.auto_confirm
    engine.auto_confirm = True
    assert engine._dispatch(action, 0, engine._turn_cancel)[0]
    engine.executor.execute_op.assert_called_once()


def test_topic_survives_many_same_app_matches(tmp_path):
    memory = MemoryEngine(tmp_path / "memory.db")
    try:
        facts = tuple(dict(app_scope="editor", key_topic=f"key{i}", content=f"token{i}") for i in range(300))
        memory.vault.save(DeepBrief("ready", "", ("next",), facts))
        for index in (0, 299):
            rows = memory.vault.recall(f"token{index}", "editor")
            assert len(rows) == 4 and rows[0]["key_topic"] == f"key{index}"
    finally:
        memory.close()
