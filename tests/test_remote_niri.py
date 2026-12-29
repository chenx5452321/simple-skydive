"""Real TCP, broker, planner/executor routing and agent. No real desktop input."""
import json
from types import SimpleNamespace
from unittest.mock import Mock
import threading
import time

import httpx
import pytest
from PIL import Image

from remote_linux import niri_agent as agent
from engine_v2.executor import HumanOverrideError, PdcExecutor
from engine_v2.orchestrator import SkyDiveEngineV2
from engine_v2.remote_client import RemoteClient
from engine_v2.pdc_planner import NIRI_PROMPT, PDC_SYSTEM_PROMPT


def eventually(predicate):
    end = time.monotonic()+3
    while not predicate():
        assert time.monotonic() < end
        time.sleep(.01)


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    logical = dict(width=1600, height=900, scale=1.5, transform="Normal")
    win = dict(id=42, app_id="firefox", title="测试", is_focused=True, workspace_id=4)
    state = {"windows": [win], "focused-window": win, "workspaces": [{"id": 4, "name": "web"}],
             "outputs": {"DP-1": dict(current_mode=0, modes=[dict(width=2400, height=1350)], logical=logical)}}
    monkeypatch.setattr(agent, "query", state.__getitem__)
    calls = []
    def action(*args):
        calls.append(args)
        if args[0] == "spawn":
            win["title"] += "!"
    monkeypatch.setattr(agent, "action", action)
    monkeypatch.setattr(agent.shutil, "which", lambda name: name)
    cap = agent.Capture()
    cap.color = "white"
    cap.image = lambda out: Image.new("RGB", (1600, 900), cap.color)
    dev = agent.Input.__new__(agent.Input)
    dev.mouse, dev.kbd = Mock(), Mock()
    dev.e = SimpleNamespace(EV_KEY=1, EV_REL=2, EV_ABS=3, ABS_X=0, ABS_Y=1, BTN_LEFT=272,
                            BTN_RIGHT=273, REL_WHEEL=8, REL_HWHEEL=6)
    dev.codes = dict(leftmeta=125, left=105, esc=1, leftctrl=29, v=47, enter=28, volumeup=115)
    server = agent.Server(("127.0.0.1", 0), "test-only", cap, dev)
    thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    engine = SkyDiveEngineV2("", "", True, False, False, False, "", "", "",
                             remote_url=url, remote_token="test-only", user32=Mock(spec=["GetAsyncKeyState"]))
    ex = engine.executor
    ex.u32.GetAsyncKeyState.return_value = 0
    ex._last_agent_pos = (9999, 9999)
    ex.is_self_console_focused = Mock(side_effect=AssertionError("Windows console consulted"))
    ex.get_cursor_pos = Mock(side_effect=AssertionError("Windows mouse consulted"))
    engine.broker.discover_media_marker = Mock()
    yield SimpleNamespace(**locals())
    engine.broker.stop()
    for t in engine.broker._threads:
        t.join(2)
    engine.vision.close()
    engine.remote.close()
    server.shutdown()
    server.server_close()
    thread.join()


def test_auth(lab):
    with pytest.raises(ValueError):
        RemoteClient(lab.url, "")
    with httpx.Client(base_url=lab.url, trust_env=False, headers={"Authorization": "Bearer wrong"}) as c:
        for path in ("/state", "/frame"):
            assert c.get(path).status_code == 401
        for path in ("/action", "/cancel"):
            assert c.post(path, json={"id": "x", "action": {"op": "key", "key": "esc"}}).status_code == 401
    assert not lab.dev.kbd.write.called


def test_capture_diff_context_and_vision(lab):
    b = lab.engine.broker
    b.start()
    eventually(lambda: b.static_skips >= 2 and b.get_uia_snapshot().hwnd == 42)
    f = b.get_latest_frame()
    assert f.image_1024.size == (1280, 720)
    assert (f.screen_w, f.screen_h) == lab.ex.get_screen_size() == (2400, 1350)
    assert b._prev_grid.shape == (9, 16)
    assert b.capture_backend == "niri"
    state = b.get_uia_snapshot().to_compact_text()
    for term in ("firefox", "测试", "web", "DP-1", "1600", "2400"):
        assert term in state
    lab.cap.color = "black"
    eventually(lambda: b.get_latest_frame().frame_id > f.frame_id)
    assert b.get_latest_frame().dirty_ratio == 1
    v = lab.engine.vision
    assert v._parse_to_pdc_op("drag(0,100,500,0)", 2400, 1350)["end_y"] == 0
    v._client.close()

    def llama(req):
        payload = json.loads(req.content)["prompt"]
        assert payload["prompt_string"].startswith(b.static_system_prefix)
        assert payload["multimodal_data"][0] == b.get_latest_frame().jpeg_b64
        return httpx.Response(200, text='data: {"content":"click(500,200)","stop":true}\n\n')

    v.llama_url = "http://localhost"
    v._client = httpx.Client(transport=httpx.MockTransport(llama), trust_env=False)
    op, _ = v.ground_action("click", threading.Event())
    assert (op["x"], op["y"], op["screen"], op["space"]) == (500, 200, [2400, 1350], "norm1000")
    assert lab.ex.execute_op(op)[0]
    lab.logical.update(width=900, height=1600, transform="90")
    assert not lab.ex.execute_op(op)[0]
    eventually(lambda: b.get_latest_frame().screen_w == 1350)


@pytest.mark.parametrize("kind", ["move", "click", "double_click", "right_click", "drag", "scroll"])
def test_pointer(lab, kind):
    op = dict(op=kind, x=500, y=200, space="0-1000", end_x=1000, end_y=0, delta=-4)
    assert lab.ex.execute_op(op)[0]
    writes = [call.args for call in lab.dev.mouse.write.call_args_list]
    assert writes[:2] == [(3, 0, round(1200.5*65535/2400)), (3, 1, round(270.5*65535/1350))]
    if kind == "scroll":
        assert writes[-1] == (2, 8, -4)
    elif kind == "drag":
        assert writes[-2:] == [(3, 1, round(.5*65535/1350)), (1, 272, 0)]
    elif kind != "move":
        button = 273 if kind == "right_click" else 272
        assert writes[2:] == [(1, button, 1), (1, button, 0)] * (2 if kind == "double_click" else 1)


def test_clipboard_keys_and_local_isolation(lab, monkeypatch):
    copy = Mock()
    monkeypatch.setattr(agent.subprocess, "run", copy)
    for op in [dict(op="type", text="你好🌍", enter=True), dict(op="hotkey", keys=["Super", "left"]),
               dict(op="key", key="Escape"), dict(op="key", key="volume_up")]:
        assert lab.ex.execute_op(op)[0]
    assert copy.call_args.kwargs["input"] == "你好🌍".encode()
    assert [c.args[1] for c in lab.dev.kbd.write.call_args_list if c.args[2]] == [29, 47, 28, 125, 105, 1, 115]
    lab.ex.is_self_console_focused.assert_not_called()
    lab.ex.get_cursor_pos.assert_not_called()
    lab.ex.dry_run = True
    assert lab.ex.execute_op(dict(op="click", x=1, y=2))[0]
    assert not lab.dev.mouse.write.called


def test_apps(lab):
    for op in [dict(op="focus_app", app="browser"), dict(op="launch", app="browser"),
               dict(op="open_url", url="https://example.org")]:
        assert lab.ex.execute_op(op)[0]
    assert lab.calls.count(("focus-window", "--id", "42")) == 3
    assert ("spawn", "--", "xdg-open", "https://example.org") in lab.calls
    assert ("spawn", "--", "firefox") in lab.calls
    for op in [dict(op="open_url", url="file:///tmp/a"), dict(op="launch", app="sh")]:
        assert not lab.ex.execute_op(op)[0]


@pytest.mark.parametrize("reason", ["esc", "voice", "redirect"])
def test_interrupt_in_flight(lab, reason):
    started, stopped = threading.Event(), threading.Event()

    def long_drag(op, stop):
        started.set()
        if stop.wait(2):
            stopped.set()
            raise InterruptedError()

    lab.dev.pointer = long_drag
    engine = lab.engine
    cancel = engine._turn_cancel
    caught = []

    def work():
        try:
            lab.ex.execute_op({"op": "drag"}, cancel)
        except HumanOverrideError:
            caught.append(True)

    t = engine._active_worker = threading.Thread(target=work)
    t.start()
    assert started.wait(2)
    if reason == "esc":
        lab.ex.u32.GetAsyncKeyState.return_value = 0x8000
        watcher = threading.Thread(target=engine._esc_watcher_loop, daemon=True)
        watcher.start()
        assert cancel.wait(.5)
        engine._stop.set()
        watcher.join(1)
    elif reason == "voice":
        engine.submit_utterance("停止")
    else:
        engine.submit_utterance("next command")
        assert engine._turn_cancel is not cancel
    assert cancel.is_set()
    assert stopped.wait(1)
    t.join(1)
    assert caught
    with pytest.raises(HumanOverrideError):
        lab.ex.execute_op(dict(op="key", key="enter"), cancel)
    assert not lab.dev.kbd.write.called


def test_local_defaults(monkeypatch):
    monkeypatch.setattr(PdcExecutor, "_record_self_console", Mock())
    ex = PdcExecutor(dry_run=False, user32=Mock())
    ex.is_escape_pressed = lambda: False
    ex.is_self_console_focused = lambda: True
    assert ex.remote is None
    assert ex.execute_op(dict(op="type", text="blocked")) == (False, "blocked:self_console_focused")
    ex._last_agent_pos = (0, 0)
    ex.get_cursor_pos = lambda: (100, 0)
    with pytest.raises(HumanOverrideError, match="mouse_takeover"):
        ex.check_interrupt()
    assert "Windows" in PDC_SYSTEM_PROMPT
    assert "Windows" not in NIRI_PROMPT and "Niri" in NIRI_PROMPT


@pytest.mark.parametrize("path", ["vision_act", "vision_loop", "shortcut"])
def test_turn_routing(lab, path):
    engine = lab.engine
    engine.broker.fresh_frame = Mock(return_value=engine.broker.get_latest_frame())
    engine.planner = Mock()
    engine.planner.stream_plan.side_effect = [iter([({"op": path, "max_steps": 2}, 1)]), iter([])]
    engine.vision.ground_action = Mock(return_value=({"op": "key", "key": "esc"}, {}))
    engine.vision.describe_screen = Mock(return_value=("ok", {}))
    engine._run_turn("\u8c03\u5927\u97f3\u91cf" if path == "shortcut" else "go", 0, 0, engine._turn_cancel)
    downs = [c.args[1] for c in lab.dev.kbd.write.call_args_list if c.args[2]]
    assert downs == {"shortcut": [115], "vision_act": [1], "vision_loop": [1, 1]}[path]


def test_cancel_before_action_and_drag_release(lab):
    client = lab.engine.remote.http
    client.post("/cancel", json={"id": "early"}).raise_for_status()
    r = client.post("/action", json={"id": "early", "action": {"op": "key", "key": "esc"}})
    assert r.status_code == 409 and not lab.dev.kbd.write.called
    stop = threading.Event()
    lab.dev.mouse.write.side_effect = lambda *args: stop.set() if args == (1, 272, 1) else None
    with pytest.raises(InterruptedError):
        lab.dev.pointer(dict(op="drag", x=10, y=20, end_x=80, end_y=100), stop)
    assert lab.dev.mouse.write.call_args.args == (1, 272, 0)


def test_logical_coordinates_and_wtype(lab, monkeypatch):
    assert lab.ex.execute_op(dict(op="move", x=800, y=180, space="logical"))[0]
    assert lab.dev.mouse.write.call_args_list[0].args == (3, 0, round(1200.5*65535/2400))
    monkeypatch.setattr(agent.subprocess, "run", Mock(side_effect=FileNotFoundError))
    fallback = Mock()
    monkeypatch.setattr(agent, "run", fallback)
    assert lab.ex.execute_op(dict(op="type", text="\u4e2d\u6587"))[0]
    fallback.assert_called_once_with("wtype", "-", data="\u4e2d\u6587".encode())


def test_subgrid_change_fresh_frame(lab):
    b = lab.engine.broker
    b.start()
    eventually(lambda: b.static_skips >= 1)
    old = b.get_latest_frame()

    def checkbox(out):
        img = Image.new("RGB", (1600, 900), "white")
        img.paste("black", (11, 11, 24, 24))
        return img

    lab.cap.image = checkbox
    new = b.fresh_frame(threading.Event())
    assert new.frame_id == old.frame_id and new.capture_seq > old.capture_seq
    assert new.jpeg_b64 != old.jpeg_b64


def test_abs_nudge(lab):
    for _ in range(2):
        lab.dev.pointer(dict(op="move", x=200, y=120), threading.Event())
    calls = [c.args for c in lab.dev.mouse.write.call_args_list]
    assert calls[:2] == calls[-2:]
    assert len(calls) == 6 and abs(calls[2][2]-calls[0][2]) == 1


@pytest.mark.parametrize("op", [dict(op="launch", app="browser"), dict(op="open_url", url="https://example.org")])
def test_unchanged_browser_unverified(lab, monkeypatch, op):
    monkeypatch.setattr(agent, "action", Mock())
    monkeypatch.setattr(agent, "pause", lambda *a: None)
    ok, detail = lab.ex.execute_op(op)
    assert not ok and "focus_failed" in detail


def test_auth_before_body_and_limits(lab):
    import socket
    with socket.create_connection(lab.server.server_address, timeout=1) as sock:
        sock.sendall(b"POST /action HTTP/1.1\r\nHost: localhost\r\nContent-Length: 30000\r\n\r\n")
        assert b"401" in sock.recv(1024)
    with socket.create_connection(lab.server.server_address, timeout=1) as sock:
        sock.sendall(b"POST /action HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-only\r\n"
                     b"Content-Length: 1100000\r\n\r\n")
        assert b"400" in sock.recv(1024)
    with pytest.raises(ValueError):
        agent.validate_bind("0.0.0.0", False)
    agent.validate_bind("127.0.0.1", False)
    agent.validate_bind("0.0.0.0", True)


def test_readiness(lab, monkeypatch):
    monkeypatch.delenv("NIRI_SOCKET", raising=False)
    assert lab.engine.remote.http.get("/health").status_code == 503
    monkeypatch.setattr(agent, "session_ready", Mock())
    lab.engine.remote.health()
    agent.session_ready.assert_called_once_with(lab.cap, lab.dev)


def test_registry_keeps_active_and_rejects_duplicate(lab):
    s = lab.server
    client = lab.engine.remote.http
    body = {"id": "same", "action": {"op": "key", "key": "esc"}}
    results = []
    with s.serial:
        t = threading.Thread(target=lambda: results.append(client.post("/action", json=body)))
        t.start()
        eventually(lambda: "same" in s.pending)
        active = s.pending["same"]
        s.tombstones["expired"] = 0
        assert client.post("/action", json=body).status_code == 409
        assert "expired" not in s.tombstones and active is s.pending["same"]
        assert client.post("/cancel", json={"id": "same"}).json()["cancelled"] == "same"
    t.join(1)
    assert results[0].status_code == 409 and "same" not in s.pending
    lab.dev.kbd.write.assert_not_called()


def test_deadline(lab):
    lab.server.operation_timeout = .05
    ok, detail = lab.ex.execute_op(dict(op="wait", ms=2000))
    assert not ok and "504" in detail


def test_shutdown_ack(lab):
    client = lab.engine.remote
    t = threading.Thread(target=lab.ex.execute_op, args=(dict(op="wait", ms=3000),))
    t.start()
    eventually(lambda: bool(lab.server.pending))
    ident = next(iter(lab.server.pending))
    client.close()
    t.join(2)
    assert client.cancel_results[ident] and not client.active
    eventually(lambda: not lab.server.pending)


def test_unconfirmed_cancel_blocks_later_input(lab, monkeypatch):
    client = lab.engine.remote
    actual = client.http.post

    def post(path, **kw):
        if path == "/cancel":
            return httpx.Response(503)
        return actual(path, **kw)

    monkeypatch.setattr(client.http, "post", post)
    worker = threading.Thread(target=lab.ex.execute_op, args=(dict(op="wait", ms=250),))
    worker.start()
    eventually(lambda: bool(lab.server.pending))
    assert not client.cancel_active(wait=True)
    worker.join(1)
    assert lab.ex.execute_op(dict(op="key", key="esc")) == (False, "remote_cancel_unconfirmed")
    lab.dev.kbd.write.assert_not_called()


def test_session_probe(monkeypatch):
    from pathlib import Path
    for key in ("NIRI_SOCKET", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR"):
        monkeypatch.setenv(key, "mock")
    monkeypatch.setattr(Path, "is_dir", lambda self: True)
    monkeypatch.setattr(Path, "is_socket", lambda self: True)
    monkeypatch.setattr(agent, "snapshot", Mock())
    cap, dev = Mock(), Mock()
    agent.session_ready(cap, dev)
    agent.snapshot.assert_called_once()
    cap.frame.assert_called_once()
    dev.kbd.syn.assert_called_once()
    dev.mouse.syn.assert_called_once()
    cap.frame.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        agent.session_ready(cap, dev)


def test_connection_cap(lab):
    s = lab.server
    for _ in range(24):
        assert s.slots.acquire(blocking=False)
    s.shutdown_request = Mock()
    try:
        s.process_request("refused", None)
        s.shutdown_request.assert_called_once_with("refused")
    finally:
        for _ in range(24):
            s.slots.release()
