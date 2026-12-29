"""Acceptance tests covering all 10 architecture & reliability fixes + virtual cursor/key HUD."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from engine_v2 import executor as win
from engine_v2.browser_bridge import BrowserBridge, BrowserDomSnapshot
from engine_v2.executor import HumanOverrideError, PdcExecutor
from engine_v2.hot_vision import HotVisionClient
from engine_v2.memory_engine import bound_history
from engine_v2.orchestrator import SkyDiveEngineV2
from engine_v2.screen_broker import FrameState
from engine_v2.screen_overlay import HudEvent, ScreenOverlay, render_hud
from engine_v2.streaming_audio import StreamingAudioBridge


ROOT = Path(__file__).resolve().parent.parent


def _sse_lines(*ops):
    body = "".join(json.dumps(op, ensure_ascii=False) + "\n" for op in ops)
    return "data: " + json.dumps({"choices": [{"delta": {"content": body}}]}, ensure_ascii=False) + "\n\ndata: [DONE]\n\n"


@pytest.mark.skipif(os.name != "nt", reason="PowerShell launcher test")
def test_launcher_rejects_invalid_execute_arg():
    script = ROOT / "start_skydive_v2.ps1"
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Execute、"],
        capture_output=True,
        timeout=10,
    )
    assert proc.returncode != 0
    output = proc.stdout + proc.stderr
    combined = (output.decode("utf8", "replace") + output.decode("gbk", "replace")).lower()
    assert "parameter" in combined or "positional" in combined or "无法找到" in combined or "参数" in combined


def test_hot_vision_describe_screen_re_regression():
    broker = Mock()
    broker.get_latest_frame.return_value = FrameState(jpeg_b64="AAAA", screen_w=1280, screen_h=800, hwnd=10, capture_seq=1, frame_id=1)
    broker.is_warm.return_value = True
    broker.media_marker = "<__media__>"
    broker._llama_lock = threading.Lock()
    broker.live_vision.return_value.__enter__ = Mock(return_value=None)
    broker.live_vision.return_value.__exit__ = Mock(return_value=False)

    responses = iter(["当前显示 DeepSeek Usage 页面，余额 ¥2.11。", "click(46,282)"])

    def handler(_req):
        txt = next(responses)
        payload = f'data: {json.dumps({"content": txt, "stop": True})}\n\n'
        return httpx.Response(200, text=payload, headers={"content-type": "text/event-stream"})

    hv = HotVisionClient(broker)
    hv._client.close()
    hv._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        desc1, _ = hv.describe_screen("余额多少", threading.Event())
        assert "¥2.11" in desc1
        desc2, _ = hv.describe_screen("有几个key", threading.Event())
        assert "串台输出了动作" in desc2
    finally:
        hv.close()


def test_dry_run_browser_request_terminates_without_retry_loop(monkeypatch):
    monkeypatch.delenv("FAST_BRAIN_API_KEY", raising=False)
    e = SkyDiveEngineV2("http://local", "", False, False, False, False, "http://deep", "dummy", "deep")
    calls = []

    def handler(_req):
        calls.append(1)
        return httpx.Response(200, text=_sse_lines(
            {"op": "open_url", "url": "https://platform.deepseek.com/usage"},
            {"op": "check_screen", "question": "loaded?"},
        ))

    e.planner._client.close()
    e.planner._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        e._plan_turn("帮我看一下余额", 0, e._turn_cancel)
        assert len(calls) == 1
        assert "SIMULATED" in e.planner.history[-1]["content"]
    finally:
        e.router.close()
        e.vision.close()


def test_mouse_move_during_deep_reasoning_does_not_cancel(monkeypatch):
    monkeypatch.delenv("FAST_BRAIN_API_KEY", raising=False)
    monkeypatch.setattr(PdcExecutor, "_record_self_console", Mock())
    u32 = Mock()
    u32.GetAsyncKeyState.return_value = 0
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "http://deep", "dummy", "deep", user32=u32)
    cursor = [100, 100]
    e.executor.get_cursor_pos = lambda: tuple(cursor)
    started = threading.Event()
    release = threading.Event()

    def slow_plan(*_a, **_kw):
        started.set()
        release.wait(2.0)
        yield {"op": "say", "text": "思考完了"}, 50

    e.router.stream_plan = slow_plan
    watcher = threading.Thread(target=e._esc_watcher_loop, daemon=True)
    watcher.start()
    try:
        worker = threading.Thread(target=e._run_turn, args=("思考一下", 0, e._generation, e._turn_cancel), daemon=True)
        e._active_worker = worker
        worker.start()
        assert started.wait(1.0)
        # Move physical mouse 300px while Deep Brain is reasoning
        cursor[0] = 400
        cursor[1] = 400
        time.sleep(0.06)
        assert not e._turn_cancel.is_set()
        release.set()
        worker.join(2.0)
        assert not e._turn_cancel.is_set()
    finally:
        e._stop.set()
        watcher.join(1.0)
        e.router.close()
        e.vision.close()


def test_mouse_takeover_during_active_drag_cancels_and_releases(monkeypatch):
    monkeypatch.setattr(PdcExecutor, "_record_self_console", Mock())
    u32 = Mock()
    u32.GetAsyncKeyState.return_value = 0
    ex = PdcExecutor(False, human_override_px=40, user32=u32)
    ex.get_screen_size = lambda: (2000, 1200)
    pos = [100, 100]
    ex.get_cursor_pos = lambda: tuple(pos)

    def on_mouse(flags, *_args):
        if flags & ex.MOUSEEVENTF_LEFTDOWN:
            # Simulate human yanking physical mouse +120px right after mouse-down
            pos[0] += 120

    u32.mouse_event.side_effect = on_mouse
    ex.reset_tracking()
    with pytest.raises(HumanOverrideError, match="human_mouse_takeover"):
        ex.execute_op({"op": "drag", "space": "pixel", "x": 100, "y": 100, "end_x": 500, "end_y": 500})
    flags_sent = [c.args[0] for c in u32.mouse_event.call_args_list]
    assert ex.MOUSEEVENTF_LEFTDOWN in flags_sent
    assert flags_sent[-1] == ex.MOUSEEVENTF_LEFTUP


def test_browser_bridge_prefers_foreground_hwnd_and_filters_mismatched_cdp(monkeypatch):
    gui = Mock()
    gui.IsWindowVisible.return_value = True
    gui.GetForegroundWindow.return_value = 202
    titles = {101: "Big Background Edge", 202: "DeepSeek Platform - Edge"}
    rects = {101: (0, 0, 2560, 1600), 202: (0, 0, 1200, 900)}
    gui.GetWindowText.side_effect = lambda h: titles.get(h, "")
    gui.GetWindowRect.side_effect = lambda h: rects.get(h, (0, 0, 0, 0))
    gui.EnumWindows.side_effect = lambda fn, arg: (fn(101, arg), fn(202, arg))

    proc_mod = Mock()
    proc_mod.GetWindowThreadProcessId.return_value = (1, 999)
    psutil_mod = Mock()
    psutil_mod.Process.return_value.name.return_value = "msedge.exe"

    for name, mod in [("win32gui", gui), ("win32process", proc_mod), ("psutil", psutil_mod)]:
        monkeypatch.setitem(sys.modules, name, mod)

    bridge = BrowserBridge(enabled=True)
    hwnd, title = bridge._find_browser_hwnd()
    assert hwnd == 202 and "DeepSeek" in title

    # CDP returns unrelated tab; must be rejected when title does not match target HWND
    def cdp_handler(_req):
        return httpx.Response(200, json=[
            {"type": "page", "url": "https://other.example.com", "title": "Other Unrelated Site"},
        ])

    monkeypatch.setattr(httpx, "Client", lambda *a, **kw: httpx.Client(transport=httpx.MockTransport(cdp_handler)))
    url, cdp_title = bridge._probe_cdp_active_tab(expected_title="DeepSeek Platform - Edge")
    assert url == "" and cdp_title == ""


def test_foreground_change_during_clipboard_blocks_paste(monkeypatch):
    monkeypatch.setattr(PdcExecutor, "_record_self_console", Mock())
    u32 = Mock()
    u32.GetAsyncKeyState.return_value = 0
    u32.MapVirtualKeyW.return_value = 1
    ex = PdcExecutor(False, user32=u32)
    ex.is_self_console_focused = lambda: False

    fg_state = [100]
    monkeypatch.setattr(win, "get_foreground_info", lambda: (fg_state[0], "Browser", "msedge.exe"))

    def fake_clip(*_a, **_kw):
        # Foreground switches away to another window during clip.exe!
        fg_state[0] = 999

    monkeypatch.setattr(win.subprocess, "run", fake_clip)
    ok, detail = ex.execute_op({"op": "type", "text": "secret", "enter": True})
    assert not ok and detail == "foreground_changed"
    u32.keybd_event.assert_not_called()


def test_self_window_shield_fails_closed_on_hittest_error(monkeypatch):
    monkeypatch.setattr(PdcExecutor, "_record_self_console", Mock())
    u32 = Mock()
    u32.GetAsyncKeyState.return_value = 0
    u32.WindowFromPoint.side_effect = OSError("hittest boom")
    ex = PdcExecutor(False, user32=u32)
    ex.get_screen_size = lambda: (2000, 1200)
    ex._self_console_hwnds = {555}
    ok, detail = ex.execute_op({"op": "click", "space": "pixel", "x": 100, "y": 100})
    assert not ok and detail == "blocked:self_window_protected"
    u32.mouse_event.assert_not_called()


def test_malformed_json_and_repeated_say_promise_bounded_recovery(monkeypatch):
    monkeypatch.delenv("FAST_BRAIN_API_KEY", raising=False)
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "http://deep", "dummy", "deep")
    e.overlay = Mock()
    calls = []

    def bad_json_handler(_req):
        calls.append("bad")
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"{broken json"}}]}\n\ndata: [DONE]\n\n')

    e.planner._client.close()
    e.planner._client = httpx.Client(transport=httpx.MockTransport(bad_json_handler))
    try:
        e._plan_turn("打开浏览器", 0, e._turn_cancel)
        assert len(calls) == 2  # initial + 1 bounded recovery, then explicit failure
        assert e.overlay.update.called

        # Now test repeated say-only promise -> 1 bounded recovery then stop
        calls.clear()
        e.overlay.reset_mock()

        def promise_handler(_req):
            calls.append("promise")
            return httpx.Response(200, text=_sse_lines({"op": "say", "text": "好，这就打开浏览器"}))

        e.planner._client.close()
        e.planner._client = httpx.Client(transport=httpx.MockTransport(promise_handler))
        e._plan_turn("打开浏览器", 0, e._turn_cancel)
        assert len(calls) == 2
    finally:
        e.router.close()
        e.vision.close()


def test_check_screen_collapses_redundant_multimodal_call(monkeypatch):
    monkeypatch.delenv("FAST_BRAIN_API_KEY", raising=False)
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "http://127.0.0.1:18765/v1", "dummy", "deepseek-v4.1-flash")
    e.executor.get_cursor_pos = Mock(return_value=(20, 30))
    e.executor.execute_op = Mock(return_value=(True, "open_url(example.com)->msedge.exe"))
    e.browser.get_snapshot = Mock(return_value=BrowserDomSnapshot(url="https://example.com", title="Example", hwnd=77))
    frame1 = FrameState(jpeg_b64="FRAME1", frame_id=1, hwnd=77, capture_seq=1, screen_w=1280, screen_h=800)
    frame2 = FrameState(jpeg_b64="FRAME2", frame_id=2, hwnd=77, capture_seq=2, screen_w=1280, screen_h=800)
    e.broker.get_latest_frame = Mock(return_value=frame1)
    e.broker.wait_for_roi_change = Mock(return_value=frame2)
    e.router.deep.describe_image = Mock(side_effect=AssertionError("describe_image must NOT be called when Deep vision handles fresh frame"))

    round_bodies = []

    def handler(req):
        body = json.loads(req.content)
        round_bodies.append(body)
        if len(round_bodies) == 1:
            return httpx.Response(200, text=_sse_lines(
                {"op": "open_url", "url": "https://example.com"},
                {"op": "check_screen", "question": "loaded?"},
            ))
        return httpx.Response(200, text=_sse_lines({"op": "say", "text": "已加载完成"}))

    e.planner._client.close()
    e.planner._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        e._plan_turn("打开 example.com", 0, e._turn_cancel)
        assert len(round_bodies) == 2
        # Round 2 receives fresh FRAME2 directly without any intermediate describe_image call
        r2_content = round_bodies[1]["messages"][-1]["content"]
        assert isinstance(r2_content, list)
        assert r2_content[1]["image_url"]["url"] == "data:image/jpeg;base64,FRAME2"
        assert "FRESH_FRAME_READY" in r2_content[0]["text"]
    finally:
        e.router.close()
        e.vision.close()


def test_asr_transport_failure_reports_error_not_silence():
    noise_calls = []
    err_calls = []
    bridge = StreamingAudioBridge(
        audio_url="http://127.0.0.1:9",
        on_speech_start=lambda: None,
        on_partial=lambda _t, _m: None,
        on_emergency_stop=lambda _t, _m: None,
        on_final=lambda _t, _m: None,
        enable_tts=False,
        on_noise=lambda: noise_calls.append(1),
        on_asr_error=lambda msg: err_calls.append(msg),
    )

    def fail_transport(_req):
        raise httpx.ConnectError("audio server down")

    bridge._client.close()
    bridge._client = httpx.Client(transport=httpx.MockTransport(fail_transport))
    bridge._utt_seq = 1
    bridge._enqueue_latest("final", np.ones(1600, dtype=np.float32) * 0.2, 1)
    t = threading.Thread(target=bridge._stt_loop, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 2.0
        while not err_calls and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(err_calls) == 1
        assert "ConnectError" in err_calls[0]
        assert not noise_calls
    finally:
        bridge._stop.set()
        with bridge._jobs:
            bridge._jobs.notify_all()
        t.join(1.0)
        bridge._client.close()


def test_repeated_identical_action_on_unchanged_screen_circuit_breaker(monkeypatch):
    monkeypatch.delenv("FAST_BRAIN_API_KEY", raising=False)
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "http://deep", "dummy", "deep")
    e.overlay = Mock()
    e.browser.get_snapshot = Mock(return_value=BrowserDomSnapshot(url="https://example.com", hwnd=10))
    e.broker.get_latest_frame = Mock(return_value=FrameState(frame_id=5, hwnd=10, capture_seq=5))
    e.executor.get_cursor_pos = Mock(return_value=(20, 30))
    e.executor.execute_op = Mock(return_value=(False, "foreground_mismatch"))

    calls = []

    def repeat_handler(_req):
        calls.append(1)
        return httpx.Response(200, text=_sse_lines({"op": "click", "space": "pixel", "x": 100, "y": 100}))

    e.planner._client.close()
    e.planner._client = httpx.Client(transport=httpx.MockTransport(repeat_handler))
    try:
        e._plan_turn("点一下按钮", 0, e._turn_cancel)
        # Attempt 1 executes & fails -> Round 2 tries identical action against unchanged state -> stopped!
        assert len(calls) == 2
        assert e.executor.execute_op.call_count == 1
        assert "NO_PROGRESS_STOPPED" in e.planner.history[-1]["content"]
    finally:
        e.router.close()
        e.vision.close()


def test_bound_history_trims_whole_json_records():
    lines = [json.dumps({"action": {"op": "click", "x": i, "y": i}, "result": {"status": "ok"}}) for i in range(40)]
    history = [
        {"role": "user", "content": "点击按钮"},
        {"role": "assistant", "content": "\n".join(lines)},
    ]
    bound_history(history)
    kept_lines = [ln for ln in history[1]["content"].splitlines() if ln.strip()]
    assert kept_lines
    for ln in kept_lines:
        parsed = json.loads(ln)
        assert "action" in parsed


def test_virtual_cursor_and_virtual_key_hud_render():
    hud = ScreenOverlay()
    hud.virtual_cursor(640, 360, state="click", label="SkyDive")
    hud.virtual_key("Ctrl+L")
    c_ev = hud.layers[2].latest
    k_ev = hud.layers[3].latest
    assert c_ev.kind == "virtual_cursor" and c_ev.points == (640, 360) and c_ev.streaming is True
    assert k_ev.kind == "virtual_key" and k_ev.text == "Ctrl+L"
    c_img, c_pos = render_hud(c_ev, (1920, 1080), scale=1.5)
    k_img, k_pos = render_hud(k_ev, (1920, 1080), scale=1.5)
    assert c_img.getbbox() and c_img.mode == "RGBA"
    assert k_img.getbbox() and k_img.mode == "RGBA"
    assert 0 <= c_pos[0] < 1920 and 0 <= c_pos[1] < 1080
    assert k_pos[1] > 800
    hud.clear()
    assert not any(layer.latest for layer in hud.layers)


def test_mid_speech_speculative_execution_and_final_dedup(monkeypatch):
    from engine_v2.speculative import SpeculativeClauseTracker

    # 1. Clause-boundary trigger + negation guard + 2-partial stability
    tr = SpeculativeClauseTracker()
    assert tr.feed_partial("别打开计算器，然后打开浏览器") is None
    tr.reset()
    assert tr.feed_partial("打开计算器") is None  # 1st partial waits for stability
    hit = tr.feed_partial("打开计算器")           # 2nd consistent partial fires mid-speech!
    assert hit is not None and hit[0] == {"op": "focus_app", "app": "calc"}
    # Unconfirmed/failed speculative op must NOT be stripped on final
    rem_unconfirmed, done_unconfirmed = tr.consume_final("打开计算器。")
    assert rem_unconfirmed == "打开计算器。" and not done_unconfirmed

    # Incomplete compound phrase "打开浏览器设置" must NOT prematurely fire focus_app(browser)
    tr.reset()
    assert tr.feed_partial("打开浏览器设置") is None
    assert tr.feed_partial("打开浏览器设置") is None

    # Confirmed speculative op IS cleanly deduplicated
    tr.reset()
    assert tr.feed_partial("打开计算器") is None
    hit2 = tr.feed_partial("打开计算器")
    assert hit2 is not None
    tr.mark_result(hit2[0], hit2[1], True)
    rem, done = tr.consume_final("打开计算器。")
    assert rem == "" and len(done) == 1

    # 2. End-to-end orchestrator mid-speech execution while _speech_barrier is cleared
    monkeypatch.delenv("FAST_BRAIN_API_KEY", raising=False)
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "http://deep", "dummy", "deep")
    executed = []
    ev_ran = threading.Event()

    def fake_exec(op, cancel=None, bypass_gate=False):
        executed.append((op, bypass_gate))
        ev_ran.set()
        return True, f"ok:{op.get('op')}"

    e.executor.execute_op = fake_exec
    try:
        e._speech_start()
        assert not e._speech_barrier.is_set()  # user is actively speaking!
        # User is halfway through speaking a two-part command:
        e._partial("然后打开一下谷歌地图，然后再", 40)
        assert ev_ran.wait(1.0)
        assert executed == [({"op": "open_url", "url": "https://www.google.com/maps"}, True)]

        # When final arrives, Google Maps is deduplicated and only the remaining tail is queued
        e.submit_utterance("然后打开一下谷歌地图，然后再打开计算器。", 50)
        queued_text, _, _, _ = e._input_q.get(timeout=1.0)
        assert queued_text == "再打开计算器"
        l1_hit = e._match_l1(queued_text)
        assert l1_hit is not None and l1_hit[0] == {"op": "focus_app", "app": "calc"}
    finally:
        e.router.close()
        e.vision.close()


def test_uwp_calculator_applicationframehost_verified(monkeypatch):
    monkeypatch.setattr(PdcExecutor, "_record_self_console", Mock())
    u32 = Mock()
    u32.GetAsyncKeyState.return_value = 0
    ex = PdcExecutor(False, user32=u32)

    assert ex._matches_app("ApplicationFrameHost.exe", "计算器", ("calculator", "calc"), ("计算器", "calculator"))
    assert not ex._matches_app("ApplicationFrameHost.exe", "设置", ("calculator", "calc"), ("计算器", "calculator"))

    monkeypatch.setattr(win.subprocess, "Popen", Mock())
    seq = iter([
        (10, "PowerShell", "WindowsTerminal.exe"),
        (88, "计算器", "ApplicationFrameHost.exe"),
        (88, "计算器", "ApplicationFrameHost.exe"),
    ])
    monkeypatch.setattr(win, "get_foreground_info", lambda: next(seq))
    ex._wait = Mock()
    ok, detail = ex.execute_op({"op": "launch", "app": "calc"})
    assert ok and "ApplicationFrameHost.exe(计算器)" in detail


def test_leading_connector_not_misrouted_as_complex():
    from engine_v2.brain_router import is_complex_utterance

    assert not is_complex_utterance("然后打开一下谷歌地图。")
    assert not is_complex_utterance("再打开计算器")
    assert is_complex_utterance("打开浏览器然后登录B站")


def test_portrait_niri_capture_and_pointer_transform(monkeypatch):
    from PIL import Image
    import io
    from remote_linux import niri_agent as agent

    # Simulate a vertical 1080x1920 maimai controller screen (1920x1080 panel rotated 90 deg)
    outputs_json = {
        "HDMI-A-1": {
            "current_mode": 0,
            "modes": [{"width": 1920, "height": 1080}],
            "logical": {"width": 1080, "height": 1920, "transform": "90"},
        }
    }
    monkeypatch.setattr(agent, "query", lambda name: outputs_json if name == "outputs" else {"id": 5})
    out = agent.output()
    assert (out["width"], out["height"]) == (1080, 1920)
    assert out["orientation"] == "portrait" and out["transform"] == "90"

    cap = agent.Capture()
    cap.image = lambda _o: Image.new("RGB", (1080, 1920), "white")
    cap_out, jpeg = cap.frame()
    decoded = Image.open(io.BytesIO(jpeg))
    # Portrait thumbnail uses (800, 1280) box -> 720x1280 instead of crushed 450x800
    assert decoded.size == (720, 1280)
    assert cap_out["orientation"] == "portrait"

    # Pointer transform calibration check
    dev = object.__new__(agent.Input)
    dev.e = Mock(EV_ABS=3, ABS_X=0, ABS_Y=1, EV_KEY=1, BTN_LEFT=272)
    dev.mouse = Mock()
    dev.pointer_transform = "auto"
    dev.last_abs = None
    dev.pointer({"op": "move", "space": "norm1000", "x": 500, "y": 500}, threading.Event())
    writes = [(c.args[1], c.args[2]) for c in dev.mouse.write.call_args_list]
    assert abs(writes[0][1] - 32798) < 40 and abs(writes[1][1] - 32785) < 40


def test_long_memory_brief_does_not_force_deep_brain_and_stale_asr_skipped():
    from engine_v2.brain_router import BrainRouter
    from engine_v2.pdc_planner import StreamingPdcPlanner

    deep = StreamingPdcPlanner("http://127.0.0.1:18765/v1", "k", "deepseek-v4.1-flash", "medium", vision_enabled=True)
    fast = StreamingPdcPlanner("http://127.0.0.1:18765/v1", "k", "deepseek-v4.1-flash", "none", vision_enabled=True)
    router = BrainRouter(deep, fast, mode="auto")
    big_ctx = "Window: Edge\n[1] Btn \"Home\" @(100,100)\n[MEMORY_BRIEF]\n" + ("x" * 3500)
    # Must still select Fast Brain despite large [MEMORY_BRIEF]
    assert router._select("打开B站", big_ctx, round_no=1) > 0
    deep.close()
    fast.close()

    # Stale final ASR utterance must be skipped BEFORE calling _transcribe_wav
    bridge = StreamingAudioBridge(
        audio_url="http://127.0.0.1:9",
        on_speech_start=lambda: None,
        on_partial=lambda _t, _m: None,
        on_emergency_stop=lambda _t, _m: None,
        on_final=lambda _t, _m: None,
        enable_tts=False,
    )
    bridge._transcribe_wav = Mock(side_effect=AssertionError("stale utterance must never be transcribed"))
    bridge._utt_seq = 5
    bridge._enqueue_latest("final", np.ones(1600, dtype=np.float32) * 0.2, 2)  # obsolete seq=2
    t = threading.Thread(target=bridge._stt_loop, daemon=True)
    t.start()
    time.sleep(0.08)
    bridge._stop.set()
    with bridge._jobs:
        bridge._jobs.notify_all()
    t.join(1.0)
    bridge._client.close()
    bridge._transcribe_wav.assert_not_called()


def test_async_mouse_event_lag_does_not_self_abort(monkeypatch):
    monkeypatch.setattr(PdcExecutor, "_record_self_console", Mock())
    u32 = Mock()
    u32.GetAsyncKeyState.return_value = 0
    ex = PdcExecutor(False, human_override_px=55, user32=u32)
    ex.get_screen_size = lambda: (2560, 1600)

    # Simulate realistic Win32 async lag: GetCursorPos stays 1 step behind mouse_event!
    os_pos = [100, 100]
    queued_pos = [100, 100]

    def fake_mouse(flags, ax, ay, *_):
        if flags & ex.MOUSEEVENTF_MOVE:
            # Previous queued pos finally applies now, new pos is still in OS queue
            os_pos[0], os_pos[1] = queued_pos[0], queued_pos[1]
            queued_pos[0] = round(ax * 2559 / 65535)
            queued_pos[1] = round(ay * 1599 / 65535)

    u32.mouse_event.side_effect = fake_mouse
    ex.get_cursor_pos = lambda: (os_pos[0], os_pos[1])
    ex.reset_tracking()

    # Smooth move across 2000px on 2560x1600 screen must NOT self-abort!
    ok, detail = ex.execute_op({"op": "click", "space": "pixel", "x": 2100, "y": 1200})
    assert ok and "click" in detail

    # Genuine sideways human yank (>55px off path) STILL aborts immediately!
    os_pos[0], os_pos[1] = 2100, 900
    with pytest.raises(HumanOverrideError, match="human_mouse_takeover"):
        ex.check_interrupt()


def test_consecutive_same_batch_actions_and_wait_never_false_stop(monkeypatch):
    monkeypatch.delenv("FAST_BRAIN_API_KEY", raising=False)
    monkeypatch.setattr(PdcExecutor, "_record_self_console", Mock())
    u32 = Mock()
    u32.GetAsyncKeyState.return_value = 0
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "http://deep", "dummy", "deep", user32=u32)
    cursor = [100, 100]
    e.executor.get_screen_size = lambda: (2560, 1600)
    e.executor.get_cursor_pos = lambda: tuple(cursor)
    e.browser.get_snapshot = Mock(return_value=BrowserDomSnapshot(url="https://example.com", hwnd=10))
    e.broker.get_latest_frame = Mock(return_value=FrameState(frame_id=5, hwnd=10, capture_seq=5))

    executed_ops = []
    orig_exec = e.executor.execute_op

    def spy_exec(op, cancel=None, bypass_gate=False):
        executed_ops.append(op["op"])
        if op["op"] == "wait":
            # Cursor drifts between click and wait; wait must NOT false-abort against stale _last_agent_pos
            cursor[0] = 900
        return orig_exec(op, cancel, bypass_gate=bypass_gate)

    e.executor.execute_op = spy_exec
    e.planner._client.close()
    e.planner._client = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(
        200,
        text=_sse_lines(
            {"op": "scroll", "delta": -4},
            {"op": "scroll", "delta": -4},
            {"op": "wait", "ms": 20},
            {"op": "scroll", "delta": -4},
        ),
    )))
    try:
        e._plan_turn("往下滚三下", 0, e._turn_cancel)
        assert executed_ops == ["scroll", "scroll", "wait", "scroll"]
        assert not e._turn_cancel.is_set()
    finally:
        e.router.close()
        e.vision.close()


def test_fresh_frame_ready_requires_receiving_tier_vision(monkeypatch):
    monkeypatch.setenv("FAST_BRAIN_API_KEY", "k_fast")
    monkeypatch.setenv("FAST_BRAIN_MODEL", "deepseek-chat")
    # Deep Brain is text-only (vision_enabled=False), Fast Brain has vision=True
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "https://text-only.invalid", "k_deep", "text-deep")
    assert e.router.fast.vision_enabled is True
    assert e.router.deep.vision_enabled is False
    e.broker.wait_for_roi_change = Mock(return_value=FrameState(jpeg_b64="IMG", hwnd=10, frame_id=2))
    e.browser.get_snapshot = Mock(return_value=BrowserDomSnapshot())
    e.router.fast.describe_image = Mock(return_value=("文本摘要", {"source": "fast_vlm"}))
    try:
        obs = e._observe("看到了什么?", threading.Event(), allow_vision_handoff=True)
        # In auto mode, round 2 goes to text-only Deep Brain -> must NOT emit FRESH_FRAME_READY
        assert obs["status"] == "ok" and obs["visual"] == "文本摘要"
    finally:
        e.router.close()
        e.vision.close()


def test_promise_without_action_catches_hao_de_wo_da_kai_and_user_intent():
    from engine_v2.orchestrator import ACTION_PROMISE_RE, USER_ACTION_INTENT_RE
    from engine_v2.pdc_planner import StreamingPdcPlanner
    from engine_v2.screen_broker import UiaSnapshot
    assert ACTION_PROMISE_RE.search("好的，我打开")
    assert ACTION_PROMISE_RE.search("好，我去打开任务管理器")
    assert USER_ACTION_INTENT_RE.search("打开任务管理器")

    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "", "", "")
    e.broker.get_uia_snapshot = Mock(return_value=UiaSnapshot(hwnd=10, window_title="Desktop", process_name="explorer.exe"))
    e.browser.get_snapshot = Mock(return_value=BrowserDomSnapshot(hwnd=10))
    e.broker.get_latest_frame = Mock(return_value=FrameState(frame_id=1, hwnd=10, capture_seq=1))
    e.executor.get_cursor_pos = Mock(return_value=(20, 30))
    e.executor.execute_op = Mock(return_value=(True, "focused:taskmgr"))
    e.router.deep = StreamingPdcPlanner("http://fake", "k", "m")
    rounds = []

    def fake_stream(prompt, context, cancel, round_no=1, **kwargs):
        rounds.append(round_no)
        if round_no == 1:
            yield {"op": "say", "x": 500, "y": 500, "text": "好的，我打开"}, 5
        else:
            yield {"op": "focus_app", "app": "taskmgr"}, 5

    e.router.stream_plan = fake_stream
    try:
        e._plan_turn("帮我打开任务管理器", 0, e._turn_cancel)
        assert rounds == [1, 2]
        e.executor.execute_op.assert_called_once()
    finally:
        e.router.close()
        e.vision.close()


def test_taskmgr_l1_and_speculative_shortcuts():
    from engine_v2.speculative import SpeculativeClauseTracker
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "", "", "")
    try:
        hit = e._match_l1("帮我打开任务管理器。")
        assert hit is not None and hit[0] == {"op": "focus_app", "app": "taskmgr"}
    finally:
        e.router.close()
        e.vision.close()

    tr = SpeculativeClauseTracker()
    assert tr.feed_partial("打开任务管理器，然后看CPU") == (
        {"op": "focus_app", "app": "taskmgr"},
        "打开任务管理器",
        "打开任务管理器",
    )


def test_click_coordinate_space_aliases_and_list_fallback():
    u32 = Mock()
    u32.GetSystemMetrics.side_effect = lambda idx: 2560 if idx == 0 else 1600
    ex = PdcExecutor(dry_run=False, user32=u32)
    assert ex._resolve_pixel_coords({"op": "click", "space": "normalized", "x": 500, "y": 500}) == (1280, 800)
    assert ex._resolve_pixel_coords({"op": "click", "space": "0..1000", "x": 250, "y": 500}) == (640, 800)
    assert ex._resolve_pixel_coords({"op": "click", "space": "percent", "x": 50, "y": 50}) == (1280, 800)
    assert ex._resolve_pixel_coords({"op": "click", "space": "relative", "coordinate": [0.5, 0.25]}) == (1280, 400)


def test_stale_grounding_allows_minor_animation_but_blocks_major_change():
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "", "", "")
    e.executor.get_cursor_pos = Mock(return_value=(20, 30))
    e.executor.execute_op = Mock(return_value=(True, "click(500,500)"))
    try:
        # Minor background animation (frame_id +1, dirty_ratio=0.05) on same window -> allowed
        e.broker._latest_frame = FrameState(
            jpeg_b64="IMG", screen_w=2560, screen_h=1600, hwnd=77, capture_seq=10, frame_id=11, dirty_ratio=0.05
        )
        ok, detail = e._dispatch(
            {"op": "click", "space": "norm1000", "x": 500, "y": 500, "capture_seq": 9, "foreground_id": 77, "frame_id": 10},
            0, e._turn_cancel,
        )
        assert ok and detail == "click(500,500)"

        # Major layout change (dirty_ratio=0.45) -> blocked as stale_grounding
        e.broker._latest_frame = FrameState(
            jpeg_b64="IMG", screen_w=2560, screen_h=1600, hwnd=77, capture_seq=12, frame_id=12, dirty_ratio=0.45
        )
        ok2, detail2 = e._dispatch(
            {"op": "click", "space": "norm1000", "x": 500, "y": 500, "capture_seq": 9, "foreground_id": 77, "frame_id": 10},
            0, e._turn_cancel,
        )
        assert not ok2 and detail2 == "stale_grounding"
    finally:
        e.router.close()
        e.vision.close()


def test_elevated_uipi_window_blocks_click_cleanly(monkeypatch):
    u32 = Mock()
    u32.GetSystemMetrics.side_effect = lambda idx: 2560 if idx == 0 else 1600
    u32.GetAsyncKeyState.return_value = 0
    ex = PdcExecutor(dry_run=False, user32=u32)
    # Isolate the elevated target from the test runner's own console.
    monkeypatch.setattr(ex, "is_point_on_self_window", lambda x, y: False)
    monkeypatch.setattr(ex, "_is_point_elevated", lambda x, y: True)
    ok, detail = ex.execute_op({"op": "click", "space": "pixel", "x": 500, "y": 500})
    assert not ok and detail == "blocked:target_elevated_uipi"
    u32.mouse_event.assert_not_called()


def test_subtitle_stacking_upward_and_clear_on_next_utterance():
    from engine_v2.screen_overlay import render_bubble_stack
    from engine_v2.subtitles import SayStreamEvent
    ov = ScreenOverlay(sticky_subtitles=True)
    e1 = SayStreamEvent("第一行：正在打开浏览器", "s1", x=780, y=820, streaming=False)
    e2 = SayStreamEvent("第二行：已看到B站首页", "s2", x=780, y=820, streaming=False)
    e3 = SayStreamEvent("第三行：正在点击头像", "s3", x=780, y=820, streaming=True)
    ov.update(e1)
    img1, (_, y1) = render_bubble_stack(ov.latest, 1.0, (1920, 1080))
    ov.update(e2)
    ov.update(e3)
    assert isinstance(ov.latest, tuple) and len(ov.latest) == 3
    img3, (_, y3) = render_bubble_stack(ov.latest, 1.0, (1920, 1080))
    # Stacked image grows taller and pushes top upward while keeping newest line anchored
    assert img3.height > img1.height * 2
    assert y3 < y1
    # Aborting only s3 preserves completed e1 and e2
    ov.update(SayStreamEvent("", "s3", streaming=False, aborted=True))
    assert len(ov.latest) == 2 and [e.stream_id for e in ov.latest] == ["s1", "s2"]
    # Next utterance clears the entire stack
    ov.clear()
    assert ov.latest is None


def test_smart_fast_brain_supports_multistep_and_escalates_on_failure():
    from engine_v2.brain_router import BrainRouter
    from engine_v2.pdc_planner import StreamingPdcPlanner
    deep = StreamingPdcPlanner("http://127.0.0.1:18765/v1", "k", "deepseek-v4.1-flash", "medium", vision_enabled=True)
    fast = StreamingPdcPlanner("http://127.0.0.1:18765/v1", "k", "deepseek-v4.1-flash", "low", vision_enabled=True)
    router = BrainRouter(deep, fast, mode="auto")
    try:
        # Multi-step GUI request stays on Fast Brain (low) across rounds 1..4
        assert router._select("打开任务管理器然后看性能页CPU占用", "Window: Desktop", round_no=1) > 0
        assert router._select("[OBSERVATION] FRESH_FRAME_READY", "Window: Taskmgr", round_no=2) > 0
        assert router._select("[OBSERVATION] POST_CLICK_AUDIT", "Window: Taskmgr", round_no=4) > 0
        # Escalates to Deep Brain on round 5 or on failure/stuck
        assert router._select("[OBSERVATION] ok", "Window: Taskmgr", round_no=5) == 0
        assert router._select("[OBSERVATION] EXECUTION_FAILED", "Window: Taskmgr", round_no=2) == 0
    finally:
        deep.close()
        fast.close()


def test_multistep_auto_continues_after_navigation_only_round():
    from engine_v2.pdc_planner import StreamingPdcPlanner
    from engine_v2.screen_broker import UiaSnapshot
    e = SkyDiveEngineV2("http://local", "", True, False, False, False, "", "", "")
    e.broker.get_uia_snapshot = Mock(return_value=UiaSnapshot(hwnd=10, window_title="Desktop", process_name="explorer.exe"))
    e.browser.get_snapshot = Mock(return_value=BrowserDomSnapshot(hwnd=10))
    e.broker.get_latest_frame = Mock(return_value=FrameState(frame_id=1, hwnd=10, capture_seq=1, jpeg_b64="IMG"))
    e.broker.wait_for_roi_change = Mock(return_value=FrameState(frame_id=2, hwnd=20, capture_seq=2, jpeg_b64="IMG2"))
    e.executor.get_cursor_pos = Mock(return_value=(20, 30))
    e.executor.execute_op = Mock(return_value=(True, "focused:taskmgr"))
    e.router.deep = StreamingPdcPlanner("http://fake", "k", "m", vision_enabled=True)
    rounds = []

    def fake_stream(prompt, context, cancel, round_no=1, **kwargs):
        rounds.append((round_no, prompt))
        if round_no == 1:
            yield {"op": "focus_app", "app": "taskmgr"}, 5
            yield {"op": "say", "x": 780, "y": 140, "text": "已打开任务管理器"}, 6
        else:
            yield {"op": "say", "x": 780, "y": 180, "text": "当前CPU占用12%"}, 6

    e.router.stream_plan = fake_stream
    try:
        e._plan_turn("打开任务管理器然后看一下CPU占用", 0, e._turn_cancel)
        assert [r[0] for r in rounds] == [1, 2]
        assert "CONTINUE_MULTISTEP" in rounds[1][1]
    finally:
        e.router.close()
        e.vision.close()






