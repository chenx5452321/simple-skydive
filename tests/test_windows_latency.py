import threading
import time
from unittest.mock import Mock

import pytest
from engine_v2.orchestrator import SkyDiveEngineV2
from engine_v2.screen_broker import FrameState, UiaSnapshot, UiaControl


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("FAST_BRAIN_API_KEY", "test")
    monkeypatch.setenv("FAST_BRAIN_BASE_URL", "http://local")
    monkeypatch.setenv("FAST_BRAIN_REASONING_EFFORT", "low")
    monkeypatch.setenv("FAST_BRAIN_VISION", "1")
    monkeypatch.setenv("DEEP_BRAIN_VISION", "1")
    for key in ("FAST_BRAIN_MAX_CALLS_PER_HOUR", "FAST_BRAIN_DAILY_TOKEN_CAP"):
        monkeypatch.delenv(key, raising=False)
    e = SkyDiveEngineV2("http://local", "", False, False, False, False,
                        "http://local", "test", "deepseek-v4.1-flash", "medium")
    e.broker._latest_frame = FrameState(hwnd=7, jpeg_b64="before", frame_id=8,
                                        capture_seq=22, captured_at=time.monotonic())
    e._foreground = lambda: 7
    try:
        yield e
    finally:
        e.router.close()
        e.browser.close()
        e.vision.close()


def test_real_observation_envelope_routes_by_request(engine):
    text = ('[OBSERVATION] {"status":"FRESH_FRAME_READY","window":"' + 'x'*180 +
            '"}\nOriginal request: 打开浏览器然后点击设置\nUse the result to decide the next step.')
    assert engine.router._select(text, "Window", 2)
    assert not engine.router._select(text.replace("FRESH_FRAME_READY", "EXECUTION_FAILED"), "Window", 2)
    assert not engine.router._select(text.replace("点击设置", "分析代码"), "Window", 2)


def test_navigation_then_click_uses_one_audit_frame(engine):
    fresh = FrameState(hwnd=7, jpeg_b64="after", frame_id=8, capture_seq=23)
    engine.broker.wait_for_roi_change = Mock(return_value=fresh)
    engine.browser.get_snapshot = Mock(side_effect=AssertionError("no background browser"))
    engine._ground_once_more = Mock(return_value=({"op": "click"}, True, "click"))
    engine.router.deep.describe_image = engine.router.fast.describe_image = Mock(side_effect=AssertionError)
    calls = []

    def plan(prompt, context, cancel, round_no, **kw):
        calls.append((prompt, kw))
        if round_no == 1:
            yield {"op": "vision_act", "goal": "click tab"}, 0
        else:
            yield {"op": "say", "text": "done"}, 0

    engine.router.stream_plan = plan
    engine._plan_turn("打开设置然后点标签", 0, engine._turn_cancel)
    assert len(calls) == 2
    assert "image_b64" not in calls[0][1]
    assert calls[1][1]["image_b64"] == "after"
    assert "POST_CLICK_AUDIT" in calls[1][0] and "FRESH_FRAME_READY" in calls[1][0]
    assert "_fresh_frame" not in engine.planner.history[-1]["content"]


def test_ui_automation_center_is_physical_unique_and_fresh(engine):
    c = UiaControl(1, "Btn", "Settings", 2010, 1215, (2000, 1200, 2020, 1230))
    snap = UiaSnapshot(hwnd=7, captured_at=time.monotonic(), controls=[c])
    engine.broker._uia_snapshot = snap
    frame = engine.broker.get_latest_frame()
    engine.executor.get_screen_size = lambda: (2560, 1600)
    op = engine._named_control('Click "Settings"', frame)
    assert op["foreground_id"] == 7 and op["capture_seq"] == 22
    assert engine.executor._resolve_pixel_coords(op) == (2010, 1215)
    snap.controls.append(c)
    assert engine._named_control("点击Settings", frame) is None
    snap.controls.pop()
    snap.captured_at -= 2
    assert engine._named_control("click Settings", frame) is None


def test_grounding_xy_and_absolute_pixel_bins(engine):
    ex = engine.executor
    ex.get_screen_size = lambda: (2560, 1600)
    ex.u32 = Mock()
    op = engine.vision._parse_to_pdc_op("drag(750,250,1000,1000)", 2560, 1600)
    assert ex._resolve_pixel_coords(op) == (1920, 400)
    assert ex._resolve_pixel_coords(op, "end_") == (2559, 1599)
    for x, y in [(0, 0), (1, 1), (310, 63), (1920, 400), (2559, 1599)]:
        ex._move_abs(x, y)
        _, ax, ay, *_ = ex.u32.mouse_event.call_args.args
        assert (ax*2560//65536, ay*1600//65536) == (x, y)


@pytest.mark.parametrize("bad", ["click(1200,500)", "click(0.5,0.4)", "drag(1,2,3,-4)",
                                 '{"click":[-1,42]}', '{"click":[0.8,0.2]}'])
def test_bad_grounding_never_clamps_to_screen_edge(engine, bad):
    assert engine.vision._parse_to_pdc_op(bad, 2560, 1600) is None


def test_pending_speculation_does_not_block_asr_or_replay_after_stop(engine):
    release = threading.Event()
    pending = threading.Thread(target=release.wait, args=(2,), daemon=True)
    pending.start()
    engine._spec_threads.append(pending)
    try:
        start = time.monotonic()
        engine.submit_utterance("open settings")
        assert time.monotonic() - start < .2
        engine.trigger_interrupt("escape")
    finally:
        release.set()
        pending.join(1)
    assert engine._input_q.empty()

def test_target_change_during_inference_rejects_same_scene_click(engine):
    import httpx
    import numpy as np
    b = engine.broker
    frame = b._latest_frame
    frame.grid = np.zeros((36, 64, 3), dtype=np.int16)

    def response(req):
        after = FrameState(hwnd=7, jpeg_b64="changed", frame_id=8, capture_seq=23, grid=frame.grid.copy())
        after.grid[18, 32] = 255
        b._latest_frame = after
        return httpx.Response(200, text='data: {"content":"click(500,500)","stop":true}\n\n')

    engine.vision._client.close()
    engine.vision._client = httpx.Client(transport=httpx.MockTransport(response))
    action, info = engine.vision.ground_action("click center", threading.Event())
    assert action is None and info["error"] == "target_changed"


def test_foreground_dom_budget_and_no_background_browser(engine):
    engine.browser.get_snapshot = Mock()
    engine._browser_context(UiaSnapshot(hwnd=7, process_name="notepad.exe"))
    engine.browser.get_snapshot.assert_not_called()
    engine._browser_context(UiaSnapshot(hwnd=7, process_name="msedge.exe"))
    assert engine.browser.get_snapshot.call_args.kwargs["preferred_hwnd"] == 7
    assert engine.browser.get_snapshot.call_args.kwargs["timeout_s"] <= .1


def test_late_partial_yields_to_queued_final_without_speculation():
    from engine_v2.streaming_audio import StreamingAudioBridge
    partials = []
    finals = []
    bridge = StreamingAudioBridge("http://local", lambda: None, lambda *a: partials.append(a),
                                  lambda *a: None, lambda *a: finals.append(a), enable_tts=False)
    bridge._utt_seq = 1

    def transcribe(sample):
        if sample == "partial":
            bridge._enqueue_latest("final", "final", 1)
            return "open browser", 100
        bridge._stop.set()
        return "open browser settings", 60

    bridge._transcribe_wav = transcribe
    bridge._enqueue_latest("partial", "partial", 1)
    try:
        bridge._stt_loop()
        assert not partials and finals == [("open browser settings", 60)]
    finally:
        bridge._client.close()
