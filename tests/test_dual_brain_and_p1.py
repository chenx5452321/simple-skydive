"""Deterministic provider, input, capture and audio boundary regressions."""
import asyncio
import base64
import json
import sys
import threading
import time
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest

import local_audio_server as audio
from engine_v2 import executor, screen_broker
from engine_v2.executor import HumanOverrideError
from engine_v2.orchestrator import SkyDiveEngineV2
from engine_v2.pdc_planner import RecordScanner
from engine_v2.screen_broker import FrameState
from engine_v2.screen_overlay import ScreenOverlay
from engine_v2.streaming_audio import ClauseCursor, StreamingAudioBridge
from engine_v2.subtitles import SayStreamEvent
from test_remote_niri import lab


def delta(text):
    return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n"


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("FAST_BRAIN_API_KEY", "dummy")
    monkeypatch.setenv("FAST_BRAIN_MODEL", "deepseek-chat")
    monkeypatch.setenv("FAST_BRAIN_BASE_URL", "https://fast.invalid")
    for name in ("DAILY_TOKEN_CAP", "MAX_CALLS_PER_HOUR", "REASONING_EFFORT"):
        monkeypatch.delenv("FAST_BRAIN_" + name, raising=False)
    e = SkyDiveEngineV2("http://local", "", False, False, False, False,
                       "https://deep.invalid", "dummy", "deep")
    e.requests = []

    def handler(req):
        e.requests.append(json.loads(req.content))
        return httpx.Response(200, text=delta('{"op":"say","text":"你好"}'))

    for p in (e.router.fast, e.router.deep):
        p._client.close()
        p._client = httpx.Client(transport=httpx.MockTransport(handler))
    yield e
    e.router.close()
    e.vision.close()


def plan(e, text="你好", context="", n=1):
    return list(e.router.stream_plan(text, context, e._turn_cancel, n))


def test_policy_history_commands_and_stats(engine):
    e = engine
    e.submit_utterance("你好")
    e._plan_turn("你好", e._generation, e._turn_cancel)
    assert e.requests[0]["thinking"] == {"type": "disabled"}
    for text in ("打开B站", "点右上角头像", "切回浏览器", "帮我关掉这个窗口", "看看屏幕"):
        plan(e, text)
    assert e._command("/brain deep") and e._command("/budget")
    plan(e)
    assert e.requests[-1]["messages"][1]["content"] == "你好"
    assert e.planner.history is e.router.fast.history
    assert e._command("/brain auto")
    for text in ("分析代码", "打开网页然后登录", "游戏策略", "STUCK-ESCALATE", "a"*46):
        plan(e, text)
    plan(e, context="x"*3000)
    plan(e, n=2)
    assert e._command("/brain fast")
    plan(e, "分析代码")
    stats = e.telemetry.snapshot()
    assert (stats["fast_calls"], stats["deep_calls"]) == (7, 8)
    assert stats["fast_tokens"] and stats["deep_tokens"]
    t = stats["last_turn"]
    assert t["final_asr_ready"] <= t["planner_request"] <= t["first_visible_token"]


@pytest.mark.parametrize("status", [402, 429, 503, None])
def test_transparent_fallback_and_cooldown(engine, status):
    def fail(req):
        if not status:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(status)

    p = engine.router.fast
    p._client.close()
    p._client = httpx.Client(transport=httpx.MockTransport(fail))
    assert plan(engine) and plan(engine)
    assert engine.router.budget()["cooldown_s"] > 0
    stats = engine.telemetry.snapshot()
    assert (stats["fast_calls"], stats["deep_calls"], stats["fallbacks"]) == (1, 2, 1)


def test_no_replay_after_yield_and_budget(engine):
    def stream(*args, **kwargs):
        yield {"op": "click"}, 1
        raise httpx.ReadTimeout("late")

    r = engine.router
    r.hourly = 1
    r.daily = 1
    plan(engine)
    r.daily = None
    plan(engine)
    plan(engine)
    assert [m["model"] for m in engine.requests] == ["deep", "deepseek-chat", "deep"]
    r.hourly = None
    r.fast.stream_plan = stream
    with pytest.raises(httpx.ReadTimeout):
        plan(engine)
    assert len(engine.requests) == 3 and not r.budget()["reserved"]


def test_speech_gate_noise_and_confirm(engine):
    e = engine
    e.executor.execute_op = Mock(return_value=(True, "ok"))
    e.audio = Mock()
    owner = e._turn_cancel
    e._speech_start()
    e._speak("旧", 0, owner)
    e.audio.speak_async.assert_not_called()
    worker = threading.Thread(target=e._dispatch, args=({"op": "click"}, 0, owner), daemon=True)
    worker.start()
    worker.join(.05)
    assert worker.is_alive() and not e.executor.execute_op.called
    e._reject_noise()
    worker.join(1)
    e.executor.execute_op.assert_called_once()
    e._speech_start()
    e._confirm_speech()
    assert owner.is_set()
    with pytest.raises(HumanOverrideError):
        e._dispatch({"op": "click"}, 0, owner)
    e.submit_utterance("新")
    t = e.telemetry.snapshot()["last_turn"]
    assert t["speech_start"] <= t["final_asr_ready"]
    assert "interrupt_detected" in e.telemetry.turns[owner]


def test_injected_esc_and_user_esc(engine):
    ex = engine.executor
    ex.u32 = Mock()
    ex.u32.GetAsyncKeyState.return_value = 0
    ex.u32.MapVirtualKeyW.return_value = 1
    ex.is_self_console_focused = lambda: False

    def inject(vk, scan, flags, extra):
        ex.u32.GetAsyncKeyState.return_value = 0 if flags & 2 else 0x8000
        assert not ex.is_escape_pressed()

    ex.u32.keybd_event.side_effect = inject
    assert ex._press_keys(["esc"])[0]
    ex.u32.GetAsyncKeyState.return_value = 0x8000
    with pytest.raises(HumanOverrideError):
        ex.check_interrupt()


@pytest.mark.parametrize("outer", ['{"op":bad\n', '{"outer":\n', '[\n', '{"items":[\n'])
def test_never_promote_nested(outer):
    scanner = RecordScanner()
    raw = outer + '{"op":"say","text":"hidden"}'
    assert not [op for c in raw for op in scanner.feed(c) if op]
    scanner = RecordScanner()
    assert list(scanner.feed(r'{"op":"type","text":"\"}["}{"op":"key"}'))[-1]["op"] == "key"


def test_outer_type_and_stale_grounding(engine, monkeypatch):
    op = engine.vision._parse_to_pdc_op("""type('{"click":[22,33]}')""", 100, 100)
    assert op == dict(op="type", text='{"click":[22,33]}')
    ex = engine.executor
    ex.dry_run = False
    monkeypatch.setattr(ex, "is_escape_pressed", lambda: False)
    monkeypatch.setattr(executor, "get_foreground_info", lambda: (7, "title", "chrome.exe"))
    assert ex.execute_op(dict(op="click", foreground_id=8, capture_seq=5)) == (False, "foreground_changed")
    engine.broker._latest_frame = FrameState()
    assert not engine._dispatch(dict(op="click", foreground_id=7, capture_seq=5), 0, engine._turn_cancel)[0]


@pytest.mark.parametrize("kind", ["launch", "open_url"])
def test_navigation_unverified(engine, monkeypatch, kind):
    ex = engine.executor
    ex.dry_run = False
    ex.is_escape_pressed = lambda: False
    monkeypatch.setattr(executor, "get_foreground_info", lambda: (3, "page", "chrome.exe"))
    monkeypatch.setattr(executor.os, "startfile", Mock(), raising=False)
    monkeypatch.setattr(executor.subprocess, "Popen", Mock())
    tick = iter(range(20))
    monkeypatch.setattr(executor, "time", Mock(monotonic=lambda: next(tick)))
    ex._wait = Mock()
    ok, detail = ex.execute_op(dict(op=kind, app="browser", url="https://example.org"))
    assert not ok and "navigation_unverified" in detail


@pytest.mark.parametrize("tail", ["", 'data: {"choices":[{"finish_reason":"length"}]}\n\n', "event: error\ndata: x\n\n"])
def test_abort_partial(engine, tail):
    p = engine.planner
    p._client.close()
    p._client = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, text=delta('{"op":"say","text":"部分') + tail)))
    seen = []
    stream = p.stream_plan("test", "", threading.Event(), seen.append)
    if tail:
        with pytest.raises(RuntimeError):
            list(stream)
    else:
        assert not list(stream)
    assert seen[-1].aborted and seen[-1].stream_id == seen[0].stream_id


def test_mailbox_clear_linearizes_show():
    overlay = ScreenOverlay()
    ev = SayStreamEvent("old", "a")
    overlay.update(ev)
    overlay.clear()
    show = Mock()
    assert not overlay._present(ev, show)
    show.assert_not_called()


def test_remote_auth_order_health_and_noop(lab, monkeypatch):
    monkeypatch.setattr("remote_linux.niri_agent.session_ready", Mock())
    with httpx.Client(base_url=lab.url, trust_env=False) as c:
        for _ in range(10):
            assert c.post("/action", json={"action": {"op": "click"}}).status_code == 401
    assert lab.engine.remote.health()["ready"]
    lab.dev.mouse.write.assert_not_called()
    backend = lab.server.overlay = Mock()
    backend.status.return_value = {"available": True}
    msg = dict(action="update", text="hi", stream_id="a", seq=1)
    assert lab.server.display(dict(msg, session="old"))
    assert lab.server.display(dict(msg, session="new"))
    assert not lab.server.display(dict(msg, action="clear", session="old", seq=2))
    assert backend.post.call_count == 2


def test_clause_stream_cursor_and_prefetch(engine):
    c = ClauseCursor()
    a = SayStreamEvent("一二三四五六七八", "s")
    b = SayStreamEvent(a.text + "完成。好了", "s", streaming=False)
    assert c.feed(1, a) == [a.text]
    assert not c.feed(1, a)
    assert c.feed(1, b) == ["完成。", "好了"]
    assert not c.feed(1, b)
    assert c.feed(2, a) == [a.text]
    engine._speech_start()
    engine.executor.execute_op = Mock()
    engine.broker.prepare_context = Mock()
    for text in ("打开", "打开B", "打开B站", "不要打开", "取消"):
        engine._partial(text, 1)
    engine.broker.prepare_context.assert_called_once()
    engine.executor.execute_op.assert_not_called()
    assert not engine.requests


def test_cancellable_http_before_headers(monkeypatch):
    started, cancelled = threading.Event(), threading.Event()

    async def blocked(self, url, json):
        assert "voice" not in json
        started.set()
        try:
            await asyncio.sleep(5)
        finally:
            cancelled.set()

    monkeypatch.setattr(httpx.AsyncClient, "post", blocked)
    sd = Mock()
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    b = StreamingAudioBridge("http://test", Mock(), Mock(), Mock(), Mock())
    try:
        b.start(mic=False)
        b.speak_async("测试")
        assert started.wait(2)
        b.stop_tts()
        assert cancelled.wait(.5)
        sd.play.assert_not_called()
    finally:
        b.stop()


def test_sapi_reuse_restart_and_edge_mapping(monkeypatch):
    bad, good = [Mock(returncode=None, wait=AsyncMock()) for _ in range(2)]
    for proc in (bad, good):
        proc.stdin.drain = AsyncMock()
        proc.stdout.readline = AsyncMock(return_value=base64.b64encode(b"pcm") + b"\n")
    bad.stdout.readline.return_value = b""
    spawn = AsyncMock(side_effect=[bad, good])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

    async def run():
        worker = audio.SapiWorker()
        for _ in range(2):
            assert await worker.synthesize("你好") == b"pcm"
        await worker.close()

    asyncio.run(run())
    assert spawn.await_count == 2 and good.stdin.write.call_count == 2
    synth = AsyncMock(return_value=b"pcm")
    monkeypatch.setattr(audio, "_synthesize_pcm_24k", synth)
    asyncio.run(audio.speech(audio.SpeechRequest(input="Hi", voice="zh-CN")))
    synth.assert_awaited_once_with("Hi", "zh-CN-XiaoxiaoNeural")


def test_deep_cue_suppressed_on_content(engine):
    engine.overlay = Mock()
    e = engine
    e._start_cue(e._turn_cancel)
    time.sleep(.4)
    e.overlay.update.assert_called_once()
    e.router._content("deep", e._turn_cancel, "{")
    e.overlay.clear.assert_called_once()
    e.router.on_wait = Mock()
    plan(e)
    e.router.on_wait.assert_not_called()
    plan(e, "解释代码")
    e.router.on_wait.assert_called_once()


def test_capture_probe_and_failure_invalidation(engine, monkeypatch):
    broker = engine.broker
    broker.target_size = (32, 18)
    cam = Mock()
    probe = np.zeros((36, 64, 3), dtype=np.uint8)
    observed = []

    def grab():
        observed.append(broker.get_latest_frame().jpeg_b64)
        if len(observed) == 1:
            return probe
        if len(observed) >= 4:
            broker._stop.set()
        raise OSError("capture failed")

    cam.grab.side_effect = grab
    monkeypatch.setitem(sys.modules, "dxcam", Mock(create=Mock(return_value=cam)))
    monkeypatch.setattr(screen_broker, "get_foreground_info", lambda: (3, "", ""))
    broker.fps = 1000
    broker._capture_loop()
    assert observed[1] and not observed[-1]


def test_deep_configuration_and_no_fast(monkeypatch):
    from engine_v2.orchestrator import deep_config
    from engine_v2.brain_router import BrainRouter
    from engine_v2.pdc_planner import StreamingPdcPlanner

    keys = ("BASE_URL", "MODEL", "REASONING_EFFORT", "API_KEY")
    legacy = ("https://legacy.invalid", "legacy", "off", "old")
    for name, value in zip(keys, legacy):
        monkeypatch.delenv("DEEP_BRAIN_" + name, raising=False)
        monkeypatch.setenv("BRAIN_" + name, value)
    assert deep_config() == legacy
    monkeypatch.setenv("DEEP_BRAIN_BASE_URL", "http://127.0.0.1:18765/v1")
    monkeypatch.setenv("DEEP_BRAIN_API_KEY", "local")
    assert deep_config() == ("http://127.0.0.1:18765/v1", "legacy", "off", "local")
    for name in keys:
        monkeypatch.delenv("BRAIN_" + name)
    assert deep_config()[1:3] == ("deepseek-v4.1-flash", "low")
    deep = Mock(spec=StreamingPdcPlanner)
    deep.stream_plan.return_value = iter([])
    router = BrainRouter(deep, mode="fast")
    list(router.stream_plan("hello", "", threading.Event()))
    deep.stream_plan.assert_called_once()


def test_streamed_audio_before_eof_and_no_replay(engine):
    e = engine
    e.audio = Mock()
    e.overlay = Mock()
    first = "这是第一段回复，"

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield delta('{"op":"say","text":"' + first).encode()
            e.audio.speak_async.assert_called_once_with(first)
            e.audio.on_play()
            yield delta('第二段。"}').encode()

    e.router.fast._client.close()
    e.router.fast._client = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, stream=Stream())))
    e._plan_turn("hi", 0, e._turn_cancel)
    assert [c.args[0] for c in e.audio.speak_async.call_args_list] == [first, "第二段。"]
    times = e.telemetry.snapshot()["last_turn"]
    assert times["first_visible_token"] <= times["first_subtitle"] <= times["first_tts_audio"]


def test_server_cancels_on_http_disconnect(monkeypatch):
    cancelled = threading.Event()

    async def synth(*args):
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    monkeypatch.setattr(audio, "_synthesize_pcm_24k", synth)
    request = Mock(is_disconnected=AsyncMock(return_value=True))
    response = asyncio.run(audio.speech(audio.SpeechRequest(input="hi"), request))
    assert response.status_code == 204 and cancelled.is_set()


def test_vad_noise_rejection_then_confirmation():
    trace = []
    b = StreamingAudioBridge("http://test", lambda: trace.append("onset"), Mock(), Mock(), Mock(),
                             on_noise=lambda: trace.append("noise"),
                             on_confirmed=lambda: trace.append("confirmed"))
    for level in [1] + [0]*12 + [1]*5 + [0]*12:
        b._audio_q.put(np.full(480, level, dtype=np.float32))
    worker = threading.Thread(target=b._vad_loop, daemon=True)
    worker.start()
    try:
        with b._jobs:
            assert b._jobs.wait_for(lambda: b._finals, timeout=1)
        assert trace == ["onset", "noise", "onset", "confirmed"]
    finally:
        b.stop()
        worker.join(1)
