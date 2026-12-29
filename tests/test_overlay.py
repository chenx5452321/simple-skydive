import ctypes
import json
import os
import threading
import time
from unittest.mock import Mock

import httpx
import pytest

from engine_v2.orchestrator import SkyDiveEngineV2
from engine_v2.pdc_planner import PDC_SYSTEM_PROMPT, NIRI_PROMPT, StreamingPdcPlanner
from engine_v2.screen_overlay import NativeWindow, ScreenOverlay, position, render_bubble
from engine_v2.subtitles import SayStreamEvent, partial_say
from tests.test_remote_niri import lab, eventually


class Bytes(httpx.SyncByteStream):
    def __init__(self, deltas, observe=None):
        self.deltas = deltas
        self.observe = observe

    def __iter__(self):
        for delta in self.deltas:
            chunk = {"choices": [{"delta": {"content": delta}}]}
            data = "data: " + json.dumps(chunk, ensure_ascii=False) + "\r\n\r\n"
            for byte in data.encode():
                yield bytes([byte])
            if self.observe:
                self.observe(delta)
        yield b"data: [DONE]\n\n"


@pytest.fixture
def planner():
    p = StreamingPdcPlanner("http://planner", "dummy", "test")
    p._client.close()
    yield p
    p.close()


def attach(p, deltas, observe=None):
    p._client = httpx.Client(trust_env=False, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, stream=Bytes(deltas, observe))))


def test_live_before_last_byte_and_escape_decoding(planner):
    raw = r'{"op":"say","x":820,"y":140,"anchor":"top_right","text":"你好\n\"世界\"\u4e2d\\\ud83d\ude00"}'
    seen, states = [], []
    attach(planner, raw, lambda _: states.append(seen[-1].text if seen else ""))
    result = list(planner.stream_plan("say", "", threading.Event(), seen.append))
    expected = json.loads(raw)
    assert result[0][0] == expected
    assert states[raw.index("你")] == "你"
    assert states[raw.index(r"\u4e2d")+4].endswith('世界"')
    assert states[raw.index(r"\ud83d")+5].endswith("\\")
    assert [s.text for s in seen[:-1]] == [expected["text"][:i+1] for i in range(len(expected["text"]))]
    assert all(s.streaming for s in seen[:-1])
    assert not seen[-1].streaming and seen[-1].text == expected["text"]
    assert all((s.x, s.y, s.anchor) == (820, 140, "top_right") for s in seen)
    assert len({s.stream_id for s in seen}) == 1


@pytest.mark.parametrize("prompt", [PDC_SYSTEM_PROMPT, NIRI_PROMPT])
def test_static_prompts(prompt):
    assert '{"op":"say","x":780,"y":160,"text":"..."}' in prompt
    assert "BEFORE text" in prompt


def test_no_nested_type_leak(planner):
    raw = json.dumps({"op": "type", "text": '{"op":"say","text":"hidden"}'})
    seen = []
    attach(planner, raw)
    assert list(planner.stream_plan("go", "", threading.Event(), seen.append))[0][0]["op"] == "type"
    assert not seen
    assert partial_say('{"nested":{"op":"say","text":"hidden') is None


def test_stop_at_observation_boundary(planner):
    attach(planner, ['{"op":"check_screen"}\n{"op":"say","text":"later"}'])
    seen = []
    stream = planner.stream_plan("go", "", threading.Event(), seen.append)
    assert next(stream)[0]["op"] == "check_screen"
    stream.close()
    assert not seen


def test_legacy_zone_and_multiple_objects(planner):
    attach(planner, ['{"op":"say","text":"first"}\n{"op":"say","zone":"top_right","text":"a', 'b"}'])
    seen = []
    ops = list(planner.stream_plan("go", "", threading.Event(), seen.append))
    finals = [s for s in seen if not s.streaming]
    assert len(ops) == len(finals) == 2
    assert finals[0].text == "first" and finals[0].y > 500
    assert finals[1].anchor == "top_right" and finals[1].x > 500 and finals[1].y < 500
    assert seen[-3].text == "a"
    assert finals[0].stream_id != finals[1].stream_id


def test_plain_fallback(planner):
    attach(planner, ["hello", " world"])
    seen = []
    ops = list(planner.stream_plan("go", "", threading.Event(), seen.append))
    assert ops[0][0] == {"op": "say", "text": "hello world"}
    assert not seen[-1].streaming and seen[-1].text == "hello world"


def test_interrupt_mid_token(planner):
    attach(planner, ['{"op":"say","text":"abcd"}'])
    cancel, seen = threading.Event(), []

    def push(event):
        seen.append(event)
        cancel.set()

    assert not list(planner.stream_plan("go", "", cancel, push))
    assert len(seen) == 1 and seen[0].text == "a"


@pytest.mark.parametrize("screen,scale", [((1920, 1080), 1), ((2560, 1600), 1.5)])
def test_high_dpi_layout(screen, scale):
    text = "看看这里。" * 10 + " A long line with words\n" + "Z"*90
    img = render_bubble(text, True, scale, screen)
    assert img.mode == "RGBA" and img.getbbox()
    assert img.width <= 462*scale and img.height > 90*scale
    colors = set(img.get_flattened_data())
    assert {(250, 247, 242, 242), (30, 29, 27, 255), (216, 209, 197, 255)} <= colors
    assert img.tobytes() != render_bubble(text, False, scale, screen).tobytes()
    for anchor in ("top_left", "top_right", "center", "bottom_left", "bottom_right", "auto"):
        for x, y in ((-999, 9000), (2000, -5), (500, 500)):
            ev = SayStreamEvent.from_op(dict(text=text, x=x, y=y, anchor=anchor))
            assert 0 <= ev.x <= 1000 and 0 <= ev.y <= 1000
            left, top = position(ev, img.size, screen, scale)
            assert 0 <= left <= screen[0]-img.width
            assert 0 <= top <= screen[1]-img.height
    bottom = SayStreamEvent.from_op(dict(text="x", zone="bottom_center"))
    assert bottom.anchor == "bottom_center" and bottom.x == 500


def test_turn_guard_l1_and_tts(planner):
    engine = SkyDiveEngineV2("", "", False, False, False, False, "", "", "")
    engine.overlay = Mock()
    engine.audio = Mock()
    engine.executor = Mock()
    engine.executor.execute_op.return_value = (True, "ok")
    engine.planner = planner
    cancel = engine._turn_cancel
    attach(planner, ['{"op":"say","x":230,"y":400,"text":"你', '好"}'])
    engine._plan_turn("test", 0, cancel)
    assert [c.args[0].text for c in engine.overlay.update.call_args_list] == ["你", "你好", "你好"]
    engine.audio.speak_async.assert_called_once_with("你好")
    assert "你好" in planner.history[-1]["content"]
    engine._run_turn("打开计算器", 0, 0, cancel)
    assert "计算器" in engine.overlay.update.call_args.args[0].text
    stale = engine.overlay.update.call_args.args[0]
    engine.trigger_interrupt("test")
    engine.overlay.clear.assert_called_once()
    engine.submit_utterance("replacement")
    engine.overlay.update.reset_mock()
    engine._subtitle(stale, 0, cancel)
    engine._subtitle(stale, 0, threading.Event())
    engine.overlay.update.assert_not_called()
    engine.vision.close()


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows desktop")
def test_win32_lifecycle():
    u = ctypes.windll.user32
    before = u.GetForegroundWindow()
    overlay = ScreenOverlay()
    try:
        overlay.start()
        assert overlay.hwnd and not overlay.error
        overlay.update(SayStreamEvent("你好 SkyDive", "smoke"))
        assert overlay.visible.wait(2), overlay.error
        hwnd = ctypes.c_void_p(overlay.hwnd)
        assert u.IsWindowVisible(hwnd)
        assert u.GetWindowLongW(hwnd, -20) & NativeWindow.STYLE == NativeWindow.STYLE
        assert u.GetForegroundWindow() == before
        if overlay.excluded:
            affinity = ctypes.c_uint()
            assert u.GetWindowDisplayAffinity(hwnd, ctypes.byref(affinity))
            assert affinity.value == 0x11
        overlay.update(SayStreamEvent("你好 SkyDive!", "smoke", streaming=False))
        overlay.clear()
        eventually(lambda: not u.IsWindowVisible(hwnd))
        assert not overlay.error and u.GetForegroundWindow() == before
    finally:
        overlay.stop()
    assert not overlay.thread.is_alive() and not u.IsWindow(hwnd)


def test_remote_auth_order_health_and_noop(lab, monkeypatch):
    from remote_linux import niri_agent
    monkeypatch.setattr(niri_agent, "session_ready", Mock())
    client = lab.engine.remote
    data = dict(action="update", stream_id="s", session="test", seq=1, x=1100, y=-40, text="你好", streaming=True)
    with httpx.Client(base_url=lab.url, trust_env=False) as http:
        assert http.post("/overlay", json=data).status_code == 401
    assert not client.health()["overlay"]["available"]
    assert not client.http.post("/overlay", json=data).json()["displayed"]
    lab.server.overlay = Mock()
    lab.server.overlay.status.return_value = {"available": True}
    assert client.health()["overlay"]["available"]
    data["seq"] = 2
    assert client.http.post("/overlay", json=data).json()["displayed"]
    received = lab.server.overlay.post.call_args.args[0]
    assert received["text"] == "你好" and (received["x"], received["y"]) == (1000, 0)
    clear = dict(action="clear", stream_id="s", session="test", seq=3)
    assert client.http.post("/overlay", json=clear).json()["displayed"]
    assert not client.http.post("/overlay", json=data).json()["displayed"]
    assert lab.server.overlay.post.call_count == 2
    assert lab.server.overlay.post.call_args.args[0]["action"] == "clear"


def test_throttle_interrupt_shutdown(lab):
    backend = lab.server.overlay = Mock()
    backend.status.return_value = {"available": True}
    target = lab.engine.overlay = lab.engine.remote.start_overlay()
    for i in range(150):
        target.update(SayStreamEvent(str(i), "a"))
    target.update(SayStreamEvent("final", "a", streaming=False))
    eventually(lambda: backend.post.called and backend.post.call_args.args[0].get("text") == "final")
    assert backend.post.call_count < 10
    lab.engine.trigger_interrupt("test")
    eventually(lambda: backend.post.call_args.args[0]["action"] == "clear")
    target.update(SayStreamEvent("again", "b"))
    eventually(lambda: backend.post.call_args.args[0].get("text") == "again")
    lab.engine.remote.close()
    assert backend.post.call_args.args[0]["action"] == "clear"
    assert all(not t.is_alive() for t in target.workers)



def test_speech_start_suppresses_old_turn_during_asr():
    engine = SkyDiveEngineV2("", "", False, False, False, False, "", "", "")
    engine.overlay = Mock()
    event = SayStreamEvent("old", "one")
    engine._speech_start()
    engine._subtitle(event, 0, engine._turn_cancel)
    engine.overlay.update.assert_not_called()
    engine.submit_utterance("replacement")
    engine._subtitle(SayStreamEvent("new", "two"), engine._generation, engine._turn_cancel)
    assert engine.overlay.update.call_args.args[0].text == "new"
    engine.vision.close()


def test_clear_bypasses_slow_update():
    from engine_v2.remote_client import RemoteOverlay
    started, release, cleared = threading.Event(), threading.Event(), threading.Event()

    def post(url, json, timeout):
        if json["action"] == "clear":
            cleared.set()
        else:
            started.set()
            release.wait(2)

    overlay = RemoteOverlay(Mock(post=post))
    try:
        overlay.update(SayStreamEvent("abc", "slow"))
        assert started.wait(1)
        overlay.clear()
        assert cleared.wait(.5)
    finally:
        release.set()
        overlay.stop()


def test_no_overlay_does_not_start_gui(monkeypatch):
    from engine_v2 import orchestrator
    native = Mock()
    monkeypatch.setattr(orchestrator, "ScreenOverlay", native)
    engine = SkyDiveEngineV2("", "", False, False, False, False, "", "", "", use_overlay=False)
    engine._lines = lambda: iter(["quit"])
    engine.broker.start = Mock()
    engine.run("")
    native.assert_not_called()


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows desktop")
def test_readable_hold_and_autohide():
    overlay = ScreenOverlay()
    try:
        overlay.start()
        overlay.update(SayStreamEvent("已完成", "hold", streaming=False))
        assert overlay.visible.wait(1)
        start = time.monotonic()
        while overlay.visible.is_set() and time.monotonic()-start < 7:
            time.sleep(.02)
        assert not overlay.visible.is_set()
        assert 4.3 < time.monotonic()-start < 6.5
    finally:
        overlay.stop()
