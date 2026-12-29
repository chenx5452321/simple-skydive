import json
import threading
import time
from unittest.mock import Mock

import httpx
import pytest

from engine_v2.executor import HumanOverrideError
from engine_v2.orchestrator import SkyDiveEngineV2
from engine_v2.pdc_planner import StreamingPdcPlanner
from engine_v2.screen_broker import FrameState, ScreenAndVisionBroker
from engine_v2 import screen_broker


@pytest.fixture
def engine():
    e = SkyDiveEngineV2("http://local", "", False, False, False, False, "http://brain", "dummy", "test")
    e.executor = Mock()
    e.executor.execute_op.return_value = (True, "ok")
    yield e
    e.planner.close()
    e.vision.close()


def respond(planner, body):
    planner._client.close()
    requests = []

    def handle(req):
        requests.append(json.loads(req.content))
        return httpx.Response(200, text=body)

    planner._client = httpx.Client(transport=httpx.MockTransport(handle), trust_env=False)
    return requests


def event(text):
    return 'data: {"choices":\ndata: [{"delta":{"content":' + json.dumps(text) + '}}]}\n\n'


@pytest.mark.parametrize("effort,limit", [("none", 300), ("off", 300), ("high", 1024)])
def test_sse_ndjson_recovery_budget_and_ownership(engine, effort, limit):
    p = engine.planner
    p.reasoning_effort = effort
    requests = respond(p, event('{"op":bad}\n{"op":"ke') + event('y","key":"esc"}\n'))
    a, b = [p.stream_plan("go", "", threading.Event()) for _ in range(2)]
    assert next(a)[0] == next(b)[0] == {"op": "key", "key": "esc"}
    latest = p._active_resp
    a.close()
    assert p._active_resp is latest and len(p._responses) == 1
    b.close()
    assert not p._responses and p._active_resp is None
    assert requests[0]["max_tokens"] == limit


@pytest.mark.parametrize("raw", ['data: {"error": {"message":"no"}}', 'event: error\ndata: bad',
                                 'data: {"choices":[{"finish_reason":"length"}]}'])
def test_provider_errors(engine, raw):
    respond(engine.planner, raw + "\n\n")
    with pytest.raises(RuntimeError):
        list(engine.planner.stream_plan("go", "", threading.Event()))


def test_retry_preserves_pool(engine):
    p = engine.planner
    client = p._client
    original = client.stream
    p._client.stream = Mock(side_effect=[httpx.ReadError("stale"), httpx.ReadError("failed")])
    with pytest.raises(httpx.ReadError):
        list(p.stream_plan("go", "", threading.Event()))
    assert p._client is client and not client.is_closed
    client.stream = original


@pytest.mark.parametrize("kind,result", [
    ("check_screen", "SCREEN_CHECK_RESULT"), ("vision_act", "GROUNDING_FAILED"),
    ("failed_act", "EXECUTION_FAILED"), ("focus_app", "EXECUTION_FAILED"),
    ("open_url", "EXECUTION_FAILED"), ("launch", "EXECUTION_FAILED"),
    ("vision_loop", "step_limit")])
def test_boundary_commit_and_batch_stop(engine, kind, result):
    e = engine
    e.broker.fresh_frame = Mock(return_value=FrameState(jpeg_b64="new"))
    e.vision.describe_screen = Mock(return_value=("changed", {}))
    action = None if kind == "vision_act" else {"op": "click"}
    e.vision.ground_action = Mock(return_value=(action, {}))
    e.executor.execute_op.side_effect = [(True, "accepted"), (kind == "vision_loop", "result")]
    first = "vision_act" if kind == "failed_act" else kind
    batches = [[{"op": "wait"}, {"op": first, "max_steps": 1}, {"op": "type", "text": "unsafe"}], []]
    previous = []

    def stream(prompt, context, cancel):
        previous.append((prompt, list(e.planner.history)))
        yield from ((op, 0) for op in batches.pop(0))

    e.planner.stream_plan = stream
    e._plan_turn("go", 0, e._turn_cancel)
    assert result in previous[1][0]
    assert "accepted" in previous[1][1][-1]["content"]
    assert "unsafe" not in repr(e.executor.execute_op.call_args_list)
    if kind in ("vision_act", "failed_act"):
        e.vision.describe_screen.assert_not_called()
    if kind == "check_screen":
        e.broker.fresh_frame.assert_called_once()


def test_cancelled_generation_never_commits(engine):
    def stream(*args):
        yield {"op": "wait"}, 0
        engine._turn_cancel.set()
        yield {"op": "click"}, 0

    engine.planner.stream_plan = stream
    engine._plan_turn("go", 0, engine._turn_cancel)
    assert not engine.planner.history
    assert engine.executor.execute_op.call_count == 1


def test_generation_guard_after_lock(engine):
    rejected = threading.Event()

    def stale():
        try:
            engine._dispatch({"op": "click"}, 0, threading.Event())
        except HumanOverrideError:
            rejected.set()

    with engine._action_lock:
        t = threading.Thread(target=stale)
        t.start()
        engine._generation += 1
    t.join(1)
    assert rejected.is_set()
    engine.executor.execute_op.assert_not_called()


@pytest.mark.parametrize("name", ["ground_action", "describe_screen"])
def test_live_reservation_waiting_cancel(engine, name):
    b = engine.broker
    b._latest_frame = FrameState(jpeg_b64="fake")
    engine.vision._client.stream = Mock()
    with b.live_vision():
        with b._llama_lock:
            t = threading.Thread(target=getattr(engine.vision, name), args=("goal", engine._turn_cancel))
            t.start()
            deadline = time.monotonic()+1
            while b._live_count < 2 and time.monotonic() < deadline:
                time.sleep(.002)
            assert b._live_count == 2
            engine._turn_cancel.set()
        t.join(1)
        assert b._busy_with_live_infer.is_set()
    assert not b._busy_with_live_infer.is_set()
    engine.vision._client.stream.assert_not_called()


@pytest.mark.parametrize("body,expected", [('data: {"stop":true}\n\n', 1), ('data: {"content":"a"}\n\n', 0)])
def test_prewarm_requires_trigger_settle_and_completion(monkeypatch, body, expected):
    b = ScreenAndVisionBroker(settle_ms=100, min_prewarm_interval_s=0)
    b._latest_frame = FrameState(frame_id=1, jpeg_b64="fake")
    b._last_change_ts = time.monotonic()-1
    seen = threading.Event()

    def handle(request):
        seen.set()
        return httpx.Response(200, text=body)

    c = httpx.Client(transport=httpx.MockTransport(handle), trust_env=False)
    monkeypatch.setattr(screen_broker.httpx, "Client", lambda **kw: c)
    t = threading.Thread(target=b._prewarm_loop, daemon=True)
    t.start()
    try:
        assert not seen.wait(.55)
        b._last_change_ts = time.monotonic()
        b._prewarm_trigger.set()
        assert not seen.wait(.04)
        b._last_change_ts -= 1
        b._prewarm_trigger.set()
        assert seen.wait(1)
        with b._llama_lock:
            assert b.prewarm_count == expected
    finally:
        b.stop()
        t.join(1)


@pytest.mark.parametrize("status", ["completed", "execution_failed", "stuck", "cancelled"])
def test_loop_status(engine, status):
    if status == "cancelled":
        engine._turn_cancel.set()
    act = {"op": "click"} if status == "execution_failed" else None
    engine.vision.ground_action = Mock(return_value=(act, {"raw": "terminate()" if status == "completed" else ""}))
    engine.executor.execute_op.return_value = (False, "denied")
    engine._observe = Mock(return_value={})
    assert engine._vision_loop({}, "go", 0, engine._turn_cancel)["status"] == status



def test_successful_vision_audit_requires_fresh_capture(engine):
    sequence = []
    engine.vision.ground_action = Mock(return_value=({"op": "click"}, {}))
    engine.executor.execute_op.side_effect = lambda *a: (sequence.append("execute") is None, "click")
    engine.broker.fresh_frame = lambda cancel: sequence.append("fresh") or FrameState(jpeg_b64="after")
    engine.vision.describe_screen = lambda *a: (sequence.append("audit") or "done", {})
    engine.planner.stream_plan = Mock(side_effect=[iter([({"op": "vision_act"}, 0)]), iter([])])
    engine._plan_turn("go", 0, engine._turn_cancel)
    assert sequence == ["execute", "fresh", "audit"]
    assert "POST_CLICK_AUDIT" in engine.planner.history[-1]["content"]


def test_no_capture_no_stale_audit(engine):
    engine.broker.fresh_frame = Mock(return_value=None)
    engine.vision.describe_screen = Mock()
    assert engine._observe("goal", engine._turn_cancel)["status"] == "CAPTURE_FAILED"
    engine.vision.describe_screen.assert_not_called()


def test_action_lock_serializes_release_before_new_dispatch(engine):
    entered, release = threading.Event(), threading.Event()
    trace = []

    def execute(op, cancel):
        trace.append(op["op"])
        if op["op"] == "drag":
            entered.set()
            release.wait(2)
            trace.append("leftup")
        return True, "ok"

    engine.executor.execute_op.side_effect = execute
    old = threading.Thread(target=engine._dispatch, args=({"op": "drag"}, 0, engine._turn_cancel))
    old.start()
    assert entered.wait(1)
    engine.submit_utterance("replacement")
    new = threading.Thread(target=engine._dispatch, args=({"op": "key"}, engine._generation, engine._turn_cancel))
    new.start()
    release.set()
    old.join(1)
    new.join(1)
    assert trace == ["drag", "leftup", "key"]


def test_say_only_promise_auto_executes(engine):
    prompts = []

    def stream(prompt, context, cancel, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            yield {"op": "say", "x": 780, "y": 160, "text": "好，这就打开浏览器"}, 0
        else:
            yield {"op": "focus_app", "app": "browser"}, 0

    engine.planner.stream_plan = stream
    engine._plan_turn("那你打开浏览器", 0, engine._turn_cancel)
    assert len(prompts) == 2 and "PROMISED_ACTION_MISSING" in prompts[1]
    engine.executor.execute_op.assert_called_once()
    assert engine.executor.execute_op.call_args.args[0]["op"] == "focus_app"

