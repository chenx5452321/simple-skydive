"""Tests for Route A (multimodal Deep Brain vision) and Route B (Browser DOM / Deep UIA bridge)."""
import json
import threading
from unittest.mock import Mock

import httpx

from engine_v2.brain_router import BrainRouter
from engine_v2.browser_bridge import BrowserBridge, BrowserDomSnapshot
from engine_v2.pdc_planner import StreamingPdcPlanner


def test_browser_dom_snapshot_compact_format():
    snap = BrowserDomSnapshot(
        url="https://platform.deepseek.com/usage",
        title="DeepSeek Platform",
        hwnd=1234,
        source="uia",
        controls=[("Menu", "API keys", 195, 449), ("Btn", "Top up", 913, 350)],
        texts=["Usage", "Topped-up balance", "¥2.11"],
    )
    txt = snap.to_compact_text()
    assert "[BROWSER_DOM source=uia url=https://platform.deepseek.com/usage" in txt
    assert "[Menu] API keys @(195,449)" in txt
    assert "¥2.11" in txt


def test_multimodal_deep_brain_receives_image_fast_brain_stays_text_only():
    seen = []

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        sse = 'data: {"choices":[{"delta":{"content":"{\\"op\\":\\"say\\",\\"text\\":\\"ok\\"}\\n"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    deep = StreamingPdcPlanner("http://127.0.0.1:18765/v1", "k_deep", "deepseek-v4.1-flash", "high", vision_enabled=True)
    fast = StreamingPdcPlanner("https://api.deepseek.com/v1", "k_fast", "deepseek-chat", "", vision_enabled=False)
    deep._client = httpx.Client(transport=httpx.MockTransport(handler))
    fast._client = httpx.Client(transport=httpx.MockTransport(handler))
    router = BrainRouter(deep, fast, mode="auto")
    cancel = threading.Event()

    # 1. Casual chat goes to Fast Brain and MUST NOT receive image_url
    ops1 = list(router.stream_plan("你好", "fg=pwsh", cancel, round_no=1, image_b64="AAAA"))
    assert len(ops1) == 1
    assert seen[-1]["model"] == "deepseek-chat"
    assert isinstance(seen[-1]["messages"][-1]["content"], str)

    # 2. Visual query routes to multimodal Deep Brain and includes image_url
    ops2 = list(router.stream_plan("去看一下我有几个API keys", "fg=pwsh", cancel, round_no=1, image_b64="BBBB"))
    assert len(ops2) == 1
    assert seen[-1]["model"] == "deepseek-v4.1-flash"
    last_content = seen[-1]["messages"][-1]["content"]
    assert isinstance(last_content, list)
    assert last_content[1]["type"] == "image_url"
    assert last_content[1]["image_url"]["url"] == "data:image/jpeg;base64,BBBB"

    deep.close()
    fast.close()


def test_describe_image_multimodal_and_dom_hint():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content.decode("utf-8"))
        sse = 'data: {"choices":[{"delta":{"content":"当前页面为Usage页，未显示API keys列表，需点击左侧API keys菜单。"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    deep = StreamingPdcPlanner("http://127.0.0.1:18765/v1", "k_deep", "deepseek-v4.1-flash", "high", vision_enabled=True)
    deep._client = httpx.Client(transport=httpx.MockTransport(handler))
    text, meta = deep.describe_image("有几个API keys?", "CCCC", threading.Event(), dom_hint="[BROWSER_DOM] url=usage")
    assert "Usage" in text and meta["source"] == "deep_vlm"
    assert captured["body"]["reasoning_effort"] == "none"
    assert captured["body"]["messages"][0]["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,CCCC"
    deep.close()


def test_fast_brain_multimodal_vision_for_visual_query_and_text_only_for_chat():
    seen = []

    def handler(request):
        body = json.loads(request.content.decode("utf-8"))
        seen.append(body)
        sse = 'data: {"choices":[{"delta":{"content":"{\\"op\\":\\"say\\",\\"text\\":\\"ok\\"}\\n"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=sse.encode("utf-8"), headers={"content-type": "text/event-stream"})

    deep = StreamingPdcPlanner("http://127.0.0.1:18765/v1", "k_deep", "deepseek-v4.1-flash", "high", vision_enabled=True)
    fast = StreamingPdcPlanner("https://api.deepseek.com/v1", "k_fast", "deepseek-chat", "", vision_enabled=True)
    deep._client = httpx.Client(transport=httpx.MockTransport(handler))
    fast._client = httpx.Client(transport=httpx.MockTransport(handler))
    router = BrainRouter(deep, fast, mode="auto")
    cancel = threading.Event()

    # 1. Casual chat stays text-only on Fast Brain (saves image tokens)
    list(router.stream_plan("你好", "fg=pwsh", cancel, round_no=1, image_b64="IMG1"))
    assert seen[-1]["model"] == "deepseek-chat"
    assert isinstance(seen[-1]["messages"][-1]["content"], str)

    # 2. Simple visual query stays on Official Fast Brain WITH image_url + thinking disabled!
    list(router.stream_plan("看一下屏幕上有几个API keys", "fg=edge", cancel, round_no=1, image_b64="IMG2"))
    assert seen[-1]["model"] == "deepseek-chat"
    assert seen[-1]["thinking"] == {"type": "disabled"}
    assert isinstance(seen[-1]["messages"][-1]["content"], list)
    assert seen[-1]["messages"][-1]["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,IMG2"

    deep.close()
    fast.close()


def test_browser_bridge_disabled_in_remote_mode():
    bridge = BrowserBridge(enabled=False)
    snap = bridge.get_snapshot()
    assert snap.to_compact_text() == ""
