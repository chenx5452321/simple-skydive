"""Latency policy, shared planner state and process-local Fast spending limits."""
import os
import re
import threading
import time
from collections import deque
from datetime import date

import httpx

from engine_v2.pdc_planner import StreamingPdcPlanner, NIRI_PROMPT, PDC_SYSTEM_PROMPT
from engine_v2.telemetry import Telemetry


COMPLEX = re.compile(
    r"STUCK|ESCALATE|FAILED|failure|recover|retry|observation|然后|接着|再(?:打|点|关|切|帮|搜|输|把|去|看|做|来一|发)|之后|并且|同时|"
    r"分步|步骤|分析|解释|为什么|原理|教程|比较|如何|写个|写一|推理|代码|编程|脚本|算法|游戏|策略|规划|方案|对比|总结|"
    r"失败|重试|卡住|一直|连续|2048|玩|[;；]|[，,。].*(?:打开|关|点|切|搜|输入|帮)|"
    r"(?:打开|切到|点击|关闭|帮我).+(?:搜索|下载|并|点击|打开|关闭|切换|输入)|"
    r"\b(?:then|and|explain|why|code|debug|game|play|strategy|plan|analy[sz]e)\b", re.I)

HEAVY_DEEP = re.compile(
    r"STUCK|ESCALATE|FAILED|failure|recover|retry|NO_PROGRESS|"
    r"分析|解释|为什么|原理|教程|比较|如何|写个|写一|推理|代码|编程|脚本|算法|策略|规划|方案|对比|总结|失败|重试|卡住|"
    r"\b(?:explain|why|code|debug|strategy|plan|analy[sz]e)\b", re.I)


FILLER_PREFIX = re.compile(r"^(?:(?:呃|嗯|啊|诶|哎|那个|喂|请问|麻烦|你好|然后|接着|顺便|再|在)[，,\s]*)+")
PURE_CHAT_RE = re.compile(
    r"^(?:你好|哈喽|嗨|在不|在吗|在不在|喂|谢谢|多谢|晚安|早安|早上好|拜拜|再见|哈哈+|嗯+|哦+|啊+|好|好的|行|可以|ok|hi|hello|hey)[。！!.,，~\s]*$",
    re.I,
)


def is_complex_utterance(text: str) -> bool:
    cleaned = FILLER_PREFIX.sub("", text.strip())
    return bool(COMPLEX.search(cleaned))


def estimate(text):
    if isinstance(text, list):
        total = 0
        for part in text:
            if isinstance(part, dict):
                if part.get("type") == "image_url":
                    total += 800
                else:
                    total += estimate(str(part.get("text") or ""))
        return total
    return (len(str(text).encode("utf8")) + 2) // 3


def limit(name):
    raw = os.getenv(name, "").strip()
    return max(0, int(raw)) if raw else None


class BrainRouter:
    def __init__(self, deep, fast=None, mode="auto", telemetry=None):
        self.deep, self.fast = deep, fast
        self.mode = mode
        self.telemetry = telemetry or Telemetry()
        self.lock = threading.Lock()
        self.calls = deque()
        self.day = date.today()
        self.tokens = self.reserved = self.cooldown = 0
        self.hourly = limit("FAST_BRAIN_MAX_CALLS_PER_HOUR")
        self.daily = limit("FAST_BRAIN_DAILY_TOKEN_CAP")
        self.on_tier = None
        self.on_wait = self.on_visible = None
        if fast:
            fast.fast = True
            if not fast.reasoning_effort and "127.0.0.1:18765" in fast.base_url:
                fast.reasoning_effort = "none"
            if deep and not deep.reasoning_effort:
                deep.reasoning_effort = "high"
            if deep:
                fast.history, fast.history_lock = deep.history, deep.history_lock
        for tier, planner in (("fast", fast), ("deep", deep)):
            if planner:
                planner.on_request = lambda owner, msgs, t=tier: self._request(t, owner, msgs)
                planner.on_content = lambda owner, delta, t=tier: self._content(t, owner, delta)

    @classmethod
    def from_env(cls, deep, remote, mode, telemetry, enabled=True):
        key = os.getenv("FAST_BRAIN_API_KEY", "").strip()
        fast = None
        if enabled and key:
            f_url = os.getenv("FAST_BRAIN_BASE_URL") or "https://api.deepseek.com/v1"
            f_model = os.getenv("FAST_BRAIN_MODEL") or "deepseek-chat"
            f_effort = os.getenv("FAST_BRAIN_REASONING_EFFORT", "").strip()
            if not f_effort and "127.0.0.1:18765" in f_url:
                f_effort = "none"
            fv_env = os.getenv("FAST_BRAIN_VISION", "").strip().lower()
            fast_vision = (fv_env in ("1", "true", "yes", "on")) or (
                fv_env not in ("0", "false", "no", "off") and f_model.lower().startswith("deepseek")
            )
            fast = StreamingPdcPlanner(
                f_url,
                key,
                f_model,
                f_effort,
                remote,
                vision_enabled=fast_vision,
            )
        return cls(deep, fast, mode, telemetry)

    def _charge(self, tier, amount):
        self.telemetry.add(tier + "_tokens", amount)
        if tier == "fast":
            with self.lock:
                self.tokens += amount

    def _request(self, tier, owner, messages):
        self.telemetry.mark(owner, "planner_request")
        self.telemetry.add(tier + "_calls")
        self._charge(tier, sum(estimate(m["content"]) + 4 for m in messages))

    def _content(self, tier, owner, delta):
        self._charge(tier, estimate(delta))
        if delta.strip():
            self.telemetry.mark(owner, "first_visible_token")
            if self.on_visible:
                self.on_visible(owner)

    def _refresh(self):
        now = time.monotonic()
        while self.calls and self.calls[0] <= now - 3600:
            self.calls.popleft()
        if self.day != date.today():
            self.day, self.tokens = date.today(), 0
        return now

    def budget(self):
        with self.lock:
            now = self._refresh()
            return dict(mode=self.mode, configured=bool(self.fast), hourly_calls=len(self.calls),
                        hourly_limit=self.hourly, daily_estimated_tokens=self.tokens,
                        reserved=self.reserved, daily_limit=self.daily,
                        cooldown_s=round(max(0, self.cooldown-now), 2))

    def _select(self, text, context, round_no):
        if not self.fast or self.mode == "deep":
            return 0
        with self.fast.history_lock:
            history = "".join(m["content"] for m in self.fast.history[-8:])
        ctx_base = re.split(r"\n\[(?:BROWSER_DOM|MEMORY_BRIEF|SCREEN)\b", context, maxsplit=1)[0]
        if self.fast.remote and "Niri {" in ctx_base:
            # Do not let opening many Linux windows push simple Niri commands over 2400 chars
            ctx_base = ctx_base.split('"windows":', 1)[0]
        need_deep_only_vision = (
            getattr(self.deep, "vision_enabled", False)
            and not getattr(self.fast, "vision_enabled", False)
            and not bool(PURE_CHAT_RE.match(text.strip()))
        )
        fast_is_smart = bool(
            getattr(self.fast, "vision_enabled", False)
            and self.fast.reasoning_effort.lower() not in ("", "none", "off")
        )
        if self.deep and self.mode == "auto":
            if fast_is_smart:
                # Reasoning + Vision Fast Brain (e.g. WorkBuddy low) handles multi-step GUI
                # workflows up to round 4; escalate to Deep Brain only on failures, deep analysis,
                # or long/exhausted rounds.
                # Observation envelopes include titles, URLs, and instructions. Only
                # the user request determines complexity, with explicit failure escalation.
                request = text
                if round_no > 1 and text.startswith("[OBSERVATION]"):
                    envelope, sep, tail = text.partition("\nOriginal request: ")
                    if re.search(r"STUCK|ESCALATE|FAILED|failure|NO_PROGRESS|RECOVERY", envelope):
                        return 0
                    if sep:
                        request = tail.partition("\nUse the result")[0]
                cleaned_text = FILLER_PREFIX.sub("", request.strip())
                if (
                    round_no > 4
                    or len(request) > 120
                    or bool(HEAVY_DEEP.search(cleaned_text))
                    or len(ctx_base) > 3600
                ):
                    return 0
            elif (
                round_no > 1
                or len(text) > 45
                or is_complex_utterance(text)
                or len(ctx_base) > 2400
                or need_deep_only_vision
            ):
                return 0
        system = NIRI_PROMPT if self.fast.remote else PDC_SYSTEM_PROMPT
        output = 1024 if self.fast.reasoning_effort.lower() not in ("", "off", "none") else 300
        reserve = estimate(system + history + context + text) + 48 + output
        with self.lock:
            now = self._refresh()
            if (now < self.cooldown or self.hourly is not None and len(self.calls) >= self.hourly
                    or self.daily is not None and self.tokens + self.reserved + reserve > self.daily):
                return 0
            self.calls.append(now)
            self.reserved += reserve
            return reserve

    def stream_plan(self, text, context, cancel, round_no=1, **kwargs):
        if cancel.is_set():
            return
        if round_no == 1 and PURE_CHAT_RE.match(text.strip()):
            kwargs.pop("image_b64", None)
        reserve = self._select(text, context, round_no)
        image_b64 = kwargs.pop("image_b64", "")
        if reserve:
            emitted = False
            is_pure_chat = bool(round_no == 1 and "[OBSERVATION]" not in text and PURE_CHAT_RE.match(text.strip()))
            use_fast_vision = bool(
                image_b64
                and getattr(self.fast, "vision_enabled", False)
                and not is_pure_chat
            )
            try:
                if self.on_tier:
                    self.on_tier("fast_vision" if use_fast_vision else "fast", cancel)
                fast_kwargs = dict(kwargs)
                if use_fast_vision:
                    fast_kwargs["image_b64"] = image_b64
                if is_pure_chat and self.fast.reasoning_effort:
                    fast_kwargs["effort_override"] = "none"
                for item in self.fast.stream_plan(text, context, cancel, **fast_kwargs):
                    emitted = True
                    yield item
                return
            except (httpx.HTTPError, TimeoutError) as exc:
                if cancel.is_set():
                    return
                if isinstance(exc, httpx.HTTPStatusError):
                    status = exc.response.status_code
                    if status not in (402, 429) and status < 500:
                        raise
                with self.lock:
                    self.cooldown = time.monotonic() + 60
                if emitted or not self.deep:
                    raise
                self.telemetry.add("fallbacks")
            finally:
                with self.lock:
                    self.reserved -= reserve
        if not self.deep:
            raise RuntimeError("Deep Brain unavailable and Fast Brain disabled by policy or budget")
        if cancel.is_set():
            return
        if (os.getenv("DEEP_BRAIN_ESCALATE_MAX") == "1" and
                ("STUCK-ESCALATE" in text.upper() or round_no >= 3 and "FAILED" in text.upper())):
            kwargs["effort_override"] = "max"
        if self.on_tier:
            self.on_tier("deep", cancel)
        if round_no == 1 and self.on_wait:
            self.on_wait(cancel)
        try:
            deep_kwargs = dict(kwargs)
            if image_b64 and getattr(self.deep, "vision_enabled", False):
                deep_kwargs["image_b64"] = image_b64
            yield from self.deep.stream_plan(text, context, cancel, **deep_kwargs)
        finally:
            if self.on_visible:
                self.on_visible(cancel)

    def abort_inflight(self, owner):
        return sum(p.abort_inflight(owner) for p in (self.fast, self.deep) if p)

    def close(self):
        for planner in (self.fast, self.deep):
            if planner:
                planner.close()
