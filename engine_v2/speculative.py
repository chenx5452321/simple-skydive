"""Mid-speech speculative clause executor for true Skydive-style low-latency response.

Allows safe, reversible actions (open_url, focus_app, launch, scroll, media keys)
to begin executing WHILE the user is still speaking, using stability-verified partial
ASR clauses, and deduplicates them cleanly when the final transcript arrives.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple


NEGATION_RE = re.compile(
    r"(?:别|不要|不用|先别|取消|算了|停|停止|不对|不是|换一个|never\s+mind|don'?t|stop|cancel)",
    re.IGNORECASE,
)

PREFIX_RE = (
    r"^(?:(?:呃|嗯|啊|诶|哎|那|好|麻烦|请|你|帮我|给我|帮|然后|接着|顺便|再|在|也|把|先|去)[，,\s]*){0,6}"
)

CLAUSE_BOUNDARY_RE = re.compile(
    r"^(?:[，,。！!；;\s]+|(?:一下|吧|啊|呀|呢)?(?:[，,。！!；;\s]+|然后|接着|顺便|再|并且|同时|并))",
    re.IGNORECASE,
)

# Safe, reversible actions eligible for mid-speech speculative execution
SPECULATIVE_RULES: List[Tuple[re.Pattern[str], Dict[str, Any], str]] = [
    (
        re.compile(PREFIX_RE + r"(?:打开|启动|切到|切回)(?:一下)?(?:谷歌地图|google\s*maps?)", re.I),
        {"op": "open_url", "url": "https://www.google.com/maps"},
        "打开谷歌地图",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|去|看看|切到)(?:一下)?(?:b站|哔哩哔哩|bilibili)", re.I),
        {"op": "open_url", "url": "https://www.bilibili.com"},
        "打开B站",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|玩|启动)(?:一下)?(?:网页版)?2048(?:小游戏|网页游戏|游戏)?", re.I),
        {"op": "open_url", "url": "https://play2048.co"},
        "打开2048",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|去)(?:一下)?(?:deepseek|深度求索)(?:的)?(?:api)?(?:平台|后台|用量|余额)?", re.I),
        {"op": "open_url", "url": "https://platform.deepseek.com/usage"},
        "打开DeepSeek平台",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|去)(?:一下)?百度", re.I),
        {"op": "open_url", "url": "https://www.baidu.com"},
        "打开百度",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|去)(?:一下)?知乎", re.I),
        {"op": "open_url", "url": "https://www.zhihu.com"},
        "打开知乎",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|去)(?:一下)?github", re.I),
        {"op": "open_url", "url": "https://github.com"},
        "打开GitHub",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|去)(?:一下)?(?:youtube|油管)", re.I),
        {"op": "open_url", "url": "https://www.youtube.com"},
        "打开YouTube",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|启动|切到|切回)(?:一下)?计算器", re.I),
        {"op": "focus_app", "app": "calc"},
        "打开计算器",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|启动|切到|切回)(?:一下)?记事本", re.I),
        {"op": "focus_app", "app": "notepad"},
        "打开记事本",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|启动|切到|切回)(?:一下)?(?:浏览器|edge)", re.I),
        {"op": "focus_app", "app": "browser"},
        "打开浏览器",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|启动)(?:一下)?(?:终端|命令行)", re.I),
        {"op": "launch", "app": "terminal"},
        "打开终端",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|启动|切到|切回)(?:一下)?(?:资源管理器|文件管理器)", re.I),
        {"op": "focus_app", "app": "explorer"},
        "打开资源管理器",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|启动)(?:一下)?(?:系统)?设置", re.I),
        {"op": "focus_app", "app": "settings"},
        "打开设置",
    ),
    (
        re.compile(PREFIX_RE + r"(?:打开|启动|切到|切回)(?:一下)?(?:任务管理器|task\s*manager)", re.I),
        {"op": "focus_app", "app": "taskmgr"},
        "打开任务管理器",
    ),
    (
        re.compile(PREFIX_RE + r"(?:调大音量|声音大一点|大点声)", re.I),
        {"op": "key", "key": "volume_up"},
        "调大音量",
    ),
    (
        re.compile(PREFIX_RE + r"(?:调小音量|声音小一点|小点声)", re.I),
        {"op": "key", "key": "volume_down"},
        "调小音量",
    ),
    (
        re.compile(PREFIX_RE + r"(?:静音|取消静音)", re.I),
        {"op": "key", "key": "mute"},
        "切换静音",
    ),
    (
        re.compile(PREFIX_RE + r"(?:向下滚|往下滑|滚屏)", re.I),
        {"op": "scroll", "delta": -5},
        "向下滚动",
    ),
    (
        re.compile(PREFIX_RE + r"(?:向上滚|往上滑)", re.I),
        {"op": "scroll", "delta": 5},
        "向上滚动",
    ),
]


def _op_key(op: Dict[str, Any]) -> str:
    return json.dumps(op, sort_keys=True, ensure_ascii=False)


class SpeculativeClauseTracker:
    """Tracks rolling partial ASR transcripts and emits stability-verified mid-speech ops."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.consumed_end: int = 0
        self.dispatched_keys: List[str] = []
        self.confirmed_keys: List[str] = []
        self.confirmed_ops: List[Tuple[Dict[str, Any], str]] = []
        self._pending_count: int = 0
        self._done_cv = getattr(self, "_done_cv", None)
        self._last_candidate: Optional[str] = None
        self._last_partial: str = ""

    def mark_result(self, op: Dict[str, Any], ack: str, ok: bool) -> None:
        key = _op_key(op)
        if ok and key not in self.confirmed_keys:
            self.confirmed_keys.append(key)
            self.confirmed_ops.append((op, ack))

    def _match_front(self, text: str) -> Optional[Tuple[Dict[str, Any], str, int]]:
        for pat, op, ack in SPECULATIVE_RULES:
            m = pat.match(text)
            if m:
                return dict(op), ack, m.end()
        return None

    def feed_partial(self, partial_text: str) -> Optional[Tuple[Dict[str, Any], str, str]]:
        """Inspect a rolling partial transcript.

        Returns (op_dict, ack_text, matched_phrase) when a safe reversible action is
        ready to execute mid-speech, otherwise None.
        """
        text = (partial_text or "").strip()
        if not text or NEGATION_RE.search(text):
            self._last_candidate = None
            self._last_partial = text
            return None

        # If ASR revised earlier characters and shortened below consumed_end, stay safe
        start = min(self.consumed_end, len(text))
        rest = text[start:].lstrip("，,。！!；; ")
        if not rest:
            self._last_partial = text
            return None

        hit = self._match_front(rest)
        if not hit:
            self._last_candidate = None
            self._last_partial = text
            return None

        op, ack, end_idx = hit
        key = _op_key(op)
        if key in self.dispatched_keys:
            offset = len(text) - len(rest)
            self.consumed_end = max(self.consumed_end, offset + end_idx)
            self._last_partial = text
            return None

        after = rest[end_idx:]
        clean_after = re.sub(r"^(?:一下|吧|啊|呀|呢)?", "", after)
        explicit_boundary = bool(after) and bool(CLAUSE_BOUNDARY_RE.match(after))
        complete_end = (clean_after.strip("。！!., ") == "")
        # Reject unmatched noun suffixes like "打开浏览器设置" (where clean_after == "设置")
        if not explicit_boundary and not complete_end:
            self._last_candidate = None
            self._last_partial = text
            return None

        stable_repeat = complete_end and (self._last_candidate == key)
        self._last_partial = text
        if explicit_boundary or stable_repeat:
            offset = len(text) - len(rest)
            self.consumed_end = offset + end_idx
            self.dispatched_keys.append(key)
            self._last_candidate = None
            return op, ack, rest[:end_idx]

        self._last_candidate = key
        return None

    def consume_final(self, final_text: str) -> Tuple[str, List[Tuple[Dict[str, Any], str]]]:
        """Strip ONLY confirmed-successful speculative clauses from the final transcript.

        Returns (remaining_text, confirmed_executed_ops).
        """
        executed = list(self.confirmed_ops)
        confirmed_keys = list(self.confirmed_keys)
        self.reset()

        text = (final_text or "").strip()
        if not confirmed_keys or not text:
            return text, executed

        rem = text
        for expected_key in confirmed_keys:
            rem_stripped = rem.lstrip("，,。！!；; ")
            hit = self._match_front(rem_stripped)
            if hit and _op_key(hit[0]) == expected_key:
                tail = rem_stripped[hit[2]:]
                tail = re.sub(r"^(?:一下|吧|啊|呀|呢)?[，,。！!；;\s]*(?:然后|接着|并且|并)?[，,\s]*", "", tail)
                rem = tail
            else:
                break

        rem = rem.strip("，,。！!；;. ")
        if re.fullmatch(r"(?:然后|接着|顺便|再|在|呃|嗯|啊|好|好的|行|可以)?", rem):
            rem = ""
        return rem, executed
