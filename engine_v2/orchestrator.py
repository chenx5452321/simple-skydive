#!/usr/bin/env python3
"""SkyDive Engine v2 Orchestrator — Deeply Tuned Local+External Full-Duplex Agent.

4-Layer Funnel:
  L0 (<5ms)   : Partial-ASR stop-word + Esc + Physical mouse override (>40px)
                -> aborts in-flight SSE & llama-server sockets + cuts TTS + halts PDC
  L1 (<20ms)  : Zero-LLM regex local shortcuts (calc, browser, notepad, volume, mute)
  L2 (260ms+) : Streaming NDJSON External Brain (DeepSeek/WorkBuddy) + live CPU UIA tree
                -> step #1 executes while step #2 is still streaming!
  L3 (100ms+) : Hot-prefilled local SkyDuplex-Qwen3.5-4B (Vulkan1 RTX 5070, id_slot=0)
                for non-UIA visual targets (icons/canvas/games)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import os
import queue
import re
import sys
import threading
import time
from urllib.parse import urlsplit
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine_v2.browser_bridge import BrowserBridge, BrowserDomSnapshot, BROWSER_EXES
from engine_v2.memory_engine import MemoryEngine
from engine_v2.safety_policy import ConfirmationGate, classify
from engine_v2.screen_broker import get_foreground_info, physical_thread
from engine_v2.brain_router import BrainRouter, PURE_CHAT_RE
from engine_v2.telemetry import Telemetry
from engine_v2.streaming_audio import ClauseCursor, StablePrefix
from engine_v2.remote_client import RemoteClient
from engine_v2.executor import HumanOverrideError, PdcExecutor  # noqa: E402
from engine_v2.hot_vision import HOT_VISION_SYSTEM_PREFIX, HotVisionClient  # noqa: E402
from engine_v2.screen_overlay import ScreenOverlay
from engine_v2.subtitles import SayStreamEvent
from engine_v2.pdc_planner import StreamingPdcPlanner  # noqa: E402
from engine_v2.screen_broker import ScreenAndVisionBroker  # noqa: E402
from engine_v2.speculative import SpeculativeClauseTracker  # noqa: E402
from engine_v2.streaming_audio import STOP_PARTIAL_RE, StreamingAudioBridge  # noqa: E402


_L1_PREFIX = r"^(?:(?:呃|嗯|啊|诶|哎|那|好|麻烦|请|你|帮我|给我|帮|然后|接着|顺便|再|在|也|把|先|去)[，,\s]*){0,6}"

L1_SHORTCUTS: list[tuple[re.Pattern[str], Dict[str, Any], str]] = [
    (re.compile(_L1_PREFIX + r"(?:打开|启动|切到|切回)(?:一下)?计算器[。！!.\s]*$"), {"op": "focus_app", "app": "calc"}, "好的，打开计算器"),
    (re.compile(_L1_PREFIX + r"(?:打开|启动|切到|切回)(?:一下)?记事本[。！!.\s]*$"), {"op": "focus_app", "app": "notepad"}, "好的，打开记事本"),
    (re.compile(_L1_PREFIX + r"(?:打开|启动)(?:一下)?(?:终端|命令行)[。！!.\s]*$"), {"op": "launch", "app": "terminal"}, "好的，打开终端"),
    (re.compile(_L1_PREFIX + r"(?:打开|启动|切到|切回)(?:一下)?(?:浏览器|edge)[。！!.\s]*$", re.I), {"op": "focus_app", "app": "browser"}, "好，这就打开浏览器"),
    (re.compile(_L1_PREFIX + r"(?:打开|启动|切到|切回)(?:一下)?(?:资源管理器|文件管理器)[。！!.\s]*$"), {"op": "focus_app", "app": "explorer"}, "好的，打开资源管理器"),
    (re.compile(_L1_PREFIX + r"(?:打开|启动)(?:一下)?(?:系统)?设置[。！!.\s]*$"), {"op": "focus_app", "app": "settings"}, "好的，打开设置"),
    (re.compile(_L1_PREFIX + r"(?:打开|启动|切到|切回)(?:一下)?(?:任务管理器|task\s*manager)[。！!.\s]*$", re.I), {"op": "focus_app", "app": "taskmgr"}, "好的，打开任务管理器"),
    (re.compile(_L1_PREFIX + r"(?:打开|去|看看|切到)(?:一下)?(?:谷歌地图|google\s*maps?)[。！!.\s]*$", re.I), {"op": "open_url", "url": "https://www.google.com/maps"}, "好的，打开谷歌地图"),
    (re.compile(_L1_PREFIX + r"(?:打开|去|看看|切到)(?:一下)?(?:b站|哔哩哔哩|bilibili)[。！!.\s]*$", re.I), {"op": "open_url", "url": "https://www.bilibili.com"}, "好的，打开B站"),
    (re.compile(_L1_PREFIX + r"(?:调大音量|声音大一点|大点声)[。！!.\s]*$"), {"op": "key", "key": "volume_up"}, "音量调大了"),
    (re.compile(_L1_PREFIX + r"(?:调小音量|声音小一点|小点声)[。！!.\s]*$"), {"op": "key", "key": "volume_down"}, "音量调小了"),
    (re.compile(_L1_PREFIX + r"(?:静音|取消静音)[。！!.\s]*$"), {"op": "key", "key": "mute"}, "已切换静音"),
    (re.compile(_L1_PREFIX + r"(?:向下滚|往下滑|滚屏)[。！!.\s]*$"), {"op": "scroll", "delta": -5}, ""),
    (re.compile(_L1_PREFIX + r"(?:向上滚|往上滑)[。！!.\s]*$"), {"op": "scroll", "delta": 5}, ""),
]

ACTION_PROMISE_RE = re.compile(
    r"(?:这就|马上|正在|现在|先|我去|我来|我帮你|我给你|为你|帮你|我|好[的，,\s]+|行[，,\s]+|开始|已经)(?:去|来|先)?"
    r"(?:打开|开启|启动|切到|切回|切换|点击|点开|点一下|关闭|关掉|最小化|最大化|搜索|输入|查看|看一下|查一下|进入|跳转|玩)"
)

USER_ACTION_INTENT_RE = re.compile(
    r"(?:打开|启动|切到|切回|切换|点击|点开|点一下|关闭|关掉|最小化|最大化|搜索|输入|播放|暂停|滚动|往下滑|往上滑|调大|调小|静音|玩一下|玩一把|去打开|帮我开|给我开)"
)

ACTION_REFUSAL_RE = re.compile(
    r"(?:无法|不能|没法|做不到|不支持|没有权限|管理员权限|权限不足|没有找到|找不到|请问|哪个|哪一个|已经打开|当前已经|已显示|已经在这)"
)

MULTISTEP_FOLLOWUP_RE = re.compile(
    r"(?:然后|接着|再|并且|顺便|并|去|里|中|上).*(?:看|查|点|搜|输|关|切|玩|找|读|多少|性能|页面|视频|主页|设置|余额|cpu|内存|显卡|gpu)",
    re.I,
)


def load_local_env(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


class SkyDiveEngineV2:
    def __init__(
        self,
        llama_url: str,
        audio_url: str,
        execute: bool,
        use_mic: bool,
        use_tts: bool,
        use_prewarm: bool,
        brain_url: str,
        brain_key: str,
        brain_model: str,
        brain_reasoning_effort: str = "",
        remote_url: str = "",
        remote_token: str = "",
        user32=None,
        use_overlay=True,
        brain_mode="auto",
        enable_brain=True,
        auto_confirm=False,
    ) -> None:
        self.remote = RemoteClient(remote_url, remote_token) if remote_url else None
        self.execute = execute
        self.auto_confirm = auto_confirm
        self.gate = ConfirmationGate()
        self.memory = None
        self._offline_history = []
        self.use_overlay = use_overlay
        self.overlay = None
        self._hidden_generation = None
        self.use_mic = use_mic
        self.use_tts = use_tts

        self.broker = ScreenAndVisionBroker(
            remote=self.remote,
            llama_url=llama_url,
            target_size=(1280, 800),
            fps=8.0,
            dirty_threshold=0.04,
            settle_ms=450.0,
            min_prewarm_interval_s=4.0,
            enable_prewarm=use_prewarm,
            enable_uia=True,
            static_system_prefix=HOT_VISION_SYSTEM_PREFIX,
        )
        self.vision = HotVisionClient(self.broker, llama_url=llama_url)
        self.browser = BrowserBridge(enabled=not bool(self.remote))
        self.executor = PdcExecutor(dry_run=not execute, human_override_px=55, remote=self.remote, user32=user32)
        self.executor.url_verifier = self._verify_browser_url
        v_env = os.getenv("DEEP_BRAIN_VISION", "").strip().lower()
        deep_vision = (v_env in ("1", "true", "yes", "on")) or (
            v_env not in ("0", "false", "no", "off") and "127.0.0.1:18765" in str(brain_url)
        )
        deep = (
            StreamingPdcPlanner(
                brain_url,
                brain_key,
                brain_model,
                reasoning_effort=brain_reasoning_effort,
                remote=bool(self.remote),
                vision_enabled=deep_vision,
            )
            if brain_key and enable_brain
            else None
        )
        self.telemetry = Telemetry()
        self.router = BrainRouter.from_env(deep, bool(self.remote), brain_mode, self.telemetry, enable_brain)
        self.router.on_tier = lambda tier, owner: (
            self._status(
                "快脑看图" if tier == "fast_vision" else ("快脑思考" if tier == "fast" else "深脑看图"),
                owner,
            ),
            print(
                f"[L2 {'FAST-VISION' if tier == 'fast_vision' else ('FAST' if tier == 'fast' else 'DEEP-VISION')}] thinking...",
                flush=True,
            ),
        )
        self.router.on_wait = self._start_cue
        self.router.on_visible = self._end_cue
        self._cue = None
        self._clauses = ClauseCursor()
        self._prefix = StablePrefix()
        self._speculative = SpeculativeClauseTracker()
        self._spec_cancel = threading.Event()
        self._spec_threads: list[threading.Thread] = []
        self._spec_utt_id: int = 0
        self._speech_time = None
        self._speech_barrier = threading.Event()
        self.executor.dispatch_gate = self._speech_barrier
        self._speech_barrier.set()  # set means dispatch is permitted
        self.audio: Optional[StreamingAudioBridge] = None

        self._stop = threading.Event()
        self._turn_cancel = threading.Event()
        self._turn_lock = threading.RLock()
        self._action_lock = threading.Lock()
        self._tracking = None
        self._input_q: "queue.Queue[tuple[str, int, int, threading.Event]]" = queue.Queue()
        self._active_worker: Optional[threading.Thread] = None
        self._generation = 0

    @property
    def planner(self):
        return self.router.deep or self.router.fast

    @planner.setter
    def planner(self, value):
        self.router.deep = value

    def trigger_interrupt(self, reason: str, expected=None) -> None:
        """L0 <5ms hard preemption: aborts SSE + llama sockets, cuts TTS, stops PDC."""
        t0 = time.perf_counter()
        with self._turn_lock:
            owner = self._turn_cancel
            if expected is not None and owner is not expected:
                return
            self.telemetry.mark(owner, "interrupt_detected")
            owner.set()
            self._prefix = StablePrefix()
            if reason != "speech_confirmed":
                self._spec_cancel.set()
                self._speculative.reset()
            if reason != "speech_confirmed" and not reason.startswith("redirect:"):
                self._speech_time = None
            self._speech_barrier.set()
            if self.overlay:
                self.overlay.clear()
            if self.overlay and self._active_worker and reason != "speech_confirmed":
                tag = (
                    "已中断·鼠标" if "mouse" in reason
                    else "已中断·Esc" if "esc" in reason.lower()
                    else "已中断·语音" if ("stop" in reason or "redirect" in reason)
                    else "已中断"
                )
                self.overlay.status(tag)
            self._generation += 1
            if self.audio:
                self.audio.stop_tts()
        if self.remote:
            self.remote.cancel_active(owner)
        b_ms = self.router.abort_inflight(owner)
        v_ms = self.vision.abort_inflight(owner)
        self.broker.abort_prewarm()
        total_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"\n[L0 INTERRUPT | {reason}] abort={total_ms:.1f}ms (sse={b_ms:.1f}ms, gpu={v_ms:.1f}ms)",
            flush=True,
        )

    def submit_utterance(self, text: str, asr_ms: int = 0) -> None:
        ready = time.monotonic()
        clean = text.strip()
        if not clean or self._stop.is_set():
            return
        if self.gate.answer(clean):
            self._speech_time = self._hidden_generation = None
            self._speech_barrier.set()
            return
        if STOP_PARTIAL_RE.search(clean):
            self.trigger_interrupt("stop:input")
            return
        with self._turn_lock:
            pending_ts = [t for t in self._spec_threads if t.is_alive()]
            utterance_id = self._spec_utt_id
            owner = self._spec_cancel
        if pending_ts:
            # Never block the ASR consumer behind launch/URL verification. Reconcile
            # only after the actual result, so a slow successful launch isn't replayed.
            def reconcile():
                for pending in pending_ts:
                    while pending.is_alive():
                        if owner.is_set() or self._stop.is_set():
                            return
                        pending.join(.025)
                self._submit_final(clean, asr_ms, ready, utterance_id, owner)

            threading.Thread(target=reconcile, name="spec-final", daemon=True).start()
            return
        self._submit_final(clean, asr_ms, ready, utterance_id, None)

    def _submit_final(self, clean, asr_ms, ready, utterance_id, owner):
        with self._turn_lock:
            if utterance_id != self._spec_utt_id or self._stop.is_set() or owner and owner.is_set():
                return
            self._spec_utt_id += 1
            self._spec_threads.clear()
            remaining, spec_ops = self._speculative.consume_final(clean)
        if spec_ops:
            if not remaining:
                with self._turn_lock:
                    if self._spec_utt_id != utterance_id + 1:
                        return
                    self._speech_time = self._hidden_generation = None
                    self._speech_barrier.set()
                print(f"[SPECULATIVE-DONE] already executed mid-speech ({len(spec_ops)} op)", flush=True)
                return
            print(f"[SPECULATIVE-DEDUP] {len(spec_ops)} op(s) already ran mid-speech", flush=True)
            clean = remaining
        # Barge-in: cancel any currently running turn immediately before queuing new one
        if not self._turn_cancel.is_set() and self._active_worker is not None and self._active_worker.is_alive():
            self.trigger_interrupt("redirect:input")
        elif self.audio:
            self.audio.stop_tts()
        with self._turn_lock:
            if self._stop.is_set() or self._spec_utt_id != utterance_id + 1:
                return
            self._turn_cancel.set()
            if self.overlay:
                self.overlay.clear()
            self._turn_cancel = threading.Event()
            self._generation += 1
            if self._speech_time is not None:
                self.telemetry.mark(self._turn_cancel, "speech_start", self._speech_time)
            self.telemetry.mark(self._turn_cancel, "final_asr_ready", ready)
            self._speech_time = None
            self._prefix = StablePrefix()
            self._speech_barrier.set()
            self._input_q.put((clean, asr_ms, self._generation, self._turn_cancel))

    def _match_l1(self, text: str) -> Optional[Tuple[Dict[str, Any], str]]:
        for pat, op, ack in L1_SHORTCUTS:
            if pat.match(text):
                return op, ack
        return None

    def _status(self, text, owner=None):
        with self._turn_lock:
            if self.overlay and (owner is None or owner is self._turn_cancel and not owner.is_set()):
                self.overlay.status(text)

    def _foreground(self):
        return self.remote.snapshot()["focused"].get("id") if self.remote else get_foreground_info()[0]

    def _ask(self, summary):
        prompt = "等待确认 [y/确认 或 n/取消] " + summary
        print(prompt, flush=True)
        if self.overlay:
            self.overlay.confirmation(prompt[:480])

    def _point(self, op, prefix=""):
        frame = self.broker.get_latest_frame()
        w, h = frame.screen_w, frame.screen_h
        if self.remote and self.overlay:
            self.overlay.screen = (w, h)
        space = str(op.get("space", "pixel")).strip().lower()
        sx, sy = w, h
        if space == "logical":
            logical = self.broker.get_uia_snapshot().niri["output"]["logical"]
            sx, sy = logical["width"], logical["height"]
        elif space in ("norm1000", "0-1000", "0..1000", "normalized", "norm"):
            sx = sy = 1000
        elif space in ("0-1", "0..1", "relative", "rel"):
            sx = sy = 1
        elif space in ("percent", "pct", "0-100", "100"):
            sx = sy = 100
        coord = op.get(prefix + "coordinate") or op.get(prefix + "point")
        raw_x = op[prefix + "x"] if (prefix + "x") in op else coord[0]
        raw_y = op[prefix + "y"] if (prefix + "y") in op else coord[1]
        return (max(0, min(w-1, round(float(raw_x)*w/sx))),
                max(0, min(h-1, round(float(raw_y)*h/sy))))

    def _dispatch(self, op, gen, cancel, goal=""):
        # The guard stays held through releases and remote cancellation. L0
        # signals the event independently, even when this lock is contended.
        with self._action_lock:
            while not self._speech_barrier.wait(.02):
                if cancel.is_set() or self._stop.is_set() or gen != self._generation:
                    raise HumanOverrideError("superseded")
            if cancel.is_set() or gen != self._generation:
                raise HumanOverrideError("superseded")
            if "capture_seq" in op:
                frame = self.broker.get_latest_frame()
                frame_drifted = (
                    "frame_id" in op
                    and frame.frame_id != op["frame_id"]
                    and (frame.dirty_ratio >= 0.18 or abs(frame.frame_id - op["frame_id"]) > 6)
                )
                if (not frame.jpeg_b64 or frame.capture_seq < op["capture_seq"]
                        or frame.hwnd != op.get("foreground_id")
                        or frame_drifted):
                    return False, "stale_grounding"
            try:
                kind = op.get("op", "")
                if self.execute and not self.auto_confirm and classify(op, goal) in ("high", "critical"):
                    hwnd = self.gate.request(gen, op, self._foreground,
                                             lambda: gen == self._generation and not cancel.is_set()
                                             and not self._stop.is_set(), self._ask, goal)
                    if not hwnd:
                        return False, "confirmation_rejected"
                    op = dict(op, foreground_id=hwnd)
                self._status("正在操作", cancel)
                point = None
                has_pt = ("x" in op and "y" in op) or isinstance(op.get("coordinate") or op.get("point"), (list, tuple))
                if self.overlay and has_pt and kind in (
                        "click", "double_click", "right_click", "drag", "move"):
                    point = self._point(op)
                    if kind == "drag":
                        self.overlay.drag_path(*point, *self._point(op, "end_"))
                    elif kind != "move":
                        self.overlay.target_ring(*point)
                    if self.remote and hasattr(self.overlay, "virtual_cursor"):
                        self.overlay.virtual_cursor(*point, "click" if kind != "move" else "move", "SkyDive")
                elif self.remote and self.overlay and hasattr(self.overlay, "virtual_key"):
                    if kind == "key" and op.get("key"):
                        self.overlay.virtual_key(str(op["key"]).capitalize())
                    elif kind == "hotkey" and op.get("keys"):
                        ks = op["keys"].split("+") if isinstance(op["keys"], str) else op["keys"]
                        self.overlay.virtual_key("+".join(str(k).upper() if len(str(k)) == 1 else str(k).capitalize() for k in ks))
                    elif kind == "type" and op.get("text"):
                        self.overlay.virtual_key(f"输入: {str(op['text'])[:16]}")
                if kind != "wait":
                    self.telemetry.mark(cancel, "first_action")
                track_mouse = (not self.remote and self.execute and kind != "wait")
                if track_mouse:
                    self.executor.reset_tracking()
                    self._tracking = cancel
                else:
                    self.executor.clear_tracking()
                try:
                    result = self.executor.execute_op(op, cancel)
                finally:
                    if track_mouse and self._tracking is cancel:
                        self._tracking = None
                    self.executor.clear_tracking()
                if point and kind != "drag" and result[0] and not cancel.is_set():
                    self.overlay.click_pulse(*point)
                return result
            except (OSError, ValueError, KeyError, TypeError, OverflowError, subprocess.SubprocessError) as exc:
                return False, type(exc).__name__

    def _verify_browser_url(self, expected_netloc: str, cancel_event: Optional[threading.Event] = None) -> Tuple[bool, str]:
        if not self.browser.enabled or not expected_netloc:
            return False, "browser_bridge_disabled"
        target = (urlsplit("//" + expected_netloc).hostname or "").removeprefix("www.")
        deadline = time.monotonic() + 1.2
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                raise HumanOverrideError("voice_or_user_interrupt")
            hwnd, _, exe = get_foreground_info()
            if hwnd and exe.lower() in BROWSER_EXES:
                snap = self.browser.get_snapshot(force=True, preferred_hwnd=hwnd, timeout_s=.15)
                parsed = urlsplit(snap.url if "://" in snap.url else "//" + snap.url)
                if (target and snap.hwnd == hwnd and (parsed.hostname or "").removeprefix("www.") == target
                        and self._foreground() == hwnd):
                    return True, "url_verified"
            if cancel_event is None:
                time.sleep(.06)
            else:
                cancel_event.wait(.06)
        return False, "url_unverified"

    def _named_control(self, goal, frame):
        """Resolve only an unambiguous, current, verbatim control name."""
        if self.remote or not frame.hwnd or not frame.jpeg_b64:
            return None
        match = re.fullmatch(r'(?:click\s+|点击|点一下)\s*["“]?([^"”]+?)["”]?[。.！!]?', goal.strip(), re.I)
        if not match:
            return None
        snap = self.broker.get_uia_snapshot()
        if snap.hwnd != frame.hwnd or time.monotonic() - snap.captured_at > .65:
            return None
        matches = [c for c in snap.controls if c.role not in ("Txt", "Edit")
                   and c.name.casefold() == match[1].strip().casefold()]
        if len(matches) != 1:
            return None
        c = matches[0]
        if not (0 <= c.cx < frame.screen_w and 0 <= c.cy < frame.screen_h):
            return None
        return dict(op="click", x=c.cx, y=c.cy, space="pixel", screen=[frame.screen_w, frame.screen_h],
                    foreground_id=frame.hwnd, frame_id=frame.frame_id, capture_seq=frame.capture_seq)

    def _ground_once_more(self, goal, gen, cancel, request):
        self._status("正在看屏", cancel)
        latest = self.broker.get_latest_frame()
        fg_now = self._foreground()
        # Ensure grounding uses a freshly painted frame of the current foreground window
        # (prevents clicking stale coordinates right after focus_app/open_url).
        if latest.captured_at > 0 and (
            (fg_now and latest.hwnd and latest.hwnd != fg_now)
            or (time.monotonic() - latest.captured_at) > 0.18
        ):
            fresh0 = self.broker.fresh_frame(cancel)
            if fresh0 is None or fg_now and fresh0.hwnd != fg_now:
                return None, False, "stale_grounding"
            latest = fresh0
        initial = latest.hwnd
        exact = self._named_control(goal, latest) if fg_now == initial else None
        if exact:
            ok, detail = self._dispatch(exact, gen, cancel, request+" "+goal)
            return exact, ok, detail
        for attempt in range(2):
            if cancel.is_set() or gen != self._generation:
                break
            if attempt:
                fresh = self.broker.fresh_frame(cancel)
                if not fresh or initial and fresh.hwnd != initial:
                    break
            action, meta = self.vision.ground_action(goal, cancel)
            if not action and "terminate(" in str(meta.get("raw", "")):
                return None, False, "target_not_visible"
            if not action:
                continue
            ok, detail = self._dispatch(action, gen, cancel, request+" "+goal)
            if ok or detail not in ("foreground_changed", "stale_grounding", "foreground_mismatch"):
                return action, ok, detail
        return None, False, "grounding unavailable"

    def _observe(self, question, cancel, action=None, allow_vision_handoff=False):
        self.broker.request_uia_refresh()
        self.browser.invalidate()
        self._status("正在看屏", cancel)
        point = self._point(action) if action and "x" in action and "y" in action else (None, None)
        frame = self.broker.wait_for_roi_change(*point, cancel=cancel)
        if frame is None or cancel.is_set():
            return {"status": "CAPTURE_FAILED"}
        fast_smart_vision = bool(
            self.router.fast
            and getattr(self.router.fast, "vision_enabled", False)
            and self.router.fast.reasoning_effort.lower() not in ("", "none", "off")
        )
        next_tier = (
            self.router.fast
            if (self.router.mode == "fast" or (self.router.mode == "auto" and fast_smart_vision))
            else (self.router.deep or self.router.fast)
        )
        next_tier_has_vision = bool(next_tier and getattr(next_tier, "vision_enabled", False))
        if self.router.mode == "auto" and self.router.deep:
            next_tier_has_vision &= self.router.deep.vision_enabled
        if allow_vision_handoff and next_tier_has_vision and frame.jpeg_b64:
            fg_hwnd, fg_title, fg_exe = (frame.hwnd, "", "") if self.remote else get_foreground_info()
            return {
                "status": "FRESH_FRAME_READY",
                "question": question[:160],
                "hwnd": frame.hwnd or fg_hwnd,
                "window": fg_title[:80],
                "app": fg_exe[:40],
                "_fresh_frame": frame,
            }
        dom = self._browser_context(self.broker.get_uia_snapshot())
        dom_hint = dom.to_compact_text(max_controls=24, max_text_chars=700)
        desc = ""
        for tier in (next_tier, self.router.fast, self.router.deep):
            if tier and tier.vision_enabled and frame.jpeg_b64:
                desc, _ = tier.describe_image(question, frame.jpeg_b64, cancel, dom_hint=dom_hint)
                break
        if not desc and not cancel.is_set():
            desc, _ = self.vision.describe_screen(question, cancel)
        return {"status": "ok" if desc else "DESCRIPTION_FAILED", "visual": desc[:800]}

    def _vision_loop(self, op, text, gen, cancel):
        goal = str(op.get("goal") or text)
        keys = op.get("allowed_keys")
        if not keys and any(k in goal.lower() for k in ("2048", "arrow key", "snake", "tetris")):
            keys = ["up", "down", "left", "right"]
        moves, blocked = [], set()
        unchanged = 0

        def outcome(status, detail=""):
            return {"status": status, "moves": moves[-5:], "detail": detail[:240]}

        for _ in range(max(1, min(150, int(op.get("max_steps", 60))))):
            if cancel.is_set() or gen != self._generation:
                return outcome("cancelled")
            before = self.broker.get_latest_frame()
            choices = ([k for k in keys if k not in blocked] or keys) if keys else None
            instruction = goal + (f"\nRecent moves: {moves[-5:]}" if moves else "")
            self._status("正在看屏", cancel)
            action, meta = self.vision.ground_action(instruction, cancel, allowed_keys=choices)
            if cancel.is_set() or gen != self._generation:
                return outcome("cancelled")
            raw = str(meta.get("raw") or "").lower()
            if not action and ("terminate(" in raw or "<|sleep|>" in raw):
                return outcome("completed")
            if not action:
                unchanged += 1
                cancel.wait(.06)
            else:
                try:
                    ok, detail = self._dispatch(action, gen, cancel, text+" "+goal)
                except HumanOverrideError:
                    if cancel.is_set() or gen != self._generation:
                        return outcome("cancelled")
                    raise
                moves.append(detail[:100])
                if not ok:
                    return outcome("execution_failed", detail)
                after = self.broker.wait_for_roi_change(before=before, cancel=cancel)
                if cancel.is_set():
                    return outcome("cancelled")
                if after is None:
                    return outcome("execution_failed", "no fresh frame")
                if before.jpeg_b64 == after.jpeg_b64:
                    unchanged += 1
                    if action.get("op") == "key":
                        blocked.add(action.get("key"))
                else:
                    unchanged = 0
                    blocked.clear()
            if cancel.is_set() or gen != self._generation:
                return outcome("cancelled")
            if unchanged >= 4:
                result = outcome("stuck")
                result["diagnosis"] = self._observe("Why have the last four actions had no effect?", cancel)
                return result
        return outcome("step_limit")

    def _subtitle(self, event, gen, cancel):
        with self._turn_lock:
            if (self.overlay and not cancel.is_set() and gen == self._generation
                    and gen != self._hidden_generation and not self._stop.is_set()):
                self.telemetry.mark(cancel, "first_subtitle")
                self.overlay.update(event)

    def _speech_start(self):
        self._speech_barrier.clear()
        with self._turn_lock:
            self._speech_barrier.clear()
            self._speech_time = time.monotonic()
            self._prefix = StablePrefix()
            self._spec_cancel.set()
            self._spec_utt_id += 1
            self._speculative.reset()
            self._spec_cancel = threading.Event()
            self._spec_threads.clear()
            self._hidden_generation = self._generation
        if not self.gate.pending:
            self._status("正在听")

    def _confirm_speech(self):
        if self.gate.pending:
            return
        with self._turn_lock:
            owner = self._turn_cancel
            if self._speech_barrier.is_set():
                return
        self.trigger_interrupt("speech_confirmed", owner)
        self._status("正在识别")

    def _reject_noise(self):
        with self._turn_lock:
            if not self.gate.pending:
                self._status("")
            self._spec_cancel.set()
            self._spec_utt_id += 1
            self._speculative.reset()
            self._spec_threads.clear()
            self._hidden_generation = self._speech_time = None
            self._speech_barrier.set()

    def _asr_error(self, msg: str):
        with self._turn_lock:
            if not self.gate.pending:
                self._status("语音服务异常")
            self._spec_cancel.set()
            self._spec_utt_id += 1
            self._speculative.reset()
            self._spec_threads.clear()
            self._hidden_generation = self._speech_time = None
            self._speech_barrier.set()

    def _run_speculative_op(self, op: Dict[str, Any], ack: str, phrase: str, ms: int, spec_cancel: threading.Event, utt_id: int) -> None:
        if not self.remote:
            physical_thread()
        with self._action_lock:
            if spec_cancel.is_set() or self._stop.is_set() or utt_id != self._spec_utt_id:
                return
            try:
                self._status("边听边做")
                self.executor.clear_tracking()
                ok, detail = self.executor.execute_op(op, spec_cancel, bypass_gate=True)
                if spec_cancel.is_set() or utt_id != self._spec_utt_id:
                    return
                with self._turn_lock:
                    if utt_id == self._spec_utt_id:
                        self._speculative.mark_result(op, ack, bool(ok))
                self.broker.request_uia_refresh()
                self.browser.invalidate()
                print(f"\n[L1-SPECULATIVE mid-speech ~{ms}ms] '{phrase}' -> ok={ok} {detail}", flush=True)
                if ok and ack and self.overlay and not spec_cancel.is_set():
                    self.overlay.update(SayStreamEvent.from_op({"text": ack}))
                self._remember_local(phrase, ok, detail, spec_cancel, op=op)
            except HumanOverrideError:
                pass
            except Exception as exc:
                print(f"\n[L1-SPECULATIVE error] {exc}", flush=True)

    def _partial(self, text, ms):
        if not self.gate.pending:
            self._status("正在识别")
        print(f"\r[ASR ~{ms}ms] {len(text)} chars   ", end="", flush=True)
        spec_hit = None
        spec_cancel = None
        utt_id = 0
        with self._turn_lock:
            if self._speech_time is not None and self._prefix.feed(text):
                self.broker.prepare_context()
            if not self.gate.pending and not self._stop.is_set():
                spec_hit = self._speculative.feed_partial(text)
                spec_cancel = self._spec_cancel
                utt_id = self._spec_utt_id
        if spec_hit is not None and spec_cancel is not None and not spec_cancel.is_set():
            op, ack, phrase = spec_hit
            t = threading.Thread(
                target=self._run_speculative_op,
                args=(op, ack, phrase, ms, spec_cancel, utt_id),
                name="speculative-l1",
                daemon=True,
            )
            with self._turn_lock:
                if utt_id == self._spec_utt_id:
                    self._spec_threads.append(t)
            t.start()

    def _stream_say(self, event, gen, cancel):
        if cancel.is_set() or gen != self._generation:
            return
        clauses = self._clauses.feed(gen, event)
        if event.aborted:
            with self._turn_lock:
                if gen == self._generation and not cancel.is_set():
                    if self.overlay:
                        self.overlay.update(event)
                    if self.audio:
                        self.audio.stop_tts()
            return
        self._subtitle(event, gen, cancel)
        for clause in clauses:
            self._speak(clause, gen, cancel)

    def _start_cue(self, owner):
        if not (self.overlay or self.use_tts and self.audio):
            return

        def show():
            with self._turn_lock:
                if (not self._cue or self._cue[0] is not owner or owner.is_set()
                        or owner is not self._turn_cancel or not self._speech_barrier.is_set()):
                    return
                self._cue = owner, timer, True
                if self.overlay:
                    self.overlay.update(SayStreamEvent.from_op({"text": "好，我看看…"}))
                else:
                    self.audio.on_play = None
                    self.audio.speak_async("好，我看看")

        timer = threading.Timer(.3, show)
        timer.daemon = True
        with self._turn_lock:
            if owner.is_set():
                return
            self._cue = owner, timer, False
        timer.start()

    def _end_cue(self, owner):
        with self._turn_lock:
            if self._cue and self._cue[0] is owner:
                _, timer, shown = self._cue
                self._cue = None
                timer.cancel()
                if shown and owner is self._turn_cancel:
                    if self.overlay:
                        self.overlay.clear()
                    elif self.audio:
                        self.audio.stop_tts()

    def _compress(self, screen=""):
        with self._turn_lock:
            if not self.memory:
                return
            if self.planner:
                with self.planner.history_lock:
                    history = list(self.planner.history)
            else:
                history = self._offline_history
            if history:
                self.memory.schedule(history, screen)

    def _remember_local(self, text, ok, detail, cancel, op=None):
        with self._turn_lock:
            if not self.memory or cancel.is_set():
                return
            entry = {
                "action": op or {"op": "local_shortcut"},
                "result": {"status": "ok" if ok else "EXECUTION_FAILED", "detail": str(detail)[:200]},
            }
            if self.planner:
                self.planner.commit(text, [entry])
            else:
                self._offline_history.extend([dict(role="user", content=text[:200]),
                                              dict(role="assistant", content=json.dumps(entry, ensure_ascii=False)[:240])])
                del self._offline_history[:-8]
            self._compress()

    def _command(self, text):
        parts = text.lower().split()
        if parts in (["/memory"], ["/memory", "clear"]):
            if len(parts) == 2:
                with self._turn_lock:
                    self._offline_history.clear()
                    if self.planner:
                        with self.planner.history_lock:
                            self.planner.history.clear()
                    if self.memory:
                        self.memory.clear()
            print(self.memory.context() if self.memory else "[MEMORY_BRIEF] empty", flush=True)
        elif parts[:1] == ["/brain"]:
            if len(parts) == 2 and parts[1] in ("auto", "fast", "deep"):
                self.router.mode = parts[1]
            print(f"[Brain] {self.router.mode} (/brain auto|fast|deep)", flush=True)
        elif parts == ["/budget"]:
            print(self.router.budget(), flush=True)
        else:
            return False
        return True

    def _browser_context(self, snap):
        if self.remote or snap.process_name.lower() not in BROWSER_EXES or not snap.hwnd:
            return BrowserDomSnapshot()
        return self.browser.get_snapshot(preferred_hwnd=snap.hwnd, timeout_s=.075)

    def _plan_turn(self, text, gen, cancel):
        prompt = text
        turn_records = []
        last_sent_frame_id = None
        last_sent_jpeg = None
        chat = bool(PURE_CHAT_RE.match(text.strip()))
        # Explicit launch/keyboard instructions need no image until the first observation.
        navigation = re.match(r"^(?:请|帮我|麻烦|先|你|\s)*(?:打开|启动|切到|切换到|按下|输入|open |launch |press |type )", text, re.I)
        need_image = self.remote or not (chat or navigation)
        force_image_next = True
        pending_fresh_frame = None
        promise_recovered = False
        empty_recovered = False
        last_action_state = None
        repeat_no_progress = 0
        multistep_continued = False
        max_rounds = 8

        try:
            for round_no in range(1, max_rounds + 1):
                if cancel.is_set() or gen != self._generation:
                    return
                snap = self.broker.get_uia_snapshot()
                latest_frame = pending_fresh_frame or self.broker.get_latest_frame()
                aligned = self.remote or not latest_frame.hwnd or latest_frame.hwnd == snap.hwnd
                use_context = aligned and not chat and (round_no > 1 or need_image)
                context = snap.to_compact_text() if use_context else ""
                dom_snap = self._browser_context(snap) if use_context else BrowserDomSnapshot()
                dom_txt = dom_snap.to_compact_text(max_controls=20, max_text_chars=320)
                if dom_txt:
                    context += "\n" + dom_txt
                live = self.broker.live
                if aligned and live.visual_summary and live.foreground_id == snap.hwnd:
                    context += "\n[SCREEN] " + live.visual_summary
                if self.remote:
                    context += "\nNative ops: focus_workspace(workspace), focus_window(window_id), move_window_to_workspace(workspace,window_id)"
                if self.memory:
                    context += "\n" + self.memory.context(text, snap.process_name)
                records = []
                observation = None
                simulated_stop = False
                no_progress_stop = False
                kwargs = {}
                if self.overlay or self.audio:
                    kwargs["on_say_stream"] = lambda event: self._stream_say(event, gen, cancel)
                pending_fresh_frame = None
                has_vision_brain = bool(
                    (self.router.fast and getattr(self.router.fast, "vision_enabled", False))
                    or (self.router.deep and getattr(self.router.deep, "vision_enabled", False))
                )
                if has_vision_brain and (round_no > 1 or need_image):
                    if latest_frame.jpeg_b64 and (force_image_next or latest_frame.frame_id != last_sent_frame_id
                                                  or latest_frame.jpeg_b64 != last_sent_jpeg):
                        last_sent_jpeg = latest_frame.jpeg_b64
                        kwargs["image_b64"] = latest_frame.jpeg_b64
                        last_sent_frame_id = latest_frame.frame_id
                        force_image_next = False
                state_key = (snap.hwnd, latest_frame.frame_id, dom_snap.url)
                stream = self.router.stream_plan(prompt, context, cancel, round_no, **kwargs)
                try:
                    for op, _ms in stream:
                        if cancel.is_set() or gen != self._generation:
                            return
                        kind = str(op.get("op", "")).lower()
                        result = {"status": "ok"}
                        if kind == "say":
                            self._status("", cancel)
                            msg = str(op.get("text") or "").strip()
                            print(f"[L2 SAY] {len(msg)} chars", flush=True)
                        elif kind == "check_screen":
                            obs_res = self._observe(
                                str(op.get("question") or "Describe the screen"),
                                cancel,
                                allow_vision_handoff=True,
                            )
                            pending_fresh_frame = obs_res.pop("_fresh_frame", None)
                            if pending_fresh_frame is not None:
                                force_image_next = True
                            result = obs_res
                            observation = {"event": "SCREEN_CHECK_RESULT", **result}
                        elif kind == "vision_act":
                            goal = str(op.get("goal") or text)
                            changed = any(r["action"].get("op") not in ("say", "wait") for r in records)
                            if changed and self.broker.wait_for_roi_change(before=latest_frame, cancel=cancel) is None:
                                action, ok, detail = None, False, "stale_grounding"
                            else:
                                action, ok, detail = self._ground_once_more(goal, gen, cancel, text)
                            if not action:
                                result = {"status": "GROUNDING_FAILED", "error": detail}
                            elif not ok:
                                result = {"status": "EXECUTION_FAILED", "detail": detail}
                            else:
                                force_image_next = True
                                audit = self._observe(f"Did {detail} achieve {goal}?", cancel, action,
                                                      allow_vision_handoff=True)
                                pending_fresh_frame = audit.pop("_fresh_frame", None)
                                result = {"status": "POST_CLICK_AUDIT", "executed": detail, "audit": audit}
                            observation = {"event": "vision_act", **result}
                        elif kind == "vision_loop":
                            result = self._vision_loop(op, text, gen, cancel)
                            force_image_next = True
                            if result["status"] != "completed":
                                observation = {"event": "vision_loop", **result}
                        else:
                            act_sig = json.dumps(op, sort_keys=True, ensure_ascii=False)
                            if kind != "wait":
                                # Compare ONLY against previous round's state so intra-batch
                                # consecutive identical actions (e.g. scroll->scroll, key->key) never false-stop.
                                if round_no > 1 and last_action_state == (act_sig, state_key):
                                    repeat_no_progress += 1
                                    if repeat_no_progress >= 1:
                                        result = {"status": "NO_PROGRESS_STOPPED", "detail": "repeated_identical_action_on_unchanged_screen"}
                                        print(f"[Turn #{gen} stopped] Repeated action produced no screen change", flush=True)
                                        self._subtitle(SayStreamEvent.from_op({"text": "页面无变化，已停止重复尝试"}), gen, cancel)
                                        no_progress_stop = True
                                        records.append({
                                            "action": {k: (v[:160] if isinstance(v, str) else v) for k, v in op.items()},
                                            "result": {k: str(v)[:240] for k, v in result.items()},
                                        })
                                        break
                                else:
                                    repeat_no_progress = 0
                            if (not self.remote and kind in ("click", "double_click", "right_click")
                                    and latest_frame.hwnd and latest_frame.jpeg_b64):
                                # Bind copied UIA/DOM centers to the same foreground and frame.
                                centers = {(c.cx, c.cy) for c in snap.controls} if use_context else set()
                                centers.update((x, y) for _, _, x, y in dom_snap.controls)
                                if (op.get("space", "pixel") not in ("pixel", "pixels", "px")
                                        or (op.get("x"), op.get("y")) not in centers
                                        or any(r["action"].get("op") not in ("say", "wait") for r in records)):
                                    ok, detail = False, "unverified_target_use_vision_act"
                                else:
                                    bound = dict(op, foreground_id=latest_frame.hwnd, frame_id=latest_frame.frame_id,
                                                 capture_seq=latest_frame.capture_seq,
                                                 screen=[latest_frame.screen_w, latest_frame.screen_h])
                                    ok, detail = self._dispatch(bound, gen, cancel, text)
                            else:
                                ok, detail = self._dispatch(op, gen, cancel, text)
                            if (not ok and kind == "focus_app" and op.get("launch_if_missing", True)
                                    and detail in ("foreground_mismatch", "focus_failed", "remote HTTP 400: focus_failed")):
                                ok, detail = self._dispatch(op, gen, cancel, text)
                            if kind != "wait":
                                last_action_state = (act_sig, state_key)
                            if not self.execute and str(detail).startswith("SIMULATED:"):
                                result = {"status": "SIMULATED", "detail": detail}
                                simulated_stop = True
                            else:
                                result = {"status": "ok" if ok else "EXECUTION_FAILED", "detail": detail}
                            self.broker.request_uia_refresh()
                            self.browser.invalidate()
                            if not ok and not simulated_stop:
                                if detail == "blocked:target_elevated_uipi":
                                    self._subtitle(SayStreamEvent.from_op({"text": "目标窗口需管理员权限，请加 -Admin 启动"}), gen, cancel)
                                observation = {"event": kind, **result}
                        print(f"[PDC {kind}] {result.get('status')}", flush=True)
                        records.append({
                            "action": {
                                k: (v[:160] if isinstance(v, str) else v)
                                for k, v in op.items()
                            },
                            "result": {k: str(v)[:240] for k, v in result.items()},
                        })
                        if simulated_stop or observation is not None:
                            break
                finally:
                    close = getattr(stream, "close", None)
                    if close:
                        close()
                    if records:
                        turn_records.extend(records)
                        with self._turn_lock:
                            if not cancel.is_set() and gen == self._generation:
                                if round_no == 1 or not self.planner.history:
                                    self.planner.commit(text, records)
                                else:
                                    with self.planner.history_lock:
                                        if self.planner.history and self.planner.history[-1].get("role") == "assistant":
                                            prev_txt = self.planner.history[-1]["content"]
                                            extra = "\n".join(json.dumps(entry, ensure_ascii=False) for entry in records[-12:])
                                            self.planner.history[-1]["content"] = (prev_txt + "\n" + extra).strip()
                                        else:
                                            self.planner.history.extend([
                                                {"role": "user", "content": text[:1600]},
                                                {"role": "assistant", "content": "\n".join(json.dumps(entry, ensure_ascii=False) for entry in records[-12:])},
                                            ])
                                        from engine_v2.memory_engine import bound_history as _bh
                                        _bh(self.planner.history)
                if simulated_stop or no_progress_stop:
                    return
                if observation is None:
                    parse_failed = any(
                        getattr(p, "last_parse_failed", False)
                        for p in (self.router.fast, self.router.deep) if p is not None
                    )
                    if not records and (round_no == 1 or parse_failed):
                        if not empty_recovered:
                            empty_recovered = True
                            observation = {
                                "event": "EMPTY_OUTPUT_RECOVERY",
                                "detail": "Previous output yielded no valid JSON op. Emit valid NDJSON op(s) or explain clearly via say().",
                            }
                        else:
                            print(f"[Turn #{gen} failed] Planner emitted no valid operations.", flush=True)
                            self._subtitle(SayStreamEvent.from_op({"text": "指令解析失败，请再说一次"}), gen, cancel)
                            return
                    elif (not promise_recovered and records
                          and all(r["action"].get("op") == "say" for r in records)):
                        spoken = " ".join(str(r["action"].get("text") or "") for r in records)
                        if ACTION_PROMISE_RE.search(spoken) or (
                            round_no == 1
                            and USER_ACTION_INTENT_RE.search(text)
                            and not ACTION_REFUSAL_RE.search(spoken)
                        ):
                            promise_recovered = True
                            observation = {
                                "event": "PROMISED_ACTION_MISSING",
                                "detail": "You promised an action in say() without emitting any executable op. Emit ONLY the executable JSON op(s) NOW.",
                            }
                    elif (not multistep_continued and round_no == 1 and records
                          and MULTISTEP_FOLLOWUP_RE.search(text)):
                        non_say_ops = [r["action"].get("op") for r in records if r["action"].get("op") != "say"]
                        if non_say_ops and all(k in ("focus_app", "launch", "open_url", "wait") for k in non_say_ops):
                            multistep_continued = True
                            obs_res = self._observe(
                                "Inspect the newly opened window and continue the remaining steps of the user's request.",
                                cancel,
                                allow_vision_handoff=True,
                            )
                            pending_fresh_frame = obs_res.pop("_fresh_frame", None)
                            if pending_fresh_frame is not None:
                                force_image_next = True
                            observation = {
                                "event": "CONTINUE_MULTISTEP",
                                "detail": "Navigation step succeeded. Now complete the remaining part of the user's request.",
                                **obs_res,
                            }
                if observation is None:
                    return
                if round_no == max_rounds:
                    print(f"[Turn #{gen} exhausted] Reached {max_rounds} rounds without completion.", flush=True)
                    self._subtitle(SayStreamEvent.from_op({"text": "多步操作未完成，已停止"}), gen, cancel)
                    return
                prompt = (f"[OBSERVATION] {json.dumps(observation, ensure_ascii=False)}\n"
                          f"Original request: {text}\nUse the result to decide the next step. "
                          "Do not assume success or repeat a failed prerequisite blindly.")
        finally:
            if turn_records and not cancel.is_set():
                self._compress(self.broker.live.visual_summary)

    def _speak(self, msg, gen, cancel):
        with self._turn_lock:
            if (self.audio and msg and gen == self._generation and not cancel.is_set()
                    and self._speech_barrier.is_set() and gen != self._hidden_generation):
                self.audio.on_play = lambda: self.telemetry.mark(cancel, "first_tts_audio")
                self.audio.speak_async(msg)

    def _run_turn(self, text, asr_ms, gen, cancel):
        if not self.remote:
            physical_thread()
        try:
            with self._action_lock:
                if cancel.is_set() or gen != self._generation:
                    return
            shortcut = self._match_l1(text)
            if not shortcut and not self.remote and re.match(r"^(?:click\s+|点击|点一下)", text, re.I):
                frame = self.broker.get_latest_frame()
                if time.monotonic() - frame.captured_at < .25 and frame.hwnd == self._foreground():
                    exact = self._named_control(text, frame)
                    if exact:
                        shortcut = exact, ""
            if shortcut:
                op, ack = shortcut
                ok, detail = self._dispatch(op, gen, cancel, text)
                self._remember_local(text, ok, detail, cancel, op=op)
                print(f"[L1 asr={asr_ms}ms] ok={ok} {detail}", flush=True)
                if ok and ack:
                    self._subtitle(SayStreamEvent.from_op({"text": ack}), gen, cancel)
                    self._speak(ack, gen, cancel)
                self.broker.request_uia_refresh()
            elif self.planner:
                # Keep background summaries out of slot 0 between actions as well.
                with self.broker.live_vision():
                    self._plan_turn(text, gen, cancel)
            else:
                action, ok, detail = self._ground_once_more(text, gen, cancel, text)
                self._remember_local(text, ok, detail, cancel, op=action)
                print("[L3]", ok, detail, flush=True)
        except HumanOverrideError as exc:
            if not cancel.is_set():
                self.trigger_interrupt(str(exc), cancel)
        except Exception as exc:
            if not cancel.is_set():
                print(f"[Turn #{gen} error] {type(exc).__name__}", flush=True)
                self._subtitle(SayStreamEvent.from_op({"text": "执行出错，请看终端日志"}), gen, cancel)

        finally:
            if self._tracking is cancel:
                self._tracking = None
            self._status("", cancel)

    def _dispatcher_loop(self) -> None:
        while not self._stop.is_set():
            try:
                text, asr_ms, gen, cancel = self._input_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if cancel.is_set():
                continue
            t = threading.Thread(target=self._run_turn, args=(text, asr_ms, gen, cancel), daemon=True)
            self._active_worker = t
            t.start()

    def _esc_watcher_loop(self) -> None:
        while not self._stop.is_set():
            owner = self._turn_cancel
            if self._active_worker and self._active_worker.is_alive() and not owner.is_set():
                try:
                    if self._tracking is owner and not self.remote:
                        self.executor.check_interrupt(owner)
                    elif self.executor.is_escape_pressed():
                        raise HumanOverrideError("physical_esc")
                except HumanOverrideError as exc:
                    self.trigger_interrupt(str(exc), owner)
            self._stop.wait(.001)

    def _lines(self):
        if not self.remote or not sys.stdin.isatty() or os.name != "nt":
            yield from sys.stdin
            return
        # Read only our console. Barge in on the first character, even before Enter.
        import msvcrt
        buf = []
        while True:
            c = msvcrt.getwch()
            if c in ("\x00", "\xe0"):
                msvcrt.getwch()
            elif c == "\x1a":
                return
            elif c == "\r":
                print(flush=True)
                yield "".join(buf)
                buf.clear()
            elif c == "\b" and buf:
                buf.pop()
                print("\b \b", end="", flush=True)
            elif c.isprintable():
                if not buf:
                    if not self.gate.pending and c != "/" and (self.audio or self.overlay or self._active_worker):
                        self.trigger_interrupt("terminal_input")
                buf.append(c)
                print(c, end="", flush=True)

    def run(self, audio_url: str) -> None:
        init_state = None
        if self.remote:
            # Fail before enabling commands on auth, geometry or capture errors.
            health = self.remote.health()
            init_state = self.remote.snapshot()
            self.remote.frame()
        if self.use_overlay:
            if self.remote:
                if (health or {}).get("overlay", {}).get("available"):
                    out = (init_state or {}).get("output") or {}
                    scr = (out["width"], out["height"]) if out.get("width") and out.get("height") else None
                    self.overlay = self.remote.start_overlay(screen=scr)
                else:
                    print("[Niri] Optional subtitle helper unavailable", flush=True)
            elif os.name == "nt":
                self.overlay = ScreenOverlay(sticky_subtitles=True)
                self.overlay.start()
                self.executor.on_cursor = self.overlay.virtual_cursor
                self.executor.on_key = self.overlay.virtual_key
        self.memory = MemoryEngine(
            ROOT_DIR / "memory" / "long_term.db",
            self.router.deep.summarize if self.router.deep else None,
            delay=1.5,
            busy=lambda: self._active_worker is not None and self._active_worker.is_alive(),
            min_llm_interval_s=12.0,
        )
        self.broker.start()
        # Wait briefly for initial frame + UIA snapshot
        time.sleep(0.35)

        if self.use_mic or self.use_tts:
            self.audio = StreamingAudioBridge(
                audio_url=audio_url,
                on_speech_start=self._speech_start,
                on_partial=self._partial,
                on_confirmed=self._confirm_speech,
                on_noise=self._reject_noise,
                on_asr_error=self._asr_error,
                on_emergency_stop=lambda txt, ms: self.trigger_interrupt(f"partial_stop({ms}ms):'{txt}'"),
                on_final=lambda txt, ms: (
                    print(f"\n[USER {ms}ms] {len(txt)} chars", flush=True),
                    self.submit_utterance(txt, ms),
                ),
                enable_tts=self.use_tts,
                rms_threshold=0.018,
                silence_ms=270,
                partial_interval_ms=180,
            )
            self.audio.start(mic=self.use_mic)

        threading.Thread(target=self._dispatcher_loop, name="dispatcher", daemon=True).start()
        threading.Thread(target=self._esc_watcher_loop, name="esc-watch", daemon=True).start()

        f0 = self.broker.get_latest_frame()
        u0 = self.broker.get_uia_snapshot()
        print(
            f"[SkyDive-v2] Ready | execute={self.execute} | mic={self.use_mic} | tts={self.use_tts} "
            f"| brain={(self.planner.model + ('(' + self.planner.reasoning_effort + ')' if self.planner.reasoning_effort else '')) if self.planner else 'off'} "
            f"| cap={f0.capture_ms:.1f}ms diff={f0.diff_ms:.2f}ms | uia={len(u0.controls)} ctrls ({u0.elapsed_ms}ms)",
            flush=True,
        )
        if self.remote:
            print("[SkyDive-v2] Target Niri | local Esc, voice stop or terminal input interrupt. Type quit to exit.", flush=True)
        else:
            print("[SkyDive-v2] Speak or type anytime (partial stop-words, Esc, or >40px mouse move abort in <5ms). Type 'quit' to exit.", flush=True)

        try:
            for line in self._lines():
                txt = line.strip()
                if not txt:
                    continue
                if txt.lower() in ("quit", "exit"):
                    break
                if self._command(txt):
                    continue
                if txt.lower() == "/stats":
                    print(self.telemetry.snapshot(), flush=True)
                    f = self.broker.get_latest_frame()
                    u = self.broker.get_uia_snapshot()
                    print(
                        f"[STATS] frame={f.frame_id} cap={f.capture_ms:.1f}ms diff={f.diff_ms:.2f}ms "
                        f"static_skips={self.broker.static_skips} prewarm_hits={self.broker.prewarm_count} "
                        f"last_prewarm={self.broker.last_prewarm_ms}ms uia={len(u.controls)}({u.elapsed_ms}ms)",
                        flush=True,
                    )
                    continue
                self.submit_utterance(txt, 0)
        except KeyboardInterrupt:
            pass
        finally:
            self._stop.set()
            with self._turn_lock:
                self._turn_cancel.set()
                if self.overlay:
                    self.overlay.clear()
                self._generation += 1
            if self.remote:
                self.remote.cancel_active()
            if self._active_worker:
                self._active_worker.join(timeout=.25)
            if self.audio:
                self.audio.stop()
            self.browser.close()
            self.broker.stop()
            self.memory.close()
            self.router.close()
            self.vision.close()
            if self.overlay and not self.remote:
                self.overlay.stop()
            if self.remote:
                self.remote.close()


def deep_config():
    # Retain legacy DeepSeek defaults unless explicitly configuring a Deep tier.
    explicit = any(os.getenv("DEEP_BRAIN_" + k) for k in ("API_KEY", "BASE_URL", "MODEL"))
    url = (os.getenv("DEEP_BRAIN_BASE_URL") or os.getenv("BRAIN_BASE_URL")
           or ("http://127.0.0.1:18765/v1" if explicit else "https://api.deepseek.com/v1"))
    local = "127.0.0.1:18765" in url and explicit
    model = (os.getenv("DEEP_BRAIN_MODEL") or os.getenv("BRAIN_MODEL")
             or ("deepseek-v4.1-flash" if local else "deepseek-chat"))
    default_effort = "high" if os.getenv("FAST_BRAIN_API_KEY") else "low" if local else ""
    effort = os.getenv("DEEP_BRAIN_REASONING_EFFORT", os.getenv("BRAIN_REASONING_EFFORT", default_effort))
    key = os.getenv("DEEP_BRAIN_API_KEY") or os.getenv("BRAIN_API_KEY") or os.getenv("DEEPSEEK_API_KEY", "")
    return url, model, effort, key


def main() -> None:
    load_local_env(ROOT_DIR / ".env.local")
    parser = argparse.ArgumentParser(allow_abbrev=False, description="SkyDive Engine v2 — Tuned Full-Duplex Desktop Agent")
    parser.add_argument("--llama-url", default="http://127.0.0.1:8780")
    parser.add_argument("--audio-url", default="http://127.0.0.1:8781")
    parser.add_argument("--remote-url", default=os.getenv("SKYDIVE_REMOTE_URL", ""))
    parser.add_argument("--remote-token", default=os.getenv("SKYDIVE_REMOTE_TOKEN", ""))
    parser.add_argument("--auto-confirm", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Dispatch input on the selected desktop")
    parser.add_argument("--no-mic", action="store_true")
    parser.add_argument("--tts", action="store_true", help="Enable spoken TTS playback (off by default; on-screen subtitles are used)")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--no-prewarm", action="store_true")
    parser.add_argument("--brain-mode", choices=("auto", "fast", "deep"), default="auto")
    parser.add_argument("--no-brain", action="store_true")
    url, model, effort, key = deep_config()
    parser.add_argument("--brain-url", default=url)
    parser.add_argument("--brain-model", default=model)
    parser.add_argument("--brain-reasoning-effort", default=effort)
    args = parser.parse_args()

    brain_key = "" if args.no_brain else key
    engine = SkyDiveEngineV2(
        llama_url=args.llama_url,
        audio_url=args.audio_url,
        execute=args.execute,
        auto_confirm=args.auto_confirm,
        remote_url=args.remote_url,
        remote_token=args.remote_token,
        use_mic=not args.no_mic,
        use_tts=bool(args.tts and not args.no_tts),
        use_overlay=not args.no_overlay,
        use_prewarm=not args.no_prewarm,
        brain_mode=args.brain_mode,
        enable_brain=not args.no_brain,
        brain_url=args.brain_url,
        brain_key=brain_key,
        brain_model=args.brain_model,
        brain_reasoning_effort=args.brain_reasoning_effort,
    )
    engine.run(args.audio_url)


if __name__ == "__main__":
    main()
