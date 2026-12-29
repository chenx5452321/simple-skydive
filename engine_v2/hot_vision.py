"""Cancellable Hot-KV Vision Client for local SkyDuplex-Qwen3.5-4B (llama-server).

Shares the exact byte-identical prompt prefix with ScreenAndVisionBroker._prewarm_loop()
to permit prefix reuse. Actual cache reuse depends on server-side checkpoints.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx
from engine_v2.sse import events
from engine_v2.perception_state import roi_changed

ROOT_DIR = Path(__file__).resolve().parent.parent
REPO_SRC = ROOT_DIR / "skyduplex-repo" / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from skydive.protocol.ir import ActionStep, CoordConfig, CoordFormat, CoordOrder, parse_action_text  # noqa: E402
from skydive.protocol.tokens import ACT_END, ACT_START, SAY_END, SLEEP_TOKEN, WAIT_TOKEN  # noqa: E402

from engine_v2.screen_broker import FrameState, ScreenAndVisionBroker  # noqa: E402


HOT_VISION_SYSTEM_PREFIX = (
    "<|im_start|>system\n"
    "You are Skydive, a real-time full-duplex GUI agent.<|im_end|>\n"
)

STOP_SEQS = [ACT_END, SAY_END, WAIT_TOKEN, SLEEP_TOKEN, "<|im_end|>"]


class HotVisionClient:
    """Executes single-shot visual GUI grounding against hot-prefilled llama-server."""

    def __init__(
        self,
        broker: ScreenAndVisionBroker,
        llama_url: str = "http://127.0.0.1:8780",
    ) -> None:
        self.broker = broker
        self.llama_url = llama_url.rstrip("/")
        self._client = httpx.Client(trust_env=False, timeout=httpx.Timeout(45.0, connect=2.0))
        self._active_lock = threading.Lock()
        self._active_resp: Optional[httpx.Response] = None
        self.coord_config = CoordConfig(coord_format=CoordFormat.NORM_1000, coord_order=CoordOrder.XY)

    def abort_inflight(self, owner=None) -> float:
        t0 = time.perf_counter()
        with self._active_lock:
            if owner is not None and owner is not getattr(self, "_owner", None):
                return 0.0
            resp = self._active_resp
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
                self._active_resp = None
        return (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        self.abort_inflight()
        self._client.close()

    def ground_action(
        self,
        goal: str,
        cancel_event: threading.Event,
        allowed_keys: Optional[list[str]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Query local SkyDuplex-4B using hot-prefilled frame KV on id_slot=0.

        When `allowed_keys` is provided (e.g. ['up','down','left','right'] for 2048),
        uses llama-server GBNF grammar + forced `<|act|>key(` prefix so the model
        is mathematically constrained to emit fast valid keystrokes instead of clicks.
        """
        if cancel_event.is_set():
            return None, {"aborted": True}
        t0 = time.perf_counter()
        frame: FrameState = self.broker.get_latest_frame()
        if not frame.jpeg_b64:
            return None, {"error": "no_frame"}

        was_hot = self.broker.is_warm(frame)
        marker = self.broker.media_marker

        if allowed_keys:
            clean_keys = [str(k).strip().lower() for k in allowed_keys if str(k).strip()]
            keys_str = ", ".join(clean_keys)
            gbnf_choices = " | ".join(f'"{k}"' for k in clean_keys)
            prompt_str = (
                f"{HOT_VISION_SYSTEM_PREFIX}"
                f"<|im_start|>user\n{marker}<|im_end|>\n"
                f"<|im_start|>user\n<0.0s>[GOAL] {goal}\n"
                f"Look closely at the screen and choose the single best key from: {keys_str}.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think><|act|>key("
            )
            payload = {
                "prompt": {
                    "prompt_string": prompt_str,
                    "multimodal_data": [frame.jpeg_b64],
                },
                "id_slot": 0,
                "cache_prompt": True,
                "n_predict": 8,
                "temperature": 0.25,
                "grammar": f'root ::= ({gbnf_choices}) ")"',
                "stop": [")", ACT_END, "<|im_end|>"],
                "stream": True,
            }
            forced_prefix = f"{ACT_START}key("
        else:
            prompt_str = (
                f"{HOT_VISION_SYSTEM_PREFIX}"
                f"<|im_start|>user\n{marker}<|im_end|>\n"
                f"<|im_start|>user\n<0.0s>[GOAL] {goal}\n"
                + ("Niri Wayland. " if self.broker.remote else "")
                + "Target the center of the requested visible control. Full image XY integers: "
                "x=0 left to 1000 right, y=0 top to 1000 bottom. Never output pixels. "
                "If hidden or ambiguous use terminate(). "
                'click(x,y), double_click(x,y), right_click(x,y), drag(x,y,end_x,end_y), key(name), type("text").\n'
                "Output ONLY one valid action.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think><|act|>"
            )
            payload = {
                "prompt": {
                    "prompt_string": prompt_str,
                    "multimodal_data": [frame.jpeg_b64],
                },
                "id_slot": 0,
                "cache_prompt": True,
                "n_predict": 32,
                "temperature": 0.0,
                "repeat_penalty": 1.0,
                "stop": STOP_SEQS,
                "stream": True,
            }
            forced_prefix = ACT_START

        raw_chunks: list[str] = []
        stopping_word = ""
        tokens_cached = 0
        tokens_evaluated = 0
        prompt_ms = 0.0
        predicted_ms = 0.0

        with self.broker.live_vision(), self.broker._llama_lock:
            if cancel_event.is_set():
                return None, {"aborted": True}
            try:
                with self._client.stream("POST", f"{self.llama_url}/completion", json=payload) as resp:
                    with self._active_lock:
                        self._owner = cancel_event
                        self._active_resp = resp
                    if cancel_event.is_set():
                        return None, {"aborted": True}
                    if resp.status_code != 200:
                        return None, {"error": f"HTTP {resp.status_code}"}
                    for ev in events(resp):
                        if cancel_event.is_set():
                            break
                        if ev.get("content"):
                            raw_chunks.append(ev["content"])
                        if ev.get("stop"):
                            stopping_word = str(ev.get("stopping_word") or "")
                            tokens_cached = int(ev.get("tokens_cached") or 0)
                            timings = ev.get("timings") or {}
                            # llama-server's tokens_evaluated includes the cached prefix.
                            tokens_evaluated = int(timings.get("prompt_n", ev.get("tokens_evaluated")) or 0)
                            prompt_ms = round(float(timings.get("prompt_ms") or 0.0), 1)
                            predicted_ms = round(float(timings.get("predicted_ms") or 0.0), 1)
            except (httpx.StreamClosed, httpx.ReadError, httpx.CloseError):
                return None, {"aborted": True, "wall_ms": int((time.perf_counter() - t0) * 1000)}
            finally:
                with self._active_lock:
                    self._active_resp = None

        wall_ms = int((time.perf_counter() - t0) * 1000)
        raw_text = f"{forced_prefix}{''.join(raw_chunks)}{stopping_word}"
        action_op = self._parse_to_pdc_op(raw_text, frame.screen_w, frame.screen_h)
        source = dict(capture_seq=frame.capture_seq, foreground_id=frame.hwnd, frame_id=frame.frame_id)
        if action_op:
            action_op.update(source)
        if action_op and "x" in action_op:
            action_op.update(space="norm1000", screen=[frame.screen_w, frame.screen_h])
            latest = self.broker.get_latest_frame()
            if (not self.broker.remote and latest.capture_seq > frame.capture_seq
                    and latest.frame_id == frame.frame_id and frame.grid is not None and latest.grid is not None
                    and roi_changed(frame, latest, action_op["x"] * frame.screen_w / 1000,
                                    action_op["y"] * frame.screen_h / 1000, 32)):
                return None, {"error": "target_changed", "wall_ms": wall_ms}
        metrics = {
            **source, "hot_kv": was_hot,
            "wall_ms": wall_ms,
            "prompt_ms": prompt_ms,
            "predicted_ms": predicted_ms,
            "tokens_cached": tokens_cached,
            "tokens_evaluated": tokens_evaluated,
            "raw": raw_text.strip(),
        }
        return action_op, metrics

    def describe_screen(
        self,
        question: str,
        cancel_event: threading.Event,
    ) -> Tuple[str, Dict[str, Any]]:
        """Answer a short visual verification question using hot-KV local SkyDuplex-4B (0 API cost)."""
        if cancel_event.is_set():
            return "", {"aborted": True}
        t0 = time.perf_counter()
        frame: FrameState = self.broker.get_latest_frame()
        if not frame.jpeg_b64:
            return "", {"error": "no_frame"}

        was_hot = self.broker.is_warm(frame)
        marker = self.broker.media_marker
        prompt_str = (
            f"{HOT_VISION_SYSTEM_PREFIX}"
            f"<|im_start|>user\n{marker}<|im_end|>\n"
            "<|im_start|>user\n[VISUAL QA ONLY — DO NOT OUTPUT click()/drag()/tool_call] "
            "First state the visible window/page/active tab/URL. Only report text, numbers, or items "
            "clearly visible in the screenshot; NEVER guess or invent values (like API keys or counts). "
            "If the requested page/section is NOT open or is covered by a terminal window, explicitly say "
            "'当前页面未显示该内容' and name any visible navigation button/tab to click. "
            f"Answer strictly in Chinese (1-2 sentences): {question}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>当前画面："
        )
        payload = {
            "prompt": {
                "prompt_string": prompt_str,
                "multimodal_data": [frame.jpeg_b64],
            },
            "id_slot": 0,
            "cache_prompt": True,
            "n_predict": 80,
            "temperature": 0.1,
            "stop": ["<|im_end|>", SAY_END, ACT_END],
            "stream": True,
        }
        chunks: list[str] = []
        with self.broker.live_vision(), self.broker._llama_lock:
            if cancel_event.is_set():
                return "", {"aborted": True}
            try:
                with self._client.stream("POST", f"{self.llama_url}/completion", json=payload) as resp:
                    with self._active_lock:
                        self._owner = cancel_event
                        self._active_resp = resp
                    if cancel_event.is_set():
                        return "", {"aborted": True}
                    if resp.status_code != 200:
                        return "", {"error": f"HTTP {resp.status_code}"}
                    for ev in events(resp):
                        if cancel_event.is_set():
                            break
                        if ev.get("content"):
                            chunks.append(ev["content"])
            except (httpx.StreamClosed, httpx.ReadError, httpx.CloseError):
                return "", {"aborted": True}
            finally:
                with self._active_lock:
                    self._active_resp = None

        clean = "".join(chunks).replace("<|say|>", "").replace("<|/say|>", "").replace("<|act|>", "").replace("<|/act|>", "").strip()
        if re.match(r"^(?:click|double_click|right_click|drag|move|key|hotkey|type|scroll)\s*\(", clean, re.I):
            clean = f"当前页面未直接回答（视觉小脑串台输出了动作 {clean[:40]}，需先切到目标窗口并用 vision_act 点击对应入口）"
        return clean, {"hot_kv": was_hot, "wall_ms": int((time.perf_counter() - t0) * 1000)}

    def _parse_to_pdc_op(self, raw_text: str, screen_w: int, screen_h: int) -> Optional[Dict[str, Any]]:
        op = self._decode_action(raw_text, screen_w, screen_h)
        if op and "x" in op:
            for key in ("x", "y", "end_x", "end_y"):
                if key in op and not (0 <= op[key] <= 1000 and float(op[key]).is_integer()):
                    return None
        return op

    def _decode_action(self, raw_text, screen_w, screen_h):
        text = raw_text.strip()
        body = text.removeprefix(ACT_START).removesuffix(ACT_END).strip()
        if body.startswith("type("):
            import ast
            try:
                value = ast.literal_eval(body[4:])
            except (SyntaxError, ValueError):
                return None
            return {"op": "type", "text": value} if isinstance(value, str) else None
        # 1. Handle Qwen3.5 / SkyDuplex Bucket-3 <tool_call>{...}</tool_call> JSON format
        outer = body.removeprefix("<tool_call>").removesuffix("</tool_call>").strip()
        if outer.startswith("{"):
            try:
                obj = json.loads(outer)
                if isinstance(obj, dict):
                    # Case A: {"click": [x, y]} or {"double_click": [x, y]} / {"right_click": [x, y]}
                    for k in ("click", "double_click", "right_click"):
                        if k in obj and isinstance(obj[k], list) and len(obj[k]) >= 2:
                            x, y = float(obj[k][0]), float(obj[k][1])
                            return {"op": k, "space": "norm1000", "x": x, "y": y}
                    # Case B: {"action": "click", "coordinate": [x, y], ...} or {"arguments": {...}}
                    args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj
                    act = str(args.get("action") or obj.get("name") or "").strip().lower()
                    coord = args.get("coordinate") or args.get("point")
                    if act in ("click", "left_click", "double_click", "right_click") and isinstance(coord, list) and len(coord) >= 2:
                        op_k = "click" if act == "left_click" else act
                        x, y = float(coord[0]), float(coord[1])
                        return {"op": op_k, "space": "norm1000", "x": x, "y": y}
                    if act == "drag":
                        start = args.get("start") or coord
                        end = args.get("end") or args.get("end_coordinate")
                        if isinstance(start, list) and isinstance(end, list):
                            return {"op": "drag", "space": "norm1000", "x": float(start[0]),
                                    "y": float(start[1]), "end_x": float(end[0]), "end_y": float(end[1])}
                    if act == "type" and args.get("text"):
                        return {"op": "type", "text": str(args["text"])}
                    if act in ("key", "press") and args.get("key"):
                        return {"op": "key", "key": str(args["key"])}
                    if act == "hotkey" and args.get("keys"):
                        return {"op": "hotkey", "keys": args["keys"]}
                    if act == "scroll":
                        return {"op": "scroll", "delta": int(args.get("delta", -3))}
            except Exception:
                return None
            return None

        # 2. Handle SkyDuplex streaming <|act|>...<|/act|> format
        if ACT_START in text:
            body = text.split(ACT_START, 1)[1].split(ACT_END, 1)[0].strip()
        else:
            body = text.replace(ACT_END, "").strip()
        if not body:
            return None
        # CoordConfig clamps before returning. Reject malformed model output first.
        pointer = re.fullmatch(r"(click|double_click|right_click|zoom_click|drag)\((.*)\)", body)
        if pointer:
            values = [v.strip() for v in pointer[2].split(",")]
            if len(values) != (4 if pointer[1] == "drag" else 2) or any(
                    not re.fullmatch(r"[0-9]{1,4}", v) or int(v) > 1000 for v in values):
                return None
        # Fast fallback for key(up/down/left/right/enter) / press(...) variations
        m_key = re.match(r"^(?:key|press)\(\s*['\"]?([a-zA-Z0-9_+-]+)['\"]?\s*\)$", body, re.I)
        if m_key:
            k_norm = m_key.group(1).lower().replace("arrow", "")
            return {"op": "key", "key": k_norm}
        try:
            step: ActionStep = parse_action_text(
                f"{ACT_START}{body}{ACT_END}",
                width=screen_w,
                height=screen_h,
                coord_config=self.coord_config,
            )
        except Exception:
            return None

        kind = step.action_type.value if hasattr(step.action_type, "value") else str(step.action_type)
        if kind in ("click", "double_click", "right_click", "zoom_click", "drag") and not pointer:
            return None
        if kind in ("click", "double_click", "right_click", "zoom_click"):
            op_kind = "click" if kind == "zoom_click" else kind
            return {
                "op": op_kind, "space": "norm1000",
                "x": int(round((step.x if step.x is not None else 0.5) * 1000)),
                "y": int(round((step.y if step.y is not None else 0.5) * 1000)),
            }
        if kind == "drag":
            return {
                "op": "drag", "space": "norm1000",
                "x": int(round((step.x if step.x is not None else 0.5) * 1000)),
                "y": int(round((step.y if step.y is not None else 0.5) * 1000)),
                "end_x": int(round((step.end_x if step.end_x is not None else step.x) * 1000)),
                "end_y": int(round((step.end_y if step.end_y is not None else step.y) * 1000)),
            }
        if kind == "type":
            return {"op": "type", "text": step.text or ""}
        if kind == "key":
            return {"op": "key", "key": step.key or ""}
        if kind == "hotkey":
            return {"op": "hotkey", "keys": list(step.keys or [])}
        if kind == "scroll":
            return {"op": "scroll", "delta": int(step.scroll_y or -3)}
        return None
