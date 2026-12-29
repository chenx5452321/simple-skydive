"""Async 8fps screen capture, 16x9 grid frame-diff gate, background UIA tree,
and cancellable llama-server visual KV pre-warmer (n_predict=0, cache_prompt=true).
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
from engine_v2.sse import events
from engine_v2.perception_state import LiveDesktopState, change_grid, changed, roi_changed
from collections import deque
import ctypes
import io
import zlib
import threading
import json
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import httpx
import mss
import numpy as np
from PIL import Image


def initialize_dpi():
    try:
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return True
    except (AttributeError, OSError):
        pass
    try:
        return ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0
    except (AttributeError, OSError):
        return False


initialize_dpi()


def physical_thread():
    """Process awareness can be locked by the embedding host before import."""
    try:
        ctypes.windll.user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass



@dataclass
class UiaControl:
    idx: int
    role: str
    name: str
    cx: int
    cy: int
    bbox: Tuple[int, int, int, int]


@dataclass
class UiaSnapshot:
    hwnd: int = 0
    window_title: str = ""
    process_name: str = ""
    controls: List[UiaControl] = field(default_factory=list)
    captured_at: float = 0.0
    elapsed_ms: int = 0

    niri: Optional[dict] = None

    def to_compact_text(self, max_controls: int = 32) -> str:
        if self.niri is not None:
            out = self.niri.get("output") or {}
            w, h = out.get("width", 0), out.get("height", 0)
            orient = out.get("orientation") or ("portrait" if h > w else "landscape")
            tr = out.get("transform") or (out.get("logical") or {}).get("transform", "Normal")
            geom = f"[SCREEN_GEOM] {w}x{h} {orient} (transform={tr}, prefer space=norm1000)\n" if w and h else ""
            return geom + "Niri " + json.dumps({
                **self.niri, "windows": self.niri["windows"][:max_controls]
            }, ensure_ascii=False, separators=(",", ":"))
        lines = [f"Window: {self.window_title or 'Unknown'} ({self.process_name or 'unknown'})"]
        for c in self.controls[:max_controls]:
            clean_name = c.name.replace("\n", " ").strip()[:36]
            lines.append(f"[{c.idx}] {c.role} \"{clean_name}\" @({c.cx},{c.cy})")
        return "\n".join(lines)


@dataclass
class FrameState:
    frame_id: int = 0
    captured_at: float = 0.0
    hwnd: int = 0
    dirty_ratio: float = 1.0
    image_1024: Optional[Image.Image] = None
    jpeg_b64: str = ""
    screen_w: int = 2560
    screen_h: int = 1600
    capture_ms: float = 0.0
    diff_ms: float = 0.0
    capture_seq: int = 0
    grid: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    @property
    def scene_seq(self):
        return self.frame_id


def get_foreground_info() -> Tuple[int, str, str]:
    """Return (hwnd, window_title, exe_name) via Win32 API (<1ms)."""
    import win32gui
    import win32process

    try:
        hwnd = int(win32gui.GetForegroundWindow())
        title = str(win32gui.GetWindowText(hwnd) or "").strip()
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        exe = _get_process_name(pid)
        return hwnd, title, exe
    except Exception:
        return 0, "", ""


def _get_process_name(pid: int) -> str:
    if pid <= 0:
        return ""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(260)
        size = ctypes.c_ulong(260)
        if k32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1]
        return ""
    finally:
        k32.CloseHandle(handle)


class ScreenAndVisionBroker:
    """Continuously monitors screen at 8fps, maintains a compact UIA snapshot,
    and asynchronously pre-warms llama-server's visual KV cache while idle.
    """

    INTERACTIVE_ROLES = {
        "ButtonControl": "Btn",
        "EditControl": "Edit",
        "HyperlinkControl": "Link",
        "MenuItemControl": "Menu",
        "TabItemControl": "Tab",
        "CheckBoxControl": "Chk",
        "RadioButtonControl": "Radio",
        "ComboBoxControl": "Combo",
        "ListItemControl": "Item",
        "TextControl": "Txt",
        "TreeItemControl": "Tree",
        "DataItemControl": "Row",
        "SplitButtonControl": "Split",
        "MenuControl": "Menu",
        "SliderControl": "Slider",
    }

    def __init__(
        self,
        llama_url: str = "http://127.0.0.1:8780",
        target_size: Tuple[int, int] = (1280, 800),
        fps: float = 8.0,
        dirty_threshold: float = 0.025,
        settle_ms: float = 350.0,
        min_prewarm_interval_s: float = 1.5,
        enable_prewarm: bool = True,
        enable_uia: bool = True,
        static_system_prefix: str = "",
        remote=None,
    ) -> None:
        self.remote = remote
        self.llama_url = llama_url.rstrip("/")
        self.target_size = target_size
        self.fps = max(1.0, min(15.0, fps))
        self.dirty_threshold = dirty_threshold
        self.settle_ms = settle_ms
        self.min_prewarm_interval_s = min_prewarm_interval_s
        self._last_prewarm_ts = 0.0
        self.enable_prewarm = enable_prewarm
        self.enable_uia = enable_uia
        self.static_system_prefix = static_system_prefix

        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self._llama_lock = threading.Lock()

        self._fresh = threading.Condition(self._state_lock)
        self._force = threading.Event()
        self._latest_frame = FrameState()
        self.live = LiveDesktopState()
        self.on_scene = None
        self._last_summary = -100.
        self._prev_grid: Optional[np.ndarray] = None
        self._last_change_ts = 0.0
        self._last_hwnd = 0

        self._uia_snapshot = UiaSnapshot()
        self._uia_trigger = threading.Event()

        # Pre-warming state (n_predict=1 + cache_prompt=true on id_slot=0)
        self._prewarm_trigger = threading.Event()
        self._prewarm_abort = threading.Event()
        self._prewarm_active_resp: Optional[httpx.Response] = None
        self._prewarm_resp_lock = threading.Lock()
        self.prewarmed_frame_id: int = -1
        self.last_prewarm_ms: int = 0
        self.prewarm_count: int = 0
        self.last_prewarm_error: str = ""
        self.static_skips: int = 0
        self.capture_backend: str = "niri" if remote else "mss"
        self.media_marker: str = "<__media__>"
        self._reservations = threading.Lock()
        self._live_count = 0
        self._busy_with_live_infer = threading.Event()
        self._warm_jpeg = ""

        self._threads: List[threading.Thread] = []

    def discover_media_marker(self) -> str:
        """Query llama-server GET /props for its active mtmd media_marker."""
        try:
            with httpx.Client(trust_env=False, timeout=2.0) as c:
                r = c.get(f"{self.llama_url}/props")
                if r.status_code == 200:
                    marker = r.json().get("media_marker")
                    if isinstance(marker, str) and marker.strip():
                        self.media_marker = marker
        except Exception:
            pass
        return self.media_marker

    def start(self) -> None:
        self.discover_media_marker()
        t_cap = threading.Thread(target=self._capture_loop, name="screen-cap", daemon=True)
        t_cap.start()
        self._threads.append(t_cap)

        if self.enable_uia:
            t_uia = threading.Thread(target=self._uia_loop, name="uia-worker", daemon=True)
            t_uia.start()
            self._threads.append(t_uia)

        if self.enable_prewarm:
            t_pw = threading.Thread(target=self._prewarm_loop, name="kv-prewarm", daemon=True)
            t_pw.start()
            self._threads.append(t_pw)

    def stop(self) -> None:
        self._stop.set()
        self._force.set()
        self.abort_prewarm()
        self._uia_trigger.set()
        self._prewarm_trigger.set()

    def get_latest_frame(self) -> FrameState:
        with self._state_lock:
            return self._latest_frame

    def get_uia_snapshot(self) -> UiaSnapshot:
        with self._state_lock:
            return self._uia_snapshot

    def request_uia_refresh(self) -> None:
        self._uia_trigger.set()

    @contextmanager
    def live_vision(self):
        with self._reservations:
            self._live_count += 1
            self._busy_with_live_infer.set()
        try:
            self.abort_prewarm()
            yield
        finally:
            with self._reservations:
                self._live_count -= 1
                if not self._live_count:
                    self._busy_with_live_infer.clear()

    def prepare_context(self):
        self.request_uia_refresh()
        self._force.set()

    def wait_for_roi_change(self, x=None, y=None, radius=90, *, cancel, timeout=.75, before=None):
        before = before or self.get_latest_frame()
        if not self._threads and before.grid is None:
            return self.fresh_frame(cancel)
        deadline = time.monotonic()+timeout
        if cancel.wait(.022 if not self.remote else .05):
            return None
        latest = None
        seen_change = False
        while not cancel.is_set() and time.monotonic() < deadline:
            frame = self.fresh_frame(cancel, max(0, deadline-time.monotonic()))
            if frame is None:
                break
            seen_change |= roi_changed(before, frame, x, y, radius)
            if latest and not roi_changed(latest, frame, x, y, radius):
                if seen_change or time.monotonic() >= deadline-timeout+(.16 if self.remote else .10):
                    return frame
            latest = frame
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                break
            if cancel.wait(min(.055 if self.remote else .025, remaining)):
                return None
        return latest

    def fresh_frame(self, cancel, timeout=.85):
        # Reject captures already in flight at the observation boundary.
        since = time.monotonic()
        with self._fresh:
            self._force.set()
            while not cancel.is_set() and not self._stop.is_set():
                frame = self._latest_frame
                if frame.captured_at >= since and frame.jpeg_b64:
                    return frame
                remaining = since + timeout - time.monotonic()
                if remaining <= 0:
                    break
                self._fresh.wait(min(.02, remaining))
        return None

    def is_warm(self, frame):
        return self.prewarmed_frame_id == frame.frame_id and self._warm_jpeg == frame.jpeg_b64

    def abort_prewarm(self) -> None:
        self._prewarm_abort.set()
        with self._prewarm_resp_lock:
            resp = self._prewarm_active_resp
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass

    def _compute_grid_16x9(self, rgb_arr: np.ndarray) -> np.ndarray:
        """Compute fast 16x9 downsampled luminance block grid (<1ms on CPU)."""
        # Sample stride to 144x81 -> reshape (9, 9, 16, 9) -> mean per block
        h, w, _ = rgb_arr.shape
        ys = np.linspace(0, h - 1, 81, dtype=np.int32)
        xs = np.linspace(0, w - 1, 144, dtype=np.int32)
        sub = rgb_arr[np.ix_(ys, xs)].astype(np.float32)
        gray = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
        return gray.reshape(9, 9, 16, 9).mean(axis=(1, 3))

    def _capture_loop(self) -> None:
        interval = 1.0 / self.fps
        frame_seq = capture_seq = 0
        failures = 0
        test_f = None
        cam = None
        sct = None
        last_crc = None
        encoded_at = 0.0
        if not self.remote:
            physical_thread()
            try:
                import dxcam

                cam = dxcam.create(output_color="RGB")
                if cam is not None:
                    probe_time = time.monotonic()
                    test_f = cam.grab()
                    if test_f is not None:
                        self.capture_backend = "dxcam-dxgi"
                    else:
                        cam = None
            except Exception:
                cam = None

            sct = None if cam is not None else mss.mss()
        mon = sct.monitors[1] if sct is not None else None
        try:
            while not self._stop.is_set():
                forced = self._force.is_set()
                self._force.clear()
                started = time.monotonic()
                t0 = time.perf_counter()
                try:
                    if self.remote:
                        img, jpeg, raw_w, raw_h = self.remote.frame()
                        arr = np.asarray(img)
                        cap_ms = (time.perf_counter() - t0) * 1000.0
                    elif cam is not None:
                        if test_f is not None:
                            arr, test_f, started = test_f, None, probe_time
                        else:
                            arr = cam.grab()
                        if arr is None and (forced or failures):
                            with mss.mss() as fallback:
                                shot = fallback.grab(fallback.monitors[1])
                                arr = np.frombuffer(shot.rgb, dtype=np.uint8).reshape(shot.height, shot.width, 3)
                        if arr is None:
                            # DXGI returns None when screen pixels did not change at all!
                            cap_ms = (time.perf_counter() - t0) * 1000.0
                            hwnd, _, _ = get_foreground_info()
                            now = time.monotonic()
                            self.static_skips += 1
                            if (
                                self.enable_prewarm
                                and not self._busy_with_live_infer.is_set()
                                and (not self.is_warm(self.get_latest_frame()) or not self.live.visual_summary)
                                and frame_seq > 0
                                and (now - self._last_change_ts) * 1000.0 >= self.settle_ms
                            ):
                                self._prewarm_trigger.set()
                            elapsed = time.perf_counter() - t0
                            if interval - elapsed > 0.005:
                                self._force.wait(interval - elapsed)
                            continue
                        cap_ms = (time.perf_counter() - t0) * 1000.0
                        raw_h, raw_w = int(arr.shape[0]), int(arr.shape[1])
                    else:
                        raw = sct.grab(mon)
                        cap_ms = (time.perf_counter() - t0) * 1000.0
                        arr = np.frombuffer(raw.rgb, dtype=np.uint8).reshape(raw.height, raw.width, 3)
                        raw_h, raw_w = raw.height, raw.width

                    t_diff = time.perf_counter()
                    grid = self._compute_grid_16x9(arr)
                    if self.remote:
                        hwnd = img.info.get("foreground_id", self.get_uia_snapshot().hwnd)
                        old = self.get_latest_frame()
                        hwnd_changed = hwnd != self._last_hwnd or (old.screen_w, old.screen_h) != (raw_w, raw_h)
                    else:
                        hwnd, _, _ = get_foreground_info()
                        hwnd_changed = hwnd != self._last_hwnd

                    if self._prev_grid is None:
                        dirty_ratio = 1.0
                    else:
                        block_delta = np.abs(grid - self._prev_grid)
                        dirty_ratio = float(np.mean(block_delta > 4.5))
                    diff_ms = (time.perf_counter() - t_diff) * 1000.0

                    now = time.monotonic()
                    settled = False
                    if dirty_ratio >= self.dirty_threshold or hwnd_changed or frame_seq == 0:
                        self._prev_grid = grid
                        self._last_hwnd = hwnd
                        self._last_change_ts = now
                        frame_seq += 1

                        if hwnd_changed or frame_seq == 1:
                            self._uia_trigger.set()
                    else:
                        self.static_skips += 1
                        if (
                            self.enable_prewarm
                            and not self._busy_with_live_infer.is_set()
                            and (not self.is_warm(self.get_latest_frame()) or not self.live.visual_summary)
                            and frame_seq > 0
                            and (now - self._last_change_ts) * 1000.0 >= self.settle_ms
                        ):
                            settled = True
                    capture_seq += 1
                    prev_state = self.get_latest_frame()
                    # A sampled grid can miss a caret, tiny button, or selected tab.
                    # Only reuse bytes for matching RGB, with a hard re-encode bound.
                    crc = None if self.remote else zlib.crc32(np.ascontiguousarray(arr))
                    can_reuse_jpeg = (
                        not self.remote
                        and not forced
                        and not hwnd_changed
                        and frame_seq > 1
                        and dirty_ratio == 0.0
                        and prev_state.jpeg_b64
                        and crc == last_crc and started - encoded_at <= 1.0
                        and prev_state.screen_w == raw_w
                        and prev_state.screen_h == raw_h
                        and prev_state.image_1024 is not None
                        and prev_state.grid is not None
                    )
                    if not self.remote:
                        if can_reuse_jpeg:
                            img = prev_state.image_1024
                            jpeg_b64 = prev_state.jpeg_b64
                            c_grid = prev_state.grid
                        else:
                            img = Image.fromarray(arr, mode="RGB")
                            # Orientation-aware resize: keep portrait screens crisp without stretching
                            long_s, short_s = max(self.target_size), min(self.target_size)
                            box = (short_s, long_s) if raw_h > raw_w else (long_s, short_s)
                            img.thumbnail(box, Image.Resampling.BILINEAR)
                            buf = io.BytesIO()
                            img.save(buf, format="JPEG", quality=89)
                            jpeg = buf.getvalue()
                            jpeg_b64 = base64.b64encode(jpeg).decode("ascii")
                            c_grid = change_grid(img)
                            last_crc, encoded_at = crc, started
                    else:
                        jpeg_b64 = base64.b64encode(jpeg).decode("ascii")
                        c_grid = change_grid(img)
                    state = FrameState(
                        frame_id=frame_seq,
                        captured_at=started,
                        capture_seq=capture_seq,
                        grid=c_grid,
                        hwnd=hwnd,
                        dirty_ratio=dirty_ratio,
                        image_1024=img,
                        jpeg_b64=jpeg_b64,
                        screen_w=raw_w,
                        screen_h=raw_h,
                        capture_ms=cap_ms,
                        diff_ms=diff_ms,
                    )
                    ys, xs = np.nonzero(changed(self.get_latest_frame().grid, state.grid))
                    regions = tuple(zip(xs[:32].tolist(), ys[:32].tolist()))
                    snapshot = self.get_uia_snapshot()
                    self.live.update(state, snapshot.window_title if snapshot.hwnd == hwnd else "", regions)
                    with self._fresh:
                        self._latest_frame = state
                        self._fresh.notify_all()
                    failures = 0
                    if settled:
                        self._prewarm_trigger.set()
                except Exception as exc:
                    failures += 1
                    if (self.remote or failures >= 2) and self._prev_grid is not None:
                        self._prev_grid = None
                        self.live.update(FrameState(), "", ())
                        with self._state_lock:
                            self._latest_frame = FrameState()
                        print(f"[Capture] frame unavailable ({type(exc).__name__})", flush=True)

                elapsed = time.perf_counter() - t0
                sleep_s = interval - elapsed
                if sleep_s > 0.005:
                    self._force.wait(sleep_s)
        finally:
            if sct is not None:
                try:
                    sct.close()
                except Exception:
                    pass

    def _remote_state_loop(self):
        while not self._stop.is_set():
            self._uia_trigger.clear()
            start = time.monotonic()
            try:
                state = self.remote.snapshot()
                focus = state["focused"]
                snap = UiaSnapshot(hwnd=focus.get("id") or 0, window_title=focus.get("title") or "",
                                   process_name=focus.get("app_id") or "", niri=state,
                                   captured_at=time.monotonic(), elapsed_ms=round((time.monotonic()-start)*1000))
            except Exception:
                snap = UiaSnapshot(window_title="Niri unavailable")
            with self._state_lock:
                self._uia_snapshot = snap
            self._uia_trigger.wait(.6)

    def _uia_loop(self) -> None:
        """Use Niri IPC remotely or an isolated COM walker locally."""
        if self.remote:
            return self._remote_state_loop()
        import comtypes
        import uiautomation as auto
        physical_thread()

        comtypes.CoInitialize()
        try:
            last_run = 0.0
            while not self._stop.is_set():
                self._uia_trigger.wait(timeout=1.5)
                self._uia_trigger.clear()
                if self._stop.is_set():
                    break
                if self._stop.wait(max(0, last_run + .35 - time.monotonic())):
                    break
                last_run = time.monotonic()
                t0 = time.perf_counter()
                hwnd, title, exe = get_foreground_info()
                controls: List[UiaControl] = []
                try:
                    import win32gui

                    roots = []
                    fg_root = auto.ControlFromHandle(hwnd) if hwnd else auto.GetForegroundControl()
                    if fg_root is not None:
                        roots.append(fg_root)
                    tray_hwnd = win32gui.FindWindow("Shell_TrayWnd", None)
                    if tray_hwnd and tray_hwnd != hwnd:
                        tray_root = auto.ControlFromHandle(tray_hwnd)
                        if tray_root is not None:
                            roots.append(tray_root)

                    # Reserve the foreground budget before walking the crowded taskbar.
                    q = deque((r, 0) for r in roots[:1])
                    tray = roots[1:]
                    frame = self.get_latest_frame()
                    width, height = frame.screen_w, frame.screen_h
                    deadline = t0 + 0.30  # strict 300ms wall budget (BFS avoids deep DOM trap)
                    idx = 1
                    seen = set()
                    while (q or tray) and len(controls) < 80 and time.perf_counter() < deadline:
                        if not q:
                            q.append((tray.pop(), 0))
                        ctrl, depth = q.popleft()
                        if depth > 14:
                            continue
                        try:
                            ctype = ctrl.ControlTypeName
                            role = self.INTERACTIVE_ROLES.get(ctype)
                            if role and not ctrl.IsOffscreen and ctrl.IsEnabled:
                                name = (ctrl.Name or "").strip()
                                if name and len(name) <= 60:
                                    rect = ctrl.BoundingRectangle
                                    if rect and rect.width() >= 8 and rect.height() >= 8:
                                        cx = int((rect.left + rect.right) / 2)
                                        cy = int((rect.top + rect.bottom) / 2)
                                        key = (role, name[:24], cx // 12, cy // 12)
                                        if 0 <= cx < width and 0 <= cy < height and key not in seen:
                                            seen.add(key)
                                            controls.append(
                                                UiaControl(
                                                    idx=idx,
                                                    role=role,
                                                    name=name,
                                                    cx=cx,
                                                    cy=cy,
                                                    bbox=(rect.left, rect.top, rect.right, rect.bottom),
                                                )
                                            )
                                            idx += 1
                            child = ctrl.GetFirstChildControl()
                            child_count = 0
                            while child is not None and child_count < 40 and time.perf_counter() < deadline:
                                q.append((child, depth + 1))
                                child = child.GetNextSiblingControl()
                                child_count += 1
                        except Exception:
                            continue
                except Exception:
                    pass

                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                snap = UiaSnapshot(
                    hwnd=hwnd,
                    window_title=title,
                    process_name=exe,
                    controls=sorted(controls, key=lambda c: c.role == "Txt"),
                    captured_at=last_run,
                    elapsed_ms=elapsed_ms,
                )
                with self._state_lock:
                    self._uia_snapshot = snap
        finally:
            comtypes.CoUninitialize()

    def _prewarm_loop(self) -> None:
        """Prefill settled screen frame into llama-server KV cache (one decode token, id_slot=0)."""
        client = httpx.Client(trust_env=False, timeout=httpx.Timeout(45.0, connect=.5))
        try:
            while not self._stop.is_set():
                if not self._prewarm_trigger.wait(timeout=0.5):
                    continue
                self._prewarm_trigger.clear()
                if self._stop.is_set() or self._busy_with_live_infer.is_set():
                    continue
                frame = self.get_latest_frame()
                if frame.frame_id <= 0 or not frame.jpeg_b64:
                    continue
                if self.is_warm(frame) and (
                        self.live.visual_summary or time.monotonic()-self._last_summary < 30):
                    continue
                if time.monotonic() - self._last_prewarm_ts < self.min_prewarm_interval_s:
                    continue

                self._prewarm_abort.clear()
                t0 = time.perf_counter()
                prompt_str = (
                    f"{self.static_system_prefix}"
                    f"<|im_start|>user\n{self.media_marker}<|im_end|>\n"
                )
                payload = {
                    "prompt": {
                        "prompt_string": prompt_str,
                        "multimodal_data": [frame.jpeg_b64],
                    },
                    "id_slot": 0,
                    "cache_prompt": True,
                    "n_predict": 1,
                    "max_tokens": 1,
                    "stream": True,
                }
                # A short prefix-only request seeds a recurrent checkpoint. A later
                # idle summary exercises decode kernels without evicting that prefix.
                summarize = (time.monotonic()-self._last_summary >= 30
                             and time.monotonic()-self._last_change_ts >= 1.5)
                chunks = []
                if summarize:
                    payload["prompt"]["prompt_string"] += (
                        "<|im_start|>user\nBriefly describe active task, dialog and visible progress. "
                        "No actions.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>")
                    payload.update(n_predict=32, max_tokens=32, temperature=.1, stop=["<|im_end|>"])
                if not self._llama_lock.acquire(blocking=False):
                    continue
                try:
                    if (self._busy_with_live_infer.is_set() or self._prewarm_abort.is_set()
                            or self._stop.is_set() or self.get_latest_frame().frame_id != frame.frame_id
                            or self.get_latest_frame().jpeg_b64 != frame.jpeg_b64
                            or (time.monotonic() - self._last_change_ts)*1000 < self.settle_ms):
                        continue
                    self._last_prewarm_ts = time.monotonic()
                    if summarize:
                        self._last_summary = self._last_prewarm_ts
                    # First Vulkan image evaluation can compile kernels for >20s.
                    # Live reservations still close the active stream immediately.
                    timeout = httpx.Timeout(2.0 if self.prewarm_count and not summarize else 45.0, connect=.5)
                    with client.stream("POST", f"{self.llama_url}/completion",
                                       json=payload, timeout=timeout) as resp:
                        with self._prewarm_resp_lock:
                            self._prewarm_active_resp = resp
                        if resp.status_code == 200:
                            complete = False
                            for item in events(resp):
                                if self._prewarm_abort.is_set() or self._stop.is_set():
                                    break
                                if summarize:
                                    chunks.append(item.get("content") or "")
                                complete = item.get("stop") is True
                            latest = self.get_latest_frame()
                            if (complete and not self._prewarm_abort.is_set() and not self._stop.is_set()
                                    and latest.frame_id == frame.frame_id and latest.jpeg_b64 == frame.jpeg_b64):
                                if chunks and self.live.publish(frame.frame_id, "".join(chunks)) and self.on_scene:
                                    self.on_scene(self.live.visual_summary)
                                self._warm_jpeg = frame.jpeg_b64
                                self.prewarmed_frame_id = frame.frame_id
                                self.last_prewarm_ms = int((time.perf_counter() - t0) * 1000)
                                self.prewarm_count += 1
                                self.last_prewarm_error = ""
                        else:
                            self.last_prewarm_error = f"HTTP {resp.status_code}"
                except Exception as exc:
                    self.last_prewarm_error = str(exc)[:180]
                finally:
                    with self._prewarm_resp_lock:
                        self._prewarm_active_resp = None
                    self._llama_lock.release()
        finally:
            client.close()
