"""Browser DOM / Deep UIA Bridge for high-precision web page perception and control.

Layer B1 (Zero-config, works on any already-open Edge/Chrome/Brave window even when covered by a terminal):
  - Uses Windows UIAutomation to penetrate the browser Document (ControlType 50030),
    extracting the live page URL, interactive element pixel centers (MenuItem/Button/Link/Edit/Tab),
    and visible text snippets in ~60-90ms with zero OCR hallucination.

Layer B2 (Optional CDP fast-path):
  - If an Edge/Chrome DevTools endpoint is reachable (SKYDIVE_CDP_URL or http://127.0.0.1:9222),
    augments the snapshot with live active-tab metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import threading
import time
from typing import List, Optional, Tuple

import httpx


BROWSER_EXES = ("msedge.exe", "chrome.exe", "brave.exe")
INTERACTIVE_TYPES = {
    50000: "Btn",
    50002: "Chk",
    50003: "Cmb",
    50004: "Edit",
    50005: "Link",
    50011: "Menu",
    50019: "Tab",
    50007: "Item",
    50013: "Radio",
    50024: "Tree",
    50031: "Split",
}


@dataclass
class BrowserDomSnapshot:
    url: str = ""
    title: str = ""
    hwnd: int = 0
    source: str = ""
    controls: List[Tuple[str, str, int, int]] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)
    elapsed_ms: int = 0
    captured_at: float = field(default_factory=time.monotonic)

    def to_compact_text(self, max_controls: int = 32, max_text_chars: int = 480) -> str:
        if not self.url and not self.controls and not self.texts:
            return ""
        lines = [
            f"[BROWSER_DOM source={self.source or 'uia'} url={self.url or 'unknown'} "
            f"title={self.title[:50]} hwnd={self.hwnd}]"
        ]
        if self.controls:
            lines.append("Interactive web controls (exact screen pixels; focus_app('browser') before clicking):")
            for role, name, cx, cy in self.controls[:max_controls]:
                lines.append(f"  [{role}] {name[:42]} @({cx},{cy})")
        if self.texts:
            joined = " | ".join(self.texts)
            if len(joined) > max_text_chars:
                joined = joined[:max_text_chars] + "..."
            lines.append(f"Visible page text: {joined}")
        return "\n".join(lines)


class BrowserBridge:
    """Zero-config Windows deep UIA browser reader with bounded COM worker and HWND-keyed cache."""

    def __init__(self, enabled: bool = True, cache_ttl_s: float = 0.45, timeout_s: float = 0.55) -> None:
        self.enabled = enabled and (os.name == "nt")
        self.cache_ttl_s = cache_ttl_s
        self.timeout_s = timeout_s
        self.cdp_url = os.getenv("SKYDIVE_CDP_URL", "http://127.0.0.1:9222").rstrip("/")
        self._lock = threading.Lock()
        self._cache_by_hwnd: dict[int, BrowserDomSnapshot] = {}
        self._last_hwnd: int = 0
        self._cdp_checked_at = 0.0
        self._cdp_available = False
        self._worker_lock = threading.Lock()
        self._cv = threading.Condition(self._worker_lock)
        self._closed = False
        self._pending_req: Optional[Tuple[int, int]] = None  # (seq, preferred_hwnd)
        self._req_seq = 0
        self._done_seq = 0
        self._invalidated_through = 0
        self._done_snap: Optional[BrowserDomSnapshot] = None
        self._worker: Optional[threading.Thread] = None

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._com_worker_loop, name="browser-uia-com", daemon=True)
        self._worker.start()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=0.4)

    def invalidate(self, hwnd: Optional[int] = None) -> None:
        with self._cv:
            self._invalidated_through = self._req_seq
        with self._lock:
            if hwnd is None:
                self._cache_by_hwnd.clear()
            else:
                self._cache_by_hwnd.pop(hwnd, None)

    def get_snapshot(self, force: bool = False, preferred_hwnd: int = 0, timeout_s: Optional[float] = None) -> BrowserDomSnapshot:
        if not self.enabled:
            return BrowserDomSnapshot()
        target_hwnd = preferred_hwnd
        if not target_hwnd:
            try:
                target_hwnd, _ = self._find_browser_hwnd()
            except Exception:
                target_hwnd = self._last_hwnd
        with self._lock:
            cached = self._cache_by_hwnd.get(target_hwnd) if target_hwnd else None
            if not force and cached and (time.monotonic() - cached.captured_at) <= self.cache_ttl_s:
                return cached
        snap = self._collect_bounded(target_hwnd, timeout_s=self.timeout_s if timeout_s is None else timeout_s)
        if snap is None or target_hwnd and snap.hwnd != target_hwnd:
            return BrowserDomSnapshot(hwnd=target_hwnd)
        return snap

    def _collect_bounded(self, preferred_hwnd: int, timeout_s: float) -> Optional[BrowserDomSnapshot]:
        with self._cv:
            if self._closed:
                return None
            self._ensure_worker()
            self._req_seq += 1
            my_seq = self._req_seq
            self._pending_req = (my_seq, preferred_hwnd)
            self._cv.notify()
            deadline = time.monotonic() + max(0.05, float(timeout_s))
            while self._done_seq < my_seq and not self._closed:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._cv.wait(timeout=rem)
            return self._done_snap if self._done_seq == my_seq > self._invalidated_through else None

    def _com_worker_loop(self) -> None:
        from engine_v2.screen_broker import physical_thread
        physical_thread()
        com_inited = False
        uia_mod = None
        ui = None
        try:
            import comtypes
            import comtypes.client

            comtypes.CoInitialize()
            com_inited = True
            uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
            ui = comtypes.client.CreateObject(
                "{ff48dba4-60ef-4201-aa87-54103eef594e}",
                interface=uia_mod.IUIAutomation,
            )
        except Exception:
            ui = None

        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda: self._closed or self._pending_req is not None)
                    if self._closed:
                        return
                    seq, pref_hwnd = self._pending_req
                    self._pending_req = None
                snap = self._collect_windows_browser(preferred_hwnd=pref_hwnd, ui=ui, uia_mod=uia_mod)
                with self._cv:
                    # Late COM results can serve the next round, unless an action intervened.
                    if seq > self._invalidated_through and snap.hwnd:
                        with self._lock:
                            self._cache_by_hwnd[snap.hwnd] = snap
                            self._last_hwnd = snap.hwnd
                    self._done_seq = seq
                    self._done_snap = snap
                    self._cv.notify_all()
        finally:
            if com_inited:
                try:
                    import comtypes
                    comtypes.CoUninitialize()
                except Exception:
                    pass

    def _probe_cdp_active_tab(self, expected_title: str = "") -> Tuple[str, str]:
        now = time.monotonic()
        if not self._cdp_available and (now - self._cdp_checked_at) < 15.0:
            return "", ""
        self._cdp_checked_at = now
        try:
            with httpx.Client(trust_env=False, timeout=0.15) as c:
                r = c.get(f"{self.cdp_url}/json/list")
                if r.status_code != 200:
                    self._cdp_available = False
                    return "", ""
                self._cdp_available = True
                pages = [
                    p for p in r.json()
                    if p.get("type") == "page" and str(p.get("url", "")).startswith(("http://", "https://"))
                ]
                if not pages:
                    return "", ""
                # Only bind a CDP page whose title agrees with the target browser HWND title
                norm_win = expected_title.lower().strip()
                if norm_win:
                    for page in pages:
                        p_title = str(page.get("title", "")).strip()
                        if p_title and (p_title.lower() in norm_win or norm_win.startswith(p_title.lower()[:16])):
                            return str(page.get("url", "")), p_title
                    return "", ""
                return str(pages[0].get("url", "")), str(pages[0].get("title", ""))
        except Exception:
            self._cdp_available = False
        return "", ""

    def _find_browser_hwnd(self, preferred_hwnd: int = 0) -> Tuple[int, str]:
        import psutil
        import win32gui
        import win32process

        def _is_valid_browser(h: int) -> Tuple[bool, str]:
            if not h or not win32gui.IsWindowVisible(h):
                return False, ""
            title = (win32gui.GetWindowText(h) or "").strip()
            if not title or title.lower() in ("restore pages", "恢复页面"):
                return False, ""
            try:
                _, pid = win32process.GetWindowThreadProcessId(h)
                exe = psutil.Process(pid).name().lower()
            except Exception:
                return False, ""
            if exe not in BROWSER_EXES:
                return False, ""
            try:
                l, t, r, b = win32gui.GetWindowRect(h)
                if max(0, r - l) * max(0, b - t) < 120000:
                    return False, ""
            except Exception:
                return False, ""
            return True, title

        # 1. Explicit caller-bound HWND
        if preferred_hwnd:
            ok, title = _is_valid_browser(preferred_hwnd)
            if ok:
                return preferred_hwnd, title

        # 2. If foreground window IS a browser, bind strictly to it (never drift to a background window)
        try:
            fg = win32gui.GetForegroundWindow()
            ok, title = _is_valid_browser(fg)
            if ok:
                return fg, title
        except Exception:
            pass

        # 3. Fallback when foreground is non-browser (e.g. terminal): largest visible browser window
        best_hwnd = 0
        best_title = ""
        best_area = 0

        def _cb(hwnd, _):
            nonlocal best_hwnd, best_title, best_area
            ok, title = _is_valid_browser(hwnd)
            if not ok:
                return
            try:
                l, t, r, b = win32gui.GetWindowRect(hwnd)
                area = max(0, r - l) * max(0, b - t)
            except Exception:
                area = 0
            if area > best_area:
                best_area = area
                best_hwnd = hwnd
                best_title = title

        win32gui.EnumWindows(_cb, None)
        return best_hwnd, best_title

    def _collect_windows_browser(self, preferred_hwnd: int = 0, ui=None, uia_mod=None) -> BrowserDomSnapshot:
        t0 = time.perf_counter()
        try:
            hwnd, title = self._find_browser_hwnd(preferred_hwnd=preferred_hwnd)
        except Exception:
            return BrowserDomSnapshot()
        if not hwnd:
            return BrowserDomSnapshot()

        url = ""
        controls: List[Tuple[str, str, int, int]] = []
        texts: List[str] = []

        local_com = False
        try:
            if ui is None or uia_mod is None:
                import comtypes
                import comtypes.client

                comtypes.CoInitialize()
                local_com = True
                uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
                ui = comtypes.client.CreateObject(
                    "{ff48dba4-60ef-4201-aa87-54103eef594e}",
                    interface=uia_mod.IUIAutomation,
                )
            root = ui.ElementFromHandle(hwnd)
            if root:
                # Locate active web page Document element (ControlType = 50030)
                doc = root.FindFirst(4, ui.CreatePropertyCondition(30003, 50030))
                if doc:
                    try:
                        vp = doc.GetCurrentPattern(10002).QueryInterface(uia_mod.IUIAutomationValuePattern)
                        val = (vp.CurrentValue or "").strip()
                        if val:
                            url = val
                    except Exception:
                        pass

                    # 1. Interactive elements inside Document
                    conds = [ui.CreatePropertyCondition(30003, ct) for ct in INTERACTIVE_TYPES]
                    or_cond = conds[0]
                    for c_item in conds[1:]:
                        or_cond = ui.CreateOrCondition(or_cond, c_item)
                    arr = doc.FindAll(4, or_cond)
                    seen_ctrl = set()
                    if arr:
                        for i in range(min(arr.Length, 140)):
                            try:
                                el = arr.GetElement(i)
                                if el.CurrentIsOffscreen or not el.CurrentIsEnabled:
                                    continue
                                name = " ".join((el.CurrentName or "").split())
                                if not name:
                                    continue
                                rc = el.CurrentBoundingRectangle
                                w, h = rc.right - rc.left, rc.bottom - rc.top
                                if w <= 4 or h <= 4 or rc.right <= 0 or rc.bottom <= 0:
                                    continue
                                cx, cy = (rc.left + rc.right) // 2, (rc.top + rc.bottom) // 2
                                role = INTERACTIVE_TYPES.get(int(el.CurrentControlType), "Ctrl")
                                key = (role, name[:32], cx // 8, cy // 8)
                                if key in seen_ctrl:
                                    continue
                                seen_ctrl.add(key)
                                controls.append((role, name[:48], cx, cy))
                                if len(controls) >= 45:
                                    break
                            except Exception:
                                continue

                    # 2. Visible text snippets (for exact counts, balances, tables, keys without OCR guessing)
                    t_arr = doc.FindAll(4, ui.CreatePropertyCondition(30003, 50020))
                    seen_txt = set()
                    if t_arr:
                        for i in range(min(t_arr.Length, 120)):
                            try:
                                el = t_arr.GetElement(i)
                                s = " ".join((el.CurrentName or "").split())
                                if not s or len(s) <= 1 or s in seen_txt:
                                    continue
                                rc = el.CurrentBoundingRectangle
                                if (rc.right - rc.left) <= 2 or (rc.bottom - rc.top) <= 2:
                                    continue
                                seen_txt.add(s)
                                texts.append(s[:80])
                                if len(texts) >= 40:
                                    break
                            except Exception:
                                continue
        except Exception:
            pass
        finally:
            if local_com:
                try:
                    import comtypes
                    comtypes.CoUninitialize()
                except Exception:
                    pass

        cdp_url = ""
        if not url:
            cdp_url, cdp_title = self._probe_cdp_active_tab(expected_title=title)
            if cdp_url:
                url = cdp_url
                if cdp_title:
                    title = cdp_title

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return BrowserDomSnapshot(
            url=url,
            title=title,
            hwnd=hwnd,
            source="cdp+uia" if cdp_url else "uia",
            controls=controls,
            texts=texts,
            elapsed_ms=elapsed_ms,
        )
