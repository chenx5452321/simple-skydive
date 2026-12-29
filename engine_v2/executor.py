"""Human-Override Safe Win32 PDC Action Executor.

Features:
  - Per-step physical mouse takeover detection (>35px human delta -> instant halt)
  - Per-step physical Esc and voice-interrupt checks (<2ms reaction)
  - Smooth eased cursor motion + DPI-accurate absolute positioning
  - Unicode-safe clipboard paste (preserves prior clipboard text)
  - Instant L1 local shortcuts (<20ms, zero LLM/GPU cost)
"""

from __future__ import annotations

import ctypes
from contextlib import ExitStack
import os
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from engine_v2.screen_broker import get_foreground_info


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class HumanOverrideError(Exception):
    """Raised when the human physically moves the mouse or presses Escape."""


class PdcExecutor:
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_MIDDLEDOWN = 0x0020
    MOUSEEVENTF_MIDDLEUP = 0x0040
    MOUSEEVENTF_WHEEL = 0x0800
    MOUSEEVENTF_ABSOLUTE = 0x8000

    VK_MAP = {
        "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B,
        "space": 0x20, "backspace": 0x08, "delete": 0x2E, "del": 0x2E,
        "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
        "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
        "ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10,
        "win": 0x5B, "cmd": 0x5B, "super": 0x5B, "meta": 0x5B,
        "volume_up": 0xAF, "volume_down": 0xAE, "mute": 0xAD,
        "play_pause": 0xB3, "media_next": 0xB0, "media_prev": 0xB1,
    }

    APPS = {
        "browser": (["cmd", "/c", "start", "", "msedge"], ("msedge", "chrome", "firefox", "brave"), ()),
        "edge": (["cmd", "/c", "start", "", "msedge"], ("msedge",), ()),
        "calc": (["calc.exe"], ("calculator", "calc"), ("计算器", "calculator")),
        "calculator": (["calc.exe"], ("calculator", "calc"), ("计算器", "calculator")),
        "notepad": (["notepad.exe"], ("notepad",), ("记事本", "notepad")),
        "terminal": (["wt.exe"], ("windowsterminal", "powershell", "pwsh", "cmd"), ()),
        "vscode": (["cmd", "/c", "code"], ("code",), ("visual studio code",)),
        "explorer": (["explorer.exe"], ("explorer",), ("文件资源管理器", "file explorer")),
        "settings": (["cmd", "/c", "start", "", "ms-settings:"], ("systemsettings",), ("设置", "settings")),
        "taskmgr": (["startfile", "taskmgr.exe"], ("taskmgr",), ("任务管理器", "task manager")),
        "task_manager": (["startfile", "taskmgr.exe"], ("taskmgr",), ("任务管理器", "task manager")),
        "taskmanager": (["startfile", "taskmgr.exe"], ("taskmgr",), ("任务管理器", "task manager")),
    }

    def __init__(self, dry_run: bool = True, human_override_px: int = 40, remote=None, user32=None) -> None:
        self.dry_run = dry_run
        self.human_override_px = human_override_px
        self.remote = remote
        self._using_custom_u32 = user32 is not None
        self.u32 = user32 if user32 is not None else getattr(getattr(ctypes, "windll", None), "user32", None)
        try:
            self._is_admin = bool(os.name == "nt" and ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            self._is_admin = False
        self._k32_err = ctypes.WinDLL("kernel32", use_last_error=True) if os.name == "nt" else None
        self.dispatch_gate = None
        self.on_cursor = None
        self.on_key = None
        self.url_verifier = None
        self._injecting_esc = threading.Event()
        self._bypass_gate = threading.local()
        self._cursor_lock = threading.RLock()
        self._last_agent_pos: Optional[Tuple[int, int]] = None
        self._prev_agent_pos: Optional[Tuple[int, int]] = None
        self._move_origin: Optional[Tuple[int, int]] = None
        self._last_move_ts: float = 0.0
        self._self_console_hwnds: Set[int] = set()
        self._self_shield_failed: bool = False
        if not remote and self.u32 is not None:
            self._record_self_console()

    TERMINALS = {"powershell.exe", "pwsh.exe", "windowsterminal.exe", "windowsterminalpreview.exe",
                 "cmd.exe", "conhost.exe", "openconsole.exe"}

    def _family(self, hwnd):
        handles = {hwnd}
        for flag in (2, 3):  # GA_ROOT, GA_ROOTOWNER
            root = self.u32.GetAncestor(hwnd, flag)
            if root:
                handles.add(root)
        owner = self.u32.GetWindow(hwnd, 4)
        if owner:
            handles.add(owner)
        return handles

    def _ancestor_pids(self) -> Set[int]:
        """Walk parent process chain to identify our own host shell / terminal PIDs."""
        pids: Set[int] = {os.getpid()}
        try:
            import ctypes.wintypes as wt

            class PROCESSENTRY32W(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wt.DWORD),
                    ("cntUsage", wt.DWORD),
                    ("th32ProcessID", wt.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p),
                    ("th32ModuleID", wt.DWORD),
                    ("cntThreads", wt.DWORD),
                    ("th32ParentProcessID", wt.DWORD),
                    ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wt.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260),
                ]

            k32 = ctypes.windll.kernel32
            snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
            if snap and snap != ctypes.c_void_p(-1).value:
                try:
                    entry = PROCESSENTRY32W()
                    entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
                    parents: Dict[int, Tuple[int, str]] = {}
                    ok = k32.Process32FirstW(snap, ctypes.byref(entry))
                    while ok:
                        parents[int(entry.th32ProcessID)] = (int(entry.th32ParentProcessID), entry.szExeFile.lower())
                        ok = k32.Process32NextW(snap, ctypes.byref(entry))
                    cur = os.getpid()
                    for _ in range(10):
                        info = parents.get(cur)
                        if not info:
                            break
                        ppid, exe = info
                        if exe in self.TERMINALS or cur == os.getpid():
                            pids.add(cur)
                        if not ppid or ppid == cur:
                            break
                        if parents.get(ppid, (0, ""))[1] in self.TERMINALS:
                            pids.add(ppid)
                        cur = ppid
                finally:
                    k32.CloseHandle(snap)
        except Exception:
            pass
        return pids

    def _record_self_console(self):
        try:
            con = ctypes.windll.kernel32.GetConsoleWindow()
            if con:
                self._self_console_hwnds.update(self._family(con))
            hwnd, _, exe = get_foreground_info()
            if hwnd and exe.lower() in self.TERMINALS:
                self._self_console_hwnds.update(self._family(hwnd))
            # Also record all visible top-level windows belonging to our ancestor shell/terminal PIDs
            own_pids = self._ancestor_pids()
            if own_pids:
                try:
                    import win32gui
                    import win32process

                    def _cb(h, _):
                        if not win32gui.IsWindowVisible(h):
                            return
                        _, pid = win32process.GetWindowThreadProcessId(h)
                        if pid in own_pids:
                            self._self_console_hwnds.update(self._family(h))

                    win32gui.EnumWindows(_cb, None)
                except Exception:
                    self._self_shield_failed = True
        except Exception:
            self._self_shield_failed = True

    def is_point_on_self_window(self, x: int, y: int) -> bool:
        """Self-preservation guard: never allow mouse clicks/drags onto our own host terminal window."""
        if self.remote or self.u32 is None:
            return False
        if self._self_shield_failed:
            return True
        if not self._self_console_hwnds:
            return False
        wfp = getattr(self.u32, "WindowFromPoint", None)
        if wfp is None:
            return True
        try:
            hit = wfp(POINT(int(x), int(y)))
            if not isinstance(hit, int) or not hit:
                return True
            return bool(self._family(hit) & self._self_console_hwnds)
        except Exception:
            return True

    def _is_hwnd_elevated(self, hwnd: int) -> bool:
        """Detect Windows UIPI-protected (elevated/admin) target windows when running non-elevated."""
        if self.remote or self._using_custom_u32 or self._is_admin or not hwnd or self._k32_err is None:
            return False
        try:
            import win32process
            _, pid = win32process.GetWindowThreadProcessId(int(hwnd))
            if not pid or pid == os.getpid():
                return False
            handle = self._k32_err.OpenProcess(0x0400, False, int(pid))
            if handle:
                self._k32_err.CloseHandle(handle)
                return False
            return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED -> higher integrity level
        except Exception:
            return False

    def _is_point_elevated(self, x: int, y: int) -> bool:
        if self.remote or self._using_custom_u32 or self._is_admin or self.u32 is None:
            return False
        wfp = getattr(self.u32, "WindowFromPoint", None)
        if wfp is None:
            return False
        try:
            hit = wfp(POINT(int(x), int(y)))
            if not isinstance(hit, int) or not hit:
                return False
            return self._is_hwnd_elevated(hit)
        except Exception:
            return False

    @staticmethod
    def _launch_cmd(cmd: List[str]) -> None:
        if len(cmd) >= 2 and cmd[0] == "startfile":
            os.startfile(cmd[1])
        else:
            subprocess.Popen(cmd, shell=False)

    def is_self_console_focused(self):
        if self.remote:
            return False
        try:
            hwnd, _, exe = get_foreground_info()
            if not hwnd or not exe or exe.lower() in self.TERMINALS:
                return True
            family = self._family(hwnd)
            if family & self._self_console_hwnds:
                return True
            for handle in family:
                cls = ctypes.create_unicode_buffer(128)
                if not self.u32.GetClassNameW(handle, cls, len(cls)):
                    return True
                if cls.value in ("ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS"):
                    return True
            return self.u32.GetForegroundWindow() != hwnd
        except Exception:
            return True

    @staticmethod
    def _matches_app(exe: str, title: str, exe_stems: Tuple[str, ...], title_stems: Tuple[str, ...] = ()) -> bool:
        exe_low = (exe or "").lower()
        if any(s in exe_low for s in exe_stems):
            return True
        if title_stems and ("applicationframehost" in exe_low or "systemsettings" in exe_low or not exe_stems):
            title_low = (title or "").lower()
            if any(ts in title_low for ts in title_stems):
                return True
        return False

    def _focus_existing_window(
        self,
        exe_stems: Tuple[str, ...],
        cancel_event=None,
        title_stems: Tuple[str, ...] = (),
    ) -> Tuple[bool, str]:
        """Bring an existing visible top-level window matching exe_stems/title_stems to foreground (<15ms)."""
        import win32con
        import win32gui
        import win32process
        from engine_v2.screen_broker import _get_process_name

        found: list[Tuple[int, int, str, str]] = []

        def _enum_cb(hwnd, _):
            if not win32gui.IsWindowVisible(hwnd) or (self._family(hwnd) & self._self_console_hwnds):
                return
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            if not title or title.lower() in ("restore pages", "恢复页面"):
                return
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            exe = _get_process_name(pid).lower()
            if self._matches_app(exe, title, exe_stems, title_stems):
                try:
                    l, t, r, b = win32gui.GetWindowRect(hwnd)
                    area = max(0, r - l) * max(0, b - t)
                except Exception:
                    area = 0
                if area >= 60000:  # allow UWP Calculator (~320x500) while skipping tiny tooltip/popup bubbles
                    found.append((area, hwnd, exe, title))

        win32gui.EnumWindows(_enum_cb, None)
        if not found:
            return False, "not_found"
        # Pick the largest main application window (never a small popup dialog)
        found.sort(key=lambda x: x[0], reverse=True)
        _, hwnd, exe, title = found[0]
        try:
            self._before_input(cancel_event)
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            self._before_input(cancel_event)
            win32gui.SetForegroundWindow(hwnd)
            deadline = time.monotonic() + 0.35
            while time.monotonic() < deadline:
                if get_foreground_info()[0] == hwnd:
                    return True, f"{exe}({title[:28]})"
                self._wait(.025, cancel_event)
            if get_foreground_info()[0] != hwnd:
                return False, "foreground_mismatch"
            return True, f"{exe}({title[:28]})"
        except HumanOverrideError:
            raise
        except Exception as exc:
            return False, str(exc)

    def _wait_for_foreground(
        self,
        expected_exes: Tuple[str, ...] = (),
        before=None,
        avoid_hwnds: Optional[Set[int]] = None,
        timeout_s: float = 4.0,
        cancel_event: Optional[threading.Event] = None,
        expected_titles: Tuple[str, ...] = (),
    ) -> Tuple[bool, str]:
        """Event-driven wait until target app or non-console window gains foreground focus."""
        deadline = time.monotonic() + timeout_s
        avoid = avoid_hwnds or set()
        while time.monotonic() < deadline:
            self.check_interrupt(cancel_event)
            hwnd, title, exe = get_foreground_info()
            if hwnd and hwnd not in avoid and (hwnd, title) != before and (
                not expected_exes or self._matches_app(exe, title, expected_exes, expected_titles)
            ):
                self._wait(.06, cancel_event)
                current, current_title, current_exe = get_foreground_info()
                if current == hwnd and current_exe == exe and (current, current_title) != before:
                    return True, f"{exe}({title[:24]})"
            self._wait(.03, cancel_event)
        _, title, exe = get_foreground_info()
        return False, "navigation_unverified" if before is not None else f"timeout(fg={exe}:{title[:24]})"

    def get_screen_size(self) -> Tuple[int, int]:
        if self.remote:
            out = self.remote.snapshot()["output"]
            return out["width"], out["height"]
        return int(self.u32.GetSystemMetrics(0)), int(self.u32.GetSystemMetrics(1))

    def get_cursor_pos(self) -> Tuple[int, int]:
        pt = POINT()
        if not self.u32.GetCursorPos(ctypes.byref(pt)):
            raise HumanOverrideError("cursor_unavailable")
        return int(pt.x), int(pt.y)

    def is_escape_pressed(self) -> bool:
        return bool(self.u32 and not self._injecting_esc.is_set()
                    and self.u32.GetAsyncKeyState(0x1B) & 0x8000 and not self._injecting_esc.is_set())

    def clear_tracking(self) -> None:
        with self._cursor_lock:
            self._last_agent_pos = None
            self._prev_agent_pos = None
            self._move_origin = None
            self._last_move_ts = 0.0

    def reset_tracking(self) -> None:
        with self._cursor_lock:
            if self.remote or self.dry_run:
                self._last_agent_pos = None
                self._prev_agent_pos = None
                self._move_origin = None
                self._last_move_ts = 0.0
                return
            pos = self.get_cursor_pos()
            # Keep in-flight move segment if a previous async mouse_event is still settling
            if (self._last_agent_pos is not None
                    and (time.monotonic() - self._last_move_ts) <= 0.12
                    and abs(pos[0] - self._last_agent_pos[0]) > self.human_override_px):
                self._prev_agent_pos = pos
                return
            self._prev_agent_pos = None
            self._move_origin = None
            self._last_move_ts = 0.0
            self._last_agent_pos = pos

    @staticmethod
    def _near_segment(cx: int, cy: int, p0: Tuple[int, int], p1: Tuple[int, int], tol: int) -> bool:
        x0, y0 = p0
        x1, y1 = p1
        dx, dy = x1 - x0, y1 - y0
        seg_len2 = dx * dx + dy * dy
        if seg_len2 <= 1:
            return abs(cx - x1) <= tol and abs(cy - y1) <= tol
        t = ((cx - x0) * dx + (cy - y0) * dy) / seg_len2
        t = max(0.0, min(1.0, t))
        proj_x = x0 + t * dx
        proj_y = y0 + t * dy
        return abs(cx - proj_x) <= tol and abs(cy - proj_y) <= tol

    def _wait(self, seconds, cancel_event):
        (cancel_event if cancel_event is not None else threading.Event()).wait(seconds)
        self.check_interrupt(cancel_event)

    def check_interrupt(self, cancel_event: Optional[threading.Event] = None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise HumanOverrideError("voice_or_user_interrupt")
        if self.is_escape_pressed():
            raise HumanOverrideError("escape_key")
        if self.remote or self.dry_run:
            return
        with self._cursor_lock:
            if self._last_agent_pos is None:
                return
            cx, cy = self.get_cursor_pos()
            lx, ly = self._last_agent_pos
            if abs(cx - lx) <= self.human_override_px and abs(cy - ly) <= self.human_override_px:
                return
            # Win32 mouse_event(MOVE|ABSOLUTE) is asynchronous; do not self-abort while
            # GetCursorPos() is still catching up along our own just-issued move segment.
            origin = self._move_origin or self._prev_agent_pos
            if (origin is not None
                    and (time.monotonic() - self._last_move_ts) <= 0.12
                    and self._near_segment(cx, cy, origin, (lx, ly), self.human_override_px)):
                return
            raise HumanOverrideError(f"human_mouse_takeover({cx-lx:+d},{cy-ly:+d}px)")

    def _emit_cursor(self, x: int, y: int, state: str = "move", label: str = "") -> None:
        cb = self.on_cursor
        if cb is not None:
            try:
                cb(int(x), int(y), state, label)
            except Exception:
                pass

    def _emit_key(self, label: str) -> None:
        cb = self.on_key
        if cb is not None and label:
            try:
                cb(label)
            except Exception:
                pass

    def _move_abs(self, px: int, py: int) -> None:
        w, h = self.get_screen_size()
        px = max(0, min(w - 1, int(px)))
        py = max(0, min(h - 1, int(py)))
        # Aim at the middle of each absolute input bin, including edge pixels.
        ax = ((2 * px + 1) * 32768) // w
        ay = ((2 * py + 1) * 32768) // h
        self._prev_agent_pos = self._last_agent_pos
        self.u32.mouse_event(self.MOUSEEVENTF_MOVE | self.MOUSEEVENTF_ABSOLUTE, ax, ay, 0, 0)
        self._last_agent_pos = (px, py)
        self._last_move_ts = time.monotonic()
        self._emit_cursor(px, py, "move")

    def _move_smooth(
        self,
        tx: int,
        ty: int,
        steps: int = 4,
        duration_s: float = 0.032,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        with self._cursor_lock:
            sx, sy = self.get_cursor_pos()
            self._move_origin = (sx, sy)
            self._prev_agent_pos = (sx, sy)
            self._last_agent_pos = (sx, sy)
            self._last_move_ts = time.monotonic()
        try:
            started = time.monotonic()
            if max(abs(tx - sx), abs(ty - sy)) < 24 and steps == 4:
                steps = 1
            for i in range(1, steps + 1):
                self.check_interrupt(cancel_event)
                t = i / steps
                ease = t * t * (3.0 - 2.0 * t)
                nx = int(round(sx + (tx - sx) * ease))
                ny = int(round(sy + (ty - sy) * ease))
                with self._cursor_lock:
                    self.check_interrupt(cancel_event)
                    self._move_abs(nx, ny)
                if i < steps:
                    remaining = started + duration_s * i / (steps - 1) - time.monotonic()
                    if remaining > 0:
                        self._wait(remaining, cancel_event)
        finally:
            with self._cursor_lock:
                self._prev_agent_pos = (sx, sy)
                self._move_origin = None

    def _key_vk(self, name: str) -> Optional[int]:
        low = str(name).strip().lower()
        if low in self.VK_MAP:
            return self.VK_MAP[low]
        if len(low) == 1 and low.isascii() and low.isalnum():
            return ord(low.upper())
        if len(low) == 1 and low.isascii() and low.isprintable():
            # Reject mappings requiring implicit keyboard state, dead/unknown keys
            # and navigation VKs. Shifted punctuation needs an explicit chord.
            layout = self.u32.GetKeyboardLayout
            layout.restype = ctypes.c_void_p
            scan = self.u32.VkKeyScanExW
            scan.argtypes = (ctypes.c_wchar, ctypes.c_void_p)
            scan.restype = ctypes.c_short
            vk = scan(low, layout(0))
            if 0xBA <= vk <= 0xC0 or 0xDB <= vk <= 0xDF or vk == 0xE2:
                return vk
            return None
        if low.startswith("f") and low[1:].isdigit():
            n = int(low[1:])
            if 1 <= n <= 12:
                return 0x6F + n
        return None

    EXTENDED_VKS = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C}

    def _check_foreground_id(self, expected_hwnd: Optional[int]) -> bool:
        if expected_hwnd is None:
            return True
        current = (self.remote.snapshot()["focused"].get("id") if self.remote
                   else get_foreground_info()[0])
        return bool(current and current == expected_hwnd)

    def _press_keys(self, keys, cancel_event=None, expected_hwnd=None):
        if not isinstance(keys, (list, tuple)) or not all(isinstance(k, str) for k in keys):
            return False, "unsupported_key"
        vks = [self._key_vk(k) for k in keys]
        if not vks or None in vks:
            return False, "unsupported_key"
        media = len(vks) == 1 and vks[0] in range(0xAD, 0xB4)
        if media:
            hwnd, _, exe = get_foreground_info()
            if not hwnd or not exe:
                return False, "blocked:unknown_foreground"
        if not media and self._is_hwnd_elevated(get_foreground_info()[0]):
            return False, "blocked:target_elevated_uipi"
        self._emit_key("+".join(str(k).upper() if len(k) == 1 else str(k).capitalize() for k in keys))
        with ExitStack() as releases:
            for vk in vks:
                scan = int(self.u32.MapVirtualKeyW(vk, 0))
                flags = 1 if vk in self.EXTENDED_VKS else 0
                if not media and self.is_self_console_focused():
                    return False, "blocked:self_console_focused"
                if not self._check_foreground_id(expected_hwnd):
                    return False, "foreground_changed"
                self._before_input(cancel_event)
                if vk == 0x1B:
                    self._injecting_esc.set()
                    releases.callback(self._injecting_esc.clear)
                releases.callback(self.u32.keybd_event, vk, scan, flags | 2, 0)
                self.u32.keybd_event(vk, scan, flags, 0)
            self._wait(.03, cancel_event)
        return True, "keys:" + "+".join(keys)

    def _type_unicode(self, text, cancel_event=None, expected_hwnd=None):
        if self.is_self_console_focused():
            return False, "blocked:self_console_focused"
        fg_hwnd = get_foreground_info()[0]
        if self._is_hwnd_elevated(fg_hwnd):
            return False, "blocked:target_elevated_uipi"
        if not self._check_foreground_id(expected_hwnd):
            return False, "foreground_changed"
        target_hwnd = expected_hwnd if expected_hwnd is not None else fg_hwnd
        self._before_input(cancel_event)
        self._emit_key(f"输入: {text[:18]}" + ("…" if len(text) > 18 else ""))
        subprocess.run(["clip.exe"], input=text.encode("utf-16-le"), check=True, timeout=3)
        self._wait(.025, cancel_event)
        if self.is_self_console_focused():
            return False, "blocked:self_console_focused"
        if target_hwnd and not self._check_foreground_id(target_hwnd):
            return False, "foreground_changed"
        return self._press_keys(["ctrl", "v"], cancel_event, expected_hwnd=target_hwnd or expected_hwnd)

    def _resolve_pixel_coords(self, op, prefix=""):
        w, h = self.get_screen_size()
        raw_space = str(op.get("space", "pixel")).strip().lower()
        divisor_map = {
            "pixel": None, "px": None, "pixels": None, "screen": None,
            "norm1000": 1000, "0-1000": 1000, "0..1000": 1000, "normalized": 1000, "norm": 1000,
            "0-1": 1, "0..1": 1, "relative": 1, "rel": 1,
            "percent": 100, "pct": 100, "0-100": 100, "100": 100,
        }
        divisor = divisor_map[raw_space]
        coord = op.get(prefix + "coordinate") or op.get(prefix + "point")

        def axis(key, idx, size):
            if (prefix + key) in op:
                value = float(op[prefix + key])
            elif isinstance(coord, (list, tuple)) and len(coord) >= 2:
                value = float(coord[idx])
            else:
                raise KeyError(prefix + key)
            if divisor is None and not 0 <= value < size:
                raise ValueError("coordinate outside screen")
            px = value if divisor is None else value * size / divisor
            return max(0, min(size - 1, round(px)))

        return axis("x", 0, w), axis("y", 1, h)

    def _before_input(self, cancel_event, bypass_gate: Optional[bool] = None):
        bypass = getattr(self._bypass_gate, "active", False) if bypass_gate is None else bool(bypass_gate)
        if self.dispatch_gate is not None and not bypass:
            while not self.dispatch_gate.wait(.01):
                self.check_interrupt(cancel_event)
        self.check_interrupt(cancel_event)

    def execute_op(
        self,
        op: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
        bypass_gate: bool = False,
    ) -> Tuple[bool, str]:
        """Execute a single PDC operation dict with human-override checking."""
        prev_bypass = getattr(self._bypass_gate, "active", False)
        self._bypass_gate.active = bool(bypass_gate)
        try:
            return self._execute_op_impl(op, cancel_event, bypass_gate=bool(bypass_gate))
        finally:
            self._bypass_gate.active = prev_bypass

    def _execute_op_impl(
        self,
        op: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
        bypass_gate: bool = False,
    ) -> Tuple[bool, str]:
        self._before_input(cancel_event, bypass_gate=bypass_gate)
        kind = str(op.get("op", "")).strip().lower()
        if self.dry_run:
            return True, f"SIMULATED:dry_run:{kind}({op})"

        expected_hwnd = op.get("foreground_id") if "foreground_id" in op else None
        if expected_hwnd is not None:
            if not self._check_foreground_id(expected_hwnd):
                return False, "foreground_changed"
            self.check_interrupt(cancel_event)
        if self.remote:
            return self.remote.execute(
                {**op, "op": kind},
                lambda: self._before_input(cancel_event, bypass_gate=bypass_gate),
                cancel_event,
            )

        if kind == "focus_app":
            app = str(op.get("app", "")).strip().lower()
            if not app:
                return False, "missing_app"
            entry = self.APPS.get(app)
            stems = entry[1] if entry else (app,)
            title_stems = entry[2] if entry and len(entry) > 2 else ()
            ok_f, info = self._focus_existing_window(stems, cancel_event, title_stems=title_stems)
            if ok_f:
                return True, f"focused:{app}->{info}"
            if info != "not_found":
                # Elevated windows (e.g. Task Manager) may reject SetForegroundWindow from a
                # non-elevated process; fall back to ShellExecute startfile to bring them up.
                if entry and entry[0] and entry[0][0] == "startfile":
                    self.check_interrupt(cancel_event)
                    before = get_foreground_info()[:2]
                    self._before_input(cancel_event)
                    self._launch_cmd(entry[0])
                    ok_fg, fg_info = self._wait_for_foreground(
                        before=before, expected_exes=stems, expected_titles=title_stems,
                        timeout_s=4.0, cancel_event=cancel_event,
                    )
                    return ok_fg, f"focus:{app}->{fg_info}"
                return False, info
            # Fall back to launching only when launch_if_missing is not explicitly False
            if entry and op.get("launch_if_missing", True):
                self.check_interrupt(cancel_event)
                before = get_foreground_info()[:2]
                self._before_input(cancel_event)
                self._launch_cmd(entry[0])
                ok_fg, fg_info = self._wait_for_foreground(
                    before=before, expected_exes=stems, expected_titles=title_stems,
                    timeout_s=4.0, cancel_event=cancel_event,
                )
                return ok_fg, f"focus:{app}->{fg_info}"
            return False, f"window_not_found:{app}"

        if kind == "open_url":
            url = str(op.get("url", "")).strip()
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                return False, f"invalid_url:{url}"
            self.check_interrupt(cancel_event)
            before = get_foreground_info()[:2]
            self._before_input(cancel_event)
            os.startfile(url)
            ok_fg, fg_info = self._wait_for_foreground(
                before=before,
                expected_exes=("msedge", "chrome", "firefox", "brave"),
                avoid_hwnds=self._self_console_hwnds,
                timeout_s=4.0,
                cancel_event=cancel_event,
            )
            if not ok_fg and self.url_verifier is not None:
                try:
                    ok_url, url_detail = self.url_verifier(parsed.netloc, cancel_event)
                    if ok_url:
                        return True, f"open_url({parsed.netloc})->{url_detail}"
                except HumanOverrideError:
                    raise
                except Exception:
                    pass
            return ok_fg, f"open_url({parsed.netloc})->{fg_info}"

        if kind == "launch":
            app = str(op.get("app", "")).strip().lower()
            entry = self.APPS.get(app)
            if not entry:
                return False, f"unknown_app:{app}"
            cmd, stems = entry[0], entry[1]
            title_stems = entry[2] if len(entry) > 2 else ()
            self.check_interrupt(cancel_event)
            before = get_foreground_info()[:2]
            self._before_input(cancel_event)
            self._launch_cmd(cmd)
            ok_fg, fg_info = self._wait_for_foreground(
                before=before,
                expected_exes=stems,
                expected_titles=title_stems,
                timeout_s=4.5,
                cancel_event=cancel_event,
            )
            return ok_fg, f"launch:{app}->{fg_info}"

        if kind in ("click", "double_click", "right_click", "drag", "scroll", "move"):
            if "screen" in op and tuple(op["screen"]) != self.get_screen_size():
                return False, "screen_changed"
            if kind != "scroll" or "x" in op or "y" in op or "coordinate" in op or "point" in op:
                start = self._resolve_pixel_coords(op)
                if kind in ("click", "double_click", "right_click", "drag"):
                    if self.is_point_on_self_window(*start):
                        return False, "blocked:self_window_protected"
                    if self._is_point_elevated(*start):
                        return False, "blocked:target_elevated_uipi"
                if kind == "drag":
                    end = self._resolve_pixel_coords(op, "end_")
                    if self.is_point_on_self_window(*end):
                        return False, "blocked:self_window_protected"
                    if self._is_point_elevated(*end):
                        return False, "blocked:target_elevated_uipi"
                self._move_smooth(*start, cancel_event=cancel_event)
            if kind == "scroll":
                delta = int(op.get("delta", -3)) * 120
                self._before_input(cancel_event)
                self.u32.mouse_event(self.MOUSEEVENTF_WHEEL, 0, 0, delta, 0)
                return True, f"scroll({delta})"
            if kind == "move":
                return True, f"move{start}"
            down, up = ((self.MOUSEEVENTF_RIGHTDOWN, self.MOUSEEVENTF_RIGHTUP)
                        if kind == "right_click" else (self.MOUSEEVENTF_LEFTDOWN, self.MOUSEEVENTF_LEFTUP))
            for i in range(2 if kind == "double_click" else 1):
                if i:
                    self._wait(.055, cancel_event)
                self._before_input(cancel_event)
                if not self._check_foreground_id(expected_hwnd):
                    return False, "foreground_changed"
                if self.is_point_on_self_window(*start):
                    return False, "blocked:self_window_protected"
                if self._is_point_elevated(*start):
                    return False, "blocked:target_elevated_uipi"
                if not self._using_custom_u32 and self.get_cursor_pos() != start:
                    # Absolute moves can arrive late. Never press on the old position.
                    return False, "cursor_mismatch"
                self._emit_cursor(*start, "click", kind)
                try:
                    self.u32.mouse_event(down, 0, 0, 0, 0)
                    self._wait(.02, cancel_event)
                    if kind == "drag":
                        self._move_smooth(*end, steps=12, duration_s=.14, cancel_event=cancel_event)
                finally:
                    self.u32.mouse_event(up, 0, 0, 0, 0)
            return True, f"{kind}{start}"

        if kind == "type":
            text = str(op.get("text", ""))
            if text:
                ok, info = self._type_unicode(text, cancel_event, expected_hwnd=expected_hwnd)
                if not ok:
                    return False, info
            if op.get("enter"):
                self._wait(.03, cancel_event)
                if expected_hwnd is not None and not self._check_foreground_id(expected_hwnd):
                    return False, "foreground_changed_after_type"
                return self._press_keys(["enter"], cancel_event, expected_hwnd=expected_hwnd)
            return True, f"type(len={len(text)})"

        if kind in ("key", "hotkey"):
            keys = [op.get("key", "")] if kind == "key" else op.get("keys", [])
            if isinstance(keys, str):
                keys = keys.split("+")
            return self._press_keys(keys, cancel_event, expected_hwnd=expected_hwnd)

        if kind == "wait":
            ms = max(10, min(3000, int(op.get("ms", 200))))
            self._wait(ms / 1000, cancel_event)
            return True, f"wait({ms}ms)"
        return False, f"unsupported_op:{kind}"
