import threading
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest
from engine_v2 import executor as win
from engine_v2.executor import HumanOverrideError, PdcExecutor
from engine_v2.orchestrator import SkyDiveEngineV2
from engine_v2 import screen_broker as broker


@pytest.fixture
def ex(monkeypatch):
    monkeypatch.setattr(PdcExecutor, "_record_self_console", Mock())
    u32 = Mock()
    u32.GetAsyncKeyState.return_value = 0
    u32.MapVirtualKeyW.return_value = 0
    e = PdcExecutor(False, user32=u32)
    e.get_screen_size = lambda: (2000, 1200)
    e.get_cursor_pos = lambda: (20, 30)
    return e


@pytest.mark.parametrize("kind,button", [("drag", 2), ("double_click", 2), ("right_click", 8)])
def test_button_release_on_cancel(ex, kind, button):
    cancel = threading.Event()
    ex._move_smooth = Mock()
    ex.u32.mouse_event.side_effect = lambda *a: cancel.set()
    with pytest.raises(HumanOverrideError):
        ex.execute_op(dict(op=kind, x=100, y=200, end_x=400, end_y=500), cancel)
    assert [c.args[0] for c in ex.u32.mouse_event.call_args_list] == [button, button*2]


def test_drag_endpoint_scaling_and_override(ex):
    ex._move_smooth = Mock(side_effect=[None, HumanOverrideError()])
    with pytest.raises(HumanOverrideError):
        ex.execute_op(dict(op="drag", space="norm1000", x=1, y=-50, end_x=1000, end_y=500))
    assert [c.args for c in ex._move_smooth.call_args_list] == [(2, 0), (1999, 600)]
    assert ex.u32.mouse_event.call_args.args[0] == 4
    assert ex._resolve_pixel_coords(dict(x=1, y=1)) == (1, 1)


@pytest.mark.parametrize("op", ["scroll", "drag", "click"])
def test_cancel_after_positioning(ex, op):
    cancel = threading.Event()
    ex._move_smooth = Mock(side_effect=lambda *a, **kw: cancel.set())
    with pytest.raises(HumanOverrideError):
        ex.execute_op(dict(op=op, x=1, y=2, end_x=3, end_y=4), cancel)
    ex.u32.mouse_event.assert_not_called()


def test_chord_release_and_validation(ex):
    ex.is_self_console_focused = lambda: False
    ex.u32.VkKeyScanExW.return_value = 190
    assert ex._key_vk(".") == 190
    ex.u32.VkKeyScanExW.return_value = 46
    assert ex._key_vk(".") is None
    assert not ex.execute_op(dict(op="hotkey", keys=["ctrl", "impossible"]))[0]
    ex.u32.keybd_event.assert_not_called()
    cancel = threading.Event()
    ex.u32.keybd_event.side_effect = lambda *a: cancel.set() if a[0] == 16 else None
    with pytest.raises(HumanOverrideError):
        ex._press_keys(["ctrl", "shift", "v"], cancel)
    assert [(c.args[0], c.args[2]) for c in ex.u32.keybd_event.call_args_list] == [
        (17, 0), (16, 0), (16, 2), (17, 2)]


def test_console_and_unknown_foreground(ex, monkeypatch):
    for hwnd, exe in [(0, ""), (5, ""), (6, "WindowsTerminal.exe"), (8, "other.exe")]:
        ex.u32.GetAncestor.return_value = 9
        ex._self_console_hwnds.add(9)
        monkeypatch.setattr(win, "get_foreground_info", lambda: (hwnd, "", exe))
        assert not ex.execute_op(dict(op="key", key="enter"))[0]
    ex.u32.keybd_event.assert_not_called()


def test_cancel_clipboard_and_enter(ex, monkeypatch):
    ex.is_self_console_focused = lambda: False
    cancel = threading.Event()
    monkeypatch.setattr(win.subprocess, "run", lambda *a, **kw: cancel.set())
    with pytest.raises(HumanOverrideError):
        ex.execute_op(dict(op="type", text="abc", enter=True), cancel)
    ex.u32.keybd_event.assert_not_called()


@pytest.mark.parametrize("kind", ["launch", "focus_app", "open_url"])
def test_failed_foreground(ex, kind, monkeypatch):
    monkeypatch.setattr(win.subprocess, "Popen", Mock())
    monkeypatch.setattr(win.os, "startfile", Mock(), raising=False)
    ex._wait_for_foreground = Mock(return_value=(False, "timeout"))
    ex._focus_existing_window = Mock(return_value=(False, "not_found"))
    assert not ex.execute_op(dict(op=kind, app="browser", url="https://example.org"))[0]


def test_set_foreground_must_be_verified(ex, monkeypatch):
    gui = Mock()
    gui.EnumWindows.side_effect = lambda fn, arg: fn(12, arg)
    gui.GetWindowText.return_value = "Editor"
    gui.GetWindowRect.return_value = (0, 0, 900, 600)
    proc = Mock()
    proc.GetWindowThreadProcessId.return_value = (1, 22)
    for key, module in [("win32gui", gui), ("win32process", proc), ("win32con", Mock())]:
        monkeypatch.setitem(sys.modules, key, module)
    monkeypatch.setattr(broker, "_get_process_name", lambda pid: "notepad.exe")
    monkeypatch.setattr(win, "get_foreground_info", lambda: (13, "Editor", "notepad.exe"))
    assert not ex.execute_op(dict(op="focus_app", app="notepad"))[0]
    gui.SetForegroundWindow.assert_called_once_with(12)


def test_mouse_watch_before_first_move(ex):
    e = SkyDiveEngineV2("", "", False, False, False, False, "", "", "")
    e.executor = ex
    ex.reset_tracking()
    ex.get_cursor_pos = lambda: (90, 30)
    e._tracking = e._turn_cancel
    e._active_worker = threading.current_thread()
    watcher = threading.Thread(target=e._esc_watcher_loop, daemon=True)
    watcher.start()
    assert e._turn_cancel.wait(1)
    e._stop.set()
    watcher.join(1)
    e.vision.close()


def test_dpi_fallback(monkeypatch):
    libraries = SimpleNamespace(user32=Mock(), shcore=Mock())
    libraries.user32.SetProcessDpiAwarenessContext.return_value = 0
    libraries.shcore.SetProcessDpiAwareness.return_value = 0
    monkeypatch.setattr(broker.ctypes, "windll", libraries, raising=False)
    assert broker.initialize_dpi()
    libraries.shcore.SetProcessDpiAwareness.assert_called_once_with(2)


def test_self_window_click_and_drag_blocked(ex):
    ex._self_console_hwnds = {555}
    ex.u32.WindowFromPoint = Mock(return_value=555)
    ex.u32.GetAncestor = Mock(return_value=555)
    ex.u32.GetWindow = Mock(return_value=0)
    ok_click, msg_click = ex.execute_op({"op": "click", "space": "pixel", "x": 1200, "y": 18})
    assert not ok_click and msg_click == "blocked:self_window_protected"
    ex.u32.WindowFromPoint = Mock(side_effect=[100, 555])
    ex.u32.GetAncestor = Mock(side_effect=[100, 100, 555, 555])
    ok_drag, msg_drag = ex.execute_op({"op": "drag", "space": "pixel", "x": 200, "y": 200, "end_x": 1200, "end_y": 18})
    assert not ok_drag and msg_drag == "blocked:self_window_protected"
    ex.u32.mouse_event.assert_not_called()


