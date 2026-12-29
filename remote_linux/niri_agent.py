#!/usr/bin/env python3
"""Single-output Niri desktop bridge. Run as the graphical session user."""
import argparse
import hmac
import io
import ipaddress
import logging
import sys
import json
import re
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from PIL import Image


_operation = threading.local()
_clipboard_lock = threading.Lock()


def remaining(limit):
    deadline = getattr(_operation, "deadline", None)
    if deadline is None:
        return limit
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("operation deadline")
    return min(limit, seconds)


def run(*args, data=None):
    return subprocess.run(args, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          check=True, timeout=remaining(3)).stdout


def query(name):
    return json.loads(run("niri", "msg", "-j", name))


def action(*args):
    run("niri", "msg", "action", *args)


_PREFERRED_OUTPUT = os.getenv("SKYDIVE_NIRI_OUTPUT", "").strip()


def output(preferred_name=None):
    outputs = query("outputs")
    active = [(name, o) for name, o in outputs.items() if o.get("logical")]
    # Enforce single enabled output so capture, uinput absolute axes, and overlay share one display
    if len(active) != 1:
        raise ValueError("expected_one_enabled_output")
    name, o = active[0]
    target_name = preferred_name if preferred_name is not None else _PREFERRED_OUTPUT
    if target_name and name != target_name:
        raise ValueError("expected_one_enabled_output")
    mode = o["modes"][o["current_mode"]]
    logical = o["logical"]
    transform = str(logical.get("transform") or "Normal")
    w, h = mode["width"], mode["height"]
    if "90" in transform or "270" in transform:
        w, h = h, w
    orientation = "portrait" if h > w else "landscape"
    return dict(name=name, width=w, height=h, logical=logical, orientation=orientation, transform=transform)


def snapshot():
    def window(w):
        return dict(id=w.get("id"), app_id=w.get("app_id"), title=(w.get("title") or "")[:160],
                    workspace_id=w.get("workspace_id"), is_focused=w.get("is_focused"))
    return dict(output=output(), focused=window(query("focused-window") or {}),
                windows=[window(w) for w in query("windows")],
                workspaces=query("workspaces"))


def pause(stop, seconds=0):
    if stop.wait(seconds):
        raise InterruptedError()


class Capture:
    def __init__(self, node=None):
        self.capture_lock = threading.Lock()
        self.grim = bool(shutil.which("grim"))
        self.pipe = None
        if node:
            import gi
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
            Gst.init(None)
            self.pipe = Gst.parse_launch(
                f"pipewiresrc path={int(node)} ! videoconvert ! video/x-raw,format=RGB "
                "! appsink name=sink sync=false max-buffers=1 drop=true")
            self.pipe.set_state(Gst.State.PLAYING)

    def image(self, out):
        if self.pipe:
            sink = self.pipe.get_by_name("sink")
            clock = self.pipe.get_clock()
            boundary = clock.get_time() - self.pipe.get_base_time() if clock else None
            deadline = time.monotonic() + 1
            sample = None
            while boundary is not None and time.monotonic() < deadline:
                sample = sink.emit("try-pull-sample", max(0, int((deadline-time.monotonic())*1e9)))
                if not sample:
                    break
                pts = sample.get_buffer().pts
                if pts < 2**64-1:
                    segment = sample.get_segment()
                    running = segment.to_running_time(segment.format, pts)
                    if boundary <= running < 2**64-1:
                        break
                sample = None
            if sample:
                caps = sample.get_caps().get_structure(0)
                w, h = caps["width"], caps["height"]
                buf = sample.get_buffer()
                size = buf.get_size()
                return Image.frombytes("RGB", (w, h), buf.extract_dup(0, size), "raw", "RGB", size // h)
        if self.grim:
            try:
                return Image.open(io.BytesIO(run("grim", "-o", out["name"], "-t", "ppm", "-")))
            except (OSError, subprocess.SubprocessError):
                self.grim = False
        # Niri writes asynchronously and also replaces the clipboard; serialize with paste.
        with _clipboard_lock, tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "screen.png"
            action("screenshot-screen", "--path", str(path), "--show-pointer", "false",
                   "--send-notification", "false")
            for _ in range(100):
                try:
                    return Image.open(io.BytesIO(path.read_bytes())).convert("RGB")
                except OSError:
                    time.sleep(.01)
            raise TimeoutError()

    def frame(self):
        with self.capture_lock:
            return self._capture()

    def _capture(self):
        out = output()
        focus = (query("focused-window") or {}).get("id")
        img = self.image(out)
        out["foreground_id"] = focus if (query("focused-window") or {}).get("id") == focus else 0
        # Preserve sharpness for both vertical/portrait (e.g. 1080x1920) and landscape displays
        box = (800, 1280) if img.height > img.width else (1280, 800)
        img.thumbnail(box, Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=82)
        return out, buf.getvalue()


ALIASES = dict(super="leftmeta", meta="leftmeta", win="leftmeta", mod="leftmeta",
               ctrl="leftctrl", control="leftctrl", shift="leftshift", alt="leftalt",
               escape="esc", media_next="nextsong", media_prev="previoussong",
               play_pause="playpause", volume_up="volumeup", volume_down="volumedown",
               media_stop="stopcd")
ALIASES.update({"return": "enter", "del": "delete", ".": "dot", ",": "comma",
                "/": "slash", "-": "minus", "=": "equal", "[": "leftbrace", "]": "rightbrace"})


class Input:
    def __init__(self, pointer_transform="auto"):
        from evdev import AbsInfo, UInput, ecodes as e
        self.e = e
        self.pointer_transform = str(pointer_transform or "auto").strip().lower()
        self.last_abs = None
        self.codes = {k[4:].lower(): v for k, v in e.ecodes.items()
                      if k.startswith("KEY_") and 0 < v < e.BTN_MISC}
        self.kbd = UInput({e.EV_KEY: sorted(set(self.codes.values()))}, name="SkyDive keyboard")
        axis = AbsInfo(0, 0, 65535, 0, 0, 0)
        self.mouse = UInput({e.EV_ABS: [(e.ABS_X, axis), (e.ABS_Y, axis)],
                             e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE],
                             e.EV_REL: [e.REL_WHEEL, e.REL_HWHEEL]}, name="SkyDive pointer")
        time.sleep(.35)

    def keys(self, keys, stop):
        if isinstance(keys, str):
            keys = keys.split("+")
        names = [k.strip().lower().removeprefix("arrow") for k in keys]
        codes = [self.codes[ALIASES.get(k, k)] for k in names]
        if not codes or len(codes) > 16:
            raise ValueError("empty_chord")
        held = []
        try:
            for code in codes:
                pause(stop)
                self.kbd.write(self.e.EV_KEY, code, 1)
                held.append(code)
                self.kbd.syn()
            pause(stop, .022)
        finally:
            for code in reversed(held):
                self.kbd.write(self.e.EV_KEY, code, 0)
                self.kbd.syn()

    def type_text(self, text, stop):
        data = text.encode()
        app = (query("focused-window") or {}).get("app_id") or ""
        terminal = matches(app, "terminal")
        pause(stop)
        with _clipboard_lock:
            try:
                # Avoid argv exposure. wl-copy forks, so never leave a captured pipe open.
                subprocess.run(["wl-copy", "--type", "text/plain;charset=utf-8"], input=data,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=remaining(2))
            except (OSError, subprocess.SubprocessError):
                for i in range(0, len(text), 32):
                    pause(stop)
                    run("wtype", "-", data=text[i:i+32].encode())
                return
            pause(stop, .04)
            self.keys("ctrl+shift+v" if terminal else "ctrl+v", stop)
            pause(stop, .1)

    def pointer(self, op, stop):
        e, mouse = self.e, self.mouse
        kind = op["op"]
        if kind != "scroll" or "x" in op:
            out = output()
            w, h = out["width"], out["height"]
            if op.get("screen", [w, h]) != [w, h]:
                raise ValueError("screen_changed")

            def point(prefix):
                x, y = float(op[prefix+"x"]), float(op[prefix+"y"])
                space = op.get("space", "pixel")
                if space == "logical":
                    x *= w / out["logical"]["width"]
                    y *= h / out["logical"]["height"]
                elif space in ("norm1000", "0-1000", "0-1"):
                    scale = 1 if space == "0-1" else 1000
                    x, y = x*w/scale, y*h/scale
                elif space != "pixel":
                    raise ValueError("unknown_space")
                return min(w-1, max(0, round(x))), min(h-1, max(0, round(y)))

            def _apply_ptr_transform(ax, ay):
                pt = getattr(self, "pointer_transform", "auto")
                if pt == "90":
                    return ay, 65535 - ax
                if pt == "270":
                    return 65535 - ay, ax
                if pt == "180":
                    return 65535 - ax, 65535 - ay
                return ax, ay

            def move(x, y):
                pause(stop)
                raw_ax, raw_ay = round((x+.5)*65535/w), round((y+.5)*65535/h)
                target = _apply_ptr_transform(
                    max(0, min(65535, raw_ax)),
                    max(0, min(65535, raw_ay)),
                )

                def emit(ax, ay):
                    mouse.write(e.EV_ABS, e.ABS_X, ax)
                    mouse.write(e.EV_ABS, e.ABS_Y, ay)
                    mouse.syn()
                    self.last_abs = (ax, ay)

                if target == getattr(self, "last_abs", None):
                    ax, ay = target
                    emit(ax+1 if ax < 65535 else ax-1, ay)
                emit(*target)

            x, y = point("")
            if kind == "drag":
                tx, ty = point("end_")
            move(x, y)
            pause(stop, .016)
        if kind == "move":
            return
        if kind == "scroll":
            pause(stop)
            mouse.write(e.EV_REL, e.REL_WHEEL, int(op.get("delta", -3)))
            if op.get("delta_x"):
                mouse.write(e.EV_REL, e.REL_HWHEEL, int(op["delta_x"]))
            mouse.syn()
            return
        button = e.BTN_RIGHT if kind == "right_click" else e.BTN_LEFT
        for i in range(2 if kind == "double_click" else 1):
            pause(stop, .045 if i else 0)
            try:
                mouse.write(e.EV_KEY, button, 1)
                mouse.syn()
                pause(stop, .02)
                if kind == "drag":
                    for j in range(1, 17):
                        move(x+(tx-x)*j/16, y+(ty-y)*j/16)
                        pause(stop, .009)
            finally:
                mouse.write(e.EV_KEY, button, 0)
                mouse.syn()


APPS = {
    "browser": ("firefox", "chromium", "google-chrome", "brave", "librewolf", "zen", "vivaldi", "microsoft-edge"),
    "terminal": ("foot", "kitty", "alacritty", "konsole", "ghostty", "wezterm", "gnome-terminal", "kgx"),
    "calc": ("kcalc", "gnome-calculator", "qalculate-gtk", "galculator"),
    "notepad": ("kate", "gedit", "mousepad", "gnome-text-editor"),
    "explorer": ("dolphin", "nautilus", "thunar", "pcmanfm"),
    "vscode": ("code", "codium"),
}


def matches(app_id, app):
    stem = app_id.lower().split(".")[-1]
    desktop_ids = {"calculator": "gnome-calculator", "texteditor": "gnome-text-editor",
                   "terminal": "gnome-terminal", "brave-browser": "brave", "footclient": "foot",
                   "google-chrome-stable": "google-chrome", "firefox-esr": "firefox"}
    return (app_id.lower() == app or stem == app or
            desktop_ids.get(stem, stem) in APPS.get(app, (app,)))


def application(op, stop):
    kind = op["op"]
    app = "browser" if kind == "open_url" else op["app"].strip().lower()
    if not app:
        raise ValueError("missing_app")
    previous = {}
    if kind != "focus_app":
        previous = {w["id"]: (w.get("title"), bool(w.get("is_focused")))
                    for w in query("windows") if matches(w.get("app_id") or "", app)}
    if kind == "open_url":
        url = urlsplit(op["url"])
        if url.scheme not in ("http", "https") or not url.hostname:
            raise ValueError("invalid_url")
        pause(stop)
        action("spawn", "--", "xdg-open", op["url"])
    elif kind == "launch":
        choices = APPS.get(app, (app,) if any(app in group for group in APPS.values()) else ())
        exe = next((x for x in choices if shutil.which(x)), None)
        if not exe:
            raise ValueError("app_unavailable")
        pause(stop)
        action("spawn", "--", exe)
    if kind != "focus_app":
        pause(stop, .2)
    for _ in range(45):
        pause(stop)
        windows = [w for w in query("windows") if matches(w.get("app_id") or "", app)]
        if kind != "focus_app":
            windows = [w for w in windows if w["id"] not in previous
                       or w.get("title") != previous[w["id"]][0]
                       or (w.get("is_focused") and not previous[w["id"]][1])]
        if windows:
            target = max(windows, key=lambda w: (
                w["id"] not in previous,
                bool(w.get("is_focused")), w["id"]))
            pause(stop)
            action("focus-window", "--id", str(target["id"]))
            pause(stop, .05)
            if (query("focused-window") or {}).get("id") == target["id"]:
                return
        elif kind == "focus_app":
            break
        pause(stop, .08)
    raise ValueError("focus_failed")


def execute(dev, op, stop):
    pause(stop)
    kind = op["op"]
    if "foreground_id" in op and (query("focused-window") or {}).get("id") != op["foreground_id"]:
        raise ValueError("foreground_changed")
    if kind in ("focus_workspace", "focus_window", "move_window_to_workspace"):
        args = [kind.replace("_", "-")]
        if kind != "focus_workspace" and (kind == "focus_window" or "window_id" in op):
            ident = int(op["window_id"])
            if ident <= 0:
                raise ValueError()
            args.extend(["--id", str(ident)])
        if kind != "focus_window":
            workspace = str(op["workspace"]).strip()
            if not workspace or workspace.startswith("-"):
                raise ValueError()
            args.append(workspace)
        action(*args)
    elif kind in ("focus_app", "launch", "open_url"):
        application(op, stop)
    elif kind in ("key", "hotkey"):
        dev.keys(op["key" if kind == "key" else "keys"], stop)
    elif kind == "type":
        if op.get("text"):
            dev.type_text(op["text"], stop)
        if op.get("enter"):
            if "foreground_id" in op and (query("focused-window") or {}).get("id") != op["foreground_id"]:
                raise ValueError("foreground_changed")
            dev.keys("enter", stop)
    elif kind in ("move", "drag", "click", "double_click", "right_click", "scroll"):
        dev.pointer(op, stop)
    elif kind == "wait":
        pause(stop, min(3, max(0, int(op.get("ms", 200))/1000)))
    else:
        raise ValueError("unsupported_operation")

def session_ready(capture, device):
    for key in ("XDG_RUNTIME_DIR", "WAYLAND_DISPLAY", "NIRI_SOCKET"):
        if not os.getenv(key):
            raise RuntimeError("Missing " + key + " in the Niri session")
    runtime = Path(os.environ["XDG_RUNTIME_DIR"])
    if not runtime.is_dir() or not (runtime / os.environ["WAYLAND_DISPLAY"]).is_socket():
        raise RuntimeError("Invalid Wayland runtime directory or display socket")
    if not Path(os.environ["NIRI_SOCKET"]).is_socket():
        raise RuntimeError("Invalid NIRI_SOCKET")
    snapshot()
    if capture is not None:
        capture.frame()
        # SYN exercises both UInput descriptors without any keys or motion.
        device.mouse.syn()
        device.kbd.syn()


def validate_bind(host, allow):
    if not allow and host != "localhost" and not ipaddress.ip_address(host).is_loopback:
        raise ValueError("Non-loopback bind requires --allow-remote-bind")


class WaylandOverlay:
    """A separate process owns GTK. A slow compositor never blocks HTTP input."""
    def __init__(self):
        self.ready = threading.Event()
        self.condition = threading.Condition()
        self.messages = {}
        self.process = None
        self.error = "starting"
        threading.Thread(target=self._run, name="wayland-subtitles", daemon=True).start()
        if not self.ready.wait(2):
            self.error = "helper startup timeout"

    def _run(self):
        try:
            helper = Path(__file__).with_name("wayland_overlay.py")
            with subprocess.Popen([sys.executable, str(helper)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  env={**os.environ, "GDK_BACKEND": "wayland"}) as proc:
                if proc.stdout.readline().strip() != b"ready":
                    self.error = "GTK3 layer-shell helper unavailable"
                    return
                self.process = proc
                self.error = ""
                self.ready.set()
                while proc.poll() is None:
                    with self.condition:
                        if not self.condition.wait_for(lambda: self.messages, timeout=1):
                            continue
                        _, message = self.messages.popitem()
                    proc.stdin.write(json.dumps(message).encode() + b"\n")
                    proc.stdin.flush()
        except OSError:
            self.error = "helper I/O failed"
        finally:
            self.ready.set()

    def status(self):
        alive = self.process is not None and self.process.poll() is None
        return {"available": alive, "detail": "gtk-layer-shell" if alive else self.error or "helper exited"}

    def post(self, message):
        with self.condition:
            self.messages[message["layer"]] = message
            self.condition.notify()


class DuplicateAction(Exception):
    pass


class CaptureMailbox:
    """Coalesce simultaneous readers. Sequence numbers are reserved before capture."""
    def __init__(self, capture):
        self.capture = capture
        self.cv = threading.Condition()
        self.started = self.finished = 0
        self.requested = self.closed = False
        self.worker = threading.Thread(target=self._run, name="capture", daemon=True)
        self.worker.start()

    def frame(self, after_seq=0):
        with self.cv:
            # A capture already in progress may predate the caller's input.
            boundary = max(after_seq, self.started)
            self.requested = True
            self.cv.notify_all()
            if not self.cv.wait_for(lambda: self.closed or self.finished > boundary, 5) or self.closed:
                raise TimeoutError()
            if self.error:
                raise self.error
            return self.latest

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.requested)
                if self.closed:
                    return
                self.requested = False
                self.started += 1
            timestamp = max(time.monotonic_ns(), getattr(self, "_last_ts", 0) + 1)
            self._last_ts = timestamp
            try:
                out, jpeg = self.capture.frame()
                latest = dict(out, capture_seq=self.started, captured_ns=timestamp), jpeg
                error = None
            except Exception as exc:
                latest, error = None, exc
            with self.cv:
                self.latest, self.error, self.finished = latest, error, self.started
                self.cv.notify_all()

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.worker.join(.5)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    operation_timeout = 7

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


    def __init__(self, addr, token, capture, device, overlay=None):
        if not token or not token.isascii() or not token.isprintable() or " " in token:
            raise ValueError("A nonempty ASCII bearer token without whitespace is required")
        self.auth = ("Bearer " + token).encode()
        self.capture, self.device = capture, device
        self.overlay = overlay
        self.overlay_lock = threading.Lock()
        self.sequences = {}
        self.owners = {}
        self.serial = threading.Lock()
        self.registry = threading.Lock()
        self.pending = {}
        self.tombstones = {}
        self.slots = threading.BoundedSemaphore(24)
        super().__init__(addr, Handler)
        self.frames = CaptureMailbox(capture)

    def server_close(self):
        if hasattr(self, "frames"):
            self.frames.close()
        super().server_close()

    def overlay_status(self):
        return self.overlay.status() if self.overlay else {"available": False, "detail": "disabled"}

    def display(self, data):
        kind, stream = data["action"], data["stream_id"]
        if kind not in ("clear", "update") or not isinstance(stream, str) or not 0 < len(stream) <= 80:
            raise ValueError()
        layer = data.get("layer", "subtitle")
        if layer not in ("subtitle", "status", "ring", "cursor", "key"):
            raise ValueError()
        message = {"action": kind, "stream_id": stream, "layer": layer}
        if kind == "update":
            text = data["text"]
            if not isinstance(text, str) or len(text) > 512 or "\x00" in text:
                raise ValueError()
            text.encode("utf8")
            anchor = data.get("anchor", "auto")
            if anchor not in ("auto", "top_left", "top_right", "center", "bottom_left",
                              "bottom_right", "bottom_center", "top_center", "center_left", "center_right"):
                raise ValueError()
            message.update(confirmation=bool(data.get("confirmation")), text=text, streaming=bool(data.get("streaming", False)), anchor=anchor,
                           x=max(0, min(1000, int(data.get("x", 500)))),
                           y=max(0, min(1000, int(data.get("y", 920)))))
        with self.overlay_lock:
            # Clear and update requests travel on independent connections.
            if "session" in data:
                session, seq = data["session"], data["seq"]
                if not isinstance(session, str) or len(session) > 80 or not isinstance(seq, int):
                    raise ValueError()
                if seq <= self.sequences.get(session, -1):
                    return False
                self.sequences[session] = seq
                if len(self.sequences) > 32:
                    self.sequences.pop(next(iter(self.sequences)))
            if not self.overlay_status()["available"]:
                return False
            if kind == "clear" and self.owners.get(layer) != data.get("session"):
                return False
            self.owners[layer] = data.get("session") if kind == "update" else None
            self.overlay.post(message)
            return True

    def dispatch(self, ident, op):
        with self.registry:
            now = time.monotonic()
            self.tombstones = {k: expiry for k, expiry in self.tombstones.items() if expiry > now}
            if op is None:
                if ident in self.pending:
                    self.pending[ident].set()
                else:
                    self.tombstones[ident] = now + 30
                return
            if ident in self.pending:
                raise DuplicateAction()
            if ident in self.tombstones:
                raise InterruptedError()
            stop = self.pending[ident] = threading.Event()

        # Deadline includes queuing. Keep the entry and input lock until all
        # releases have run, even when a subprocess is slow to exit.
        deadline = time.monotonic() + self.operation_timeout
        expired = threading.Event()

        def expire():
            expired.set()
            stop.set()

        timer = threading.Timer(self.operation_timeout, expire)
        timer.daemon = True
        timer.start()
        _operation.deadline = deadline
        try:
            while not self.serial.acquire(timeout=.02):
                pause(stop)
            try:
                pause(stop)
                execute(self.device, op, stop)
                pause(stop)
            finally:
                self.serial.release()
        except (InterruptedError, subprocess.TimeoutExpired):
            if expired.is_set() or time.monotonic() >= deadline:
                raise TimeoutError("operation deadline")
            raise
        finally:
            del _operation.deadline
            timer.cancel()
            with self.registry:
                self.pending.pop(ident, None)
                self.tombstones[ident] = time.monotonic() + 30


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 15

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
            # The client can close a keep-alive stream during shutdown.
            return

    def log_message(self, *args):
        pass

    def reply(self, status, obj, out=None):
        body = obj if out else json.dumps(obj).encode()
        self.send_response(status)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", "image/jpeg" if out else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if out:
            self.send_header("X-Capture-Seq", str(out["capture_seq"]))
            self.send_header("X-Captured-Ns", str(out["captured_ns"]))
            self.send_header("X-Foreground-Id", str(out.get("foreground_id") or 0))
            for key in ("width", "height"):
                self.send_header("X-Screen-"+key, str(out[key]))
                self.send_header("X-Logical-"+key, str(out["logical"][key]))
            self.send_header("X-Screen-Orientation", str(out.get("orientation", "landscape")))
            self.send_header("X-Screen-Transform", str(out.get("transform", "Normal")))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        headers = self.headers.get_all("Authorization", [])
        if len(headers) == 1 and hmac.compare_digest(headers[0].encode(), self.server.auth):
            return True
        self.close_connection = True
        lengths = self.headers.get_all("Content-Length", [])
        if (self.command == "POST" and "Expect" not in self.headers
                and "Transfer-Encoding" not in self.headers and len(lengths) == 1
                and re.fullmatch(r"[0-9]{1,4}", lengths[0]) and int(lengths[0]) <= 4096):
            self.connection.settimeout(.15)
            try:
                self.rfile.read(int(lengths[0]))
            except OSError:
                pass
        self.reply(401, {"error": "unauthorized"})
        return False

    def handle_expect_100(self):
        return self.authorized() and super().handle_expect_100()

    def do_GET(self):
        s = self.server
        try:
            if not self.authorized():
                return
            if self.command == "GET" and ("Transfer-Encoding" in self.headers or
                                          self.headers.get("Content-Length", "0") != "0"):
                self.close_connection = True
                return self.reply(400, {"error": "unexpected_body"})
            if self.command == "GET" and self.path == "/health":
                try:
                    session_ready(s.capture, s.device)
                except Exception as exc:
                    reason = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                    logging.error("Niri readiness failed: %s", reason)
                    return self.reply(503, {"ready": False, "error": reason})
                return self.reply(200, {"ready": True, "ipc": True, "capture": True, "uinput": True,
                                        "overlay": s.overlay_status()})
            frame = re.fullmatch(r"/frame(?:[?]after_seq=([0-9]{1,18}))?", self.path)
            if self.command == "GET" and frame:
                out, jpeg = s.frames.frame(int(frame[1] or 0))
                return self.reply(200, jpeg, out)
            if self.command == "GET" and self.path == "/state":
                return self.reply(200, snapshot())
            if self.command == "POST" and self.path in ("/action", "/cancel", "/overlay"):
                self.close_connection = True
                if len(self.headers.get_all("Content-Length", [])) != 1:
                    return self.reply(400, {"error": "bad_length"})
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 1048576 or "Transfer-Encoding" in self.headers:
                    self.close_connection = True
                    return self.reply(400, {"error": "bad_length"})
                data = json.loads(self.rfile.read(n))
                self.close_connection = False
                if self.path == "/overlay":
                    return self.reply(200, {"ok": True, "displayed": s.display(data)})
                ident = data["id"]
                if not isinstance(ident, str) or not 1 <= len(ident) <= 64:
                    raise ValueError()
                if self.path == "/cancel":
                    s.dispatch(ident, None)
                    return self.reply(200, {"cancelled": ident})
                if not isinstance(data.get("action"), dict):
                    raise ValueError()
                s.dispatch(ident, data["action"])
                return self.reply(200, {"ok": True, "capture_seq": s.frames.started})
            self.close_connection = True
            self.reply(404, {})
        except DuplicateAction:
            self.reply(409, {"error": "duplicate_action"})
        except TimeoutError:
            self.reply(504, {"error": "timeout"})
        except InterruptedError:
            self.reply(409, {"error": "cancelled"})
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            reason = str(exc)
            self.reply(400, {"error": reason if reason in (
                "app_unavailable", "focus_failed", "screen_changed", "expected_one_enabled_output",
                "foreground_changed", "invalid_url", "unsupported_operation") else "invalid_request"})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            self.reply(503, {"error": type(exc).__name__})

    do_POST = do_GET


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8790, type=int)
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--allow-remote-bind", action="store_true")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--output", default=os.getenv("SKYDIVE_NIRI_OUTPUT", ""))
    parser.add_argument("--pointer-transform", choices=("auto", "none", "90", "180", "270"),
                        default=os.getenv("SKYDIVE_POINTER_TRANSFORM", "auto"))
    parser.add_argument("--pipewire-node", type=int, default=os.getenv("SKYDIVE_PIPEWIRE_NODE"))
    args, unknown = parser.parse_known_args()
    if unknown:
        parser.error("Unsupported options. Use SKYDIVE_REMOTE_TOKEN or --token-file.")
    _PREFERRED_OUTPUT = args.output.strip()
    if args.host == "localhost":
        args.host = "127.0.0.1"
    validate_bind(args.host, args.allow_remote_bind)
    token = args.token_file.read_text().strip() if args.token_file else os.getenv("SKYDIVE_REMOTE_TOKEN")
    if not token:
        parser.error("Set SKYDIVE_REMOTE_TOKEN or --token-file")
    session_ready(None, None)
    capture, device = Capture(args.pipewire_node), Input(pointer_transform=args.pointer_transform)
    session_ready(capture, device)
    overlay = None if args.no_overlay else WaylandOverlay()
    with Server((args.host, args.port), token, capture, device, overlay) as server:
        server.serve_forever()
