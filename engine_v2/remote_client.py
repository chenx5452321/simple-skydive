"""Authenticated Niri transport. Never retry input or redirect credentials."""
import io
import threading
import uuid
import time
from dataclasses import dataclass, field

import httpx
from PIL import Image


@dataclass
class Pending:
    owner: object
    requested: bool = False
    acknowledged: bool = False
    finished: threading.Event = field(default_factory=threading.Event)
    responded: threading.Event = field(default_factory=threading.Event)


class RemoteClient:
    def __init__(self, url, token):
        if not token or not token.isascii() or not token.isprintable() or " " in token:
            raise ValueError("Remote mode requires SKYDIVE_REMOTE_TOKEN or -RemoteToken")
        self._lock = threading.Lock()
        self._closing = False
        self.active = {}
        self.overlay = None
        self.capture_seq = 0
        self.cancel_results = {}
        self._unconfirmed = False
        self.http = httpx.Client(base_url=url.rstrip("/"), trust_env=False,
                                 timeout=httpx.Timeout(10, connect=2),
                                 headers={"Authorization": "Bearer " + token})

    def start_overlay(self, screen=None):
        if self.overlay is None:
            self.overlay = RemoteOverlay(self.http)
        if screen:
            self.overlay.screen = tuple(screen)
        return self.overlay

    def close(self):
        with self._lock:
            self._closing = True
            pending = list(self.active.values())
        self.cancel_active(wait=True)
        deadline = time.monotonic() + .5
        for item in pending:
            item.responded.wait(max(0, deadline - time.monotonic()))
        if self.overlay:
            self.overlay.stop()
        self.http.close()

    def health(self):
        status = self.http.get("/health").raise_for_status().json()
        if not status.get("ready"):
            raise RuntimeError("Niri session unavailable")
        return status

    def snapshot(self):
        return self.http.get("/state").raise_for_status().json()

    def frame(self, after_seq=None):
        boundary = self.capture_seq if after_seq is None else after_seq
        r = self.http.get(f"/frame?after_seq={int(boundary)}").raise_for_status()
        seq = int(r.headers["x-capture-seq"])
        with self._lock:
            if seq <= boundary or seq <= self.capture_seq:
                raise ValueError("stale remote frame")
            self.capture_seq = seq
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img.info.update(capture_seq=seq, captured_ns=int(r.headers["x-captured-ns"]))
        if "x-foreground-id" in r.headers:
            img.info["foreground_id"] = int(r.headers["x-foreground-id"])
        if "x-screen-orientation" in r.headers:
            img.info["orientation"] = r.headers["x-screen-orientation"]
        if "x-screen-transform" in r.headers:
            img.info["transform"] = r.headers["x-screen-transform"]
        sw, sh = int(r.headers["x-screen-width"]), int(r.headers["x-screen-height"])
        if self.overlay:
            self.overlay.screen = (sw, sh)
        return img, r.content, sw, sh

    def _cancel(self, ident, item):
        try:
            reply = self.http.post("/cancel", json={"id": ident}, timeout=.6)
            item.acknowledged = reply.is_success and reply.json().get("cancelled") == ident
        except (httpx.HTTPError, ValueError, RuntimeError):
            pass
        finally:
            with self._lock:
                if not item.acknowledged:
                    self._unconfirmed = True
                self.cancel_results[ident] = item.acknowledged
                if len(self.cancel_results) > 128:
                    self.cancel_results.pop(next(iter(self.cancel_results)))
                item.finished.set()
            if not item.acknowledged:
                print("[Niri] cancellation unconfirmed", flush=True)

    def cancel_active(self, owner=None, wait=False):
        waiting = []
        with self._lock:
            for ident, item in self.active.items():
                if owner is not None and owner is not item.owner:
                    continue
                if not item.requested:
                    item.requested = True
                    threading.Thread(target=self._cancel, args=(ident, item), daemon=True).start()
                waiting.append(item)
        if wait:
            deadline = time.monotonic() + 1.5
            for item in waiting:
                item.finished.wait(max(0, deadline - time.monotonic()))
            return all(item.acknowledged for item in waiting)

    def execute(self, op, check, owner=None):
        ident = uuid.uuid4().hex
        item = Pending(owner)
        done = item.responded
        result = []

        def send():
            try:
                check()
                if item.requested:
                    result.append((False, "remote_cancelled"))
                    return
                r = self.http.post("/action", json={"id": ident, "action": op})
                if r.is_success and r.json().get("ok"):
                    with self._lock:
                        self.capture_seq = max(self.capture_seq, r.json().get("capture_seq", 0))
                    result.append((True, "remote:" + op["op"]))
                else:
                    result.append((False, f"remote HTTP {r.status_code}: "
                                   + str(r.json().get("error", "failed"))[:80]))
            except Exception as exc:
                result.append((False, "remote:" + type(exc).__name__))
                if not item.requested:
                    self.cancel_active(owner, wait=True)
            finally:
                done.set()

        with self._lock:
            if self._unconfirmed or any(v.requested and not v.acknowledged for v in self.active.values()):
                return False, "remote_cancel_unconfirmed"
            if self._closing:
                return False, "remote_closed"
            check()
            self.active[ident] = item
        try:
            threading.Thread(target=send, daemon=True).start()
            while not done.wait(.001):
                check()
            check()
            return result[0]
        except Exception:
            self.cancel_active(owner, wait=True)
            raise
        finally:
            if item.requested and not item.finished.wait(1.5):
                with self._lock:
                    self._unconfirmed = True
            with self._lock:
                self.active.pop(ident, None)


class RemoteOverlay:
    """Latest update wins. Clears use a separate lane, including during a slow POST."""
    def __init__(self, http, layer="subtitle"):
        self.layer = layer
        self.layers = [RemoteOverlay(http, k) for k in ("status", "ring", "cursor", "key")] if layer == "subtitle" else []
        self.screen = (1920, 1080)
        self.http = http
        self.session = uuid.uuid4().hex
        self.lock = threading.Condition()
        self.seq = 0
        self.stream_id = ""
        self.pending = self.clearing = None
        self.closed = False
        self.workers = [threading.Thread(target=self._run, args=(clear,), daemon=True,
                                         name="subtitle-clear" if clear else "subtitle-send")
                        for clear in (False, True)]
        for thread in self.workers:
            thread.start()

    def status(self, text):
        if text:
            self.layers[0]._hud(text, 500, 20)
        else:
            self.layers[0].clear()

    def confirmation(self, text):
        self.layers[0]._hud(text, 500, 20, True)

    def target_ring(self, x, y, label=""):
        self.layers[1]._hud("◯" + (" " + label if label else ""), round(x*1000/self.screen[0]), round(y*1000/self.screen[1]))

    def click_pulse(self, x, y):
        self.target_ring(x, y)

    def drag_path(self, x, y, u, v):
        self.target_ring(u, v)

    def virtual_cursor(self, x, y, state="move", label=""):
        if len(self.layers) > 2:
            tag = ("◉ " if state == "click" else "▸ ") + (label or "SkyDive")
            self.layers[2]._hud(tag, round(x*1000/max(1, self.screen[0])), round(y*1000/max(1, self.screen[1])))

    def virtual_key(self, label):
        if len(self.layers) > 3 and label:
            self.layers[3]._hud(str(label)[:28], 500, 940)

    def _hud(self, text, x, y, confirmation=False):
        with self.lock:
            self.seq += 1
            self.stream_id = self.layer
            anchor = (
                "center" if self.layer == "ring"
                else "top_left" if self.layer == "cursor"
                else "bottom_center" if self.layer == "key"
                else "top_center"
            )
            self.pending = dict(action="update", layer=self.layer, session=self.session, seq=self.seq,
                                stream_id=self.layer, text=text[:512], x=x, y=y, streaming=False,
                                anchor=anchor, confirmation=confirmation)
            self.lock.notify_all()

    def update(self, event):
        with self.lock:
            if self.closed:
                return
            self.seq += 1
            self.stream_id = event.stream_id
            self.pending = dict(action="update", session=self.session, seq=self.seq, **vars(event))
            self.lock.notify_all()

    def clear(self):
        for layer in self.layers:
            layer.clear()
        with self.lock:
            self.pending = None
            if self.stream_id:
                self.seq += 1
                self.clearing = dict(action="clear", layer=self.layer, stream_id=self.stream_id, session=self.session, seq=self.seq)
                self.stream_id = ""
                self.lock.notify_all()

    def stop(self):
        for layer in self.layers:
            layer.stop()
        with self.lock:
            self.clear()
            self.closed = True
            self.lock.notify_all()
        for worker in self.workers:
            worker.join(.8)

    def _run(self, clear):
        field = "clearing" if clear else "pending"
        next_send = 0
        while True:
            with self.lock:
                self.lock.wait_for(lambda: self.closed or getattr(self, field))
                message = getattr(self, field)
                if message is None:
                    return
                delay = next_send-time.monotonic()
                if not clear and message["streaming"] and delay > 0:
                    self.lock.wait(delay)
                    continue
                setattr(self, field, None)
            try:
                self.http.post("/overlay", json=message, timeout=.35)
            except (httpx.HTTPError, RuntimeError, ValueError, UnicodeError):
                pass
            next_send = time.monotonic() + .032
