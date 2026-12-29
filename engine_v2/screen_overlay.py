"""Click-through Windows subtitle surface. All native resources belong to one thread."""
from dataclasses import dataclass, field
import ctypes as c
from ctypes import wintypes as w
from functools import lru_cache
import os
from pathlib import Path
import re
import struct
import threading
import time

from PIL import Image, ImageDraw, ImageFont

from engine_v2.subtitles import SayStreamEvent


@lru_cache(maxsize=12)
def _font(size):
    root = Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts"
    for name in ("msyh.ttc", "msyhl.ttc", "simhei.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(str(root / name) if name != "DejaVuSans.ttf" else name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def wrap(text, font, width):
    lines = []
    for paragraph in text.expandtabs(2).split("\n"):
        line = ""
        for token in re.findall(r"[A-Za-z0-9_]+|.", paragraph):
            if line and font.getlength(line + token) > width:
                lines.append(line.rstrip())
                line = ""
            if not line and token.isspace():
                continue
            if font.getlength(token) > width:
                for char in token:
                    if line and font.getlength(line + char) > width:
                        lines.append(line)
                        line = ""
                    line += char
            else:
                line += token
        lines.append(line.rstrip())
    return lines


def render_bubble(text, streaming=True, scale=1.0, screen=(1920, 1080)):
    def px(n):
        return max(1, round(n * scale))

    font = _font(px(21))
    accent = px(5)
    pad_l, pad_r, dot, inset = px(16) + accent, px(16), px(12), px(12)
    shadow = px(4)
    limit = max(1, min(px(456), screen[0] - 2 * inset - shadow) - pad_l - pad_r - dot)
    lines = wrap(text[-512:], font, limit)
    stride = px(30)
    lines = lines[-max(1, (screen[1] - 4 * inset) // stride):]
    body_w = min(px(456), screen[0] - shadow, round(max(font.getlength(line) for line in lines) + .5) + pad_l + pad_r + dot)
    body_h = min(screen[1] - shadow, 2 * inset + stride * len(lines))
    width, height = body_w + shadow, body_h + shadow
    image = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(image)
    radius = px(12)
    # Soft drop shadow + outer border + warm paper-white body + terracotta left accent bar
    draw.rounded_rectangle((shadow, shadow, width - 1, height - 1), radius, fill=(24, 22, 19, 88))
    draw.rounded_rectangle((0, 0, body_w - 1, body_h - 1), radius, fill=(250, 247, 242, 242),
                           outline="#8A8073", width=px(2))
    draw.rounded_rectangle((px(2), px(2), body_w - 1 - px(2), body_h - 1 - px(2)), max(1, radius - px(2)),
                           outline="#D8D1C5", width=px(1))
    draw.rounded_rectangle((px(5), px(8), px(5) + accent, body_h - px(8)), px(2), fill="#B85A3F")
    for i, line in enumerate(lines):
        draw.text((pad_l, inset + i * stride + stride // 2), line, font=font, fill="#1E1D1B", anchor="lm")
    if streaming:
        x, y, r = body_w - pad_r // 2 - px(4), inset + stride // 2, px(3.5)
        draw.ellipse((x - r, y - r, x + r, y + r), fill="#B85A3F")
    return image


def render_bubble_stack(events, scale=1.0, screen=(1920, 1080)):
    """Render 1..N subtitle bubbles stacked upward (oldest at top, newest at bottom)."""
    if not isinstance(events, (list, tuple)):
        events = (events,)
    items = [e for e in events if e and getattr(e, "text", "")]
    if not items:
        return Image.new("RGBA", (1, 1)), (0, 0)
    newest = items[-1]
    if len(items) == 1:
        img = render_bubble(newest.text, newest.streaming, scale, screen)
        return img, position(newest, img.size, screen, scale)

    gap = max(4, round(8 * scale))
    margin = max(4, round(12 * scale))
    rendered = []
    for idx, ev in enumerate(items):
        is_last = (idx == len(items) - 1)
        b = render_bubble(ev.text, bool(ev.streaming and is_last), scale, screen)
        if not is_last:
            # Slightly soften older stacked lines so the newest bottom line leads visually
            r, g, bl, a = b.split()
            a = a.point(lambda v: int(v * 0.86))
            b = Image.merge("RGBA", (r, g, bl, a))
        rendered.append(b)

    # Trim oldest bubbles if total stack exceeds viewport height
    max_h = max(64, screen[1] - 2 * margin)
    kept = []
    total_h = 0
    for b in reversed(rendered):
        extra = b.height + (gap if kept else 0)
        if kept and total_h + extra > max_h:
            break
        kept.append(b)
        total_h += extra
    kept.reverse()

    stack_w = max(b.width for b in kept)
    stack_h = sum(b.height for b in kept) + gap * (len(kept) - 1)
    canvas = Image.new("RGBA", (stack_w, stack_h))

    # Align horizontally according to newest bubble's x/anchor
    anchor = newest.anchor
    if anchor == "auto":
        horiz = "left" if newest.x < 400 else "right" if newest.x > 600 else "center"
    else:
        _, _, horiz = anchor.partition("_")

    y_cur = 0
    for b in kept:
        if horiz == "right":
            x_off = stack_w - b.width
        elif horiz == "center":
            x_off = (stack_w - b.width) // 2
        else:
            x_off = 0
        canvas.alpha_composite(b, (x_off, y_cur))
        y_cur += b.height + gap

    # Anchor bottom-most (newest) bubble at its natural spot and push older lines UPWARD
    newest_h = kept[-1].height
    base_x, base_y = position(newest, (stack_w, newest_h), screen, scale)
    stack_y = max(margin, min(screen[1] - stack_h - margin, base_y - (stack_h - newest_h)))
    return canvas, (base_x, stack_y)


def position(event, size, screen, scale=1.0):
    x, y = event.x, event.y
    anchor = event.anchor
    if anchor == "auto":
        horizontal = "left" if x < 400 else "right" if x > 600 else "center"
        vertical = "top" if y < 500 else "bottom"
    else:
        vertical, _, horizontal = anchor.partition("_")

    def axis(coord, span, length, side):
        offset = 0 if side in ("left", "top") else length if side in ("right", "bottom") else length/2
        margin = max(0, min(round(12*scale), (span-length)//2))
        return max(margin, min(span-length-margin, round(coord*span/1000-offset)))

    return axis(x, screen[0], size[0], horizontal), axis(y, screen[1], size[1], vertical)


@dataclass(frozen=True)
class HudEvent:
    kind: str
    text: str = ""
    points: tuple = ()
    started: float = field(default_factory=time.monotonic)
    streaming: bool = False


def render_hud(event, screen, scale=1):
    if event.kind in ("status", "confirmation"):
        if event.kind == "confirmation":
            image = render_bubble(event.text, False, scale, screen)
        else:
            font = _font(round(15*scale))
            width, height = round(font.getlength(event.text)+38*scale), round(34*scale)
            image = Image.new("RGBA", (width, height))
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((0, 0, width-1, height-1), height//2, "#FAF7F2", "#D8D1C5")
            draw.text((width//2, height//2), event.text, "#1E1D1B", font=font, anchor="mm")
        return image, ((screen[0]-image.width)//2, round(14*scale))
    if event.kind == "virtual_key":
        font = _font(max(12, round(17*scale)))
        label = event.text[:28]
        pad_x = round(18*scale)
        width = max(round(68*scale), round(font.getlength(label) + pad_x*2 + 24*scale))
        height = round(40*scale)
        shadow = max(2, round(3*scale))
        image = Image.new("RGBA", (width + shadow, height + shadow))
        draw = ImageDraw.Draw(image)
        rad = round(10*scale)
        draw.rounded_rectangle((shadow, shadow, width + shadow - 1, height + shadow - 1), rad, fill=(24, 22, 19, 86))
        draw.rounded_rectangle((0, 0, width - 1, height - 1), rad, fill=(250, 247, 242, 244),
                               outline="#8A8073", width=max(1, round(2*scale)))
        draw.rounded_rectangle((round(6*scale), round(8*scale), round(11*scale), height - round(8*scale)),
                               round(2*scale), fill="#B85A3F")
        draw.text((round(20*scale), height // 2), label, "#1E1D1B", font=font, anchor="lm")
        return image, ((screen[0] - image.width) // 2, max(round(14*scale), screen[1] - image.height - round(68*scale)))
    if event.kind == "virtual_cursor":
        x, y = event.points[:2]
        pad = round(24*scale)
        tag = event.text[:14] if event.text else "SkyDive"
        font = _font(max(11, round(12*scale)))
        tag_w = round(font.getlength(tag) + 16*scale)
        tag_h = round(22*scale)
        w_img = pad + round(32*scale) + tag_w
        h_img = pad + round(44*scale)
        image = Image.new("RGBA", (w_img, h_img))
        draw = ImageDraw.Draw(image)
        ox, oy = pad, pad
        if event.streaming:
            t = min(1.0, (time.monotonic() - event.started) / 0.28)
            r = round((10 + 14 * t) * scale)
            draw.ellipse((ox - r, oy - r, ox + r, oy + r), outline=(184, 90, 63, int(235 * (1 - 0.65 * t))), width=max(2, round(2*scale)))
        # Crisp pointer polygon with hotspot strictly at (ox, oy)
        s = scale
        pts = [
            (ox, oy),
            (ox, oy + round(24*s)),
            (ox + round(6*s), oy + round(18*s)),
            (ox + round(11*s), oy + round(27*s)),
            (ox + round(15*s), oy + round(25*s)),
            (ox + round(10*s), oy + round(16*s)),
            (ox + round(18*s), oy + round(16*s)),
        ]
        shadow_pts = [(px + round(2*s), py + round(2*s)) for px, py in pts]
        draw.polygon(shadow_pts, fill=(24, 22, 19, 95))
        draw.polygon(pts, fill="#B85A3F", outline="#FAF7F2")
        # Compact floating agent badge beside the pointer
        bx, by = ox + round(20*s), oy + round(16*s)
        draw.rounded_rectangle((bx, by, bx + tag_w - 1, by + tag_h - 1), round(6*s),
                               fill=(250, 247, 242, 236), outline="#8A8073", width=1)
        draw.text((bx + tag_w // 2, by + tag_h // 2), tag, "#1E1D1B", font=font, anchor="mm")
        return image, (max(0, min(screen[0] - w_img, x - ox)), max(0, min(screen[1] - h_img, y - oy)))
    x, y = event.points[:2]
    u, v = event.points[-2:]
    pad = round(34*scale)
    left, top = min(x,u)-pad, min(y,v)-pad
    image = Image.new("RGBA", (abs(x-u)+2*pad+(180 if event.text else 0), abs(y-v)+2*pad))
    draw = ImageDraw.Draw(image)
    ink = "#AC573E"
    if event.kind == "drag_path":
        draw.line((x-left, y-top, u-left, v-top), ink, width=3)
    cx, cy = u-left, v-top
    r = round(14*scale)
    draw.ellipse((cx-r,cy-r,cx+r,cy+r), outline=ink, width=3)
    if event.kind == "click_pulse":
        t = min(1, (time.monotonic()-event.started)/.36)
        r += round(17*t*scale)
        draw.ellipse((cx-r,cy-r,cx+r,cy+r), outline=(172,87,62,int(240*(1-t))), width=2)
    if event.text:
        draw.text((cx+r+5, cy), event.text[:12], "#1E1D1B", font=_font(14), anchor="lm",
                  stroke_width=2, stroke_fill="#FAF7F2")
    return image, (left, top)


class NativeWindow:
    # LAYERED | TRANSPARENT | TOPMOST | NOACTIVATE | TOOLWINDOW
    STYLE = 0x80000 | 0x20 | 0x8 | 0x08000000 | 0x80

    def __init__(self):
        self.u = u = c.WinDLL("user32", use_last_error=True)
        self.g = g = c.WinDLL("gdi32", use_last_error=True)
        handle, ptr = w.HANDLE, c.c_void_p

        def bind(dll, name, result, *params):
            fn = getattr(dll, name)
            fn.restype, fn.argtypes = result, params

        bind(u, "CreateWindowExW", handle, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD,
             c.c_int, c.c_int, c.c_int, c.c_int, handle, handle, handle, ptr)
        bind(u, "ShowWindow", w.BOOL, handle, c.c_int)
        bind(u, "SetWindowPos", w.BOOL, handle, handle, c.c_int, c.c_int, c.c_int, c.c_int, w.UINT)
        bind(u, "DestroyWindow", w.BOOL, handle)
        bind(u, "UpdateLayeredWindow", w.BOOL, handle, handle, ptr, ptr, handle, ptr, w.DWORD, ptr, w.DWORD)
        bind(u, "PeekMessageW", w.BOOL, ptr, handle, w.UINT, w.UINT, w.UINT)
        bind(u, "DispatchMessageW", c.c_ssize_t, ptr)
        bind(g, "CreateCompatibleDC", handle, handle)
        bind(g, "CreateDIBSection", handle, handle, ptr, w.UINT, ptr, handle, w.DWORD)
        bind(g, "SelectObject", handle, handle, handle)
        bind(g, "DeleteObject", w.BOOL, handle)
        bind(g, "DeleteDC", w.BOOL, handle)
        if hasattr(u, "SetThreadDpiAwarenessContext"):
            u.SetThreadDpiAwarenessContext(ptr(-4))
        # The built-in STATIC window class needs no Python WNDPROC or class registration.
        self.dc = self.bitmap = self.original = None
        self.capacity = (0, 0)
        # WS_POPUP (0x80000000) | WS_DISABLED (0x08000000) + WS_EX_TRANSPARENT guarantees 100% click-through
        self.hwnd = u.CreateWindowExW(self.STYLE, "STATIC", "SkyDive subtitles", 0x88000000,
                                      0, 0, 1, 1, None, None, None, None)
        if not self.hwnd:
            raise c.WinError(c.get_last_error())
        self.excluded = bool(hasattr(u, "SetWindowDisplayAffinity") and
                             u.SetWindowDisplayAffinity(handle(self.hwnd), 0x11))

    def pump(self):
        msg = w.MSG()
        while self.u.PeekMessageW(c.byref(msg), None, 0, 0, 1):
            self.u.TranslateMessage(c.byref(msg))
            self.u.DispatchMessageW(c.byref(msg))

    def raise_topmost(self):
        # HWND_TOPMOST (-1), SWP_NOMOVE|SWP_NOSIZE|SWP_NOACTIVATE|SWP_SHOWWINDOW (0x0053)
        self.u.SetWindowPos(self.hwnd, w.HANDLE(-1), 0, 0, 0, 0, 0x0053)

    def hide(self):
        self.u.ShowWindow(self.hwnd, 0)

    def close(self):
        if self.bitmap:
            self.g.SelectObject(self.dc, self.original)
            self.g.DeleteObject(self.bitmap)
        if self.dc:
            self.g.DeleteDC(self.dc)
        self.u.DestroyWindow(self.hwnd)

    def reserve(self, width, height):
        if width <= self.capacity[0] and height <= self.capacity[1]:
            return
        g = self.g
        if not self.dc:
            self.dc = g.CreateCompatibleDC(None)
            if not self.dc:
                raise c.WinError(c.get_last_error())
        width, height = max(width, self.capacity[0]), max(height, self.capacity[1])
        info = c.create_string_buffer(struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0))
        bits = c.c_void_p()
        bitmap = g.CreateDIBSection(self.dc, info, 0, c.byref(bits), None, 0)
        old = g.SelectObject(self.dc, bitmap) if bitmap and bits.value else None
        if not old:
            if bitmap:
                g.DeleteObject(bitmap)
            raise c.WinError(c.get_last_error())
        if self.bitmap:
            g.DeleteObject(self.bitmap)
        else:
            self.original = old
        self.bitmap, self.bits, self.capacity = bitmap, bits.value, (width, height)

    def draw(self, event, current):
        u, g = self.u, self.g
        screen = (u.GetSystemMetrics(0), u.GetSystemMetrics(1))
        scale = (u.GetDpiForWindow(w.HANDLE(self.hwnd)) or 96)/96 if hasattr(u, "GetDpiForWindow") else 1
        if isinstance(event, HudEvent):
            image, point = render_hud(event, screen, scale)
        elif isinstance(event, (list, tuple)):
            image, point = render_bubble_stack(event, scale, screen)
        else:
            image = render_bubble(event.text, event.streaming, scale, screen)
            point = position(event, image.size, screen, scale)
        width, height = image.size
        dest = w.POINT(*point)
        size, src = w.SIZE(width, height), w.POINT()
        blend = (c.c_ubyte*4)(0, 0, 255, 1)  # AC_SRC_OVER, AC_SRC_ALPHA
        self.reserve(width, height)
        pixels = image.convert("RGBa").tobytes("raw", "BGRa")
        if width == self.capacity[0]:
            c.memmove(self.bits, pixels, len(pixels))
        else:
            for row in range(height):
                c.memmove(self.bits+row*self.capacity[0]*4, pixels[row*width*4:(row+1)*width*4], width*4)

        def show():
            if not u.UpdateLayeredWindow(self.hwnd, None, c.byref(dest), c.byref(size), self.dc,
                                         c.byref(src), 0, c.byref(blend), 2):
                raise c.WinError(c.get_last_error())
            self.raise_topmost()
            return True
        return current(show)


class ScreenOverlay:
    """Single latest-value mailbox. Clearing bypasses the repaint interval."""
    def __init__(self, main=True, sticky_subtitles=False):
        # layers[0]=status/confirmation, [1]=target/click/drag, [2]=virtual_cursor, [3]=virtual_key
        self.layers = [ScreenOverlay(False) for _ in range(4)] if main else []
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.ready = threading.Event()
        self.stopping = threading.Event()
        self.thread = None
        self.latest = self.error = None
        self._stack = []
        self._is_main = bool(main)
        self.sticky_subtitles = bool(sticky_subtitles)
        self.visible = threading.Event()
        self.hwnd = None
        self.excluded = False

    def status(self, text):
        self.layers[0].update(HudEvent("status", text) if text else None)

    def confirmation(self, text):
        self.layers[0].update(HudEvent("confirmation", text))

    def target_ring(self, x, y, label=""):
        self.layers[1].update(HudEvent("target_ring", label, (x,y)))

    def click_pulse(self, x, y):
        self.layers[1].update(HudEvent("click_pulse", points=(x,y)))

    def drag_path(self, x1, y1, x2, y2):
        self.layers[1].update(HudEvent("drag_path", points=(x1,y1,x2,y2)))

    def virtual_cursor(self, x, y, state="move", label=""):
        if len(self.layers) > 2:
            self.layers[2].update(HudEvent("virtual_cursor", label or "SkyDive", (int(x), int(y)), streaming=(state == "click")))

    def virtual_key(self, label):
        if len(self.layers) > 3 and label:
            self.layers[3].update(HudEvent("virtual_key", str(label)))

    def start(self):
        for layer in self.layers:
            layer.thread = threading.Thread(target=layer._run, name="subtitle-win32", daemon=True)
            layer.thread.start()
        self.thread = threading.Thread(target=self._run, name="subtitle-win32", daemon=True)
        self.thread.start()
        for layer in self.layers:
            layer.ready.wait(0.8)
        self.ready.wait(0.8)

    def update(self, event: SayStreamEvent):
        with self.lock:
            if self._is_main and isinstance(event, SayStreamEvent):
                if event.aborted:
                    self._stack = [e for e in self._stack if e.stream_id != event.stream_id]
                else:
                    replaced = False
                    for idx, existing in enumerate(self._stack):
                        if existing.stream_id == event.stream_id:
                            self._stack[idx] = event
                            replaced = True
                            break
                    if not replaced:
                        self._stack.append(event)
                        if len(self._stack) > 6:
                            self._stack = self._stack[-6:]
                self.latest = tuple(self._stack) if self._stack else None
            else:
                self.latest = event
        self.wake.set()

    def clear(self):
        for layer in self.layers:
            layer.clear()
        with self.lock:
            self._stack.clear()
            self.latest = None
        self.wake.set()

    def stop(self):
        for layer in self.layers:
            layer.stop()
        self.stopping.set()
        self.clear()
        if self.thread:
            self.thread.join(2)

    def _present(self, event, show):
        with self.lock:
            if self.latest is not event or self.stopping.is_set():
                return False
            show()
            self.visible.set()
            return True

    def _run(self):
        native = None
        try:
            native = NativeWindow()
            self.hwnd, self.excluded = native.hwnd, native.excluded
            self.ready.set()
            last, deadline, next_draw, next_raise = None, 0, 0, 0
            while not self.stopping.is_set():
                native.pump()
                now = time.monotonic()
                with self.lock:
                    event = self.latest
                    if event is last and now >= deadline:
                        event = self.latest = None
                if event is None:
                    if last:
                        native.hide()
                        self.visible.clear()
                        last = None
                elif now >= next_draw and (event is not last or getattr(event, "kind", "") in ("click_pulse", "virtual_cursor")):
                    native.draw(event, lambda show: self._present(event, show))
                    last = event
                    if isinstance(event, HudEvent):
                        if event.kind == "virtual_cursor":
                            duration = 1.6
                        elif event.kind == "virtual_key":
                            duration = 1.25
                        else:
                            duration = .45 if event.points else .9 if event.text.startswith("已中断") else 32
                        deadline = event.started + duration
                    else:
                        if self.sticky_subtitles:
                            # Live mode: keep stacked turn subtitles visible until next user utterance clears them
                            deadline = now + 300.0
                        else:
                            tail = event[-1] if isinstance(event, (list, tuple)) and event else event
                            is_stream = bool(getattr(tail, "streaming", False))
                            txt_len = sum(len(getattr(x, "text", "")) for x in (event if isinstance(event, (list, tuple)) else (event,)))
                            deadline = now + (12 if is_stream else min(9.0, 5.5 + txt_len * .05))
                    next_draw = now + 1 / 45
                    next_raise = now + 0.35
                elif last is not None and now >= next_raise:
                    native.raise_topmost()
                    next_raise = now + 0.35
                with self.lock:
                    if self.latest is not event:
                        continue
                    self.wake.clear()
                self.wake.wait(.01 if event is not last else .025)
        except Exception as exc:
            self.error = str(exc)
            print(f"[Overlay disabled] {exc}", flush=True)
        finally:
            if native:
                native.close()
            self.visible.clear()
            self.ready.set()

