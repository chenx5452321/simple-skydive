"""Optional GTK3 layer-shell renderer, isolated from the Niri input server."""
import json
import sys
import threading

import cairo
import gi

gi.require_version("Gtk", "3.0")
gi.require_version("GtkLayerShell", "0.1")
from gi.repository import Gtk, Gdk, GLib, Pango, GtkLayerShell as Layer


class Bubble:
    def __init__(self, layer):
        if not Layer.is_supported():
            raise RuntimeError("Compositor lacks layer-shell")
        self.timer = None
        self.window = win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        win.set_decorated(False)
        win.set_accept_focus(False)
        win.set_focus_on_map(False)
        win.set_resizable(False)
        win.set_visual(win.get_screen().get_rgba_visual())
        Layer.init_for_window(win)
        Layer.set_namespace(win, "skydive-subtitles")
        Layer.set_layer(win, Layer.Layer.OVERLAY)
        Layer.set_keyboard_mode(win, Layer.KeyboardMode.NONE)
        Layer.set_exclusive_zone(win, -1)
        for edge in (Layer.Edge.TOP, Layer.Edge.LEFT):
            Layer.set_anchor(win, edge, True)
        # Fail before showing anything if the empty input region cannot be applied.
        win.realize()
        win.get_window().input_shape_combine_region(cairo.Region(), 0, 0)
        style = Gtk.CssProvider()
        style.load_from_data(b"""
            window { background-color: transparent; }
            label { font: 18px sans-serif; color: #1E1D1B; padding: 12px 17px;
                    background-color: rgba(250,247,242,0.95);
                    border: 1px solid #D8D1C5; border-radius: 11px; }
        """)
        if layer == "ring":
            style.load_from_data(b"window, label { background-color: transparent; } label { color: #AC573E; font: 32px sans-serif; }")
        elif layer == "cursor":
            style.load_from_data(b"""
                window { background-color: transparent; }
                label { font: 13px sans-serif; color: #FAF7F2; padding: 3px 8px;
                        background-color: rgba(184,90,63,0.94);
                        border: 1px solid #FAF7F2; border-radius: 7px; }
            """)
        elif layer == "key":
            style.load_from_data(b"""
                window { background-color: transparent; }
                label { font: 16px sans-serif; color: #1E1D1B; padding: 7px 14px;
                        background-color: rgba(250,247,242,0.95);
                        border: 2px solid #8A8073; border-radius: 9px; }
            """)
        self.label = Gtk.Label(xalign=0)
        self.label.set_line_wrap(True)
        self.label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        self.label.set_max_width_chars(36)
        for widget in (win, self.label):
            widget.get_style_context().add_provider(style, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        win.add(self.label)
        self.label.show()

    def hide(self):
        self.window.hide()
        self.timer = None
        return False

    def apply(self, message):
        if self.timer:
            GLib.source_remove(self.timer)
            self.timer = None
        if message["action"] == "clear":
            return self.hide()
        text = message["text"]
        streaming = message["streaming"]
        self.label.set_text(text + ("  ·" if streaming else ""))
        bounds = Gdk.Display.get_default().get_monitor(0).get_geometry()
        portrait = bounds.height > bounds.width
        self.label.set_max_width_chars(22 if portrait else 36)
        max_w = min(460, max(200, round(bounds.width * (0.82 if portrait else 0.45))), bounds.width - 24)
        width = min(max_w, max(64, self.label.get_preferred_width()[1]))
        height = self.label.get_preferred_height_for_width(width)[1]
        x, y = message["x"], message["y"]
        anchor = message["anchor"]
        if anchor == "auto":
            anchor = ("top" if y < 500 else "bottom") + ("_left" if x < 400 else "_right" if x > 600 else "_center")
        dx = width if anchor.endswith("right") else 0 if anchor.endswith("left") else width/2
        dy = height if anchor.startswith("bottom") else 0 if anchor.startswith("top") else height/2
        for edge, length, pct, offset, size in (
            (Layer.Edge.LEFT, bounds.width, x, dx, width),
            (Layer.Edge.TOP, bounds.height, y, dy, height),
        ):
            margin = max(12, min(length-size-12, round(pct*length/1000-offset)))
            Layer.set_margin(self.window, edge, margin)
        self.window.resize(width, height)
        self.window.show()
        duration = 12000 if streaming else min(6000, 4500+35*len(text))
        if message["layer"] == "ring":
            duration = 420
        elif message["layer"] == "cursor":
            duration = 1600
        elif message["layer"] == "key":
            duration = 1250
        elif message["layer"] == "status":
            duration = 800 if text == "已中断" else 32000
        self.timer = GLib.timeout_add(duration, self.hide)
        return False


def receive(bubble):
    for line in sys.stdin.buffer:
        message = json.loads(line)
        target = bubble.get(message.get("layer"))
        if target is not None:
            GLib.idle_add(target.apply, message)
    GLib.idle_add(Gtk.main_quit)


if __name__ == "__main__":
    bubble = {k: Bubble(k) for k in ("subtitle", "status", "ring", "cursor", "key")}
    threading.Thread(target=receive, args=(bubble,), daemon=True).start()
    print("ready", flush=True)
    Gtk.main()

