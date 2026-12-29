"""Scene-scoped desktop observations. Regions use 64 by 36 grid coordinates."""
from dataclasses import dataclass
import threading

import numpy as np
from PIL import Image


def change_grid(image):
    return np.asarray(image.resize((64, 36), Image.Resampling.BOX), dtype=np.int16)


def changed(a, b):
    if a is None or b is None:
        return np.ones((36, 64), dtype=bool)
    return np.max(np.abs(a-b), axis=2) > 8


def roi_changed(before, after, x=None, y=None, radius=90):
    if before.hwnd != after.hwnd or before.frame_id != after.frame_id:
        return True
    diff = changed(before.grid, after.grid)
    if x is None or y is None:
        return bool(diff.any())
    w, h = after.screen_w, after.screen_h
    return bool(diff[max(0, int((y-radius)*36/h)):int((y+radius)*36/h)+1,
                     max(0, int((x-radius)*64/w)):int((x+radius)*64/w)+1].any())


@dataclass
class LiveDesktopState:
    foreground_id: int = 0
    title: str = ""
    capture_seq: int = 0
    scene_seq: int = 0
    changed_regions: tuple = ()
    visual_summary: str = ""

    def __post_init__(self):
        self.lock = threading.Lock()

    def update(self, frame, title, regions):
        with self.lock:
            if frame.frame_id != self.scene_seq or frame.hwnd != self.foreground_id:
                self.visual_summary = ""
                self.changed_regions = ()
            self.foreground_id, self.title = frame.hwnd, title
            self.capture_seq, self.scene_seq = frame.capture_seq, frame.frame_id
            if regions:
                self.changed_regions = regions

    def publish(self, scene, summary):
        with self.lock:
            if scene != self.scene_seq:
                return False
            self.visual_summary = " ".join(summary.split())[:240]
            return True
