"""Incremental snapshots of a top-level say object, independent of the GUI."""
from dataclasses import dataclass
import json
import re
import uuid


ZONES = {
    "top_left": (40, 55), "top_center": (500, 55), "top_right": (960, 55),
    "center_left": (40, 500), "center": (500, 500), "center_right": (960, 500),
    "bottom_left": (40, 945), "bottom_center": (500, 920), "bottom_right": (960, 945),
}


@dataclass(frozen=True)
class SayStreamEvent:
    text: str
    stream_id: str
    x: int = 500
    y: int = 920
    anchor: str = "auto"
    streaming: bool = True
    aborted: bool = False

    @classmethod
    def from_op(cls, op, stream_id=None, streaming=False):
        zone = str(op.get("zone", "")).lower().replace("-", "_")
        x, y = ZONES.get(zone, ZONES["bottom_center"])
        anchor = str(op.get("anchor", zone)).lower().replace("-", "_")

        def coord(key, default):
            try:
                return max(0, min(1000, round(float(op.get(key, default)))))
            except (ValueError, TypeError, OverflowError):
                return default

        return cls(str(op.get("text") or ""), stream_id or uuid.uuid4().hex,
                   coord("x", x), coord("y", y), anchor if anchor in ZONES else "auto", streaming)


# Match only complete JSON string units. json.loads combines escaped UTF-16 pairs.
_STRING = re.compile(r'(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*')


def partial_say(buf):
    """Walk real top-level fields, never matching JSON quoted inside a type op."""
    decoder = json.JSONDecoder()
    fields = {}
    rest = buf.lstrip()
    if not rest.startswith("{"):
        return None
    rest = rest[1:].lstrip()
    try:
        while rest:
            key, end = decoder.raw_decode(rest)
            rest = rest[end:].lstrip()
            if not isinstance(key, str) or not rest.startswith(":"):
                break
            rest = rest[1:].lstrip()
            if key == "text" and fields.get("op") == "say" and rest.startswith('"'):
                encoded = _STRING.match(rest, 1).group()
                text = json.loads('"' + encoded + '"')
                if text and 0xD800 <= ord(text[-1]) <= 0xDBFF:
                    text = text[:-1]
                return dict(fields, text=text)
            value, end = decoder.raw_decode(rest)
            fields[key] = value
            if key == "op" and value != "say":
                return None
            rest = rest[end:].lstrip()
            if not rest.startswith(","):
                break
            rest = rest[1:].lstrip()
    except json.JSONDecodeError:
        pass
    return None


class SayStreamer:
    """Deliver growing text snapshots and exactly one final snapshot per say."""
    def __init__(self, callback, cancel):
        self.callback = callback
        self.cancel = cancel
        self.stream_id = None
        self.sent = ""

    def abort(self):
        if self.stream_id and not self.cancel.is_set():
            self.callback(SayStreamEvent("", self.stream_id, streaming=False, aborted=True))
        self.sent = ""
        self.stream_id = None

    def feed(self, op, final=False):
        if not self.callback or not op or op.get("op") != "say":
            return
        if not self.stream_id or not str(op.get("text") or "").startswith(self.sent):
            self.stream_id = uuid.uuid4().hex
            self.sent = ""
        text = str(op.get("text") or "")
        for i in range(len(self.sent)+1, len(text)+1):
            if self.cancel.is_set():
                return
            self.sent = text[:i]
            self.callback(SayStreamEvent.from_op(dict(op, text=self.sent), self.stream_id, True))
        if final and not self.cancel.is_set():
            self.callback(SayStreamEvent.from_op(op, self.stream_id))
            self.sent = ""
            self.stream_id = None

