"""Decode SSE fields independently of HTTP transport chunk boundaries."""
import json
from itertools import chain


def events(response):
    lines = []
    event = ""
    for line in chain(response.iter_lines(), ("",)):
        if line:
            key, _, value = line.partition(":")
            if key == "data":
                lines.append(value.removeprefix(" "))
            elif key == "event":
                event = value.strip()
            continue
        if event == "error":
            raise RuntimeError("provider error event")
        event = ""
        if not lines:
            continue
        data = "\n".join(lines).strip()
        lines.clear()
        if data == "[DONE]":
            return
        if not data:
            continue
        item = json.loads(data)
        if "error" in item and item["error"] is not None:
            raise RuntimeError("provider returned an error")
        yield item

