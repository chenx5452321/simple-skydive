"""Process-local counters and monotonic, first-occurrence turn timings."""
import threading
import time
from collections import Counter, OrderedDict


class Telemetry:
    def __init__(self):
        self.lock = threading.Lock()
        self.counts = Counter(fast_calls=0, deep_calls=0, fallbacks=0, fast_tokens=0, deep_tokens=0)
        self.turns = OrderedDict()

    def mark(self, owner, name, when=None):
        with self.lock:
            times = self.turns.setdefault(owner, {})
            times.setdefault(name, time.monotonic() if when is None else when)
            if len(self.turns) > 64:
                self.turns.popitem(last=False)

    def add(self, key, n=1):
        with self.lock:
            self.counts[key] += n

    def snapshot(self):
        with self.lock:
            last = next(reversed(self.turns.values()), {})
            return {**self.counts, "last_turn": dict(last)}
