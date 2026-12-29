"""One-shot consent tied to the exact action, owner generation and focused window."""
from dataclasses import dataclass, field
import json
import re
import threading
import time

SHELL = re.compile(r"(?<![\w-])(?:rm\s+(?:-\S+\s+)*\S|rmdir\b|del\b|erase\b|format\b|"
                   r"shutdown\b|reboot\b|poweroff\b|mkfs\b|remove-item\b|clear-disk\b|"
                   r"stop-computer\b|restart-computer\b)", re.I)
GOAL = re.compile(r"发送|发给|提交|付款|支付|转账|购买|删除|清空|下单|关机|格式化|"
                  r"\b(send|submit|confirm purchase|buy|pay|payment|transfer|delete|remove|checkout)\b", re.I)


def classify(op, goal=""):
    kind = str(op.get("op", "")).strip().lower()
    if kind in ("wait", "say", "check_screen", "move", "scroll", "focus_window", "focus_workspace"):
        return "low"
    keys = op.get("keys") or op.get("key") or []
    if isinstance(keys, str):
        keys = re.split(r"[+\s]+", keys)
    keys = {str(k).strip().lower() for k in keys}
    data = " ".join(str(v) for v in op.values())
    if kind == "hotkey" and ({"ctrl", "enter"} <= keys or {"control", "enter"} <= keys):
        return "high"
    if SHELL.search(data+" "+goal) or keys & {"delete", "del"}:
        return "critical"
    if GOAL.search(data+" "+goal) or kind in ("submit", "send", "pay", "delete"):
        return "high"
    return "low"


@dataclass
class Pending:
    generation: int
    foreground_id: int
    action_summary: str
    ready: threading.Event = field(default_factory=threading.Event)
    approved: bool = False


class ConfirmationGate:
    def __init__(self):
        self.lock = threading.Lock()
        self.pending = None

    def answer(self, text):
        response = text.lower().strip().rstrip("。.!！")
        if response not in ("y", "确认", "n", "取消"):
            return False
        with self.lock:
            if self.pending and not self.pending.ready.is_set():
                self.pending.approved = response in ("y", "确认")
                self.pending.ready.set()
                return True
        return False

    def request(self, generation, op, foreground, valid, show, goal="", timeout=30):
        hwnd = foreground()
        if not hwnd or op.get("foreground_id", hwnd) != hwnd:
            return None
        summary = json.dumps([goal, op], sort_keys=True, ensure_ascii=False)
        ticket = Pending(generation, hwnd, summary)
        with self.lock:
            if self.pending:
                return None
            self.pending = ticket
        try:
            show(summary)
            until = time.monotonic()+timeout
            while valid() and time.monotonic() < until and foreground() == hwnd:
                if ticket.ready.wait(.08):
                    if (ticket.approved and foreground() == hwnd and valid() and time.monotonic() < until and
                            summary == json.dumps([goal, op], sort_keys=True, ensure_ascii=False)):
                        return hwnd
                    break
            return None
        finally:
            with self.lock:
                self.pending = None
