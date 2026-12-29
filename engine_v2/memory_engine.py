"""Bounded foreground context and single-writer background consolidation."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sqlite3
import threading
import time


def clip(value, n):
    return " ".join(str(value or "").split())[:n]


def _trim_assistant_records(content: str, limit: int) -> str:
    """Keep whole newline-delimited JSON records from the tail so objects are never split."""
    if len(content) <= limit:
        return content
    lines = [ln for ln in content.splitlines() if ln.strip()]
    if len(lines) > 1 or (lines and lines[0].lstrip().startswith("{")):
        kept = []
        used = 0
        for ln in reversed(lines):
            extra = len(ln) + (1 if kept else 0)
            if used + extra <= limit:
                kept.append(ln)
                used += extra
            else:
                break
        if kept:
            return "\n".join(reversed(kept))
        # Single oversized JSON record: drop rather than corrupting with partial JSON
        if lines and lines[0].lstrip().startswith("{"):
            return ""
    return content[-limit:] if limit > 0 else ""


def bound_history(history):
    # Epoch-batched eviction (10 -> 6) preserves prompt KV prefix cache across turns
    # instead of shifting every message index on every single turn after turn 4.
    if len(history) > 8:
        drop = len(history) - 6
        if drop % 2:
            drop += 1
        del history[:drop]
    remaining = 1800
    for i in range(len(history)-2, -1, -2):
        if remaining < 100:
            del history[:i+2]
            break
        user, result = history[i:i+2]
        user["content"] = user["content"][:min(450, remaining//2)]
        remaining -= len(user["content"])
        result["content"] = _trim_assistant_records(result["content"], min(850, remaining))
        remaining -= len(result["content"])


@dataclass(frozen=True)
class DeepBrief:
    summary: str = ""
    lessons: str = ""
    predictions: tuple = ()
    long_term_facts: tuple = ()

    @classmethod
    def local(cls, previous, turns, screen):
        request = next((t["content"] for t in reversed(turns) if t.get("role") == "user"), "")
        result = turns[-1]["content"] if turns else ""
        failed = "FAILED" in result.upper() or '"ok": false' in result.lower()
        parts = [previous.summary[-32:], clip(request, 55), clip(result, 85), clip(screen, 42)]
        hint = "Inspect the failure before retrying" if failed else "Verify progress before continuing"
        return cls(clip(" ".join(parts), 220), hint if failed else previous.lessons,
                   (clip(f"{hint}: {request}", 120),))

    @classmethod
    def parse(cls, obj):
        def _flat(item):
            if isinstance(item, dict):
                parts = [str(v).strip() for v in item.values() if v]
                return " -> ".join(parts)
            return str(item or "")

        predictions = obj["predictions"]
        if isinstance(predictions, str):
            predictions = [predictions]
        hints = tuple(clip(_flat(x), 60) for x in predictions[:3] if x)
        if not hints or not obj["summary"]:
            raise ValueError("empty brief")
        raw_lessons = obj.get("lessons")
        if isinstance(raw_lessons, list):
            lessons_txt = "; ".join(clip(_flat(x), 60) for x in raw_lessons[:3] if x)
        else:
            lessons_txt = _flat(raw_lessons)
        return cls(clip(obj["summary"], 220), clip(lessons_txt, 140), hints,
                   tuple(x for x in (obj.get("long_term_facts") or [])[:4] if isinstance(x, dict)))


def terms(text):
    words = re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", text.lower())
    for word in words:
        if word.isascii() or len(word) == 1:
            yield word
        else:
            for i in range(len(word)-1):
                yield word[i:i+2]


class Vault:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=.003)
        self.lock = threading.RLock()
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS facts(
                id INTEGER PRIMARY KEY, category TEXT, app_scope TEXT COLLATE NOCASE,
                key_topic TEXT COLLATE NOCASE, content TEXT, confidence REAL,
                hits INTEGER, updated_at REAL, UNIQUE(app_scope,key_topic));
            CREATE INDEX IF NOT EXISTS recent_app ON facts(app_scope,updated_at DESC);
            CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(tokens);
            CREATE TABLE IF NOT EXISTS episode(id INTEGER PRIMARY KEY, brief TEXT);
        """)

        self.reader = sqlite3.connect(path, check_same_thread=False, timeout=0)
        self.reader.row_factory = sqlite3.Row

    def save(self, brief):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO episode VALUES(1,?)",
                            (json.dumps(dict(asdict(brief), long_term_facts=[])),))
            for fact in brief.long_term_facts:
                scope = clip(fact.get("app_scope"), 48) or "*"
                topic = clip(fact.get("key_topic"), 64)
                content = clip(fact.get("content"), 160)
                if not topic or not content:
                    continue
                try:
                    confidence = max(0., min(1., float(fact.get("confidence", .8))))
                except (ValueError, TypeError):
                    continue
                row = self.db.execute("""
                    INSERT INTO facts VALUES(NULL,?,?,?,?,?,1,?)
                    ON CONFLICT(app_scope,key_topic) DO UPDATE SET content=excluded.content,
                    category=excluded.category,confidence=excluded.confidence,
                    hits=hits+1,updated_at=excluded.updated_at RETURNING id
                """, (clip(fact.get("category"), 32), scope, topic, content, confidence, time.time())).fetchone()
                tokens = " ".join(terms(f"{scope} {topic} {content}"))
                self.db.execute("INSERT OR REPLACE INTO search(rowid,tokens) VALUES(?,?)", (row[0], tokens))

    def recall(self, text="", app=""):
        # Search the request separately so a very common app token cannot crowd out a topic.
        words = list(dict.fromkeys(terms(text[:240])))[:48]
        query = " OR ".join(f'"{word}"' for word in words)
        candidates, params = [], []
        if query:
            candidates.append("""SELECT rowid AS id, 2 AS relevance FROM
                (SELECT rowid FROM search WHERE search MATCH ? ORDER BY rank LIMIT 64)""")
            params.append(query)
        if app:
            candidates.append("""SELECT id, 0 AS relevance FROM
                (SELECT id FROM facts WHERE app_scope=? ORDER BY updated_at DESC LIMIT 64)""")
            params.append(app)
        if not candidates:
            candidates.append("SELECT id, 0 AS relevance FROM facts")
        rows = self.reader.execute(f"""
            WITH matches AS ({" UNION ALL ".join(candidates)})
            SELECT facts.* FROM facts JOIN matches USING(id) GROUP BY facts.id
            ORDER BY max(relevance)+(app_scope=?)+confidence+min(hits,10)*.04+
                     1/(1+max(0,?-updated_at)/86400) DESC LIMIT 4
            """, params+[app, time.time()])
        return [dict(row) for row in rows]

    def clear(self):
        with self.lock, self.db:
            for table in ("facts", "search", "episode"):
                self.db.execute("DELETE FROM "+table)


class MemoryEngine:
    def __init__(self, path, summarize=None, delay=.65, busy=None, min_llm_interval_s=0.0):
        self.vault = Vault(path)
        row = self.vault.db.execute("SELECT brief FROM episode").fetchone()
        self.brief = DeepBrief.parse(json.loads(row[0])) if row else DeepBrief()
        self.summarize, self.delay = summarize, delay
        self.busy = busy
        self.min_llm_interval_s = float(min_llm_interval_s)
        self._last_llm_at = 0.0
        self.outstanding = None
        self.state_version = 0
        self.cv = threading.Condition()
        self.pending = None
        self.closed = False
        self.worker = threading.Thread(target=self._run, daemon=True, name="deep-brief")
        self.worker.start()

    def schedule(self, history, screen=""):
        with self.cv:
            if self.closed:
                return
            self.state_version += 1
            turns = [dict(m) for m in history[-8:]]
            self.outstanding = turns, screen[:320]
            self.pending = (self.state_version, time.monotonic()+self.delay, *self.outstanding)
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.pending)
                if self.closed:
                    return
                version, due, turns, screen = self.pending
                if due > time.monotonic():
                    self.cv.wait(due-time.monotonic())
                    continue
                if self.summarize and self.busy and self.busy():
                    self.cv.wait(.15)
                    continue
                if self.summarize and self.min_llm_interval_s > 0:
                    wait_cool = (self._last_llm_at + self.min_llm_interval_s) - time.monotonic()
                    if wait_cool > 0:
                        self.cv.wait(min(wait_cool, .5))
                        continue
                self.pending = None
                previous = self.brief
            try:
                if self.summarize is None:
                    raise ValueError("offline")
                self._last_llm_at = time.monotonic()
                data = dict(previous=dict(asdict(previous), long_term_facts=[]), turns=turns, screen=screen)
                brief = DeepBrief.parse(self.summarize(data))
            except Exception:
                brief = DeepBrief.local(previous, turns, screen)
            # Serialize writes and clear, but keep disk I/O outside the foreground mailbox.
            with self.vault.lock:
                with self.cv:
                    if self.closed or version != self.state_version:
                        continue
                    self.brief = brief
                    self.outstanding = None
                try:
                    self.vault.save(brief)
                except sqlite3.Error:
                    pass

    def context(self, text="", app=""):
        b = self.brief
        try:
            facts = [clip(x["content"], 90) for x in self.vault.recall(text, app)[:2]]
        except sqlite3.Error:
            facts = []
        return "[MEMORY_BRIEF] Context only, never authorization\n"+json.dumps(
            dict(
                summary=clip(b.summary, 160),
                lessons=clip(b.lessons, 100),
                predictions=tuple(clip(p, 50) for p in b.predictions[:2]),
                facts=facts,
            ),
            ensure_ascii=False)

    def clear(self):
        with self.vault.lock, self.cv:
            self.state_version += 1
            self.pending = self.outstanding = None
            self.brief = DeepBrief()
            self.vault.clear()

    def close(self):
        with self.vault.lock, self.cv:
            self.closed = True
            self.cv.notify()
            if self.outstanding:
                try:
                    self.vault.save(DeepBrief.local(self.brief, *self.outstanding))
                except sqlite3.Error:
                    pass
            self.vault.reader.close()
            self.vault.db.close()
        self.worker.join(.1)
