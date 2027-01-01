"""SQLite store: clean turns, short-lived web cache, durable web knowledge."""
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from sora.kernel.text import clean_text
from sora.kernel.types import BaseModule, Stage, TurnPacket

DAY = 86400
HISTORY_CHARS = 12000  # keeps history near 3K tokens of the 8K window
STOPWORDS = set("a an and are can do does for from how i in is it me my of on or please tell the to was what "
                "when where which who why with you about".split())

SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, turn_id INTEGER NOT NULL,
    role TEXT NOT NULL, content TEXT NOT NULL, metadata_json TEXT NOT NULL DEFAULT '{}', created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, id);
CREATE TABLE IF NOT EXISTS ephemeral_web_cache (
    query_hash TEXT PRIMARY KEY, normalized_query TEXT NOT NULL, topic TEXT NOT NULL, depth TEXT NOT NULL,
    provider TEXT NOT NULL, answer_brief TEXT NOT NULL, chunks_json TEXT NOT NULL,
    created_at REAL NOT NULL, expires_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS web_knowledge (
    id TEXT PRIMARY KEY, topic_key TEXT NOT NULL, fact_summary TEXT NOT NULL, source_url TEXT NOT NULL,
    source_title TEXT NOT NULL, fetched_at REAL NOT NULL, ttl_days INTEGER NOT NULL, updated_at REAL NOT NULL);
"""


def normalize_query(query: str) -> str:
    return " ".join(re.findall(r"[\w.+#-]+", query.lower()))


def query_hash(query: str, topic: str, depth: str) -> str:
    return hashlib.sha256(f"{normalize_query(query)}|{topic}|{depth}".encode()).hexdigest()


def _keywords(text: str) -> set:
    return {w.strip(".-") for w in normalize_query(text).split()} - STOPWORDS


class SessionStore(BaseModule):
    name = "session_store"
    stage = Stage.CONTEXT
    has_background = True
    est_ram_mb = 5

    def __init__(self, db_path: Path, history_turns: int = 10):
        self.db_path = Path(db_path)
        self.history_turns = history_turns
        self.db: Optional[sqlite3.Connection] = None

    async def load(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self.db.execute("DELETE FROM ephemeral_web_cache WHERE expires_at < ?", (time.time(),))
        self.db.commit()

    async def unload(self) -> None:
        if self.db:
            self.db.close()
        self.db = None

    # --- pipeline ---
    async def execute(self, packet: TurnPacket) -> TurnPacket:
        rows = self.db.execute(
            "SELECT role, content, metadata_json FROM turns WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (packet.session_id, self.history_turns * 2)).fetchall()
        history, used = [], 0
        for row in rows:
            used += len(row["content"])
            if used > HISTORY_CHARS:
                break
            mark = " [interrupted]" if json.loads(row["metadata_json"]).get("interrupted") else ""
            history.append({"role": row["role"], "content": row["content"] + mark})
        history.reverse()
        while history and history[0]["role"] != "user":
            history.pop(0)
        packet.clean_history = history

        stale = self.stale_knowledge(packet.user_text)
        if stale:
            packet.ephemeral_context.append(
                f"Stored web reference on '{stale['topic_key']}' has expired. Call web_search to refresh it "
                "if the question depends on it.")
        return packet

    async def background(self, packet: TurnPacket) -> None:
        """Write the turn. Called again after a late barge-in, so it replaces earlier rows."""
        # No await before commit: the next turn must already see this one.
        user = " ".join(filter(None, [packet.image_placeholder_text, packet.user_text.strip()]))
        now = time.time()
        rows = [(packet.session_id, packet.turn_id, "user", user, "{}", now)]
        reply = clean_text(packet.response_text)
        if reply:
            meta = {"emotions": packet.detected_emotions, **({"interrupted": True} if packet.interrupted else {})}
            rows.append((packet.session_id, packet.turn_id, "assistant", reply, json.dumps(meta), now))
        elif packet.interrupted:
            rows = []  # cut off before anything was heard
        with self.db:
            self.db.execute("DELETE FROM turns WHERE session_id = ? AND turn_id = ?",
                            (packet.session_id, packet.turn_id))
            self.db.executemany("INSERT INTO turns (session_id, turn_id, role, content, metadata_json, created_at) "
                                "VALUES (?,?,?,?,?,?)", rows)

    # --- sessions ---
    def last_turn_id(self) -> int:
        return self.db.execute("SELECT COALESCE(MAX(turn_id), 0) FROM turns").fetchone()[0]

    def session(self, session_id: str) -> List[Dict[str, Any]]:
        rows = self.db.execute("SELECT turn_id, role, content, metadata_json, created_at FROM turns "
                               "WHERE session_id = ? ORDER BY id", (session_id,))
        return [{**{k: r[k] for k in ("turn_id", "role", "content", "created_at")},
                 "metadata": json.loads(r["metadata_json"])} for r in rows]

    def delete_session(self, session_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))

    def delete_all_sessions(self) -> int:
        with self.db:
            return self.db.execute("DELETE FROM turns").rowcount

    # --- web cache ---
    def cache_get(self, query: str, topic: str, depth: str) -> Optional[Dict[str, Any]]:
        row = self.db.execute("SELECT * FROM ephemeral_web_cache WHERE query_hash = ? AND expires_at > ?",
                              (query_hash(query, topic, depth), time.time())).fetchone()
        return {"provider": row["provider"], "answer": row["answer_brief"],
                "chunks": json.loads(row["chunks_json"])} if row else None

    def cache_put(self, artifact: Dict[str, Any], ttl_min: int) -> None:
        a, now = artifact, time.time()
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO ephemeral_web_cache VALUES (?,?,?,?,?,?,?,?,?)", (
                query_hash(a["query"], a["topic"], a["depth"]), normalize_query(a["query"]), a["topic"], a["depth"],
                a["provider"], a["answer"], json.dumps(a["chunks"]), now, now + ttl_min * 60))

    # --- durable knowledge ---
    def knowledge_get(self, query: str) -> Optional[Dict[str, Any]]:
        row = self.db.execute("SELECT * FROM web_knowledge WHERE topic_key = ? AND fetched_at + ttl_days * ? > ?",
                              (normalize_query(query), DAY, time.time())).fetchone()
        return dict(row) if row else None

    def knowledge_put(self, query: str, summary: str, url: str, title: str, ttl_days: int) -> None:
        key, now = normalize_query(query), time.time()
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO web_knowledge VALUES (?,?,?,?,?,?,?,?)", (
                hashlib.sha256(key.encode()).hexdigest()[:32], key, summary, url, title, now, ttl_days, now))

    def stale_knowledge(self, text: str) -> Optional[Dict[str, Any]]:
        """Expired entry whose topic is covered by the user's words."""
        words = _keywords(text)
        for row in self.db.execute("SELECT * FROM web_knowledge WHERE fetched_at + ttl_days * ? <= ?",
                                   (DAY, time.time())):
            topic = _keywords(row["topic_key"])
            if topic and len(topic & words) / len(topic) >= 0.8:
                return dict(row)
        return None
