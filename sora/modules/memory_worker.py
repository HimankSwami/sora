"""Stage 5 consolidation: episodic user memories and web cache/knowledge writes."""
import asyncio
import re
from typing import Any, Dict, List

from sora.kernel.types import BaseModule, Stage, TurnPacket

MIN_WORDS = 8
PERSONAL = re.compile(r"\b(?:i|i'm|i've|i'll|i'd|my|mine|me|we|our)\b", re.IGNORECASE)
REQUEST = re.compile(r"^(?:can|could|would|will|please|what|who|when|where|why|how|tell|show|give|help|open|play|find|"
                     r"search|write|explain|fix)\b", re.IGNORECASE)
REMEMBER = re.compile(r"\bremember\b", re.IGNORECASE)
REFERENCE = re.compile(r"\b(?:docs?|documentation|api|spec(?:s|ification)?|manual|reference|library|framework|"
                       r"syntax|protocol|algorithm|definition|tutorial|guide|how (?:to|does)|what is)\b", re.IGNORECASE)


def user_facts(text: str) -> List[str]:
    """First-person statements worth recalling. Heuristic, so the GPU stays free for the next turn."""
    if len(text.split()) < MIN_WORDS:
        return []
    facts = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = sentence.strip()
        if REMEMBER.search(s) or (PERSONAL.search(s) and not s.endswith("?") and not REQUEST.match(s)):
            if 3 <= len(s.split()) <= 60:
                facts.append(s)
    return facts


class MemoryWorker(BaseModule):
    name = "memory_worker"
    stage = Stage.BACKGROUND

    def __init__(self, store: Any, rag: Any, web: Dict[str, Any]):
        self.store, self.rag, self.web = store, rag, web

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        if self.store.loaded:
            for artifact in packet.tool_artifacts:
                self._store_web(artifact, packet.user_text)
        if self.rag.loaded:
            for fact in user_facts(packet.user_text):
                await asyncio.to_thread(self.rag.remember, fact, packet.session_id)
        return packet

    def _store_web(self, a: Dict[str, Any], user_text: str) -> None:
        self.store.cache_put(a, self.web["ephemeral_cache_ttl_min"])
        if a["volatile"] or a["topic"] == "news" or not a["chunks"]:
            return
        if REFERENCE.search(a["query"]) or REMEMBER.search(user_text):
            top = a["chunks"][0]
            self.store.knowledge_put(a["query"], (a["answer"] or top["text"])[:1200], top["url"], top["title"],
                                     self.web["durable_knowledge_ttl_days"])
