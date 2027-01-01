"""Stage 5 consolidation: episodic user memories and web cache/knowledge writes."""
import asyncio
import re
from typing import Any, Dict, List

from sora.kernel.types import BaseModule, Stage, TurnPacket

MIN_WORDS = 8
# Only lasting statements about the user. Anything looser once saved "can you open steam" as a fact,
# which then came back in every chat and made the model act on it again.
LASTING = re.compile(
    r"\bmy (?:\w+ ){1,4}(?:is|are|was|were)\b|\b(?:call me|i was born|i grew up)\b"
    r"|\b(?:i am|i'm|we are|we're) (?:an?|the|from|allergic|building|working|learning|studying|making|writing"
    r"|developing|training|planning|based|married|vegetarian|vegan)\b(?! (?:bit|little|lot)\b)"
    r"|\b(?:i|we) (?:\w+ly |always |never |also )?(?:like|love|hate|prefer|enjoy|dislike|use|work|live|own|study|speak|play"
    r"|have(?! to\b))\b", re.IGNORECASE)
TO_SORA = re.compile(r"\b(?:you|your|please|sora)\b", re.IGNORECASE)   # talking to Sora, not about the user
REMEMBER = re.compile(r"(?<!do you )(?<!don't )(?<!can't )(?<!not )\bremember (?:that|this|my|i|i'm|we|to)\b", re.IGNORECASE)
REFERENCE = re.compile(r"\b(?:docs?|documentation|api|spec(?:s|ification)?|manual|reference|library|framework|"
                       r"syntax|protocol|algorithm|definition|tutorial|guide|how (?:to|does)|what is)\b", re.IGNORECASE)


def user_facts(text: str) -> List[str]:
    """Lasting first-person statements. Heuristic, so the GPU stays free for the next turn."""
    if len(text.split()) < MIN_WORDS:
        return []
    facts = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = sentence.strip()
        if not s.endswith("?") and (REMEMBER.search(s) or (LASTING.search(s) and not TO_SORA.search(s))):
            if 3 <= len(s.split()) <= 60:
                facts.append(s)
    return facts


class MemoryWorker(BaseModule):
    name = "memory_worker"
    stage = Stage.BACKGROUND
    after_playback = True

    def __init__(self, store: Any, rag: Any, web: Dict[str, Any]):
        self.store, self.rag, self.web = store, rag, web

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        if self.store.loaded:
            for artifact in packet.tool_artifacts:
                self._store_web(artifact, packet.user_text)
        if self.rag.loaded and not packet.interrupted:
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
