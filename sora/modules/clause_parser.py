"""Streaming parser between brain tokens and the UI (and, later, TTS)."""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sora.kernel.text import Segment, StreamFilter, clean_text, speech_text
from sora.kernel.types import OutputModule, TurnPacket

# A terminator counts only when whitespace follows, so "3.14" and "app.py" stay whole.
SENTENCE = re.compile(r"[.!?]+[\"')\]*_]*(?=\s)|\n")
COMMA = re.compile(r",(?=\s)")
FIRST_CLAUSE_WORDS = 6


@dataclass
class _State:
    filter: StreamFilter = field(default_factory=StreamFilter)
    clause: str = ""
    emitted: int = 0
    unknown: str = ""   # last bracketed word that is not an emotion


class ClauseParser(OutputModule):
    name = "clause_parser"

    def __init__(self, emotions: Dict[str, Dict[str, Any]]):
        # Cue states such as "looking" are not tags the model may use.
        self.emotions = {k: v for k, v in emotions.items() if "cue_audio" not in v}
        self._turns: Dict[int, _State] = {}

    async def unload(self) -> None:
        self._turns.clear()

    async def feed(self, packet: TurnPacket, text: str) -> None:
        state = self._turns.setdefault(packet.turn_id, _State())
        await self._handle(packet, state, state.filter.feed(text))

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        """Final flush, after the last assistant completion."""
        state = self._turns.pop(packet.turn_id, None)
        if state:
            await self._handle(packet, state, state.filter.flush())
            if state.unknown and not clean_text(packet.response_text):
                # Small models sometimes bracket the whole reply, e.g. 【ready】. Show it, not silence.
                packet.response_text = state.unknown
                await self._handle(packet, state, [("text", state.unknown)])
            await self._subtitle(packet, state, state.clause)
        packet.response_text = clean_text(packet.response_text)
        return packet

    def abort(self, packet: TurnPacket) -> None:
        self._turns.pop(packet.turn_id, None)

    async def _handle(self, packet: TurnPacket, state: _State, segments: List[Segment]) -> None:
        for kind, value in segments:
            if kind == "tag":
                if value not in self.emotions:
                    state.unknown = value
                await self._emotion(packet, value)
            elif kind == "text":
                await packet.emit({"type": "token_delta", "text": value})
                state.clause += value
                while (end := self._boundary(state)) is not None:
                    clause, state.clause = state.clause[:end], state.clause[end:]
                    await self._subtitle(packet, state, clause)

    @staticmethod
    def _boundary(state: _State) -> Optional[int]:
        match = SENTENCE.search(state.clause)
        ends = [match.end()] if match else []
        if state.emitted == 0:
            ends += [m.end() for m in COMMA.finditer(state.clause)
                     if len(state.clause[:m.start()].split()) >= FIRST_CLAUSE_WORDS][:1]
        return min(ends) if ends else None

    async def _subtitle(self, packet: TurnPacket, state: _State, clause: str) -> None:
        text = speech_text(clause)
        if re.search(r"\w", text):
            state.emitted += 1
            await packet.emit({"type": "subtitle_chunk", "text": text})

    async def _emotion(self, packet: TurnPacket, tag: str) -> None:
        tag = tag if tag in self.emotions else "neutral"
        e = self.emotions[tag]
        packet.detected_emotions.append(tag)
        await packet.emit({"type": "avatar_action", "emotion": tag, "clip": e["vrma_clip"],
                           "expression": e["vrm_expression"], "weight": e["weight"], "loop": e["loop"]})
