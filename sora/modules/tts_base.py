"""Shared speech output: one ordered queue per turn, playback clock and timings."""
import asyncio
import logging
import threading
import time
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import AsyncIterator, Dict, Optional, Union

from sora.config import resolve
from sora.kernel.audio import load_wav, pcm_seconds
from sora.kernel.types import Clause, TurnPacket, VoiceOutput

log = logging.getLogger(__name__)


@dataclass
class _Turn:
    queue: "asyncio.Queue[Union[Clause, str, None]]" = field(default_factory=asyncio.Queue)  # str = cue path
    stop: threading.Event = field(default_factory=threading.Event)
    task: Optional[asyncio.Task] = None


class TTSBase(VoiceOutput):
    sample_rate = 24000

    def __init__(self) -> None:
        self._turns: Dict[int, _Turn] = {}

    @abstractmethod
    def synthesize(self, text: str, emotion: str, stop: threading.Event) -> AsyncIterator[bytes]:
        """Yield Int16 PCM at self.sample_rate, ending soon after `stop` is set."""

    def _turn(self, packet: TurnPacket) -> _Turn:
        turn = self._turns.get(packet.turn_id)
        if not turn:
            turn = self._turns[packet.turn_id] = _Turn()
            turn.task = asyncio.create_task(self._speak(packet, turn))
        return turn

    def say(self, packet: TurnPacket, clause: Clause) -> None:
        self._turn(packet).queue.put_nowait(clause)

    def cue(self, packet: TurnPacket, path: str) -> None:
        if resolve(path).is_file():
            self._turn(packet).queue.put_nowait(path)

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        turn = self._turns.get(packet.turn_id)
        if turn:
            turn.queue.put_nowait(None)
            await turn.task
            self._turns.pop(packet.turn_id, None)
        return packet

    def abort(self, packet: TurnPacket) -> None:
        self._stop(self._turns.pop(packet.turn_id, None))

    @staticmethod
    def _stop(turn: Optional[_Turn]) -> None:
        if turn:
            turn.stop.set()
            turn.task.cancel()

    async def unload(self) -> None:
        while self._turns:
            self._stop(self._turns.popitem()[1])

    async def _speak(self, packet: TurnPacket, turn: _Turn) -> None:
        while (job := await turn.queue.get()) is not None:
            try:
                if isinstance(job, str):
                    rate, pcm = load_wav(str(resolve(job)))
                    packet.playback.schedule(pcm_seconds(pcm, rate))  # a cue is not a clause: never "heard"
                    await packet.audio_sink(rate, pcm)
                    packet.timings.setdefault("cue_ms", packet.elapsed_ms())
                else:
                    await self._speak_clause(packet, turn, job)
            except Exception:
                log.exception("%s could not speak a clause", self.name)
            if isinstance(job, Clause) and job.start is None:
                job.start = packet.playback.schedule(0)  # no audio, but the text was shown

    async def _speak_clause(self, packet: TurnPacket, turn: _Turn, clause: Clause) -> None:
        stream = self.synthesize(clause.text, clause.emotion, turn.stop)
        try:
            async for pcm in stream:
                if turn.stop.is_set():
                    return
                start = packet.playback.schedule(pcm_seconds(pcm, self.sample_rate))
                if clause.start is None:
                    clause.start = start
                    if "ttfa_ms" not in packet.timings:
                        packet.timings["ttfa_ms"] = packet.elapsed_ms()
                        packet.timings["clause_to_audio_ms"] = round((time.perf_counter() - clause.created) * 1000, 1)
                await packet.audio_sink(self.sample_rate, pcm)
        finally:
            await stream.aclose()
