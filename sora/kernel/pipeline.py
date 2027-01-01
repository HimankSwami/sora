"""Five-stage turn orchestration with cancellation and detached consolidation."""
import asyncio
import logging
import time
from typing import Any, Coroutine, Dict

from sora.kernel.registry import ModuleRegistry
from sora.kernel.types import Clause, OutputModule, Stage, TurnPacket, VoiceOutput

log = logging.getLogger(__name__)


class PipelineOrchestrator:
    def __init__(self, registry: ModuleRegistry):
        self.registry = registry
        self._background: Dict[asyncio.Task, TurnPacket] = {}

    async def run(self, packet: TurnPacket) -> bool:
        """Run a turn. Returns False if it was cancelled."""
        client_sink = packet.event_sink
        stage4 = self.registry.for_stage(Stage.OUTPUT)
        outputs = [m for m in stage4 if isinstance(m, OutputModule)]
        voice = next((m for m in stage4 if isinstance(m, VoiceOutput)), None) if packet.audio_sink else None
        packet.voiced = voice is not None

        async def sink(event: Dict[str, Any]) -> None:
            # Brain text streams through the output stage while Stage 3 is still running.
            if event["type"] == "llm_text":
                for module in outputs:
                    await module.feed(packet, event["text"])
                if outputs:
                    return
                event = {"type": "token_delta", "text": event["text"]}
            elif event["type"] == "filler_cue":
                if voice and not packet.clauses:  # she has already said something: no doubled filler
                    voice.cue(packet, event["path"])
                return
            elif event["type"] == "avatar_action" and voice and not event.get("timed"):
                voice.act(packet, event)   # text runs seconds ahead of speech: the face must follow the audio
                return
            elif event["type"] == "subtitle_chunk" and not event.get("timed"):
                clause = Clause(event["text"], event["emotion"])
                packet.clauses.append(clause)
                if voice:
                    voice.say(packet, clause)   # it re-emits the caption with the clause's audio
                    return
            if client_sink:
                await client_sink(event)

        packet.event_sink = sink
        finished = False
        try:
            for stage in (Stage.PERCEPTION, Stage.CONTEXT, Stage.BRAIN, Stage.OUTPUT):
                if packet.cancel_event.is_set():
                    return False
                if not await self._race(self._run_stage(stage, packet), packet.cancel_event):
                    return False
            if packet.cancel_event.is_set():
                return False
            finished = True
        finally:
            packet.images = []       # never reaches history or Stage 5
            packet.event_sink = client_sink
            if not finished:
                for module in outputs + ([voice] if voice else []):
                    module.abort(packet)
                if packet.cancel_event.is_set():
                    await self._keep_heard(packet)

        packet.timings["total_ms"] = packet.elapsed_ms()
        # Scheduled before turn_done so the turn is persisted before a fast follow-up loads history.
        task = asyncio.create_task(self._run_background(packet))
        self._background[task] = packet
        task.add_done_callback(self._background.pop)
        await packet.emit({"type": "turn_done", "timings": dict(packet.timings)})
        return True

    async def _keep_heard(self, packet: TurnPacket) -> None:
        """Persist only what reached the user, or nothing if no clause did."""
        packet.interrupted = True
        packet.response_text = packet.heard_text()
        for module in self.registry.background_hooks():
            await module.background(packet)

    async def stop_playback(self, packet: TurnPacket, heard_only: bool) -> bool:
        """End speech still playing after turn_done. Returns False if there was none."""
        if packet.cancel_event.is_set() or not packet.playback.remaining():
            return False
        if heard_only:
            await self._keep_heard(packet)
        packet.cancel_event.set()  # releases the waiting Stage 5 work
        return True

    async def _run_stage(self, stage: Stage, packet: TurnPacket) -> None:
        start = time.perf_counter()
        for module in self.registry.for_stage(stage):
            if packet.cancel_event.is_set():
                break
            await module.execute(packet)
        packet.timings[f"{stage.value}_ms"] = round((time.perf_counter() - start) * 1000, 1)

    @staticmethod
    async def _race(work: Coroutine, cancel: asyncio.Event) -> bool:
        """Await work, or cancel it (closing its HTTP stream) as soon as the event is set."""
        task, waiter = asyncio.create_task(work), asyncio.create_task(cancel.wait())
        try:
            await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                task.result()
                return True
            return False
        finally:
            waiter.cancel()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _run_background(self, packet: TurnPacket) -> None:
        start = time.perf_counter()
        steps = [(m, m.background) for m in self.registry.background_hooks()]
        steps += [(m, m.execute) for m in sorted(self.registry.for_stage(Stage.BACKGROUND),
                                                 key=lambda m: m.after_playback)]
        for module, step in steps:
            if module.after_playback and packet.playback.remaining():
                try:
                    await asyncio.wait_for(packet.cancel_event.wait(), packet.playback.remaining())
                except asyncio.TimeoutError:
                    pass
            packet.timings["background_ms"] = round((time.perf_counter() - start) * 1000, 1)
            try:
                await step(packet)
            except Exception:
                log.exception("background step %s failed", module.name)

    async def drain(self) -> None:
        """Finish pending Stage 5 work now, without waiting for speech to end."""
        while self._background:
            for packet in self._background.values():
                packet.cancel_event.set()
            await asyncio.gather(*self._background)
            await asyncio.sleep(0)  # finished tasks leave the dict via a callback, which needs a loop pass
