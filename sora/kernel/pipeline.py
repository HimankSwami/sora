"""Five-stage turn orchestration with cancellation and detached consolidation."""
import asyncio
import logging
import time
from typing import Any, Coroutine, Dict, Set

from sora.kernel.registry import ModuleRegistry
from sora.kernel.types import OutputModule, Stage, TurnPacket

log = logging.getLogger(__name__)


class PipelineOrchestrator:
    def __init__(self, registry: ModuleRegistry):
        self.registry = registry
        self._background: Set[asyncio.Task] = set()

    async def run(self, packet: TurnPacket) -> bool:
        """Run a turn. Returns False if it was cancelled."""
        client_sink = packet.event_sink
        outputs = [m for m in self.registry.for_stage(Stage.OUTPUT) if isinstance(m, OutputModule)]

        async def sink(event: Dict[str, Any]) -> None:
            # Brain text streams through the output stage while Stage 3 is still running.
            if event["type"] != "llm_text":
                if client_sink:
                    await client_sink(event)
            elif outputs:
                for module in outputs:
                    await module.feed(packet, event["text"])
            elif client_sink:
                await client_sink({"type": "token_delta", "text": event["text"]})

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
                for module in outputs:
                    module.abort(packet)

        packet.timings["total_ms"] = packet.elapsed_ms()
        # Scheduled before turn_done so the turn is persisted before a fast follow-up loads history.
        task = asyncio.create_task(self._run_background(packet))
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        await packet.emit({"type": "turn_done", "timings": dict(packet.timings)})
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
        steps += [(m, m.execute) for m in self.registry.for_stage(Stage.BACKGROUND)]
        for module, step in steps:
            packet.timings["background_ms"] = round((time.perf_counter() - start) * 1000, 1)
            try:
                await step(packet)
            except Exception:
                log.exception("background step %s failed", module.name)

    async def drain(self) -> None:
        """Wait for pending Stage 5 work."""
        while self._background:
            await asyncio.gather(*self._background)
