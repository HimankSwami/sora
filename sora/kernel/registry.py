"""Module lifecycle: registration, gated enablement, clean unload."""
import asyncio
import gc
import logging
from typing import Any, Dict, List, Optional, Set

from sora.kernel.arbiter import ResourceArbiter, Verdict
from sora.kernel.types import BaseLLMBackend, BaseModule, Stage

log = logging.getLogger(__name__)


class ModuleRejected(Exception):
    def __init__(self, verdict: Verdict):
        super().__init__(verdict.reason)
        self.verdict = verdict


class ModuleRegistry:
    def __init__(self, arbiter: ResourceArbiter):
        self.arbiter = arbiter
        self.modules: Dict[str, BaseModule] = {}
        self.blocked: Dict[str, str] = {}      # name -> why the last enable failed
        self._brains: List[str] = []           # enabled brains, most recent last
        self._lock = asyncio.Lock()

    def register(self, module: BaseModule) -> BaseModule:
        if module.name in self.modules:
            raise ValueError(f"duplicate module: {module.name}")
        self.modules[module.name] = module
        return module

    def get(self, name: str) -> Optional[BaseModule]:
        return self.modules.get(name)

    def enabled(self) -> List[BaseModule]:
        return [m for m in self.modules.values() if m.enabled]

    @property
    def active_brain(self) -> Optional[BaseLLMBackend]:
        return self.modules[self._brains[-1]] if self._brains else None

    def for_stage(self, stage: Stage) -> List[BaseModule]:
        """Runnable modules of a stage. Only the active brain runs."""
        brain = self.active_brain
        return [m for m in self.modules.values()
                if m.stage == stage and m.enabled and m.loaded
                and (not isinstance(m, BaseLLMBackend) or m is brain)]

    def background_hooks(self) -> List[BaseModule]:
        return [m for m in self.modules.values() if m.enabled and m.loaded and m.has_background]

    async def _capabilities(self, target: BaseModule) -> Set[str]:
        if "vision" in target.required_capabilities and self.active_brain:
            if await self.active_brain.supports_vision():
                return {"vision"}
        return set()

    async def set_enabled(self, name: str, enabled: bool) -> BaseModule:
        module = self.modules[name]
        async with self._lock:
            if enabled and not module.enabled:
                await self._enable(module)
            elif not enabled and module.enabled:
                await self._disable(module)
        return module

    async def _enable(self, module: BaseModule) -> None:
        verdict = self.arbiter.check(module, self.enabled(), await self._capabilities(module))
        if verdict.ok:
            try:
                await module.load()
            except Exception as exc:
                log.warning("load of %s failed", module.name, exc_info=True)
                await self._unload(module)
                verdict = Verdict(False, 400, "LOAD_FAILED", f"{module.name} could not start: {exc}")
        if not verdict.ok:
            self.blocked[module.name] = verdict.reason
            raise ModuleRejected(verdict)
        module.enabled = module.loaded = True
        self.blocked.pop(module.name, None)
        if isinstance(module, BaseLLMBackend):
            self._brains.append(module.name)

    async def _disable(self, module: BaseModule) -> None:
        module.enabled = False
        if module.name in self._brains:
            self._brains.remove(module.name)
        await self._unload(module)

    async def _unload(self, module: BaseModule) -> None:
        try:
            await module.unload()
        except Exception:
            log.exception("unload of %s failed", module.name)
        module.loaded = False
        gc.collect()

    async def shutdown(self) -> None:
        for module in reversed(self.enabled()):
            await self.set_enabled(module.name, False)

    def snapshot(self) -> List[Dict[str, Any]]:
        brain = self.active_brain
        return [{
            "name": m.name, "stage": Stage(m.stage).value, "device": m.device.value,
            "est_vram_mb": m.est_vram_mb, "est_ram_mb": m.est_ram_mb,
            "requires_x11": m.requires_x11, "required_capabilities": list(m.required_capabilities),
            "enabled": m.enabled, "loaded": m.loaded,
            "is_brain": isinstance(m, BaseLLMBackend), "active_brain": m is brain,
            "blocked_reason": self.blocked.get(m.name),
        } for m in self.modules.values()]
