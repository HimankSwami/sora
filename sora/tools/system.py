"""system_telemetry tool."""
from typing import Any, Dict

from sora.kernel.arbiter import ResourceArbiter
from sora.kernel.types import BaseModule, Stage, TurnPacket
from sora.tools.registry import ToolRegistry, ToolSpec


class SystemTelemetry(BaseModule):
    name = "system_telemetry"
    stage = Stage.BRAIN

    def __init__(self, tools: ToolRegistry, arbiter: ResourceArbiter):
        self.tools, self.arbiter = tools, arbiter

    async def load(self) -> None:
        self.tools.register(ToolSpec(
            "system_telemetry", "Current CPU, RAM, GPU and VRAM usage of this computer.", {}, self._read, priority=1))

    async def unload(self) -> None:
        self.tools.unregister("system_telemetry")

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        return packet  # works through the tool registry

    async def _read(self, args: Dict[str, Any], packet: TurnPacket) -> Dict[str, Any]:
        return self.arbiter.readings()
