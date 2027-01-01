"""Live hardware readings plus the last turn's timings."""
from typing import Any, Dict

from sora.kernel.arbiter import ResourceArbiter
from sora.kernel.types import BaseModule, Stage, TurnPacket


class Telemetry(BaseModule):
    name = "telemetry"
    stage = Stage.BACKGROUND

    def __init__(self, arbiter: ResourceArbiter):
        self.arbiter = arbiter
        self.last_turn: Dict[str, Any] = {}

    async def unload(self) -> None:
        self.last_turn = {}

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        self.last_turn = {"turn_id": packet.turn_id, **packet.timings}
        return packet

    def report(self) -> Dict[str, Any]:
        return {**self.arbiter.readings(), "last_turn": self.last_turn}
