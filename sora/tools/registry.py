"""Native tool registry: schemas, argument validation, slow-tool signalling."""
import logging
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from sora.kernel.types import TurnPacket

log = logging.getLogger(__name__)

FORBIDDEN = {"shell", "sh", "bash", "zsh", "exec", "execute", "eval", "cmd", "subprocess"}
TYPES = {"string": str, "integer": int}


def error(code: str, message: str, **extra: Any) -> Dict[str, Any]:
    return {"error": {"code": code, "message": message, **extra}}


@dataclass
class ToolSpec:
    name: str
    description: str
    properties: Dict[str, Dict[str, Any]]
    handler: Callable[[Dict[str, Any], TurnPacket], Awaitable[Dict[str, Any]]]
    required: Tuple[str, ...] = ()
    is_slow: Callable[[Dict[str, Any]], bool] = lambda args: False
    filler_cue: Optional[str] = None
    clip: str = "thinking"             # avatar pose while a slow tool runs
    offered: Callable[[str], bool] = lambda text: True   # whether the user's message allows this tool
    hint: str = ""                     # extra context for messages that are offered this tool
    priority: int = 0                  # higher survives the max_active_tools cap

    def schema(self) -> Dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": self.properties, "required": list(self.required)}}}

    def validate(self, args: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(args, dict):
            return error("INVALID_ARGS", "Arguments must be a JSON object.")
        unknown = sorted(set(args) - set(self.properties))
        if unknown:
            return error("UNKNOWN_ARGS", f"Unknown argument(s): {', '.join(unknown)}.", allowed=list(self.properties))
        missing = [k for k in self.required if args.get(k) in (None, "")]
        if missing:
            return error("MISSING_ARGS", f"Missing argument(s): {', '.join(missing)}.")
        for key, value in args.items():
            spec = self.properties[key]
            if not isinstance(value, TYPES[spec["type"]]) or isinstance(value, bool):
                return error("INVALID_TYPE", f"'{key}' must be a {spec['type']}.")
            if "enum" in spec and value not in spec["enum"]:
                return error("INVALID_VALUE", f"'{key}' must be one of the allowed values.", allowed=spec["enum"])
        return None


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", spec.name).lower()
        banned = FORBIDDEN.intersection(re.split(r"[^a-z0-9]+", words))
        if banned:
            raise ValueError(f"tool '{spec.name}' rejected: generic command execution is forbidden ({', '.join(banned)})")
        self._tools[spec.name] = spec

    def unregister(self, *names: str) -> None:
        for name in names:
            self._tools.pop(name, None)

    def names(self) -> List[str]:
        return list(self._tools)

    def is_slow(self, name: str, args: Dict[str, Any]) -> bool:
        return self._tools[name].is_slow(args)

    def schemas(self, limit: int, user_text: str = "") -> List[Dict[str, Any]]:
        ranked = sorted((t for t in self._tools.values() if t.offered(user_text)), key=lambda t: -t.priority)  # stable
        return [t.schema() for t in ranked[:limit]]

    def hints(self, user_text: str) -> List[str]:
        return [t.hint for t in self._tools.values() if t.hint and t.offered(user_text)]

    async def execute(self, name: str, args: Any, packet: TurnPacket) -> Dict[str, Any]:
        spec = self._tools.get(name)
        if not spec or not spec.offered(packet.user_text):
            return error("UNKNOWN_TOOL", f"No tool named '{name}'.", available=self.names())
        if isinstance(args, dict):
            args = {k: v for k, v in args.items() if v is not None}  # models send null for optional arguments
        invalid = spec.validate(args)
        if invalid:
            await packet.emit({"type": "tool_status", "name": name, "state": "error", "is_slow": False})
            return invalid

        slow = spec.is_slow(args)
        await packet.emit({"type": "tool_status", "name": name, "state": "running", "is_slow": slow})
        if slow:
            packet.filler_cue = spec.filler_cue
            if spec.filler_cue:
                await packet.emit({"type": "filler_cue", "path": spec.filler_cue})  # consumed by the pipeline
            await packet.emit({"type": "avatar_action", "clip": spec.clip, "expression": "neutral", "loop": True})
        try:
            result = await spec.handler(args, packet)
        except Exception as exc:
            log.exception("tool %s failed", name)
            result = error("TOOL_FAILED", f"{name} failed: {exc}")
        state = "error" if "error" in result else "done"
        await packet.emit({"type": "tool_status", "name": name, "state": state, "is_slow": slow})
        return result
