"""Kernel contracts: stages, turn packet, module and LLM backend interfaces."""
import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional

from sora.kernel.audio import PlaybackClock
from sora.kernel.text import StreamFilter

log = logging.getLogger(__name__)


class Stage(str, Enum):
    PERCEPTION = "perception"
    CONTEXT = "context"
    BRAIN = "brain_and_tools"
    OUTPUT = "output"
    BACKGROUND = "background"


class Device(str, Enum):
    CPU = "cpu"
    GPU = "gpu"
    HYBRID = "hybrid"


@dataclass
class Clause:
    text: str
    emotion: str = "neutral"
    start: Optional[float] = None     # when playback begins; None until audio is sent
    created: float = field(default_factory=time.perf_counter)


@dataclass
class TurnPacket:
    turn_id: int
    session_id: str
    user_text: str = ""
    user_emotion: Optional[str] = None
    user_audio_event: Optional[str] = None
    images: List[str] = field(default_factory=list)      # base64, active turn only
    image_placeholder_text: Optional[str] = None
    filler_cue: Optional[str] = None
    active_window_meta: str = ""
    system_prompt: str = ""
    clean_history: List[Dict[str, str]] = field(default_factory=list)
    ephemeral_context: List[str] = field(default_factory=list)
    think_mode: bool = False
    think_override: Optional[bool] = None                # user's Fast/Think choice; None = auto
    active_tools: List[Dict[str, Any]] = field(default_factory=list)
    tool_artifacts: List[Dict[str, Any]] = field(default_factory=list)  # web results for Stage 5
    response_text: str = ""
    thinking_text: str = ""
    detected_emotions: List[str] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)
    event_sink: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None
    audio_sink: Optional[Callable[[int, bytes], Awaitable[None]]] = None  # (sample_rate, pcm); None = silent
    voiced: bool = False                                 # a TTS module is speaking this turn
    clauses: List[Clause] = field(default_factory=list)
    playback: PlaybackClock = field(default_factory=PlaybackClock)
    interrupted: bool = False
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    started_at: float = field(default_factory=time.perf_counter)

    async def emit(self, event: Dict[str, Any]) -> None:
        if self.event_sink:
            await self.event_sink(event)

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started_at) * 1000, 1)

    def heard_text(self) -> str:
        """Clauses the user has actually received: playback begun, or shown when there is no voice."""
        now = time.perf_counter()
        return " ".join(c.text for c in self.clauses
                        if not self.voiced or (c.start is not None and c.start <= now))


class BaseModule(ABC):
    name: str
    stage: Stage
    device: Device = Device.CPU
    est_vram_mb: int = 0
    est_ram_mb: int = 0
    requires_x11: bool = False
    required_binaries: List[str] = []
    required_capabilities: List[str] = []
    exclusive_group: Optional[str] = None  # at most one enabled module per group
    has_background: bool = False      # also run background() in Stage 5
    after_playback: bool = False      # Stage 5 work that waits until speech ends or is interrupted
    enabled: bool = False
    loaded: bool = False

    async def load(self) -> None:
        """Acquire resources."""

    async def unload(self) -> None:
        """Release every resource acquired by load()."""

    @abstractmethod
    async def execute(self, packet: TurnPacket) -> TurnPacket:
        """Run this module's stage logic."""

    async def background(self, packet: TurnPacket) -> None:
        """Stage 5 hook for modules with has_background."""


class OutputModule(BaseModule):
    """Output stage module that consumes brain tokens while they stream."""

    stage = Stage.OUTPUT

    @abstractmethod
    async def feed(self, packet: TurnPacket, text: str) -> None:
        """Handle one raw text delta. Called across all tool-loop iterations of a turn."""

    def abort(self, packet: TurnPacket) -> None:
        """Discard buffered state for a cancelled or failed turn."""


class VoiceOutput(BaseModule):
    """Output stage module that speaks clauses. execute() waits until all are synthesized."""

    stage = Stage.OUTPUT
    exclusive_group = "tts"

    @abstractmethod
    def say(self, packet: TurnPacket, clause: Clause) -> None:
        """Queue a clause."""

    @abstractmethod
    def act(self, packet: TurnPacket, event: Dict[str, Any]) -> None:
        """Queue an avatar_action. Re-emit it with "timed": True when its place in the audio comes."""

    @abstractmethod
    def cue(self, packet: TurnPacket, path: str) -> None:
        """Queue a pre-recorded filler, in order with the clauses."""

    @abstractmethod
    def abort(self, packet: TurnPacket) -> None:
        """Stop synthesis and drop everything queued for the turn."""


class BackendError(RuntimeError):
    """A backend problem with a message fit to show the user."""


@dataclass
class LLMDelta:
    text: str = ""
    thinking: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)  # {"id", "name", "arguments": dict}
    stats: Dict[str, float] = field(default_factory=dict)           # tokens, seconds, cache_n


class BaseLLMBackend(BaseModule):
    """Shared tool loop. Subclasses translate messages and stream normalized deltas."""

    stage = Stage.BRAIN

    def __init__(self, settings: Dict[str, Any], tools: Any = None, max_iterations: int = 4):
        self.settings = settings
        self.tools = tools
        self.max_iterations = max_iterations

    @abstractmethod
    def stream_chat(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                    think: bool, sampling: Dict[str, float]) -> AsyncIterator[LLMDelta]:
        """Stream one completion."""

    @abstractmethod
    async def supports_vision(self) -> bool:
        """Whether the configured model accepts images."""

    def sampling(self, tool_grounded: bool) -> Dict[str, float]:
        s, mode = self.settings["sampling"], "tool" if tool_grounded else "chat"
        return {
            "temperature": s[f"temperature_{mode}"],
            "top_p": s["top_p"],
            "top_k": s["top_k"],
            "presence_penalty": s[f"presence_penalty_{mode}"],
        }

    @staticmethod
    def build_messages(packet: TurnPacket) -> List[Dict[str, Any]]:
        """Stable prefix first (system, history) so the KV cache is reused."""
        messages: List[Dict[str, Any]] = []
        if packet.system_prompt:
            messages.append({"role": "system", "content": packet.system_prompt})
        messages += packet.clean_history
        content = packet.user_text
        if packet.ephemeral_context:
            content = "<context>\n" + "\n\n".join(packet.ephemeral_context) + "\n</context>\n\n" + content
        user: Dict[str, Any] = {"role": "user", "content": content}
        if packet.images:
            user["images"] = list(packet.images)
        messages.append(user)
        return messages

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        messages = self.build_messages(packet)
        tokens = seconds = 0.0
        grounded = False
        for iteration in range(self.max_iterations):
            # The last pass gets no tools, which forces a final answer.
            tools = packet.active_tools if self.tools and iteration < self.max_iterations - 1 else []
            splitter = StreamFilter(tags=False)
            content, thinking, calls = "", "", []

            async def route(segments):
                nonlocal content, thinking
                for kind, value in segments:
                    packet.timings.setdefault("ttft_ms", packet.elapsed_ms())
                    if kind == "think":
                        thinking += value
                        packet.thinking_text += value
                        await packet.emit({"type": "thinking_delta", "text": value})
                        continue
                    packet.timings.setdefault("first_text_ms", packet.elapsed_ms())
                    content += value
                    packet.response_text += value
                    await packet.emit({"type": "llm_text", "text": value})

            stream = self.stream_chat(messages, tools, packet.think_mode, self.sampling(grounded))
            try:
                async for delta in stream:
                    if packet.cancel_event.is_set():
                        return packet
                    if delta.thinking:
                        await route([("think", delta.thinking)])
                    if delta.text:
                        await route(splitter.feed(delta.text))
                    calls += delta.tool_calls
                    tokens += delta.stats.get("tokens", 0)
                    seconds += delta.stats.get("seconds", 0)
                    if "cache_n" in delta.stats:
                        packet.timings["cache_n"] = delta.stats["cache_n"]
            finally:
                await stream.aclose()
            await route(splitter.flush())

            if not calls or not tools:
                break
            if content:
                # A paragraph break now, not when text resumes: it lets the clause be spoken during the tool call.
                packet.response_text += "\n\n"
                await packet.emit({"type": "llm_text", "text": "\n\n"})
            messages.append({"role": "assistant", "content": content, "thinking": thinking, "tool_calls": calls})
            packet.images = []
            for call in calls:
                result = await self.tools.execute(call["name"], call["arguments"], packet)
                messages.append({"role": "tool", "tool_call_id": call["id"], "tool_name": call["name"],
                                 "content": json.dumps(result, ensure_ascii=False)})
            if packet.images and not await self.supports_vision():
                packet.images = []   # the brain changed since the tool was enabled
                messages[-1]["content"] = json.dumps({"error": "The active brain cannot see images."})
            if packet.images:  # a tool captured something: show it to the model for this turn only
                messages.append({"role": "user", "content": packet.user_text, "images": packet.images})
            grounded = True
        if seconds:
            packet.timings["tok_per_s"] = round(tokens / seconds, 1)
        return packet
