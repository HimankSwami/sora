"""FastAPI control plane and the /ws/chat streaming endpoint."""
import asyncio
import itertools
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sora.config import ROOT, load_config, load_emotions, module_enabled, resolve
from sora.kernel.audio import pack_frame
from sora.kernel.arbiter import ResourceArbiter
from sora.kernel.pipeline import PipelineOrchestrator
from sora.kernel.registry import ModuleRegistry, ModuleRejected
from sora.kernel.types import BackendError, BaseModule, TurnPacket
from sora.modules.avatar_vrm import AvatarVRM
from sora.modules.brain_llamacpp import BrainLlamaCpp
from sora.modules.brain_nim import BrainNIM
from sora.modules.brain_ollama import BrainOllama
from sora.modules.clause_parser import ClauseParser
from sora.modules.memory_worker import MemoryWorker
from sora.modules.persona import Persona
from sora.modules.rag_engine import EXTENSIONS, RagEngine
from sora.modules.session_store import SessionStore
from sora.modules.stt_sensevoice import SttSenseVoice, Transcript, VoiceSession
from sora.modules.telemetry import Telemetry
from sora.modules.tts_gsv_lite import TTSGsvLite
from sora.modules.tts_pocket_cpu import TTSPocketCPU
from sora.tools.desktop_actions import DesktopActions
from sora.tools.registry import ToolRegistry
from sora.tools.screen_vision import ScreenVision
from sora.tools.system import SystemTelemetry
from sora.tools.web import WebSearch

log = logging.getLogger(__name__)

# WebSocket protocol. Anything not listed here is a bug.
CLIENT_EVENTS = {"chat", "cancel", "barge_in", "vad_mode", "ptt_start", "ptt_stop", "speaker"}
VAD_MODES = ("hands_free", "push_to_talk")
SERVER_EVENTS = {"status", "thinking_delta", "token_delta", "subtitle_chunk", "avatar_action", "tool_status",
                 "transcript", "turn_done", "cancelled", "module_updated", "telemetry", "error"}
TELEMETRY_INTERVAL = 3
MAX_UPLOAD = 25 * 1024 * 1024
MAX_MESSAGE_CHARS = 12000


def build_modules(config: Dict[str, Any], arbiter: ResourceArbiter, tools: ToolRegistry,
                  emotions: Dict[str, Any]) -> List[BaseModule]:
    """Every registered module, in execution order within its stage."""
    system, modules, steps = config["system"], config["modules"], config["tools"]["max_iterations"]
    store = SessionStore(resolve(system["db_path"]), system["history_turns"])
    rag = RagEngine(config["rag"], resolve(system["chroma_path"]), resolve(system["knowledge_path"]),
                    resolve(config["rag"]["embed_cache_dir"]))
    return [
        SttSenseVoice(config["stt_sensevoice"], config["voice"]),
        store, rag, Persona(tools, config["tools"]["max_active_tools"]),
        BrainOllama(config["ollama"], tools, steps),
        BrainLlamaCpp(config["llama_server"], tools, steps),
        BrainNIM(config["nim"], tools, steps),
        WebSearch(modules["web_search"], tools, store, rag),
        DesktopActions(modules["desktop_actions"], tools),
        ScreenVision(modules["screen_vision"], tools),
        SystemTelemetry(tools, arbiter),
        ClauseParser(emotions),
        TTSPocketCPU(config["pocket_tts"], emotions),
        TTSGsvLite(config["gsv_tts_lite"], emotions),
        AvatarVRM(resolve(config["avatar"]["path"]), emotions),
        MemoryWorker(store, rag, modules["web_search"]),
        Telemetry(arbiter),
    ]


class Hub:
    """Runtime state shared by the routes."""

    def __init__(self, config: Dict[str, Any], modules: Optional[List[BaseModule]] = None):
        self.config = config
        self.emotions = load_emotions(config["voice"]["emotions_file"])
        self.arbiter = ResourceArbiter(config["system"]["vram_budget_mb"])
        self.tools = ToolRegistry()
        self.registry = ModuleRegistry(self.arbiter)
        for module in modules or build_modules(config, self.arbiter, self.tools, self.emotions):
            self.registry.register(module)
        self.pipeline = PipelineOrchestrator(self.registry)
        self.connections: Set["ChatConnection"] = set()
        self.turn_ids = itertools.count(1)
        self.started = time.time()

    async def start(self) -> None:
        names = [n for n in self.registry.modules if module_enabled(self.config, n)]
        backends = self.config["backends"]
        names.sort(key=lambda n: n == backends["llm_backend"])   # last brain enabled is the active one
        names.sort(key=lambda n: n != backends["tts_backend"])   # first TTS enabled blocks the other
        names.sort(key=lambda n: bool(self.registry.get(n).required_capabilities))  # these need the brain running
        for name in names:
            try:
                await self.registry.set_enabled(name, True)
            except ModuleRejected as exc:
                log.warning("%s stays off: %s", name, exc)
        store = self.registry.get("session_store")
        if store and store.loaded:
            self.turn_ids = itertools.count(store.last_turn_id() + 1)

    async def stop(self) -> None:
        for connection in list(self.connections):
            await connection.stop_turn(heard_only=False)
        await self.pipeline.drain()
        await self.registry.shutdown()
        self.arbiter.close()

    def telemetry(self) -> Dict[str, Any]:
        module = self.registry.get("telemetry")
        report = module.report() if module and module.loaded else self.arbiter.readings()
        return {"type": "telemetry", **report}

    async def forget(self) -> Dict[str, int]:
        """Erase all chats and memories. Running turns end first, so none can write itself back."""
        store, rag = self.require("session_store"), self.require("rag_engine")
        for connection in list(self.connections):
            await connection.stop_turn(heard_only=False)
        await self.pipeline.drain()
        return {"memories": await asyncio.to_thread(rag.forget_all), "messages": store.delete_all_sessions()}

    async def broadcast(self, event: Dict[str, Any]) -> None:
        for connection in list(self.connections):
            await connection.send(event)

    def require(self, name: str) -> Any:
        module = self.registry.get(name)
        if not module or not module.loaded:
            raise HTTPException(503, f"{name} is disabled. Enable it in the Switchboard.")
        return module


class ChatConnection:
    """One WebSocket client with at most one running turn."""

    def __init__(self, hub: Hub, ws: WebSocket):
        self.hub, self.ws = hub, ws
        self._send_lock = asyncio.Lock()
        self.packet: Optional[TurnPacket] = None
        self.task: Optional[asyncio.Task] = None
        self.voice: Optional[VoiceSession] = None
        self.vad_mode: str = hub.config["voice"]["vad_mode"]
        self.muted = False
        self.session_id: Optional[str] = None
        self.think: Optional[bool] = None

    async def send(self, event: Dict[str, Any]) -> None:
        if event["type"] not in SERVER_EVENTS:
            raise ValueError(f"undeclared server event: {event['type']}")
        await self._write(self.ws.send_json, event)

    async def _write(self, send: Callable[[Any], Awaitable[None]], data: Any) -> None:
        try:
            async with self._send_lock:
                await send(data)
        except (WebSocketDisconnect, RuntimeError):
            pass  # client left; its receive loop handles the cleanup

    @property
    def busy(self) -> bool:
        """Whether Sora is thinking or still audibly speaking."""
        if self.task and not self.task.done():
            return True
        return bool(self.packet and not self.packet.cancel_event.is_set() and self.packet.playback.remaining())

    async def stop_turn(self, heard_only: bool = True) -> None:
        """Stop generation or speech. `heard_only` trims the saved reply if only speech was left."""
        if self.task and not self.task.done():
            self.packet.cancel_event.set()
            await asyncio.gather(self.task, return_exceptions=True)
        elif self.packet and await self.hub.pipeline.stop_playback(self.packet, heard_only):
            await self.send({"type": "cancelled", "turn_id": self.packet.turn_id})

    async def handle(self, message: Any) -> None:
        kind = message.get("type") if isinstance(message, dict) else None
        if kind not in CLIENT_EVENTS:
            await self.send({"type": "error", "code": "BAD_MESSAGE", "message": "Unknown message type."})
        elif kind in ("cancel", "barge_in"):
            # A stale turn_id must not kill a newer turn.
            if self.packet and message.get("turn_id") in (None, self.packet.turn_id):
                await self.stop_turn()
        elif kind == "chat":
            await self._chat(message)
        elif kind == "speaker":
            self.muted = message.get("muted") is True
        else:
            await self._voice_control(kind, message)

    def _remember(self, message: Dict[str, Any]) -> bool:
        """Keep the session and thinking mode, which spoken turns reuse."""
        session_id, think = message.get("session_id"), message.get("think")
        if (not isinstance(session_id, str) or not 0 < len(session_id) <= 64
                or not (think is None or isinstance(think, bool))):
            return False
        self.session_id, self.think = session_id, think
        return True

    def _voice_session(self) -> Optional[VoiceSession]:
        stt = self.hub.registry.get("stt_sensevoice")
        if not stt or not stt.loaded:
            self.voice = None
        elif not self.voice:
            self.voice = stt.session(self.vad_mode)
        return self.voice

    async def _voice_control(self, kind: str, message: Dict[str, Any]) -> None:
        if kind == "vad_mode" and (message.get("mode") not in VAD_MODES or not self._remember(message)):
            await self.send({"type": "error", "code": "BAD_MESSAGE",
                             "message": f"vad_mode needs a session_id and a mode: {' or '.join(VAD_MODES)}."})
            return
        voice = self._voice_session()
        if kind == "vad_mode":
            self.vad_mode = message["mode"]
        if not voice:
            await self.send({"type": "error", "code": "STT_DISABLED",
                             "message": "Voice input is off. Enable stt_sensevoice in the Switchboard."})
        elif kind == "vad_mode":
            voice.set_mode(self.vad_mode)
        elif kind == "ptt_start":
            voice.ptt_start()
            await self.stop_turn()  # holding the key is a deliberate interruption
        else:
            await self._voice_events(await voice.ptt_stop())

    async def hear(self, pcm: bytes) -> None:
        voice = self._voice_session()
        if voice and self.session_id:
            await self._voice_events(await voice.feed(pcm, self.busy))

    async def _voice_events(self, events: List[Any]) -> None:
        for kind, transcript in events:
            if kind == "barge_in":
                await self.stop_turn()
            else:
                await self.send({"type": "transcript", "text": transcript.text, "emotion": transcript.emotion,
                                 "event": transcript.event})
                await self._start(transcript.text, transcript)

    async def _chat(self, message: Dict[str, Any]) -> None:
        text = message.get("text")
        if (not isinstance(text, str) or not text.strip() or len(text) > MAX_MESSAGE_CHARS
                or not self._remember(message)):
            await self.send({"type": "error", "code": "BAD_MESSAGE", "message":
                             f"chat needs a session_id and 1 to {MAX_MESSAGE_CHARS} characters of text."})
            return
        await self._start(text.strip())

    async def _start(self, text: str, heard: Optional[Transcript] = None) -> None:
        # A typed follow-up silences leftover speech, but that reply was read on screen: keep it whole.
        await self.stop_turn(heard_only=False)
        turn_id = next(self.hub.turn_ids)

        async def sink(event: Dict[str, Any]) -> None:
            if not packet.cancel_event.is_set():
                await self.send({**event, "turn_id": turn_id})

        async def audio(sample_rate: int, pcm: bytes) -> None:
            if not packet.cancel_event.is_set():
                await self._write(self.ws.send_bytes, pack_frame(turn_id, sample_rate, pcm))

        packet = TurnPacket(turn_id, self.session_id, text, think_override=self.think, event_sink=sink,
                            audio_sink=None if self.muted else audio)
        if heard:
            packet.user_emotion, packet.user_audio_event = heard.emotion, heard.event
            packet.timings["stt_ms"] = heard.stt_ms
        self.packet = packet
        self.task = asyncio.create_task(self._turn(packet))

    async def _turn(self, packet: TurnPacket) -> None:
        async def fail(code: str, text: str) -> None:
            await self.send({"type": "error", "turn_id": packet.turn_id, "code": code, "message": text})

        try:
            if not self.hub.registry.active_brain:
                await fail("NO_BRAIN", "No brain is enabled. Turn one on in the Switchboard.")
                return
            await packet.emit({"type": "status", "phase": "processing"})
            if not await self.hub.pipeline.run(packet):
                await self.send({"type": "cancelled", "turn_id": packet.turn_id})
        except BackendError as exc:
            await fail("BACKEND_ERROR", str(exc))
        except Exception:
            log.exception("turn %s failed", packet.turn_id)
            await fail("INTERNAL", "The turn failed. See the server log for details.")
        await self.send(self.hub.telemetry())

    async def push_telemetry(self) -> None:
        while True:
            await self.send(self.hub.telemetry())
            await asyncio.sleep(TELEMETRY_INTERVAL)


class Toggle(BaseModel):
    enabled: bool


def create_app(config: Optional[Dict[str, Any]] = None, modules: Optional[List[BaseModule]] = None) -> FastAPI:
    config = config or load_config()
    port = config["system"]["port"]
    allowed_hosts = {f"{h}:{port}" for h in ("127.0.0.1", "localhost")}

    def trusted(headers: Any) -> bool:
        """Any web page can reach localhost, so check Host (DNS rebinding) and Origin (cross-site)."""
        origin = headers.get("origin")
        return headers.get("host") in allowed_hosts and (origin is None or urlsplit(origin).netloc in allowed_hosts)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.hub = hub = Hub(config, modules)
        try:
            await hub.start()
            yield
        finally:
            await hub.stop()

    app = FastAPI(title="Sora", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def hub() -> Hub:
        return app.state.hub

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if not trusted(request.headers):
            return JSONResponse({"detail": "Forbidden host or origin."}, 403)
        return await call_next(request)

    @app.get("/")
    async def index():
        return FileResponse(ROOT / "web" / "index.html")

    @app.get("/api/health")
    async def health():
        brain = hub().registry.active_brain
        return {"status": "ok", "uptime_s": round(time.time() - hub().started, 1),
                "active_brain": brain.name if brain else None, "telemetry": hub().arbiter.readings()}

    @app.get("/api/modules")
    async def list_modules():
        return {"vram_budget_mb": hub().arbiter.vram_budget_mb, "modules": hub().registry.snapshot()}

    @app.post("/api/modules/{name}/toggle")
    async def toggle_module(name: str, body: Toggle):
        if name not in hub().registry.modules:
            raise HTTPException(404, f"Unknown module: {name}")
        try:
            module = await hub().registry.set_enabled(name, body.enabled)
        except ModuleRejected as exc:
            v = exc.verdict
            return JSONResponse({"code": v.code, "detail": v.reason, "suggestions": v.suggestions}, v.status)
        await hub().broadcast({"type": "module_updated", "name": name, "enabled": module.enabled})
        return {"name": name, "enabled": module.enabled, "loaded": module.loaded}

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str):
        return {"session_id": session_id, "turns": hub().require("session_store").session(session_id)}

    @app.delete("/api/sessions/{session_id}", status_code=204)
    async def delete_session(session_id: str):
        hub().require("session_store").delete_session(session_id)
        return Response(status_code=204)

    @app.delete("/api/memory")
    async def clear_memory():
        return await hub().forget()

    @app.get("/api/rag/stats")
    async def rag_stats():
        return await asyncio.to_thread(hub().require("rag_engine").stats)

    @app.post("/api/rag/upload", status_code=201)
    async def rag_upload(file: UploadFile):
        rag = hub().require("rag_engine")
        name = Path((file.filename or "").replace("\\", "/")).name
        if name.startswith(".") or Path(name).suffix.lower() not in EXTENSIONS:
            raise HTTPException(415, f"Supported types: {', '.join(sorted(EXTENSIONS))}")
        data = await file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Files are limited to 25 MB.")
        path = rag.knowledge_path / name

        def save() -> int:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return rag.index_file(path)

        try:
            chunks = await asyncio.to_thread(save)
        except Exception as exc:
            log.warning("could not index %s", name, exc_info=True)
            raise HTTPException(422, f"Saved {name}, but it could not be indexed: {exc}")
        return {"file": name, "chunks_indexed": chunks}

    @app.post("/api/rag/sync", status_code=202)
    async def rag_sync():
        return await asyncio.to_thread(hub().require("rag_engine").sync)

    @app.get("/api/emotions")
    async def get_emotions():
        return hub().emotions

    @app.get("/api/avatar")
    async def avatar_info():
        return hub().require("avatar_vrm").info()

    @app.get("/api/avatar/model")
    async def avatar_model():
        return FileResponse(hub().require("avatar_vrm").model, media_type="model/gltf-binary")

    @app.get("/api/avatar/anims/{name}")
    async def avatar_animation(name: str):
        path = hub().require("avatar_vrm").animations().get(name)  # lookup by known name: no path from the client
        if not path:
            raise HTTPException(404, f"No animation: {name}")
        return FileResponse(path, media_type="model/gltf-binary")

    @app.websocket("/ws/chat")
    async def chat(ws: WebSocket):
        if not trusted(ws.headers):
            await ws.close(1008)
            return
        await ws.accept()
        connection = ChatConnection(hub(), ws)
        hub().connections.add(connection)
        pusher = asyncio.create_task(connection.push_telemetry())
        try:
            while True:
                frame = await ws.receive()
                if frame["type"] == "websocket.disconnect":
                    break
                if frame.get("bytes") is not None:
                    await connection.hear(frame["bytes"])
                    continue
                try:
                    message = json.loads(frame["text"])
                except json.JSONDecodeError:
                    message = None
                await connection.handle(message)
        finally:
            hub().connections.discard(connection)
            pusher.cancel()
            await connection.stop_turn(heard_only=False)

    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
    return app
