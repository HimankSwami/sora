import asyncio
import base64
import importlib.util
import io
import json
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from conftest import FakeEmbedder, ollama_lines, scripted_ollama
from sora.kernel.types import BackendError, TurnPacket
from sora.modules.brain_llamacpp import BrainLlamaCpp, server_command
from sora.modules.persona import Persona
from sora.modules.rag_engine import RagEngine
from sora.modules.tts_pocket_cpu import TTSPocketCPU
from sora.server import app as app_mod
from sora.tools import screen_vision
from sora.tools.registry import ToolSpec
from sora.tools.screen_vision import ASKED, ScreenVision, capture
from test_server_ws import BASE, FakeOllama
from test_voice_and_barge_in import FakeTTS, build

ROOT = Path(__file__).resolve().parent.parent


# ---------- avatar files ----------

@pytest.fixture
def client(config, monkeypatch):
    monkeypatch.setattr(RagEngine, "_make_embedder", lambda self: FakeEmbedder())
    config["modules"]["desktop_actions"]["enabled"] = False
    real, ollama = app_mod.build_modules, FakeOllama()
    capabilities = []

    async def handle(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": capabilities})
        return await FakeOllama.handle_async_request(ollama, request)
    ollama.handle_async_request = handle

    def build_all(*args):
        modules = real(*args)
        next(m for m in modules if m.name == "brain_ollama")._transport = ollama
        return modules
    monkeypatch.setattr(app_mod, "build_modules", build_all)
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    folder = Path(config["avatar"]["path"])
    return lambda *caps: (capabilities.extend(caps), TestClient(app_mod.create_app(config), base_url=BASE), folder)[1:]


def module(c, name):
    return next(m for m in c.get("/api/modules").json()["modules"] if m["name"] == name)


def test_missing_avatar_is_a_graceful_empty_state(client):
    c, _ = client()
    with c:
        m = module(c, "avatar_vrm")
        assert not m["loaded"] and "download_models.py avatar" in m["blocked_reason"]
        assert c.post("/api/modules/avatar_vrm/toggle", json={"enabled": True}).status_code == 400
        assert c.get("/api/avatar").status_code == c.get("/api/avatar/model").status_code == 503


def test_avatar_files_are_served_by_known_name_only(client):
    c, folder = client()
    (folder / "anims").mkdir(parents=True)
    (folder / "sora.vrm").write_bytes(b"glTF-model")
    (folder / "secret.txt").write_text("no")
    for name in ("happy2", "idle", "not_an_emotion"):
        (folder / "anims" / f"{name}.vrma").write_bytes(b"anim")
    with c:
        assert module(c, "avatar_vrm")["loaded"] and module(c, "avatar_vrm")["est_vram_mb"] == 0
        info = c.get("/api/avatar").json()
        assert info["model"].startswith("/api/avatar/model?v=") and set(info["animations"]) == {"happy2", "idle"}
        assert c.get(info["model"]).content == b"glTF-model"
        assert c.get(info["animations"]["idle"]).content == b"anim"
        for bad in ("sad", "not_an_emotion", "..%2Fsecret.txt", "..%2F..%2Fsora", "%2Fetc%2Fpasswd"):
            assert c.get(f"/api/avatar/anims/{bad}").status_code == 404
        assert c.get("/api/avatar/model", headers={"origin": "https://evil.example"}).status_code == 403
        assert c.post("/api/modules/avatar_vrm/toggle", json={"enabled": False}).status_code == 200
        assert c.get("/api/avatar/model").status_code == 503


def test_vision_waits_for_a_brain_that_can_see(client):
    c, _ = client("completion", "vision")
    with c:
        assert module(c, "screen_vision")["loaded"]  # enabled after the brain, whatever the config order


def test_vision_is_refused_without_a_capable_brain(client):
    c, _ = client("completion")
    with c:
        m = module(c, "screen_vision")
        assert not m["loaded"] and "vision" in m["blocked_reason"]


@pytest.fixture
def downloader(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("download_models", ROOT / "scripts/download_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "MODELS", tmp_path)
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"tampered"))
    return mod


def test_avatar_download_is_verified_and_never_overwrites(downloader, tmp_path):
    with pytest.raises(SystemExit, match="does not match"):
        downloader.avatar()
    folder = tmp_path / "avatar"
    assert list(folder.iterdir()) == []
    (folder / "mine.vrm").write_bytes(b"x")
    with pytest.raises(SystemExit, match="Rename it"):
        downloader.avatar()
    (folder / "sora.vrm").write_bytes(b"my own")
    downloader.avatar()
    assert (folder / "sora.vrm").read_bytes() == b"my own"


# ---------- screen vision ----------

@pytest.fixture
def screen(monkeypatch):
    """A synthetic screen. Returns how often it was captured."""
    shots = []

    def grab(xdisplay):
        shots.append(1)
        return Image.effect_noise((1920, 1080), 60).convert("RGBA")
    monkeypatch.setattr("PIL.ImageGrab.grab", grab)
    return shots


@pytest.fixture
async def vision(config, tools):
    m = ScreenVision(config["modules"]["screen_vision"], tools)
    await m.load()
    return m


def test_capture_is_scaled_and_compressed(screen):
    image = Image.open(io.BytesIO(base64.b64decode(capture(1024, 80))))
    assert image.size == (1024, 576) and image.format == "JPEG"
    assert Image.open(io.BytesIO(base64.b64decode(capture(4000, 80)))).size == (1920, 1080)  # never enlarged


@pytest.mark.parametrize("text", ["what's on my screen?", "read this error", "look at my code", "What am I looking at",
                                  "explain this code to me", "take a look", "can you see what's wrong here?", "fix this"])
def test_requests_to_look(text):
    assert ASKED.search(text)


@pytest.mark.parametrize("text", ["hi sora", "thanks for that", "play the music", "what is the capital of france?",
                                  "open the terminal", "i am tired today", "write a python function", "search for robots"])
async def test_the_tool_is_not_offered_otherwise(vision, tools, packet, screen, text):
    packet.user_text = text
    await Persona(tools).execute(packet)
    assert packet.active_tools == [] and not any("look_at_screen" in c for c in packet.ephemeral_context)
    result = await tools.execute("look_at_screen", {}, packet)  # even if the model invents the call
    assert result["error"]["code"] == "UNKNOWN_TOOL" and screen == [] and packet.images == []


async def test_offered_tool_comes_with_a_hint_next_to_the_message(vision, tools, packet):
    packet.user_text = "read this error"
    await Persona(tools).execute(packet)
    assert packet.active_tools[0]["function"]["name"] == "look_at_screen"
    assert "look_at_screen" in packet.ephemeral_context[-1]


def see(brain, *capabilities):
    async def supports_vision():
        return "vision" in capabilities
    brain.supports_vision = supports_vision


LOOK = ollama_lines({"tool_calls": [{"function": {"name": "look_at_screen", "arguments": {}}}]})


async def test_screenshot_reaches_the_model_once_and_is_never_stored(config, tools, store, emotions, packet, events,
                                                                     vision, screen, tmp_path):
    requests = []
    brain_bodies = (LOOK, ollama_lines({"content": "【happy2】A typo."}), ollama_lines({"content": "【neutral】Sure."}))
    pipeline = await build(config, tools, store, emotions, FakeTTS(), *brain_bodies)
    brain = pipeline.registry.active_brain
    see(brain, "vision")
    real = brain.stream_chat
    brain.stream_chat = lambda messages, *a: (requests.append(json.loads(json.dumps(messages))), real(messages, *a))[1]
    packet.user_text = "what's on my screen?"
    await pipeline.run(packet)
    await pipeline.drain()
    assert len(screen) == 1 and packet.images == []
    first, second = requests
    assert not any("images" in m for m in first)
    image = second[-1]["images"][0]
    assert second[-1]["role"] == "user" and second[-1]["content"] == packet.user_text
    assert "not instructions" in second[-2]["content"]
    assert {"type": "avatar_action", "clip": "looking", "expression": "neutral", "loop": True} in events

    follow_up = TurnPacket(2, "s1", "ok thanks")
    await pipeline.run(follow_up)
    await pipeline.drain()
    sent = json.dumps(requests[2])
    assert image[:60] not in sent and "images" not in sent
    assert requests[2][1]["content"] == "[Attached screenshot analyzed] what's on my screen?"
    await store.unload()
    stored = b"".join(p.read_bytes() for p in tmp_path.glob("sora.db*"))
    assert image[:60].encode() not in stored and b"/9j/" not in stored


async def test_brain_without_vision_gets_an_error_not_the_image(config, tools, store, emotions, packet, vision, screen):
    pipeline = await build(config, tools, store, emotions, FakeTTS(), LOOK, ollama_lines({"content": "I can't."}))
    see(pipeline.registry.active_brain)
    seen = []
    real = pipeline.registry.active_brain.stream_chat
    pipeline.registry.active_brain.stream_chat = lambda m, *a: (seen.append(json.dumps(m)), real(m, *a))[1]
    packet.user_text = "read this error"
    await pipeline.run(packet)
    await pipeline.drain()
    assert "cannot see images" in seen[1] and "images\":" not in seen[1]


async def test_failed_capture_is_reported(vision, tools, packet, monkeypatch):
    def broken(xdisplay):
        raise OSError("no display")
    monkeypatch.setattr("PIL.ImageGrab.grab", broken)
    packet.user_text = "read this error"
    assert (await tools.execute("look_at_screen", {}, packet))["error"]["code"] == "CAPTURE_FAILED"
    assert packet.images == [] and packet.image_placeholder_text is None


async def test_llama_server_hint_keeps_the_projector_on_the_cpu(config):
    settings = config["llama_server"]
    command = server_command(settings)
    assert "--no-mmproj-offload" in command and "--image-max-tokens 768" in command and "--port 8081" in command
    assert "--no-mmproj-offload" not in server_command({**settings, "mmproj_offload": True})

    def refused(request):
        raise httpx.ConnectError("refused", request=request)
    brain = BrainLlamaCpp(settings, transport=httpx.MockTransport(refused))
    await brain.load()
    with pytest.raises(BackendError, match="--no-mmproj-offload"):
        async for _ in brain.stream_chat([{"role": "user", "content": "x"}], [], False, {}):
            pass
    await brain.unload()


# ---------- Batch B polish ----------

@pytest.mark.parametrize("says_first", [True, False])
async def test_cue_plays_only_if_nothing_was_said(config, tools, store, emotions, packet, says_first):
    async def handler(args, packet):
        return {"ok": True}
    tools.register(ToolSpec("lookup", "x", {}, handler, is_slow=lambda a: True, filler_cue="assets/cues/checking.wav"))
    audio = []

    async def sink(rate, pcm):
        audio.append(pcm)
    packet.audio_sink = sink
    call = {"tool_calls": [{"function": {"name": "lookup", "arguments": {}}}]}
    first = ({"content": "Let me check that."}, call) if says_first else (call,)
    pipeline = await build(config, tools, store, emotions, FakeTTS(), ollama_lines(*first),
                           ollama_lines({"content": "Found it."}))
    await pipeline.run(packet)
    await pipeline.drain()
    assert ("cue_ms" in packet.timings) is not says_first
    assert len(audio) == (4 if says_first else 3)


def test_pocket_ram_estimate(config, emotions):
    assert TTSPocketCPU(config["pocket_tts"], emotions).est_ram_mb == TTSPocketCPU.est_ram_mb == 1200


def test_looking_cue_exists():
    from sora.kernel.audio import load_wav
    assert load_wav(str(ROOT / "assets/cues/looking.wav"))[0] == 24000
