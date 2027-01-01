import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from conftest import FakeEmbedder, ollama_lines
from sora.kernel import arbiter as arbiter_mod
from sora.kernel.types import BaseModule, Stage
from sora.modules.brain_ollama import BrainOllama
from sora.modules.rag_engine import RagEngine
from sora.server import app as app_mod

BASE = "http://127.0.0.1:8000"


class FakeOllama(httpx.AsyncBaseTransport):
    """Endless token stream for prompts containing 'long'; records stream closes."""

    def __init__(self):
        self.closed = threading.Event()
        self.requests = []

    async def handle_async_request(self, request):
        body = json.loads(request.content)
        if request.url.path != "/api/chat" or not body["messages"]:
            return httpx.Response(200, json={"capabilities": []})
        self.requests.append(body)
        prompt = body["messages"][-1]["content"]
        if "explode" in prompt:
            return httpx.Response(500, text="boom")
        if "long" in prompt:
            return httpx.Response(200, stream=Endless(self.closed))
        return httpx.Response(200, content=ollama_lines({"content": "【happy2】Hi"}, {"content": " there."}))


class Endless(httpx.AsyncByteStream):
    def __init__(self, closed):
        self.closed = closed

    async def __aiter__(self):
        import asyncio
        while True:
            yield json.dumps({"message": {"content": "ghost 【hap"}, "done": False}).encode() + b"\n"
            yield json.dumps({"message": {"content": "py2】"}, "done": False}).encode() + b"\n"
            await asyncio.sleep(0.005)

    async def aclose(self):
        self.closed.set()


class Heavy(BaseModule):
    name, stage, est_vram_mb = "heavy", Stage.OUTPUT, 1500

    async def execute(self, packet):
        return packet


@pytest.fixture
def ollama():
    return FakeOllama()


@pytest.fixture
def client(config, monkeypatch, ollama):
    monkeypatch.setattr(RagEngine, "_make_embedder", lambda self: FakeEmbedder())
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setattr(arbiter_mod.shutil, "which", lambda b: None if b == "xdotool" else f"/usr/bin/{b}")
    real = app_mod.build_modules

    def build(*args):
        modules = real(*args)
        for m in modules:
            if isinstance(m, BrainOllama):
                m._transport = ollama
        return modules + [Heavy()]
    monkeypatch.setattr(app_mod, "build_modules", build)
    with TestClient(app_mod.create_app(config), base_url=BASE) as c:
        yield c


def connect(client, **headers):
    return client.websocket_connect("ws://127.0.0.1:8000/ws/chat", headers=headers)


def until(ws, *kinds):
    """Collect non-telemetry events up to the first of the given kinds."""
    out = []
    while True:
        event = ws.receive_json()
        if event["type"] != "telemetry":
            out.append(event)
        if event["type"] in kinds:
            return out


def say(ws, text, **extra):
    ws.send_json({"type": "chat", "session_id": "s1", "text": text, **extra})


def test_read_endpoints(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and health["active_brain"] == "brain_ollama"
    assert health["telemetry"]["vram_budget_mb"] == 5200
    modules = {m["name"]: m for m in client.get("/api/modules").json()["modules"]}
    assert modules["brain_ollama"]["active_brain"] and modules["brain_ollama"]["loaded"]
    assert not modules["brain_llamacpp"]["enabled"] and not modules["brain_nim"]["enabled"]
    assert not modules["desktop_actions"]["enabled"] and "xdotool" in modules["desktop_actions"]["blocked_reason"]
    assert client.get("/api/emotions").json()["happy2"]["vrma_clip"] == "joyful_nod"
    assert "Sora" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_toggle_statuses(client):
    toggle = lambda name, on: client.post(f"/api/modules/{name}/toggle", json={"enabled": on})
    over = toggle("heavy", True)
    assert over.status_code == 409 and over.json()["code"] == "RESOURCE_OVERFLOW" and over.json()["suggestions"]
    assert toggle("brain_llamacpp", True).status_code == 409
    assert toggle("desktop_actions", True).status_code == 400
    assert toggle("brain_nim", True).status_code == 400
    assert toggle("missing", True).status_code == 404
    assert client.post("/api/modules/persona/toggle", json={}).status_code == 422
    for _ in range(3):
        assert toggle("rag_engine", False).json() == {"name": "rag_engine", "enabled": False, "loaded": False}
        assert client.get("/api/rag/stats").status_code == 503
        assert toggle("rag_engine", True).json()["loaded"]
    assert toggle("brain_ollama", False).status_code == 200
    assert toggle("heavy", True).status_code == 200


def test_rag_endpoints(client, config):
    upload = lambda name, data: client.post("/api/rag/upload", files={"file": (name, data)})
    r = upload("../../escape.md", b"zephyr torque notes")
    assert r.status_code == 201 and r.json() == {"file": "escape.md", "chunks_indexed": 1}
    from pathlib import Path
    assert (Path(config["system"]["knowledge_path"]) / "escape.md").exists()
    assert upload("x.exe", b"x").status_code == 415 and upload(".env", b"x").status_code == 415
    assert upload("bad.pdf", b"nope").status_code == 422
    assert client.get("/api/rag/stats").json() == {"knowledge_chunks": 1, "knowledge_documents": 1, "memory_entries": 0}
    sync = client.post("/api/rag/sync")
    assert sync.status_code == 202 and sync.json()["unchanged"] == 1


def test_chat_round_trip_and_session(client):
    with connect(client) as ws:
        assert ws.receive_json()["type"] == "telemetry"
        ws.send_bytes(b"\x00\x01")  # future microphone frame: ignored
        say(ws, "hello")
        events = until(ws, "turn_done")
        assert events[0]["type"] == "status" and {e["turn_id"] for e in events} == {events[0]["turn_id"]}
        assert "".join(e["text"] for e in events if e["type"] == "token_delta") == "Hi there."
        assert [e["text"] for e in events if e["type"] == "subtitle_chunk"] == ["Hi there."]
        assert events[-1]["timings"]["ttft_ms"] > 0 and events[-1]["timings"]["tok_per_s"] == 20.0
        say(ws, "again")
        assert until(ws, "turn_done")[0]["turn_id"] == events[0]["turn_id"] + 1
    turns = client.get("/api/sessions/s1").json()["turns"]
    assert [t["content"] for t in turns] == ["hello", "Hi there.", "again", "Hi there."]
    assert client.delete("/api/sessions/s1").status_code == 204
    assert client.get("/api/sessions/s1").json()["turns"] == []


@pytest.mark.parametrize("kind", ["cancel", "barge_in"])
def test_cancel_mid_stream(client, ollama, kind):
    with connect(client) as ws:
        say(ws, "long story")
        turn = until(ws, "token_delta")[0]["turn_id"]
        ws.send_json({"type": kind, "turn_id": turn + 99})  # stale id: ignored
        until(ws, "subtitle_chunk")
        start = time.perf_counter()
        ws.send_json({"type": kind, "turn_id": turn})
        tail = until(ws, "cancelled")
        assert tail[-1] == {"type": "cancelled", "turn_id": turn}
        assert time.perf_counter() - start < 0.5 and ollama.closed.is_set()
        say(ws, "hello")
        events = until(ws, "turn_done")
        assert all(e["turn_id"] == turn + 1 for e in events)
        assert "".join(e["text"] for e in events if e["type"] == "token_delta") == "Hi there."
    turns = client.get("/api/sessions/s1").json()["turns"]
    assert [t["content"] for t in turns] == ["long story", "ghost", "hello", "Hi there."]  # only the delivered clause
    assert turns[1]["metadata"]["interrupted"] is True
    assert ollama.requests[-1]["messages"][2] == {"role": "assistant", "content": "ghost [interrupted]"}


def test_new_chat_replaces_running_turn(client):
    with connect(client) as ws:
        say(ws, "long story")
        first = until(ws, "token_delta")[0]["turn_id"]
        say(ws, "hello")
        events = until(ws, "turn_done")
        assert {"type": "cancelled", "turn_id": first} in events
        assert events[-1]["turn_id"] == first + 1


def test_errors_are_reported_and_recoverable(client):
    with connect(client) as ws:
        for bad in ({"type": "nope"}, {"type": "chat"}, {"type": "chat", "session_id": "s1", "text": " "}, [1]):
            ws.send_json(bad)
            assert until(ws, "error")[-1]["code"] == "BAD_MESSAGE"
        ws.send_text("{not json")
        assert until(ws, "error")[-1]["code"] == "BAD_MESSAGE"
        say(ws, "explode")
        assert until(ws, "error")[-1]["code"] == "BACKEND_ERROR"
        say(ws, "hello")
        assert until(ws, "turn_done")
        client.post("/api/modules/brain_ollama/toggle", json={"enabled": False})
        assert until(ws, "module_updated")[-1] == {"type": "module_updated", "name": "brain_ollama", "enabled": False}
        say(ws, "hello")
        assert until(ws, "error")[-1]["code"] == "NO_BRAIN"


def test_clear_memory_erases_chats_and_memories_only(client, ollama):
    hub = client.app.state.hub
    rag, store = hub.registry.get("rag_engine"), hub.registry.get("session_store")
    client.post("/api/rag/upload", files={"file": ("keep.md", b"zephyr torque notes")})
    rag.remember("I work as an engineer.", "old")
    with connect(client) as ws:
        for session in ("s1", "s2"):
            ws.send_json({"type": "chat", "session_id": session, "text": "hello"})
            until(ws, "turn_done")
        store.cache_put({"query": "q", "topic": "general", "depth": "quick", "provider": "p", "answer": "", "chunks": []}, 30)
        say(ws, "long story, I am building a robot arm with my sister Asha")
        until(ws, "token_delta")
        gone = client.delete("/api/memory").json()            # while a turn is still running
        assert gone["memories"] == 1 and gone["messages"] >= 4
        until(ws, "cancelled")
        say(ws, "hello")
        until(ws, "turn_done")
        assert len(ollama.requests[-1]["messages"]) == 2      # no history reached the model
    assert client.get("/api/sessions/s2").json()["turns"] == []
    assert client.get("/api/rag/stats").json() == {"knowledge_chunks": 1, "knowledge_documents": 1, "memory_entries": 0}
    assert store.cache_get("q", "general", "quick")
    assert client.delete("/api/memory").status_code == 200    # nothing left to delete is fine
    client.post("/api/modules/rag_engine/toggle", json={"enabled": False})
    refused = client.delete("/api/memory")
    assert refused.status_code == 503 and len(client.get("/api/sessions/s1").json()["turns"]) == 0
    assert client.delete("/api/memory", headers={"origin": "https://evil.example"}).status_code == 403


def test_think_override_reaches_backend(client, ollama):
    with connect(client) as ws:
        for think in (True, False):
            say(ws, "hello", think=think)
            until(ws, "turn_done")
    assert [r["think"] for r in ollama.requests] == [True, False]


def test_foreign_pages_are_refused(client):
    evil = {"origin": "https://evil.example"}
    assert client.get("/api/health", headers=evil).status_code == 403
    assert client.get("/api/health", headers={"host": "evil.example:8000"}).status_code == 403
    assert client.get("/api/health", headers={"origin": BASE}).status_code == 200
    with pytest.raises(WebSocketDisconnect):
        with connect(client, **evil) as ws:
            ws.receive_json()
