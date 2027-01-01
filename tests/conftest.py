"""Shared fixtures: temp databases, a fake embedder, scripted brains. No network, no GPU."""
import copy
import json
import re
from pathlib import Path

import httpx
import numpy as np
import pytest

from sora.config import load_config, load_emotions
from sora.kernel.arbiter import ResourceArbiter
from sora.kernel.types import TurnPacket
from sora.modules.brain_ollama import BrainOllama
from sora.modules.rag_engine import RagEngine
from sora.modules.session_store import SessionStore
from sora.tools.registry import ToolRegistry


class FakeEmbedder:
    """Hashed bag of words, so related texts share direction. Counts query calls."""

    def __init__(self):
        self.queries = 0

    @staticmethod
    def _vector(text):
        v = np.zeros(4096)
        for word in re.findall(r"\w{3,}", text.lower()):
            v[int.from_bytes(word.encode()[:12], "big") % 4093] += 1
        return v / (np.linalg.norm(v) or 1) if v.any() else np.eye(1, 4096, 4095)[0]

    def embed(self, texts):
        return [self._vector(t) for t in texts]

    def query_embed(self, text):
        self.queries += 1
        return [self._vector(text)]


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("NVIDIA_API_KEY", "")


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["system"].update(vram_budget_mb=5200,  # tests check the gate itself, not the configured budget
                         db_path=str(tmp_path / "sora.db"), chroma_path=str(tmp_path / "chroma"),
                         knowledge_path=str(tmp_path / "knowledge"))
    cfg["avatar"]["path"] = str(tmp_path / "avatar")
    cfg["modules"].update(stt_sensevoice=False, tts_pocket_cpu=False)  # no model files in unit tests
    return cfg


@pytest.fixture
def emotions():
    return load_emotions()


@pytest.fixture
def tools():
    return ToolRegistry()


@pytest.fixture
def arbiter():
    a = ResourceArbiter(5200)
    yield a
    a.close()


@pytest.fixture
async def store(tmp_path):
    s = SessionStore(tmp_path / "sora.db")
    await s.load()
    s.loaded = True
    yield s
    await s.unload()


@pytest.fixture
async def rag(config, tmp_path, monkeypatch):
    monkeypatch.setattr(RagEngine, "_make_embedder", lambda self: FakeEmbedder())
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    r = RagEngine(config["rag"], tmp_path / "chroma", knowledge, tmp_path / "models")
    await r.load()
    r.loaded = True
    yield r
    await r.unload()


@pytest.fixture
def events():
    return []


@pytest.fixture
def packet(events):
    async def sink(event):
        events.append(event)
    return TurnPacket(1, "s1", "hello there", event_sink=sink)


def ollama_lines(*messages, **final):
    """NDJSON body of an Ollama stream."""
    rows = [{"message": m, "done": False} for m in messages]
    rows.append({"message": {"content": ""}, "done": True, "eval_count": 10, "eval_duration": 500_000_000, **final})
    return "\n".join(json.dumps(r) for r in rows).encode()


def scripted_ollama(config, tools, *bodies, requests=None):
    """BrainOllama that replies to successive chat requests with the given bodies."""
    queue = list(bodies)

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "tools"]})
        if not body["messages"]:
            return httpx.Response(200, json={"done": True})
        if requests is not None:
            requests.append(body)
        return httpx.Response(200, content=queue.pop(0))

    return BrainOllama(config["ollama"], tools, 4, transport=httpx.MockTransport(handler))


def read_repo(path):
    return (Path(__file__).resolve().parent.parent / path).read_text(encoding="utf-8")
