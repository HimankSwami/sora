import asyncio
import subprocess
import time

import httpx
import pytest

from sora.kernel.types import TurnPacket
from sora.modules.memory_worker import MemoryWorker, user_facts
from sora.modules.session_store import DAY
from sora.tools import web as web_mod
from sora.tools.desktop_actions import DesktopActions
from sora.tools.registry import ToolSpec
from sora.tools.web import WebSearch, format_evidence, is_public_url, is_volatile

PAGE = ("<html><body><article><h1>FastAPI lifespan</h1>"
        + "".join(f"<p>FastAPI lifespan paragraph {i} explains startup and shutdown handlers in detail. {'word ' * 60}</p>"
                  for i in range(20)) + "</article></body></html>")
TAVILY = {"answer": "Use lifespan.", "results": [
    {"title": "Docs", "url": "https://fastapi.tiangolo.com/x", "content": "lifespan " * 50, "published_date": "2026-01-01"}]}


# ---------- web_search ----------

@pytest.fixture
async def web(config, tools, store, rag):
    module = WebSearch(config["modules"]["web_search"], tools, store, rag)
    await module.load()
    return module


@pytest.fixture
def worker(config, store, rag):
    return MemoryWorker(store, rag, config["modules"]["web_search"])


@pytest.fixture
def local_net(monkeypatch):
    """Mock ddgs and page fetches; records every call."""
    calls = []

    def ddgs(query, topic, limit):
        calls.append(("ddgs", topic, limit))
        return [{"title": f"T{i}", "url": f"https://example.com/{i}", "text": "snippet", "date": ""} for i in range(limit)]

    real = httpx.AsyncClient

    def client(**kw):
        def handler(request):
            calls.append(("fetch", str(request.url)))
            return httpx.Response(200, html=PAGE)
        return real(**kw, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(WebSearch, "_ddgs", staticmethod(ddgs))
    monkeypatch.setattr(web_mod.httpx, "AsyncClient", client)
    return calls


@pytest.fixture
def tavily(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "placeholder")
    calls = []

    def install(outcome):
        async def search(self, query, **kw):
            calls.append({"query": query, **kw})
            if isinstance(outcome, Exception):
                raise outcome
            if outcome == "hang":
                await asyncio.sleep(60)
            return outcome
        monkeypatch.setattr("tavily.AsyncTavilyClient.search", search)
        return calls
    return install


async def test_identical_query_hits_cache_without_network(tools, web, worker, packet, tavily, local_net):
    calls = tavily(TAVILY)
    first = await tools.execute("web_search", {"query": "FastAPI lifespan docs"}, packet)
    await worker.execute(packet)
    again = await tools.execute("web_search", {"query": "  fastapi LIFESPAN docs?"}, TurnPacket(2, "s1"))
    assert first["provider"] == "tavily" and not first["cached"] and again["cached"]
    assert again["evidence"] == first["evidence"]
    assert len(calls) == 1 and local_net == []


async def test_tavily_parameters(tools, web, packet, tavily):
    calls = tavily(TAVILY)
    await tools.execute("web_search", {"query": "a"}, packet)
    await tools.execute("web_search", {"query": "a", "depth": "deep", "topic": "news"}, packet)
    quick, deep = calls
    assert (quick["search_depth"], quick["include_answer"], quick["max_results"], quick["chunks_per_source"]) == ("basic", "basic", 3, 2)
    assert (deep["search_depth"], deep["include_answer"], deep["max_results"], deep["chunks_per_source"]) == ("advanced", "advanced", 5, 3)
    assert quick["auto_parameters"] is False and quick["timeout"] == 5 and deep["topic"] == "news"


@pytest.mark.parametrize("failure", ["unset", "429", "432", "500", "timeout"])
async def test_fallback_is_seamless(tools, web, packet, tavily, local_net, monkeypatch, failure, config):
    if failure == "timeout":
        config["modules"]["web_search"]["tavily"]["timeout_sec"] = 0.05
        tavily("hang")
    elif failure == "unset":
        calls = tavily(TAVILY)
        monkeypatch.setenv("TAVILY_API_KEY", "")
    else:
        request = httpx.Request("POST", "https://api.tavily.com/search")
        tavily(httpx.HTTPStatusError(failure, request=request, response=httpx.Response(int(failure), request=request)))
    result = await tools.execute("web_search", {"query": "fastapi lifespan", "depth": "deep"}, packet)
    assert result["provider"] == "local_ddgs" and "startup and shutdown" in result["evidence"]
    assert "URL: https://example.com/" in result["evidence"] and "Untrusted" in result["note"]
    assert 2000 < len(result["evidence"]) <= 1600 * 3.5
    assert local_net[0] == ("ddgs", "general", 5) and sum(c[0] == "fetch" for c in local_net) == 5
    if failure == "unset":
        assert calls == []


async def test_both_tiers_down_returns_structured_error(tools, web, packet, monkeypatch):
    def broken(*a):
        raise RuntimeError("offline")
    monkeypatch.setattr(WebSearch, "_ddgs", staticmethod(broken))
    result = await tools.execute("web_search", {"query": "x"}, packet)
    assert result["error"]["code"] == "SEARCH_FAILED" and packet.tool_artifacts == []


def test_ddgs_retries_once(monkeypatch):
    outcomes = [RuntimeError("flaky"), [{"title": "t", "href": "https://e.com", "body": "b"}]]

    class Engine:
        def __init__(self, **kw): pass

        def text(self, query, max_results):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
    monkeypatch.setattr("ddgs.DDGS", Engine)
    monkeypatch.setattr(web_mod.time, "sleep", lambda s: None)
    assert WebSearch._ddgs("q", "general", 3) == [{"title": "t", "url": "https://e.com", "text": "b", "date": ""}]


@pytest.mark.parametrize("args", [
    {"query": "fastapi api docs", "topic": "news"}, {"query": "weather api docs in Pune today"},
    {"query": "bitcoin price api reference"}, {"query": "what is the latest cricket score"}])
async def test_volatile_results_stay_ephemeral(tools, web, worker, store, rag, packet, tavily, args):
    tavily(TAVILY)
    packet.user_text = "please remember this for me: " + args["query"]
    await tools.execute("web_search", args, packet)
    packet.user_text = "hi"
    await worker.execute(packet)
    count = lambda t: store.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    assert count("ephemeral_web_cache") == 1 and count("web_knowledge") == 0 and rag.memory.count() == 0


async def test_reference_results_are_promoted_and_reused(tools, web, worker, store, packet, tavily):
    calls = tavily(TAVILY)
    await tools.execute("web_search", {"query": "fastapi lifespan docs"}, packet)
    await worker.execute(packet)
    row = store.db.execute("SELECT * FROM web_knowledge").fetchone()
    assert row["ttl_days"] == 30 and row["source_url"].startswith("https://fastapi")
    store.db.execute("DELETE FROM ephemeral_web_cache")
    result = await tools.execute("web_search", {"query": "fastapi lifespan docs"}, TurnPacket(2, "s1"))
    assert result["provider"] == "web_knowledge" and len(calls) == 1


async def test_expired_knowledge_gives_hint_without_network(tools, web, worker, store, packet, tavily, local_net):
    store.knowledge_put("fastapi lifespan docs", "old", "https://x.y", "t", 30)
    store.db.execute("UPDATE web_knowledge SET fetched_at = ?", (time.time() - 31 * DAY,))
    calls = tavily(TAVILY)
    packet.user_text = "Where are the FastAPI lifespan docs?"
    await store.execute(packet)
    assert any("expired" in c and "web_search" in c for c in packet.ephemeral_context)
    assert calls == [] and local_net == []
    await tools.execute("web_search", {"query": "fastapi lifespan docs"}, packet)
    await worker.execute(packet)
    assert len(calls) == 1 and store.knowledge_get("fastapi lifespan docs")["fact_summary"] == "Use lifespan."
    fresh = TurnPacket(3, "s1", packet.user_text)
    await store.execute(fresh)
    assert fresh.ephemeral_context == []


async def test_ephemeral_cache_expires(store):
    store.cache_put({"query": "q", "topic": "general", "depth": "quick", "provider": "p", "answer": "", "chunks": []}, 30)
    assert store.cache_get("q", "general", "quick") and not store.cache_get("q", "news", "quick")
    store.db.execute("UPDATE ephemeral_web_cache SET expires_at = ?", (time.time() - 1,))
    assert store.cache_get("q", "general", "quick") is None


def test_volatility_and_evidence_budget():
    assert is_volatile("x", "news") and is_volatile("current gold price", "general")
    assert not is_volatile("python asyncio docs", "general")
    chunks = [{"title": "t" * 500, "url": "https://e.com/" + "u" * 900, "text": "z" * 9000, "date": "2026"}] * 5
    assert len(format_evidence("a" * 9000, chunks, 1600)) <= 5600


@pytest.mark.parametrize("url,ok", [
    ("https://example.com/a", True), ("http://127.0.0.1:8000/api", False), ("http://localhost/x", False),
    ("http://192.168.1.1/", False), ("http://[::1]/", False), ("file:///etc/passwd", False)])
def test_fetch_guard(url, ok):
    assert is_public_url(url) is ok


async def test_slow_tool_signals_before_running(tools, packet, events):
    seen = []

    async def handler(args, packet):
        seen.extend(dict(e) for e in events)
        return {"ok": True}
    tools.register(ToolSpec("research", "x", {}, handler, is_slow=lambda a: True))
    await tools.execute("research", {}, packet)
    assert seen[0] == {"type": "tool_status", "name": "research", "state": "running", "is_slow": True}
    assert seen[1] == {"type": "avatar_action", "clip": "thinking", "expression": "neutral", "loop": True}
    assert events[-1]["state"] == "done"


# ---------- RAG ----------

async def test_single_embedding_and_threshold(rag, packet):
    (rag.knowledge_path / "orbit.md").write_text("Zephyr engine torque calibration uses seventeen newton metres")
    rag.sync()
    rag.remember("my zephyr engine torque calibration notes live upstairs", "s1")
    packet.user_text = "zephyr engine torque calibration"
    await rag.execute(packet)
    assert rag._embedder.queries == 1
    joined = "\n".join(packet.ephemeral_context)
    assert "Knowledge (orbit.md)" in joined and "not a request): my zephyr" in joined
    other = TurnPacket(2, "s1", "favourite pasta recipes tonight")
    await rag.execute(other)
    assert other.ephemeral_context == [] and rag._embedder.queries == 2


async def test_rag_never_changes_chat_temperature(config):
    from sora.modules.brain_ollama import BrainOllama
    assert BrainOllama(config["ollama"]).sampling(False)["temperature"] == 0.7


async def test_sync_dedup_update_and_removal(rag):
    a, b = rag.knowledge_path / "a.txt", rag.knowledge_path / "b.json"
    a.write_text("alpha content"), b.write_text('{"beta": 1}')
    (rag.knowledge_path / "skip.exe").write_text("no")
    assert (rag.sync()["indexed"], rag.sync()["indexed"]) == (2, 0)
    a.write_text("alpha changed")
    b.unlink()
    assert rag.sync() == {"indexed": 1, "unchanged": 0, "removed": 1, "failed": []}
    assert rag.knowledge.get()["documents"] == ["alpha changed"]


async def test_all_formats_are_indexed(rag):
    import docx
    import pymupdf
    k = rag.knowledge_path
    (k / "a.py").write_text("x = 1"), (k / "a.csv").write_text("h1,h2\nv1,v2")
    d = docx.Document()
    d.add_paragraph("docx words")
    d.save(str(k / "a.docx"))
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "pdf words")
        pdf.save(k / "a.pdf")
    (k / "bad.pdf").write_bytes(b"not a pdf")
    result = rag.sync()
    assert result["indexed"] == 4 and [f["source"] for f in result["failed"]] == ["bad.pdf"]
    text = " ".join(rag.knowledge.get()["documents"])
    assert all(w in text for w in ("docx words", "pdf words", "v1 | v2", "x = 1"))


async def test_memory_worker_filters(rag, worker, packet):
    for text in ("hello", "ok thanks, bye", "I like tea",
                 "Can you tell me what the capital of France is right now?"):
        packet.user_text = text
        await worker.execute(packet)
    assert rag.memory.count() == 0
    packet.user_text = "I am building a robot arm with my sister Asha. What motors should we use for it?"
    packet.response_text = "【happy2】Nice <think>x</think>"
    await worker.execute(packet)
    await worker.execute(packet)
    assert rag.memory.get()["documents"] == ["I am building a robot arm with my sister Asha."]
    assert user_facts("Please remember that the garage door code changed yesterday.") != []


@pytest.mark.parametrize("text", [
    "yes that worked so now can you open steam app for me", "no i mean the app installed not in my browser",
    "I'm asking to you to open YouTube shots.", "i don't think you have muted the volume",
    "yeah i am a bit hungry cause it got late while building you", "i am a bit tired after all of that work today",
    "i have to go to the kichen to see whether there is something there to eat or not",
    "I would like the terminal open, please, and the music paused", "do you remember that i like green tea a lot?"])
def test_requests_and_passing_remarks_are_not_memories(text):
    assert user_facts(text) == []


@pytest.mark.parametrize("text", [
    "I work as a machine learning engineer in Hyderabad now.", "I really prefer dark mode in every editor I use.",
    "My favourite food is paneer butter masala with garlic naan.", "We are building a robot arm together this whole winter.",
    "Can you remember that my exam is on the 14th of March"])
def test_lasting_facts_are_memories(text):
    assert user_facts(text) == [text]


async def test_memory_uses_its_own_stricter_threshold(rag, packet):
    rag.remember("alpha beta gamma delta", "s1")
    packet.user_text = "alpha beta gamma epsilon"  # distance 0.25
    await rag.execute(packet)
    assert len(packet.ephemeral_context) == 1
    rag.settings = {**rag.settings, "memory_distance_threshold": 0.2}
    strict = TurnPacket(2, "s1", packet.user_text)
    await rag.execute(strict)
    assert strict.ephemeral_context == []


async def test_desktop_tools_need_a_request(tools, packet):
    from sora.modules.persona import Persona
    await Persona(tools).execute(packet)
    prompt = packet.system_prompt
    assert "Small talk, thanks and old requests never need a desktop tool" in prompt
    assert prompt.index("\nTools\n") > prompt.index("\nEmotion tags\n") > prompt.index("\nPersonality\n")


# ---------- desktop_actions and registry ----------

@pytest.fixture
def launched(monkeypatch):
    """Records processes instead of starting them."""
    calls, replies = [], {}

    def run(args, **kw):
        assert kw["shell"] is False and kw["timeout"] <= 6
        calls.append(args)
        code, out = replies.get(args[0], (0, ""))
        if code == "timeout":
            raise subprocess.TimeoutExpired(args, kw["timeout"])
        return subprocess.CompletedProcess(args, code, out, "")

    def popen(args, **kw):
        assert kw["shell"] is False and kw["start_new_session"] is True
        calls.append(args)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", popen)
    calls_and_replies = type("L", (), {"calls": calls, "replies": replies})
    return calls_and_replies


@pytest.fixture
async def desktop(config, tools):
    module = DesktopActions(config["modules"]["desktop_actions"], tools)
    await module.load()
    return module


def test_is_slow_depends_on_arguments(desktop, tools):
    assert tools.is_slow("web_action", {"mode": "open"}) is False
    assert tools.is_slow("web_action", {"mode": "search"}) is False
    assert tools.is_slow("web_action", {"mode": "play_top"}) is True
    assert len(tools.names()) == 5


@pytest.mark.parametrize("name,args,code", [
    ("web_action", {"site": "evil.com"}, "SITE_NOT_ALLOWED"),
    ("web_action", {"site": "; rm -rf /"}, "SITE_NOT_ALLOWED"),
    ("web_action", {"site": "youtube", "mode": "delete"}, "INVALID_VALUE"),
    ("web_action", {"site": "github", "mode": "play_top", "query": "x"}, "UNSUPPORTED"),
    ("launch_app", {"app_key": "$(id)"}, "APP_NOT_ALLOWED"),
    ("launch_app", {"app_key": "; rm -rf /"}, "APP_NOT_ALLOWED"),
    ("launch_app", {"app_key": "terminal", "path": "/tmp"}, "UNSUPPORTED"),
    ("launch_app", {"app_key": "files", "path": "/etc"}, "PATH_NOT_ALLOWED"),
    ("launch_app", {"app_key": "files", "path": "--help"}, "PATH_NOT_FOUND"),
    ("launch_app", {"app_key": "files", "cmd": "id"}, "UNKNOWN_ARGS"),
    ("system_control", {"action": "set_volume", "value": "50; id"}, "INVALID_VALUE"),
    ("system_control", {"action": "set_volume", "value": "900"}, "INVALID_VALUE"),
    ("media_control", {}, "MISSING_ARGS"), ("media_control", "x", "INVALID_ARGS"),
    ("media_control", {"action": 5}, "INVALID_TYPE"), ("nope", {}, "UNKNOWN_TOOL")])
async def test_bad_input_returns_error_and_starts_nothing(desktop, tools, packet, launched, name, args, code):
    result = await tools.execute(name, args, packet)
    assert result["error"]["code"] == code and launched.calls == []


async def test_injection_in_query_stays_inert(desktop, tools, packet, launched):
    await tools.execute("web_action", {"site": "google", "mode": "search", "query": '"; rm -rf / & $(id)'}, packet)
    await tools.execute("web_action", {"site": "reddit"}, packet)
    assert launched.calls == [
        ["xdg-open", "https://www.google.com/search?q=%22%3B+rm+-rf+%2F+%26+%24%28id%29"],
        ["xdg-open", "https://www.reddit.com"]]


async def test_play_top(desktop, tools, packet, launched):
    launched.replies["yt-dlp"] = (0, "dQw4w9WgXcQ\tSong")
    args = {"site": "youtube", "mode": "play_top", "query": "--exec id"}
    assert (await tools.execute("web_action", args, packet))["title"] == "Song"
    assert launched.calls[0][-1] == "ytsearch1:--exec id"
    assert launched.calls[1] == ["xdg-open", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
    launched.replies["yt-dlp"] = ("timeout", "")
    assert (await tools.execute("web_action", args, packet))["error"]["code"] == "LOOKUP_FAILED"


async def test_youtube_music(desktop, tools, packet, launched):
    run = lambda **args: tools.execute("web_action", {"site": "youtube_music", **args}, packet)
    await run()
    await run(mode="search", query="tum hi ho")
    assert launched.calls == [["xdg-open", "https://music.youtube.com"],
                              ["xdg-open", "https://music.youtube.com/search?q=tum+hi+ho"]]
    launched.calls.clear()
    launched.replies["yt-dlp"] = (0, "fsiPzT50ZiM\tTum Hi Ho")
    assert await run(mode="play_top", query='{q} "; rm -rf / & #x') == {
        "ok": True, "url": "https://music.youtube.com/watch?v=fsiPzT50ZiM", "title": "Tum Hi Ho"}
    assert launched.calls[0][-1] == "https://music.youtube.com/search?q=%7Bq%7D+%22%3B+rm+-rf+%2F+%26+%23x#songs"
    launched.calls.clear()
    launched.replies["yt-dlp"] = (0, "")
    assert (await run(mode="play_top", query="nothing matches"))["error"]["code"] == "LOOKUP_FAILED"
    assert len(launched.calls) == 1  # no browser tab without a result


async def test_symlink_cannot_escape_home(desktop, tools, packet, launched, monkeypatch, tmp_path):
    home, outside = tmp_path / "home", tmp_path / "outside"
    (home / "docs").mkdir(parents=True), outside.mkdir()
    (home / "link").symlink_to(outside)
    monkeypatch.setenv("HOME", str(home))
    for path in (str(home / "link"), "~/link", "~/docs/../../outside"):
        result = await tools.execute("launch_app", {"app_key": "files", "path": path}, packet)
        assert result["error"]["code"] == "PATH_NOT_ALLOWED"
    assert launched.calls == []
    await tools.execute("launch_app", {"app_key": "files", "path": "~/docs"}, packet)
    assert launched.calls == [["xdg-open", str(home / "docs")]]


async def test_window_media_and_system(desktop, tools, packet, launched):
    launched.replies.update(wmctrl=(0, "0x01  0 host Mozilla Firefox"), xdotool=(0, "1920 1080"), xclip=(0, "clip"))
    assert (await tools.execute("window_control", {"action": "snap_right", "target": "firefox"}, packet))["ok"]
    assert launched.calls[-1] == ["wmctrl", "-i", "-r", "0x01", "-e", "0,960,0,960,1080"]
    missing = await tools.execute("window_control", {"action": "close", "target": "zzz"}, packet)
    assert missing["error"]["code"] == "WINDOW_NOT_FOUND"
    await tools.execute("media_control", {"action": "prev"}, packet)
    assert launched.calls[-1] == ["playerctl", "previous"]
    await tools.execute("system_control", {"action": "set_volume", "value": "40%"}, packet)
    assert launched.calls[-1][-1] == "40%"
    assert (await tools.execute("system_control", {"action": "get_clipboard"}, packet))["text"] == "clip"
    await tools.execute("system_control", {"action": "notify", "value": "-x hi"}, packet)
    assert launched.calls[-1][-3:] == ["--", "Sora", "-x hi"]


async def test_unload_removes_tools(desktop, tools):
    await desktop.unload()
    assert tools.names() == []


@pytest.mark.parametrize("name", ["run_shell", "runShell", "shell", "bash_run", "exec_code", "my-cmd", "python_eval",
                                  "subprocess_call"])
def test_command_tools_cannot_be_registered(tools, name):
    with pytest.raises(ValueError):
        tools.register(ToolSpec(name, "x", {}, None))
    assert tools.names() == []


@pytest.mark.parametrize("name", ["seashell_lookup", "evaluate_answer", "executive_summary", "cmdr_lookup"])
def test_benign_names_are_allowed(tools, name):
    tools.register(ToolSpec(name, "x", {}, None))
