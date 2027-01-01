import asyncio
import gc
import weakref

import httpx
import pytest

from conftest import ollama_lines, scripted_ollama
from sora.kernel import arbiter as arbiter_mod
from sora.kernel.pipeline import PipelineOrchestrator
from sora.kernel.registry import ModuleRegistry, ModuleRejected
from sora.kernel.types import BackendError, BaseModule, Stage
from sora.modules.brain_llamacpp import BrainLlamaCpp
from sora.modules.brain_nim import BrainNIM
from sora.modules.brain_ollama import BrainOllama
from sora.modules.session_store import SessionStore


class Dummy(BaseModule):
    def __init__(self, name="dummy", stage=Stage.CONTEXT, **attrs):
        self.name, self.stage, self.calls = name, stage, []
        for key, value in attrs.items():
            setattr(self, key, value)

    async def load(self):
        self.calls.append("load")

    async def unload(self):
        self.calls.append("unload")

    async def execute(self, packet):
        self.calls.append("execute")
        return packet


@pytest.fixture
def registry(arbiter):
    return ModuleRegistry(arbiter)


def add(registry, *modules):
    for m in modules:
        registry.register(m)


async def rejected(registry, name):
    with pytest.raises(ModuleRejected) as exc:
        await registry.set_enabled(name, True)
    module = registry.get(name)
    assert not module.enabled and not module.loaded
    return exc.value.verdict


async def test_lifecycle_and_idempotent_toggle(registry):
    m = Dummy()
    add(registry, m)
    for enabled in (True, True, False, False):
        await registry.set_enabled("dummy", enabled)
    assert m.calls == ["load", "unload"]
    assert not m.loaded and not m.enabled


async def test_disabled_module_is_pass_through(registry, packet, events):
    off, on = Dummy("off"), Dummy("on")
    add(registry, off, on)
    await registry.set_enabled("on", True)
    pipeline = PipelineOrchestrator(registry)
    assert await pipeline.run(packet)
    await pipeline.drain()
    assert "execute" not in off.calls and "execute" in on.calls
    assert packet.user_text == "hello there" and packet.response_text == ""
    assert events[-1]["type"] == "turn_done"
    assert {"perception_ms", "context_ms", "brain_and_tools_ms", "output_ms", "total_ms"} <= packet.timings.keys()


async def test_vram_budget_409(registry):
    add(registry, Dummy("big", est_vram_mb=3800), Dummy("fits", est_vram_mb=1400), Dummy("over", est_vram_mb=1))
    await registry.set_enabled("big", True)
    await registry.set_enabled("fits", True)  # exactly 5200
    verdict = await rejected(registry, "over")
    assert verdict.status == 409 and "5201" in verdict.reason and verdict.suggestions


async def test_live_vram_over_budget_warns_but_does_not_block(registry, arbiter, monkeypatch):
    class Nvml:
        NVMLError = RuntimeError
        nvmlMemory_v2 = 2
        nvmlDeviceGetMemoryInfo = staticmethod(lambda h, version: type("M", (), {"used": 5900 << 20, "total": 6141 << 20}))
        nvmlDeviceGetUtilizationRates = staticmethod(lambda h: type("U", (), {"gpu": 50}))
        nvmlShutdown = staticmethod(lambda: None)
    arbiter.close()
    arbiter._nvml, arbiter._gpu = Nvml, object()
    assert "5900" in arbiter.readings()["vram_warning"]
    add(registry, Dummy("m", est_vram_mb=3800))
    await registry.set_enabled("m", True)


async def test_cpu_only_fallback(monkeypatch):
    import pynvml
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: (_ for _ in ()).throw(RuntimeError("no driver")))
    readings = arbiter_mod.ResourceArbiter().readings()
    assert readings["gpu_available"] is False and readings["ram_total_mb"] > 0


async def test_local_brain_mutual_exclusion_and_active_brain(registry, config, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "placeholder")
    config["ollama"]["preload"] = False
    ok = httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    add(registry, BrainOllama(config["ollama"], transport=ok), BrainLlamaCpp(config["llama_server"], transport=ok),
        BrainNIM(config["nim"], transport=ok))
    await registry.set_enabled("brain_ollama", True)
    verdict = await rejected(registry, "brain_llamacpp")
    assert verdict.status == 409 and verdict.code == "BACKEND_CONFLICT"

    await registry.set_enabled("brain_nim", True)  # cloud brain may coexist; last enabled wins
    assert registry.active_brain.name == "brain_nim"
    assert [m.name for m in registry.for_stage(Stage.BRAIN)] == ["brain_nim"]
    await registry.set_enabled("brain_nim", False)
    assert registry.active_brain.name == "brain_ollama"
    await registry.set_enabled("brain_ollama", False)
    await registry.set_enabled("brain_llamacpp", True)
    assert (await rejected(registry, "brain_ollama")).status == 409


async def test_nim_without_key_is_actionable(registry, config):
    add(registry, BrainNIM(config["nim"]))
    verdict = await rejected(registry, "brain_nim")
    assert verdict.status == 400 and "NVIDIA_API_KEY" in verdict.reason


async def test_x11_and_binary_validation(registry, monkeypatch):
    add(registry, Dummy("x", requires_x11=True, required_binaries=["xdotool", "wmctrl"]))
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    assert (await rejected(registry, "x")).code == "X11_REQUIRED"
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setattr(arbiter_mod.shutil, "which", lambda b: None if b == "xdotool" else f"/usr/bin/{b}")
    verdict = await rejected(registry, "x")
    assert verdict.status == 400 and "xdotool" in verdict.reason and "wmctrl" not in verdict.reason
    assert registry.snapshot()[0]["blocked_reason"] == verdict.reason
    monkeypatch.setattr(arbiter_mod.shutil, "which", lambda b: f"/usr/bin/{b}")
    await registry.set_enabled("x", True)
    assert registry.snapshot()[0]["blocked_reason"] is None


@pytest.mark.parametrize("capabilities,allowed", [(["completion"], False), (["completion", "vision"], True)])
async def test_vision_capability_gate(registry, config, capabilities, allowed):
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"capabilities": capabilities}))
    add(registry, BrainOllama(config["ollama"], transport=transport), Dummy("eyes", required_capabilities=["vision"]))
    assert (await rejected(registry, "eyes")).code == "MISSING_CAPABILITY"  # no brain at all
    await registry.set_enabled("brain_ollama", True)
    if allowed:
        await registry.set_enabled("eyes", True)
    else:
        assert (await rejected(registry, "eyes")).status == 400


async def test_failed_load_releases_and_reports(registry):
    class Broken(Dummy):
        async def load(self):
            raise BackendError("nope")
    m = Broken("broken")
    add(registry, m)
    assert (await rejected(registry, "broken")).code == "LOAD_FAILED"
    assert m.calls == ["unload"]


async def test_repeated_toggles_leave_no_references(registry, config, tmp_path):
    evictions = []

    def handler(request):
        evictions.append(request.content)
        return httpx.Response(200, json={})
    brain = BrainOllama(config["ollama"], transport=httpx.MockTransport(handler))
    store = SessionStore(tmp_path / "x.db")
    add(registry, brain, store)
    refs = []
    for _ in range(5):
        await registry.set_enabled("brain_ollama", True)
        await registry.set_enabled("session_store", True)
        client, db = brain._client, store.db
        refs.append(weakref.ref(client))
        await registry.set_enabled("brain_ollama", False)
        await registry.set_enabled("session_store", False)
        assert client.is_closed and brain._client is None and store.db is None and brain._preload is None
        with pytest.raises(Exception, match="closed"):
            db.execute("SELECT 1")
        del client, db
    gc.collect()
    assert not any(r() for r in refs)
    assert sum(b'"keep_alive":0' in e.replace(b" ", b"") for e in evictions) == 5


async def test_ollama_unload_survives_dead_server(registry, config):
    def dead(request):
        raise httpx.ConnectError("refused", request=request)
    add(registry, BrainOllama(config["ollama"], transport=httpx.MockTransport(dead)))
    await registry.set_enabled("brain_ollama", True)
    await registry.set_enabled("brain_ollama", False)
    assert registry.get("brain_ollama")._client is None


async def test_cancel_interrupts_a_stage_and_skips_background(registry, packet):
    closed = asyncio.Event()

    class Slow(Dummy):
        async def execute(self, packet):
            try:
                await asyncio.sleep(30)
            finally:
                closed.set()
    worker = Dummy("worker", Stage.BACKGROUND)
    add(registry, Slow("slow", Stage.BRAIN), worker)
    for name in ("slow", "worker"):
        await registry.set_enabled(name, True)
    pipeline = PipelineOrchestrator(registry)
    packet.images = ["b64"]
    task = asyncio.create_task(pipeline.run(packet))
    await asyncio.sleep(0.02)
    packet.cancel_event.set()
    assert await asyncio.wait_for(task, 0.5) is False
    await pipeline.drain()
    assert closed.is_set() and "execute" not in worker.calls and packet.images == []


async def test_background_does_not_delay_turn_done(registry, packet, events):
    class Slow(Dummy):
        async def execute(self, packet):
            await asyncio.sleep(0.3)
            self.calls.append("finished")
    worker = Slow("worker", Stage.BACKGROUND)
    add(registry, worker)
    await registry.set_enabled("worker", True)
    pipeline = PipelineOrchestrator(registry)
    await pipeline.run(packet)
    assert events[-1]["type"] == "turn_done" and "finished" not in worker.calls
    await pipeline.drain()
    assert "finished" in worker.calls


async def test_ollama_request_contract_and_tool_loop(config, tools, packet, events):
    from sora.tools.registry import ToolSpec

    async def handler(args, packet):
        return {"ok": True, "echo": args["q"]}
    tools.register(ToolSpec("lookup", "x", {"q": {"type": "string"}}, handler, ("q",)))
    requests = []
    brain = scripted_ollama(
        config, tools,
        ollama_lines({"thinking": "hmm"}, {"content": "Checking."},
                     {"content": "", "tool_calls": [{"function": {"name": "lookup", "arguments": {"q": "a"}}}]}),
        ollama_lines({"content": "<thi"}, {"content": "nk>secret</think>Done."}), requests=requests)
    await brain.load()
    packet.active_tools, packet.think_mode = tools.schemas(7), True
    packet.ephemeral_context = ["ctx"]
    await brain.execute(packet)
    await brain.unload()
    first, second = requests
    assert first["think"] is True and first["keep_alive"] == -1 and first["stream"] is True
    assert first["options"] == {"num_ctx": 8192, "temperature": 0.7, "top_p": 0.9, "top_k": 20, "presence_penalty": 0.4}
    assert second["options"]["temperature"] == 0.2 and second["options"]["presence_penalty"] == 0.0
    assert second["messages"][-1]["role"] == "tool" and "echo" in second["messages"][-1]["content"]
    assert packet.response_text == "Checking.\n\nDone." and packet.thinking_text == "hmmsecret"
    assert "secret" not in "".join(e["text"] for e in events if e["type"] == "llm_text")
    assert packet.timings["tok_per_s"] == 20.0 and packet.timings["ttft_ms"] > 0


async def test_tool_loop_is_bounded(config, tools, packet):
    from sora.tools.registry import ToolSpec

    async def handler(args, packet):
        return {"ok": True}
    tools.register(ToolSpec("again", "x", {}, handler))
    call = ollama_lines({"tool_calls": [{"function": {"name": "again", "arguments": {}}}]})
    requests = []
    brain = scripted_ollama(config, tools, *[call] * 10, requests=requests)
    await brain.load()
    packet.active_tools = tools.schemas(7)
    await brain.execute(packet)
    await brain.unload()
    assert len(requests) == 4 and "tools" not in requests[-1]


async def test_openai_backends_normalize(config, tools, packet, events):
    import json
    seen = []
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "why"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
        {"choices": [], "timings": {"predicted_n": 10, "predicted_ms": 200, "cache_n": 42}},
    ]
    sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"

    def handler(request):
        if request.url.path == "/props":
            return httpx.Response(200, json={"modalities": {"vision": True}})
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=sse.encode())
    brain = BrainLlamaCpp(config["llama_server"], tools, transport=httpx.MockTransport(handler))
    await brain.load()
    packet.images = ["QUJD"]
    await brain.execute(packet)
    assert await brain.supports_vision() is True
    await brain.unload()
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen[0]["messages"][-1]["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"
    assert packet.timings["cache_n"] == 42 and packet.timings["tok_per_s"] == 50.0
    assert [e["type"] for e in events] == ["thinking_delta", "llm_text"]


async def test_openai_split_tool_call(config):
    frag = ['{"q"', ': "x"}']
    import json
    sse = "".join("data: " + json.dumps({"choices": [{"delta": {"tool_calls": [
        {"index": 0, **({"id": "c1"} if i == 0 else {}), "function": {**({"name": "f"} if i == 0 else {}), "arguments": a}}]}}]})
        + "\n\n" for i, a in enumerate(frag))
    brain = BrainLlamaCpp(config["llama_server"], transport=httpx.MockTransport(
        lambda r: httpx.Response(200, content=sse.encode())))
    await brain.load()
    deltas = [d async for d in brain.stream_chat([{"role": "user", "content": "x"}], [], False, {})]
    await brain.unload()
    assert deltas[-1].tool_calls == [{"id": "c1", "name": "f", "arguments": {"q": "x"}}]


async def test_nim_backs_off_on_429(config, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "placeholder")
    waits, replies = [], [429, 429, 200]
    real_sleep = asyncio.sleep

    async def fake_sleep(s):
        waits.append(s)
        await real_sleep(0)
    monkeypatch.setattr("sora.modules.openai_compat.asyncio.sleep", fake_sleep)
    brain = BrainNIM(config["nim"], transport=httpx.MockTransport(
        lambda r: httpx.Response(replies.pop(0), content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')))
    await brain.load()
    out = [d async for d in brain.stream_chat([{"role": "user", "content": "x"}], [], False, {"top_k": 20})]
    await brain.unload()
    assert out[0].text == "ok" and waits == [0.5, 1.0]


async def test_drain_returns_when_background_has_just_finished(registry, packet):
    pipeline = PipelineOrchestrator(registry)
    await pipeline.run(packet)
    await asyncio.sleep(0)  # the task is done, but its cleanup callback has not run yet
    await asyncio.wait_for(pipeline.drain(), 1)
    assert not pipeline._background
