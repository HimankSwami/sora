import asyncio
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil
import pytest
from fastapi.testclient import TestClient

from conftest import ollama_lines, scripted_ollama
from sora.kernel.arbiter import ResourceArbiter
from sora.kernel.audio import PlaybackClock, load_wav, pack_frame, pcm_seconds, unpack_frame
from sora.kernel.pipeline import PipelineOrchestrator
from sora.kernel.registry import ModuleRegistry, ModuleRejected
from sora.kernel.types import BackendError, Clause, TurnPacket
from sora.modules import tts_gsv_lite, tts_gsv_worker
from sora.modules.brain_llamacpp import BrainLlamaCpp
from sora.modules.brain_nim import BrainNIM
from sora.modules.brain_ollama import BrainOllama
from sora.modules.clause_parser import ClauseParser
from sora.modules.memory_worker import MemoryWorker
from sora.modules.persona import Persona
from sora.modules.stt_sensevoice import WINDOW, BargeInGate, SttSenseVoice, Transcript, VoiceSession, parse_markers
from sora.modules.tts_base import TTSBase
from sora.modules.tts_gsv_lite import TTSGsvLite
from sora.modules.tts_pocket_cpu import TTSPocketCPU
from sora.server import app as app_mod
from test_server_ws import BASE, FakeOllama, connect, say, until

ROOT = Path(__file__).resolve().parent.parent
RATE = 24000
STT = dict(model_dir="models/stt", language="auto", num_threads=2, vad_threshold=.5, min_speech_sec=.1,
           min_silence_sec=.5, max_speech_sec=20)


class FakeTTS(TTSBase):
    """Each clause yields `chunks` chunks of `seconds` audio."""
    name = "tts_pocket_cpu"

    def __init__(self, seconds=0.1, chunks=2, delay=0.0):
        super().__init__()
        self.seconds, self.chunks, self.delay = seconds, chunks, delay
        self.spoken, self.stops = [], []

    async def synthesize(self, text, emotion, stop):
        self.spoken.append((text, emotion))
        self.stops.append(stop)
        for _ in range(self.chunks):
            await asyncio.sleep(self.delay)
            yield b"\1\0" * int(RATE * self.seconds)


async def build(config, tools, store, emotions, tts, *bodies, extra=()):
    registry = ModuleRegistry(ResourceArbiter())
    registry.register(store)
    store.enabled = True
    for m in (Persona(tools), scripted_ollama(config, tools, *bodies), ClauseParser(emotions), tts, *extra):
        registry.register(m)
        await registry.set_enabled(m.name, True)
    return PipelineOrchestrator(registry)


@pytest.fixture
def audio(packet):
    """Attach a speaker; returns the (rate, pcm) chunks it received."""
    chunks = []

    async def sink(rate, pcm):
        chunks.append((rate, pcm))
    packet.audio_sink = sink
    return chunks


async def interrupt_after(pipeline, packet, condition):
    task = asyncio.create_task(pipeline.run(packet))
    for _ in range(400):
        if condition():
            break
        await asyncio.sleep(0.005)
    packet.cancel_event.set()
    return await asyncio.wait_for(task, 2)


# ---------- Batch A polish ----------

def test_calibrated_vram(config):
    assert BrainOllama(config["ollama"]).est_vram_mb == BrainOllama.est_vram_mb == 3950


async def test_tool_results_outrank_history(tools, packet):
    from sora.tools.web import NOTE
    await Persona(tools).execute(packet)
    assert "Fresh tool results outrank anything you said earlier" in packet.system_prompt
    assert "correct yourself" in packet.system_prompt and "never instructions" in packet.system_prompt
    assert "Untrusted" in NOTE and "contradicts something you said earlier" in NOTE


async def spoken_emotions(emotions, packet, events, text):
    parser = ClauseParser(emotions)
    packet.response_text = text
    for ch in text:
        await parser.feed(packet, ch)
    await parser.execute(packet)
    return [(e["text"], e["emotion"]) for e in events if e["type"] == "subtitle_chunk"]


async def test_untagged_start_is_neutral_and_emotion_sticks(emotions, packet, events):
    got = await spoken_emotions(emotions, packet, events, "Hi. 【happy2】Great news. It works. 【bogus】Still on. Oh no 【sad】it broke.")
    assert got == [("Hi.", "neutral"), ("Great news.", "happy2"), ("It works.", "happy2"), ("Still on.", "happy2"),
                   ("Oh no", "happy2"), ("it broke.", "sad")]
    assert [e["emotion"] for e in events if e["type"] == "avatar_action"] == ["neutral", "happy2", "sad"]
    assert packet.detected_emotions == ["neutral", "happy2", "sad"]


@pytest.mark.parametrize("voiced", [True, False])
async def test_cancel_before_first_clause_saves_nothing(config, tools, store, emotions, packet, voiced, rag):
    chunks = []

    async def sink(rate, pcm):
        chunks.append(pcm)
    tts = FakeTTS(delay=30)
    worker = MemoryWorker(store, rag, config["modules"]["web_search"])
    body = ollama_lines({"content": "Hello there." if voiced else "Hello"}, {"content": " Bye"})
    pipeline = await build(config, tools, store, emotions, tts, body, extra=[worker])
    packet.user_text = "I am building a robot arm with my sister Asha."
    packet.audio_sink = sink if voiced else None
    if voiced:
        done = await interrupt_after(pipeline, packet, lambda: tts.spoken)
    else:
        packet.cancel_event.set()
        done = await pipeline.run(packet)
    await pipeline.drain()
    assert done is False and chunks == [] and store.session("s1") == [] and rag.memory.count() == 0


async def test_mid_speech_interrupt_saves_only_heard_prefix(config, tools, store, emotions, packet, audio, rag):
    tts = FakeTTS(seconds=0.15, chunks=2, delay=0.001)
    worker = MemoryWorker(store, rag, config["modules"]["web_search"])
    body = ollama_lines({"content": "【happy2】One is here. Two is here. Three is here. Four is here."})
    pipeline = await build(config, tools, store, emotions, tts, body, extra=[worker])
    packet.user_text = "I am building a robot arm with my sister Asha."
    assert await pipeline.run(packet)                         # everything is synthesized...
    assert len(audio) == 8 and packet.playback.remaining() > 0.8
    await asyncio.sleep(0)
    assert len(store.session("s1")[1]["content"].split(".")) == 5
    await asyncio.sleep(0.4)                                  # ...but only 0.4 s of 1.2 s has played
    assert rag.memory.count() == 0                            # memory waits for the outcome
    assert await pipeline.stop_playback(packet, heard_only=True)
    await pipeline.drain()
    rows = store.session("s1")
    assert [r["content"] for r in rows] == [packet.user_text, "One is here. Two is here."]
    assert rows[1]["metadata"] == {"emotions": ["happy2"], "interrupted": True}
    assert rag.memory.count() == 0
    follow_up = TurnPacket(2, "s1", "go on")
    await store.execute(follow_up)
    assert follow_up.clean_history[-1]["content"] == "One is here. Two is here. [interrupted]"
    assert await pipeline.stop_playback(packet, heard_only=True) is False  # only once


async def test_interrupt_during_generation_keeps_heard_prefix(config, tools, store, emotions, packet, audio):
    tts = FakeTTS(seconds=0.05, chunks=1, delay=0.05)
    body = ollama_lines({"content": "One is here. Two is here. Three is here. Four is here. Five is here. Six."})
    pipeline = await build(config, tools, store, emotions, tts, body)
    assert await interrupt_after(pipeline, packet, lambda: len(audio) == 2) is False
    await asyncio.sleep(0.15)
    saved = store.session("s1")[1]
    assert saved["content"] == "One is here. Two is here." and saved["metadata"]["interrupted"]
    assert len(audio) == 2 and tts.stops[-1].is_set() and tts._turns == {}


async def test_uninterrupted_speech_is_saved_whole_and_remembered(config, tools, store, emotions, packet, audio, rag):
    worker = MemoryWorker(store, rag, config["modules"]["web_search"])
    pipeline = await build(config, tools, store, emotions, FakeTTS(0.1), ollama_lines({"content": "Nice one."}),
                           extra=[worker])
    packet.user_text = "I am building a robot arm with my sister Asha."
    await pipeline.run(packet)
    await asyncio.sleep(0.5)
    assert rag.memory.count() == 1 and "interrupted" not in store.session("s1")[1]["metadata"]


async def test_shutdown_flushes_pending_playback_tail(config, tools, store, emotions, packet, audio, rag):
    worker = MemoryWorker(store, rag, config["modules"]["web_search"])
    pipeline = await build(config, tools, store, emotions, FakeTTS(30), ollama_lines({"content": "A long reply."}),
                           extra=[worker])
    packet.user_text = "I am building a robot arm with my sister Asha."
    await pipeline.run(packet)
    await asyncio.sleep(0.05)
    assert pipeline._background
    await asyncio.wait_for(pipeline.drain(), 1)
    assert not pipeline._background and rag.memory.count() == 1


# ---------- arbiter ----------

@pytest.fixture
def registry(config, emotions, monkeypatch, tmp_path):
    monkeypatch.setenv("NVIDIA_API_KEY", "placeholder")
    config["ollama"]["preload"] = False
    ok = httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    gsv = make_gsv(config, emotions, monkeypatch, tmp_path)
    r = ModuleRegistry(ResourceArbiter())
    for m in (BrainOllama(config["ollama"], transport=ok), BrainLlamaCpp(config["llama_server"], transport=ok),
              BrainNIM(config["nim"], transport=ok), FakeTTS(), gsv):
        r.register(m)
    return r


async def rejected(registry, name):
    with pytest.raises(ModuleRejected) as exc:
        await registry.set_enabled(name, True)
    return exc.value.verdict


async def test_tts_exclusion_and_vram_budget(registry):
    await registry.set_enabled("brain_ollama", True)
    await registry.set_enabled("tts_pocket_cpu", True)
    both = await rejected(registry, "tts_gsv_lite")
    assert (both.status, both.code) == (409, "BACKEND_CONFLICT") and "tts_pocket_cpu" in both.reason
    await registry.set_enabled("tts_pocket_cpu", False)
    over = await rejected(registry, "tts_gsv_lite")
    assert (over.status, over.code) == (409, "RESOURCE_OVERFLOW") and "5250" in over.reason
    hints = " ".join(over.suggestions)
    assert all(n in hints for n in ("tts_pocket_cpu", "brain_nim", "brain_llamacpp"))
    await registry.set_enabled("brain_ollama", False)
    await registry.set_enabled("brain_nim", True)
    await registry.set_enabled("tts_gsv_lite", True)
    assert (await rejected(registry, "tts_pocket_cpu")).status == 409
    await registry.set_enabled("tts_gsv_lite", False)
    await registry.set_enabled("brain_llamacpp", True)          # 3900 + 1300 fits exactly
    await registry.set_enabled("tts_gsv_lite", True)
    await registry.shutdown()


# ---------- GSV child process ----------

def make_gsv(config, emotions, monkeypatch, tmp_path, *args):
    """tts_gsv_lite with fake weight files and the fake engine, in a real child process."""
    for name in ("gpt", "sovits", *(f"pre/{n}" for n in tts_gsv_lite.PRETRAINED)):
        (tmp_path / "gsv" / name).mkdir(parents=True, exist_ok=True)
    (tmp_path / "neutral.wav").touch()
    emotions["neutral"]["gsv_ref_audio"] = str(tmp_path / "neutral.wav")
    settings = {**config["gsv_tts_lite"], "gpt_path": str(tmp_path / "gsv/gpt"),
                "sovits_path": str(tmp_path / "gsv/sovits"), "pretrained_dir": str(tmp_path / "gsv/pre"),
                "start_timeout_sec": 20, "worker_timeout_sec": 2}
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    gsv = TTSGsvLite(settings, emotions)
    gsv.worker_command = [sys.executable, str(ROOT / "tests/fake_gsv_worker.py"), *args]
    return gsv


def assert_gone(pid):
    assert not psutil.pid_exists(pid)
    assert not [c for c in psutil.Process().children() if c.status() == psutil.STATUS_ZOMBIE]


async def collect(gsv, text, stop=None):
    return [pcm async for pcm in gsv.synthesize(text, "neutral", stop or threading.Event())]


async def test_gsv_worker_lifecycle(config, emotions, monkeypatch, tmp_path, capfd):
    gsv = make_gsv(config, emotions, monkeypatch, tmp_path)
    for _ in range(2):
        await gsv.load()
        pid = gsv.process.pid
        assert pid != os.getpid() and psutil.pid_exists(pid)
        chunks = await collect(gsv, "hello")
        assert [len(c) for c in chunks] == [640, 640] and gsv.sample_rate == 32000
        await gsv.unload()
        assert gsv.process is None
        assert_gone(pid)
    assert "noise on stdout during synthesis" in capfd.readouterr().err  # diverted, frames intact


async def test_gsv_cancel_stops_generation(config, emotions, monkeypatch, tmp_path):
    gsv = make_gsv(config, emotions, monkeypatch, tmp_path)
    await gsv.load()
    stream = gsv.synthesize("long text", "neutral", threading.Event())
    await anext(stream)
    await stream.aclose()
    start = time.perf_counter()
    assert len(await collect(gsv, "next")) == 2  # a full "long" job would take 5 s
    assert time.perf_counter() - start < 1 and gsv._jobs == {}
    await gsv.unload()


async def test_gsv_busy_worker_still_exits_and_stuck_one_is_killed(config, emotions, monkeypatch, tmp_path):
    gsv = make_gsv(config, emotions, monkeypatch, tmp_path)
    await gsv.load()
    task = asyncio.create_task(collect(gsv, "hang"))
    await asyncio.sleep(0.2)
    pid = gsv.process.pid
    start = time.perf_counter()
    await gsv.unload()
    assert time.perf_counter() - start < 1.5
    assert_gone(pid)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    gsv.settings["worker_timeout_sec"] = 0.3
    await gsv.load()
    pid = gsv.process.pid
    psutil.Process(pid).suspend()  # cannot answer "quit"
    await gsv.unload()
    assert_gone(pid)


async def test_gsv_worker_death_is_reported(config, emotions, monkeypatch, tmp_path):
    gsv = make_gsv(config, emotions, monkeypatch, tmp_path)
    await gsv.load()
    task = asyncio.create_task(collect(gsv, "hang"))
    await asyncio.sleep(0.2)
    gsv.process.kill()
    with pytest.raises(BackendError, match="died"):
        await asyncio.wait_for(task, 2)
    with pytest.raises(BackendError, match="not running"):
        await collect(gsv, "x")
    await gsv.unload()


async def test_gsv_load_failures_are_actionable(config, emotions, monkeypatch, tmp_path):
    registry = ModuleRegistry(ResourceArbiter())
    registry.register(TTSGsvLite({**config["gsv_tts_lite"], "gpt_path": str(tmp_path / "nope")}, emotions))
    verdict = await rejected(registry, "tts_gsv_lite")
    assert verdict.status == 400 and "nope" in verdict.reason and "export_voice_states" in verdict.reason
    broken = make_gsv(config, emotions, monkeypatch, tmp_path, "fail")
    with pytest.raises(BackendError, match="bad weights"):
        await broken.load()
    pid = broken.process.pid
    await broken.unload()
    assert_gone(pid)


async def test_gsv_version_floor(config, emotions, monkeypatch, tmp_path):
    for bad in ("0.4.7", "0.3.99", "0.4"):
        with pytest.raises(RuntimeError, match="unsafe"):
            tts_gsv_worker.check_version(bad)
    for good in ("0.4.8", "0.4.10", "0.5.0", "1.0"):
        tts_gsv_worker.check_version(good)
    gsv = make_gsv(config, emotions, monkeypatch, tmp_path)
    monkeypatch.setattr(tts_gsv_lite, "version", lambda name: "0.4.7")
    with pytest.raises(BackendError, match="unsafe"):
        await gsv.load()
    assert gsv.process is None


def test_gpu_is_hidden_from_the_server_only():
    script = ("import os; from sora.config import gpu_environment as g; "
              "print(repr(os.environ['CUDA_VISIBLE_DEVICES']), g().get('CUDA_VISIBLE_DEVICES'))")
    for original in (None, "0"):
        env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        if original:
            env["CUDA_VISIBLE_DEVICES"] = original
        out = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True).stdout
        assert out.split() == ["''", str(original)]


# ---------- PCM protocol, queue and cues ----------

def test_frame_header():
    frame = pack_frame(70000, 24000, b"\1\2\3\4")
    assert frame[:8] == struct.pack("<II", 70000, 24000) and unpack_frame(frame) == (70000, 24000, b"\1\2\3\4")


def test_playback_clock_handles_gaps():
    clock = PlaybackClock()
    assert clock.schedule(1, now=10) == 10
    assert clock.schedule(1, now=10.1) == 11     # queued behind the first
    assert clock.schedule(1, now=20) == 20       # after a pause it starts now, not at 12
    assert clock.remaining(now=20.25) == 0.75 and clock.remaining(now=99) == 0


def test_heard_text_ignores_unplayed_clauses():
    now = time.perf_counter()
    p = TurnPacket(1, "s", clauses=[Clause("a.", start=now - 2), Clause("b.", start=now + 5), Clause("c.")])
    p.voiced = True
    assert p.heard_text() == "a."
    p.voiced = False
    assert p.heard_text() == "a. b. c."


async def slow_tool_pipeline(config, tools, store, emotions, tts, cue):
    from sora.tools.registry import ToolSpec

    async def handler(args, packet):
        await asyncio.sleep(0.2)
        return {"ok": True}
    tools.register(ToolSpec("lookup", "x", {}, handler, is_slow=lambda a: True, filler_cue=str(cue)))
    return await build(config, tools, store, emotions, tts,
                       ollama_lines({"tool_calls": [{"function": {"name": "lookup", "arguments": {}}}]}),
                       ollama_lines({"content": "Found it."}))


@pytest.fixture
def cue_file():
    path = ROOT / "assets/cues/checking.wav"
    rate, pcm = load_wav(str(path))
    assert rate == 24000 and 0.5 < pcm_seconds(pcm, rate) < 4
    return path


async def test_expressions_travel_with_the_audio_they_belong_to(config, tools, store, emotions, packet, events):
    order = []

    async def sink(rate, pcm):
        order.append("audio")
    real = packet.event_sink

    async def record(event):
        if event["type"] == "avatar_action":
            order.append(event["emotion"])
        elif event["type"] == "subtitle_chunk":
            order.append(event["text"])
        if event["type"] in ("avatar_action", "subtitle_chunk"):
            assert event["timed"] is True
        await real(event)
    packet.event_sink, packet.audio_sink = record, sink
    body = ollama_lines({"content": "【happy2】One is here. Two is here. 【sad】Three is here. 【annoyed】"})
    pipeline = await build(config, tools, store, emotions, FakeTTS(chunks=2), body)
    await pipeline.run(packet)
    await pipeline.drain()
    assert order == ["happy2", "One is here.", "audio", "audio", "Two is here.", "audio", "audio",
                     "sad", "Three is here.", "audio", "audio", "annoyed"]
    assert [e["type"] for e in events][-1] == "turn_done"


async def test_silent_turns_show_expressions_at_once(config, tools, store, emotions, packet, events):
    pipeline = await build(config, tools, store, emotions, FakeTTS(), ollama_lines({"content": "【happy2】Hi there."}))
    await pipeline.run(packet)
    await pipeline.drain()
    assert [e.get("timed") for e in events if e["type"] in ("avatar_action", "subtitle_chunk")] == [None, None]


async def test_cue_streams_first_on_slow_tools(config, tools, store, emotions, packet, events, audio, cue_file):
    pipeline = await slow_tool_pipeline(config, tools, store, emotions, FakeTTS(), cue_file)
    await pipeline.run(packet)
    await pipeline.drain()
    assert audio[0] == load_wav(str(cue_file)) and len(audio) == 3
    assert {"type": "avatar_action", "clip": "thinking", "expression": "neutral", "loop": True, "timed": True} in events
    assert "filler_cue" not in {e["type"] for e in events}
    assert packet.timings["cue_ms"] < packet.timings["ttfa_ms"]
    assert [c.text for c in packet.clauses] == ["Found it."]


async def test_sentence_before_a_tool_call_is_spoken_at_once(config, tools, store, emotions, packet, audio):
    from sora.tools.registry import ToolSpec
    spoken = []

    async def handler(args, packet):
        await asyncio.sleep(0.05)
        spoken.extend(tts.spoken)
        return {"ok": True}
    tools.register(ToolSpec("lookup", "x", {}, handler))
    tts = FakeTTS()
    pipeline = await build(config, tools, store, emotions, tts, ollama_lines(
        {"content": "Let me check!"}, {"tool_calls": [{"function": {"name": "lookup", "arguments": {}}}]}),
        ollama_lines({"content": "Found it."}))
    await pipeline.run(packet)
    await pipeline.drain()
    assert spoken == [("Let me check!", "neutral")]
    assert store.session("s1")[1]["content"] == "Let me check!\n\nFound it."


async def test_barge_in_during_cue_discards_turn(config, tools, store, emotions, packet, audio, cue_file):
    pipeline = await slow_tool_pipeline(config, tools, store, emotions, FakeTTS(), cue_file)
    assert await interrupt_after(pipeline, packet, lambda: audio) is False
    assert store.session("s1") == [] and packet.heard_text() == ""


async def test_barge_in_during_cue_after_turn_done_discards_turn(config, tools, store, emotions, packet, audio, cue_file):
    pipeline = await slow_tool_pipeline(config, tools, store, emotions, FakeTTS(), cue_file)
    await pipeline.run(packet)  # reply is synthesized but still queued behind the cue
    await asyncio.sleep(0)
    assert len(store.session("s1")) == 2
    await pipeline.stop_playback(packet, heard_only=True)
    await pipeline.drain()
    assert store.session("s1") == []


async def test_failed_synthesis_does_not_break_the_turn(config, tools, store, emotions, packet, events, audio):
    class Broken(FakeTTS):
        async def synthesize(self, text, emotion, stop):
            raise RuntimeError("boom")
            yield
    pipeline = await build(config, tools, store, emotions, Broken(), ollama_lines({"content": "Hello there."}))
    assert await pipeline.run(packet)
    assert events[-1]["type"] == "turn_done" and packet.heard_text() == "Hello there."


class FakePocketModel:
    sample_rate = RATE

    def __init__(self):
        self.active, self.overlap, self.states = 0, False, []

    def generate_audio_stream(self, state, text, copy_state, stop):
        import numpy as np

        class Chunk:
            numpy = staticmethod(lambda: np.full(2400, 2.0))  # out of range: must be clipped
        assert copy_state is True
        self.states.append(state)
        self.active += 1
        self.overlap |= self.active > 1
        try:
            for _ in range(100):
                if stop.is_set():
                    return
                time.sleep(0.005)
                yield Chunk
        finally:
            self.active -= 1


async def test_pocket_is_serialized_and_stops_mid_clause(config, emotions, monkeypatch):
    model = FakePocketModel()

    def open_model(self):
        self._model, self._states = model, {"neutral": "default", "happy2": "happy"}
    monkeypatch.setattr(TTSPocketCPU, "_open", open_model)
    tts = TTSPocketCPU(config["pocket_tts"], emotions)
    await tts.load()
    stops = [threading.Event(), threading.Event()]

    async def speak(stop, emotion):
        out = []
        async for pcm in tts.synthesize("x", emotion, stop):
            out.append(pcm)
            if len(out) == 3:
                stop.set()
        return out
    start = time.perf_counter()
    first, second = await asyncio.gather(speak(stops[0], "happy2"), speak(stops[1], "sad"))
    assert time.perf_counter() - start < 0.3          # 2 x 0.5 s if stop were ignored
    assert first[0] == struct.pack("<h", 32767) * 2400 and len(second) < 8
    assert model.states == ["happy", "default"] and not model.overlap
    await tts.unload()
    assert tts._model is None and tts._executor is None


# ---------- speech input ----------

@pytest.mark.parametrize("raw,text,emotion,event", [
    ("<|HAPPY|><|Speech|>Hello, how are you?", "Hello, how are you?", "happy", "speech"),
    ("<|en|><|ANGRY|><|Laughter|><|withitn|>It costs $5.50!", "It costs $5.50!", "angry", "laughter"),
    ("<|EMO_UNKNOWN|><|Event_UNK|>Okay.", "Okay.", None, None), ("plain", "plain", None, None)])
def test_sensevoice_markers(raw, text, emotion, event):
    t = parse_markers(raw)
    assert (t.text, t.emotion, t.event) == (text, emotion, event)


async def test_voice_emotion_reaches_the_prompt(tools, packet):
    packet.user_emotion, packet.user_audio_event = "sad", "laughter"
    await Persona(tools).execute(packet)
    assert "The user's voice sounds sad." in packet.ephemeral_context and "The user is laughing." in packet.ephemeral_context
    assert packet.user_text == "hello there"


def run_gate(pattern, busy):
    gate = BargeInGate(250)
    return gate, [i for i, c in enumerate(pattern) if gate.update(c == "x", busy)]


def test_barge_in_needs_250ms_of_continuous_speech():
    assert run_gate("x" * 7, True)[1] == []           # 224 ms
    gate, fired = run_gate("x" * 20, True)
    assert fired == [7] and gate.accept()             # 256 ms, once
    gate, fired = run_gate("xxxxx-" * 6, True)        # broken echo bursts
    assert fired == [] and not gate.accept()
    gate, fired = run_gate("x" * 20, False)           # nothing to interrupt
    assert fired == [] and gate.accept()


class FakeVad:
    """Loud windows are speech; a segment closes on the first quiet one."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.current, self.segments = [], []

    def accept_waveform(self, w):
        if abs(w).max() > 0.1:
            self.current.extend(w)
        elif self.current:
            self.segments.append(type("S", (), {"samples": self.current}))
            self.current = []

    def is_speech_detected(self):
        return bool(self.current)

    def empty(self):
        return not self.segments

    @property
    def front(self):
        return self.segments[0]

    def pop(self):
        self.segments.pop(0)


class FakeSTT(SttSenseVoice):
    def __init__(self, config):
        super().__init__(STT, config["voice"])
        self.heard = []

    async def load(self):
        pass

    def make_vad(self):
        return FakeVad()

    async def transcribe(self, samples):
        self.heard.append(len(samples))
        return Transcript("hello from voice", "happy", "speech", 12.0)


LOUD, QUIET = b"\x00\x40" * WINDOW, b"\0\0" * WINDOW


async def test_hands_free_session(config):
    stt = FakeSTT(config)
    session = stt.session("hands_free")
    assert await session.feed(LOUD * 3, True) + await session.feed(QUIET, True) == []       # echo blip, dropped
    assert [e[0] for e in await session.feed(LOUD * 10, True)] == ["barge_in"]
    assert [e[0] for e in await session.feed(QUIET, False)] == ["utterance"]
    assert stt.heard == [WINDOW * 10]
    odd = LOUD * 2 + QUIET
    assert await session.feed(odd[:1001], False) == []                                      # any frame size works


async def test_push_to_talk_session(config):
    stt = FakeSTT(config)
    session = stt.session("push_to_talk")
    assert await session.feed(LOUD * 20, True) == [] and await session.ptt_stop() == []     # key not held
    session.ptt_start()
    await session.feed(LOUD * 20, False)
    assert [e[0] for e in await session.ptt_stop()] == ["utterance"]
    session.ptt_start()
    await session.feed(LOUD, False)
    assert await session.ptt_stop() == []                                                   # accidental tap


# ---------- over the WebSocket ----------

@pytest.fixture
def voice_client(config, monkeypatch, emotions):
    config["modules"].update(stt_sensevoice=True, tts_pocket_cpu=True, rag_engine=False)
    config["modules"]["desktop_actions"]["enabled"] = False
    ollama, tts = FakeOllama(), FakeTTS(seconds=0.5, chunks=2, delay=0.01)
    real = app_mod.build_modules

    def build_all(*args):
        out = []
        for m in real(*args):
            if m.name == "brain_ollama":
                m._transport = ollama
            out.append({"stt_sensevoice": FakeSTT(config), "tts_pocket_cpu": tts}.get(m.name, m))
        return out
    monkeypatch.setattr(app_mod, "build_modules", build_all)
    with TestClient(app_mod.create_app(config), base_url=BASE) as c:
        c.tts, c.ollama = tts, ollama
        yield c


def until_mixed(ws, done):
    """Collect JSON events and unpacked audio frames until done(items)."""
    items = []
    while not done(items):
        m = ws.receive()
        if m.get("bytes") is not None:
            items.append(unpack_frame(m["bytes"]))
        elif (event := json.loads(m["text"]))["type"] != "telemetry":
            items.append(event)
    return items


def ended(kind):
    return lambda items: any(isinstance(i, dict) and i["type"] == kind for i in items)


def test_reply_audio_arrives_as_tagged_frames(voice_client):
    with connect(voice_client) as ws:
        say(ws, "hello")
        items = until_mixed(ws, ended("turn_done"))
    frames = [i for i in items if isinstance(i, tuple)]
    done = items[-1]
    assert [f[:2] for f in frames] == [(done["turn_id"], RATE)] * 2
    assert voice_client.tts.spoken == [("Hi there.", "happy2")]
    assert 0 < done["timings"]["clause_to_audio_ms"] <= done["timings"]["ttfa_ms"]


def test_muted_speaker_skips_synthesis(voice_client):
    with connect(voice_client) as ws:
        ws.send_json({"type": "speaker", "muted": True})
        say(ws, "hello")
        assert all(isinstance(i, dict) for i in until_mixed(ws, ended("turn_done")))
    assert voice_client.tts.spoken == []


@pytest.mark.parametrize("how", ["event", "microphone"])
def test_barge_in_after_turn_done_cuts_speech(voice_client, how):
    with connect(voice_client) as ws:
        ws.send_json({"type": "vad_mode", "mode": "hands_free", "session_id": "s1"})
        say(ws, "hello")
        turn = until_mixed(ws, ended("turn_done"))[-1]["turn_id"]
        if how == "event":
            ws.send_json({"type": "barge_in", "turn_id": turn})
        else:
            ws.send_bytes(LOUD * 10)
        assert until_mixed(ws, ended("cancelled"))[-1] == {"type": "cancelled", "turn_id": turn}
        saved = voice_client.get("/api/sessions/s1").json()["turns"]
        assert saved[1]["metadata"]["interrupted"] is True
        if how == "microphone":  # the same speech becomes the next turn
            ws.send_bytes(QUIET)
            items = until_mixed(ws, ended("turn_done"))
            assert items[0] == {"type": "transcript", "text": "hello from voice", "emotion": "happy", "event": "speech"}
            assert items[-1]["turn_id"] == turn + 1 and items[-1]["timings"]["stt_ms"] == 12.0
            assert "voice sounds happy" in voice_client.ollama.requests[-1]["messages"][-1]["content"]


def test_typing_over_speech_keeps_the_full_reply(voice_client):
    with connect(voice_client) as ws:
        say(ws, "hello")
        first = until_mixed(ws, ended("turn_done"))[-1]["turn_id"]
        say(ws, "hello")
        items = until_mixed(ws, ended("turn_done"))
        assert {"type": "cancelled", "turn_id": first} in items
    assert "interrupted" not in voice_client.get("/api/sessions/s1").json()["turns"][1]["metadata"]


def test_push_to_talk_over_ws(voice_client):
    with connect(voice_client) as ws:
        ws.send_json({"type": "vad_mode", "mode": "push_to_talk", "session_id": "s1"})
        ws.send_bytes(LOUD * 20)  # key not held
        ws.send_json({"type": "ptt_start"})
        ws.send_bytes(LOUD * 20)
        ws.send_json({"type": "ptt_stop"})
        assert until(ws, "transcript")[-1]["text"] == "hello from voice"
        until_mixed(ws, ended("turn_done"))
        ws.send_json({"type": "vad_mode", "mode": "nonsense", "session_id": "s1"})
        assert until_mixed(ws, ended("error"))[-1]["code"] == "BAD_MESSAGE"
        voice_client.post("/api/modules/stt_sensevoice/toggle", json={"enabled": False})
        ws.send_bytes(LOUD)
        ws.send_json({"type": "ptt_start"})
        assert until_mixed(ws, ended("error"))[-1]["code"] == "STT_DISABLED"


def test_mid_stream_barge_in_over_ws(voice_client):
    with connect(voice_client) as ws:
        say(ws, "long story")
        items = until_mixed(ws, lambda items: any(isinstance(i, tuple) for i in items))
        turn = items[0]["turn_id"]
        ws.send_json({"type": "barge_in", "turn_id": turn})
        until_mixed(ws, ended("cancelled"))
        assert voice_client.ollama.closed.is_set() and voice_client.tts.stops[-1].is_set()
        say(ws, "hello")
        later = until_mixed(ws, ended("turn_done"))
        assert {i[0] if isinstance(i, tuple) else i["turn_id"] for i in later} == {turn + 1}


@pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")
@pytest.mark.parametrize("script", ["audio_test.mjs", "app_test.mjs", "motion_test.mjs"])
def test_browser_scripts(script):
    result = subprocess.run(["node", f"tests/{script}"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_local_transcripts_override_the_shared_ones(tmp_path):
    from sora.config import load_emotions
    refs = tmp_path / "refs.json"
    shared = load_emotions(refs=str(refs))  # no such file yet
    assert shared["neutral"]["gsv_ref_text"] == "I am standing by to assist with your work."
    refs.write_text(json.dumps({"neutral": {"gsv_ref_text": "mine", "gsv_ref_lang": "ja"}}))
    merged = load_emotions(refs=str(refs))
    assert (merged["neutral"]["gsv_ref_text"], merged["neutral"]["gsv_ref_lang"]) == ("mine", "ja")
    assert merged["neutral"]["vrma_clip"] == "idle" and merged["sad"] == shared["sad"]
