import json
import re

import pytest

from conftest import ollama_lines, scripted_ollama
from sora.kernel.arbiter import ResourceArbiter
from sora.kernel.pipeline import PipelineOrchestrator
from sora.kernel.registry import ModuleRegistry
from sora.kernel.text import clean_text, speech_text
from sora.kernel.types import TurnPacket
from sora.modules.clause_parser import ClauseParser
from sora.modules.persona import Persona

SAMPLE = '【happy2】Certainly! <think>analyzing deps</think> I can help *now*. {"k":1}'


def texts(events, kind):
    return [e["text"] for e in events if e["type"] == kind]


async def parse(emotions, packet, chunks):
    parser = ClauseParser(emotions)
    packet.response_text = "".join(chunks)
    for chunk in chunks:
        await parser.feed(packet, chunk)
    await parser.execute(packet)
    assert parser._turns == {}
    return parser


SPLITS = {
    "whole": [SAMPLE],
    "chars": list(SAMPLE),
    "split_tag": ["【hap", "py2】", SAMPLE[len("【happy2】"):]],
    "split_think": [SAMPLE[:20], SAMPLE[20:24], SAMPLE[24:45], SAMPLE[45:]],
}


@pytest.mark.parametrize("chunks", SPLITS.values(), ids=SPLITS.keys())
async def test_no_leak_for_any_chunking(emotions, packet, events, chunks):
    await parse(emotions, packet, chunks)
    subtitles = " ".join(texts(events, "subtitle_chunk"))
    assert not re.search(r"[【】*_#{}<>]|happy2|analyzing", subtitles)
    assert subtitles.startswith("Certainly! I can help now.")
    tokens = "".join(texts(events, "token_delta"))
    assert not re.search(r"[【】]|happy2|analyzing|think>", tokens)
    action = next(e for e in events if e["type"] == "avatar_action")
    assert (action["clip"], action["expression"]) == ("joyful_nod", "happy")
    assert packet.detected_emotions == ["happy2"]
    assert not re.search(r"[【】]|analyzing", packet.response_text)


@pytest.mark.parametrize("tag", ["bogus", "looking", "HAPPY2"])
async def test_unknown_tag_falls_back_to_neutral(emotions, packet, events, tag):
    await parse(emotions, packet, [f"【{tag}】Hi there."])
    assert packet.detected_emotions == ["neutral"]
    assert next(e for e in events if e["type"] == "avatar_action")["clip"] == "idle"


@pytest.mark.parametrize("split", [1, 4, 99])
async def test_square_bracket_tags_do_not_leak(emotions, packet, events, split):
    text = "Nice. [curious1] And you? See items[0] and [docs](x). [interrupted]"
    await parse(emotions, packet, [text[i:i + split] for i in range(0, len(text), split)])
    assert "".join(texts(events, "token_delta")) == "Nice. And you? See items[0] and [docs](x). "
    assert packet.detected_emotions == ["neutral", "curious1"]
    assert packet.response_text == "Nice. And you? See items[0] and [docs](x)."


async def test_fully_bracketed_reply_is_shown(emotions, packet, events):
    await parse(emotions, packet, ["【rea", "dy】"])
    assert texts(events, "token_delta") == texts(events, "subtitle_chunk") == ["ready"]
    assert packet.response_text == "ready" and packet.detected_emotions == ["neutral"]
    events.clear()
    await parse(emotions, packet, ["【happy2】"])
    assert texts(events, "token_delta") == []


async def test_unclosed_and_overlong_tags_never_leak(emotions, packet, events):
    await parse(emotions, packet, ["Fine. ", "【happ"])
    assert "".join(texts(events, "token_delta")) == "Fine. "
    events.clear()
    await parse(emotions, packet, ["【this is far too long to be a tag】 ok."])
    assert not re.search("[【】]", "".join(texts(events, "token_delta")))


async def test_clause_boundaries(emotions, packet, events):
    await parse(emotions, packet, list(
        "Well, the quick brown fox ran away, then it slept. Version 3.14 of app.py works, really, it does! Bye"))
    assert texts(events, "subtitle_chunk") == [
        "Well, the quick brown fox ran away,", "then it slept.",
        "Version 3.14 of app.py works, really, it does!", "Bye"]


async def test_list_numbers_stay_with_their_item(emotions, packet, events):
    await parse(emotions, packet, list("Two facts:\n\n1. It is far.\n2. It was 1990. Done."))
    assert texts(events, "subtitle_chunk") == ["Two facts:", "1. It is far.", "2. It was 1990.", "Done."]


async def test_abort_wipes_partial_tag(emotions, packet, events):
    parser = ClauseParser(emotions)
    await parser.feed(packet, "Hello 【hap")
    parser.abort(packet)
    assert parser._turns == {}
    nxt = TurnPacket(2, "s1", event_sink=packet.event_sink)
    events.clear()
    await parser.feed(nxt, "py2】World.")
    await parser.execute(nxt)
    assert "".join(texts(events, "token_delta")) == "py2World."  # nothing carried over, delimiter still stripped


def test_code_survives_cleaning_but_not_speech():
    code = "【happy2】Use:\n```python\ndef my_fn(a):\n    return {'k': a * 2}  # note\n```"
    assert clean_text(code) == code.removeprefix("【happy2】")
    assert not re.search(r"[*_#{}`]", speech_text(code))


def test_emotions_file(emotions):
    from sora.kernel.text import EMOTION_TAGS
    core = {"neutral", "happy2", "curious1", "thinking", "teasing", "surprised", "sad", "annoyed"}
    assert core == set(EMOTION_TAGS)
    assert set(emotions) == core | {"looking"}
    valid = {"neutral", "happy", "angry", "sad", "relaxed", "surprised"}
    assert {e["vrm_expression"] for e in emotions.values()} <= valid


@pytest.mark.parametrize("text,think", [
    ("hey, how was your day?", False), ("any plans tonight?", False), ("who wrote Dune?", False),
    ("debug this: Traceback (most recent call last)", True), ("what is 12 * 7 + 3?", True),
    ("write a python function to sort a list", True), ("make a study plan for finals", True)])
async def test_complexity_router(tools, packet, text, think):
    packet.user_text = text
    await Persona(tools).execute(packet)
    assert packet.think_mode is think
    packet.think_override = not think
    await Persona(tools).execute(packet)
    assert packet.think_mode is not think


async def test_persona_is_cache_safe_and_caps_tools(tools, packet):
    from sora.tools.registry import ToolSpec

    async def handler(args, packet):
        return {}
    for i in range(9):
        tools.register(ToolSpec(f"tool{i}", "x", {}, handler, priority=5 if i == 8 else 0))
    await Persona(tools, 7).execute(packet)
    assert re.search(r"Current date: \d{4}-\d\d-\d\d$", packet.system_prompt)
    assert not re.search(r"\d\d:\d\d", packet.system_prompt)
    assert re.search(r"\d\d:\d\d", packet.ephemeral_context[-1])
    names = [t["function"]["name"] for t in packet.active_tools]
    assert len(names) == 7 and "tool8" in names


async def full_pipeline(config, tools, store, emotions, *bodies, requests=None):
    registry = ModuleRegistry(ResourceArbiter())
    registry.register(store)
    store.enabled = True
    brain = scripted_ollama(config, tools, *bodies, requests=requests)
    for m in (Persona(tools), brain, ClauseParser(emotions)):
        registry.register(m)
        await registry.set_enabled(m.name, True)
    return PipelineOrchestrator(registry), brain


async def test_history_holds_only_clean_text(config, tools, store, emotions, packet):
    from sora.tools.registry import ToolSpec

    async def web(args, packet):
        return {"evidence": "EVIDENCE_BLOCK"}
    tools.register(ToolSpec("lookup", "x", {}, web))
    requests = []
    pipeline, brain = await full_pipeline(
        config, tools, store, emotions,
        ollama_lines({"thinking": "SECRET_THOUGHT"}, {"tool_calls": [{"function": {"name": "lookup", "arguments": {}}}]}),
        ollama_lines({"content": "【hap"}, {"content": "py2】Sure! <think>INLINE_THOUGHT</think> It is *done*."}),
        ollama_lines({"content": "【sad】Bye."}), requests=requests)
    packet.user_text = "what is on my screen"
    packet.images, packet.image_placeholder_text = ["IMAGE_B64"], "[User shared a screenshot]"
    packet.ephemeral_context = ["RAG_DUMP"]
    assert await pipeline.run(packet)
    assert packet.images == []

    follow_up = TurnPacket(2, "s1", "thanks")  # starts at once: must already see turn 1
    assert await pipeline.run(follow_up)
    await pipeline.drain()
    await brain.unload()

    rows = store.session("s1")
    assert [(r["role"], r["content"]) for r in rows] == [
        ("user", "[User shared a screenshot] what is on my screen"), ("assistant", "Sure! It is *done*."),
        ("user", "thanks"), ("assistant", "Bye.")]
    assert rows[1]["metadata"] == {"emotions": ["happy2"]} and rows[0]["metadata"] == {}
    raw = json.dumps([tuple(r) for r in store.db.execute("SELECT * FROM turns")], ensure_ascii=False)
    for leak in ("SECRET_THOUGHT", "INLINE_THOUGHT", "RAG_DUMP", "EVIDENCE_BLOCK", "IMAGE_B64", "【", "Local time"):
        assert leak not in raw
    assert "IMAGE_B64" in json.dumps(requests[0])
    assert "IMAGE_B64" not in json.dumps(requests[2]) and "RAG_DUMP" not in json.dumps(requests[2])
    assert requests[2]["messages"][1:3] == [{"role": "user", "content": rows[0]["content"]},
                                            {"role": "assistant", "content": rows[1]["content"]}]


async def test_parser_stays_open_across_tool_iterations(config, tools, store, emotions, packet, events):
    from sora.tools.registry import ToolSpec

    async def handler(args, packet):
        return {"ok": True}
    tools.register(ToolSpec("lookup", "x", {}, handler))
    pipeline, brain = await full_pipeline(
        config, tools, store, emotions,
        ollama_lines({"content": "【curious1】Let me check that"},
                     {"tool_calls": [{"function": {"name": "lookup", "arguments": {}}}]}),
        ollama_lines({"content": "【happy2】Found it."}))
    await pipeline.run(packet)
    await pipeline.drain()
    await brain.unload()
    kinds = [e["type"] for e in events]
    assert kinds.count("turn_done") == 1 and kinds[-1] == "turn_done"
    assert texts(events, "subtitle_chunk") == ["Let me check that", "Found it."]
    assert [e["emotion"] for e in events if e["type"] == "subtitle_chunk"] == ["curious1", "happy2"]
    assert packet.detected_emotions == ["curious1", "happy2"]
    assert store.session("s1")[1]["content"] == "Let me check that\n\nFound it."


async def test_store_strips_even_without_parser(store, packet):
    packet.response_text = SAMPLE
    await store.background(packet)
    assert not re.search("[【】]|analyzing", store.session("s1")[1]["content"])
