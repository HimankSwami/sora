# Architecture

A small kernel runs independent modules in five stages. Nothing in the kernel knows about a specific model, voice or database, so parts can be swapped while Sora is running.

```mermaid
flowchart LR
    P[1 Perception] --> C[2 Context] --> B[3 Brain and tools] --> O[4 Output] --> D[5 Background]
```

| Stage | Modules | Job |
|---|---|---|
| Perception | `stt_sensevoice` | Microphone to text, with mood and interruptions |
| Context | `session_store`, `rag_engine`, `persona` | History, memories, documents, personality, tool choice |
| Brain and tools | `brain_ollama`, `brain_llamacpp`, `brain_nim`, `web_search`, `desktop_actions`, `screen_vision`, `system_telemetry` | Stream the reply and run tools |
| Output | `clause_parser`, `tts_pocket_cpu`, `tts_gsv_lite`, `avatar_vrm` | Split text into clauses, speak, animate |
| Background | `memory_worker`, `telemetry` | Save facts and measurements after the reply |

One `TurnPacket` carries each message through the stages. Output starts while the brain is still writing, which is why she begins speaking within about a second.

## Design decisions

**The GPU belongs to the language model.** Everything else runs on the CPU. The server hides the GPU from itself, and the one optional GPU voice runs in a child process, so ending it returns every megabyte.

**Modules must fit before they start.** The arbiter adds up estimated VRAM and refuses what does not fit. It also checks for X11, missing commands, image support and modules that exclude each other. The refusal says why.

**Only what was heard is remembered.** The server mirrors the browser's audio queue. If you interrupt, the saved reply ends at the last sentence that had started playing.

**The face follows the audio, not the text.** Text is written seconds ahead of speech, so expressions and captions travel with the audio they belong to.

**Memory is picky.** Only lasting statements about the user are saved. An early version stored "can you open Steam" as a fact and then tried to open Steam in every chat.

**Tools are safe by construction.** Programs start from fixed argument lists with time limits, never through a shell. Apps and sites come from allowlists. The screen tool is offered only when a message asks about the screen.

## Where things are

| Path | Contents |
|---|---|
| `sora/kernel/` | Stages, module lifecycle, resource checks, audio and text helpers |
| `sora/modules/` | Brains, speech, memory, persona, avatar files |
| `sora/tools/` | Everything the model can call |
| `sora/server/app.py` | HTTP and WebSocket server; the list of modules |
| `web/` | The interface. Plain JavaScript, no build step |
| `config.yaml`, `emotions.json` | Settings; emotion to face, gesture and voice |
| `data/`, `models/`, `knowledge/` | Your files. Ignored by git |
| `tests/` | Automated tests. No network, GPU or microphone needed |

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status and hardware readings |
| GET | `/api/modules` | All modules and their state |
| POST | `/api/modules/{name}/toggle` | `{"enabled": true}`; 409 if it does not fit, 400 if something is missing |
| GET, DELETE | `/api/sessions/{id}` | One conversation |
| DELETE | `/api/memory` | Every conversation and memory |
| GET | `/api/rag/stats` | Document and memory counts |
| POST | `/api/rag/upload`, `/api/rag/sync` | Add a file; rescan `knowledge/` |
| GET | `/api/emotions` | The emotion map |
| GET | `/api/avatar`, `/api/avatar/model`, `/api/avatar/anims/{name}` | Avatar files |

## WebSocket `/ws/chat`

**You send:** `chat`, `cancel`, `barge_in`, `vad_mode`, `ptt_start`, `ptt_stop`, `speaker`, and microphone audio as 16 kHz mono Int16 frames.

**You receive:** `status`, `thinking_delta`, `token_delta`, `subtitle_chunk`, `avatar_action`, `tool_status`, `transcript`, `turn_done`, `cancelled`, `module_updated`, `telemetry`, `error`, and speech as binary frames: `turn_id` and `sample_rate` as little-endian uint32, then mono Int16 samples.

Events marked `"timed": true` belong to the audio that follows them.

## Adding a tool

Tools live in modules, so they can be switched off. A minimal one, `sora/tools/dice.py`:

```python
import random

from sora.kernel.types import BaseModule, Stage
from sora.tools.registry import ToolSpec


class Dice(BaseModule):
    name = "dice"
    stage = Stage.BRAIN

    def __init__(self, tools):
        self.tools = tools

    async def load(self):
        self.tools.register(ToolSpec(
            "roll_dice", "Roll a die and report the number.",
            {"sides": {"type": "integer", "description": "Number of sides, 6 by default"}},
            self.roll))

    async def unload(self):
        self.tools.unregister("roll_dice")

    async def execute(self, packet):
        return packet

    async def roll(self, args, packet):
        return {"result": random.randint(1, max(2, args.get("sides", 6)))}
```

Then:

1. Add `Dice(tools)` to `build_modules()` in `sora/server/app.py`.
2. Add `dice: true` under `modules:` in `config.yaml`.
3. Raise `tools.max_active_tools` if you now have more tools than it allows.
4. Write a test, then try it with the real model. Small models are sensitive to tool descriptions: say plainly what the tool does, in the words people use.

For tools that take a while, set `is_slow` and a `filler_cue`. To offer a tool only for certain messages, set `offered`, as `screen_vision.py` does.

`AGENTS.md` lists the rules the code must keep. Run `pytest` and `tests/check_static.py` before committing.
