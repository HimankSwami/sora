# Sora: repo contract

Local-first assistant for Linux Mint (X11), RTX 4050 6 GB, Ollama `qwen3.5:4b`.
Full spec: `Sora Architecture.docx` (read-only; never edit or delete it).

## Commands
Always use the Conda env `sora` (Python 3.12).

```bash
conda run -n sora --no-capture-output python run.py   # http://127.0.0.1:8000
conda run -n sora pytest -v
conda run -n sora python tests/check_static.py        # secrets, subprocess, CUDA, frontend/backend wiring
node --check web/app.js
```

## Pipeline (`sora/kernel/pipeline.py`)
`perception -> context -> brain_and_tools -> output -> background`

- One `TurnPacket` per turn. Disabled or unloaded modules are pass-throughs.
- `execute(packet)` runs in the module's stage. Modules with `has_background = True` also get `background(packet)` in Stage 5.
- Output modules are streaming: `feed()` sees each brain token during Stage 3, `execute()` flushes in Stage 4, and `abort()` drops buffers on cancel. They stay open across tool-call iterations.
- Each stage is raced against `packet.cancel_event`. Cancelling a stage closes its HTTP stream.
- Stage 5 is a detached task and starts only after a completed turn. `session_store.background` must write before its first `await`, so the next turn always sees the previous one.
- The kernel imports nothing from `sora/modules`, `sora/tools` or `sora/server`.

## Modules (`BaseModule` in `sora/kernel/types.py`)
- Declare `name`, `stage`, `device`, `est_vram_mb`, `est_ram_mb`, `requires_x11`, `required_binaries`, `required_capabilities`.
- `load()` acquires, `unload()` releases every client, handle and model and sets the reference to `None`.
- Lazy-import heavy libraries inside `load()`.
- Register new modules in `build_modules()` in `sora/server/app.py` and add them to `config.yaml`.
- LLM backends subclass `BaseLLMBackend` and implement `stream_chat()`; the tool loop is shared.

## VRAM rules
- Sum of `est_vram_mb` over enabled modules must stay <= 5200 MB, else HTTP 409.
- `brain_ollama` and `brain_llamacpp` are mutually exclusive (409). NIM may coexist; the last brain enabled is active.
- Live GPU usage above budget is a telemetry warning, not a block.
- The GPU is for the LLM only. No `torch` or CUDA wheels; helper models are ONNX on CPU.
- Never embed through Ollama: it evicts the chat model.

## No-leakage invariants
- SQLite `turns.content`: user text (or `[User shared a screenshot]`) and assistant text without tags or think blocks. Emotions live only in `metadata_json`.
- Never persist RAG context, tool payloads, web evidence, thinking or `TurnPacket.images`.
- Subtitle/TTS text also loses markdown `* _ #` and braces. Chat text and history keep them, because code needs them.
- The system prompt is byte-stable within a day (date only). Clock time goes in the per-turn context block.
- News and volatile queries stay in `ephemeral_web_cache`; never in `web_knowledge` or ChromaDB.
- Cancelled turns are not persisted.

## Security
- Subprocesses: argument lists, no shell, hard timeouts, allowlists from `config.yaml`.
- No generic shell tool. `ToolRegistry` rejects shell/exec-like names.
- Secrets only in `.env`. Never read, print or commit it.
- The server binds to localhost and checks Host and Origin; keep both checks, since web pages can reach localhost.
- Web evidence is untrusted data in prompts.

## Code style
- Least code that works. No speculative abstraction, no stubs for later batches.
- Config values come from `config.yaml`, not literals.
- Comments explain why, not what.
- Fix the cause, add a test, run the full suite before calling work done.

## Not built yet
Batch B: STT, TTS, VAD, cue playback. Batch C: VRM avatar, `screen_vision`, `claw_engineer`, JS crawler.
