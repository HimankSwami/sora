# Sora: repo contract

Local-first assistant for Linux Mint (X11), RTX 4050 6 GB, Ollama `qwen3.5:4b`.
Full spec: `Sora Architecture.docx` (read-only; never edit or delete it).

## Commands
Always use the Conda env `sora` (Python 3.12).

```bash
conda run -n sora --no-capture-output python run.py   # http://127.0.0.1:8000
conda run -n sora pytest -v
conda run -n sora python scripts/download_models.py     # STT models into models/stt/
conda run -n sora python scripts/download_models.py avatar   # placeholder VRM into models/avatar/sora.vrm
conda run -n sora python scripts/export_voice_states.py --help   # voices, GSV checkpoints, cue
conda run -n sora python tests/check_static.py        # secrets, subprocess, CUDA, frontend/backend wiring
for f in web/*.js; do node --check "$f"; done
```

`SORA_CONFIG=/path/to.yaml` swaps the config file. Use it for live tests so they never touch `data/`.

## Pipeline (`sora/kernel/pipeline.py`)
`perception -> context -> brain_and_tools -> output -> background`

- One `TurnPacket` per turn. Disabled or unloaded modules are pass-throughs.
- `execute(packet)` runs in the module's stage. Modules with `has_background = True` also get `background(packet)` in Stage 5.
- Output modules are streaming: `feed()` sees each brain token during Stage 3, `execute()` flushes in Stage 4, and `abort()` drops buffers on cancel. They stay open across tool-call iterations.
- Each stage is raced against `packet.cancel_event`. Cancelling a stage closes its HTTP stream.
- Each `subtitle_chunk` is also a `Clause` handed to the active `VoiceOutput` (TTS). Stage 4 waits for synthesis, not playback.
- `packet.playback` mirrors the browser's audio queue. A clause counts as heard once its playback has started; filler cues never count.
- Stage 5 is a detached task. `session_store.background` must write before its first `await`, so the next turn always sees the previous one. Modules with `after_playback = True` wait until speech ends or is interrupted.
- The kernel imports nothing from `sora/modules`, `sora/tools` or `sora/server`.

## Modules (`BaseModule` in `sora/kernel/types.py`)
- Declare `name`, `stage`, `device`, `est_vram_mb`, `est_ram_mb`, `requires_x11`, `required_binaries`, `required_capabilities`.
- `load()` acquires, `unload()` releases every client, handle and model and sets the reference to `None`.
- `exclusive_group`: only one enabled module per group (`local_brain`, `tts`), else 409.
- Lazy-import heavy libraries inside `load()`.
- Register new modules in `build_modules()` in `sora/server/app.py` and add them to `config.yaml`.
- LLM backends subclass `BaseLLMBackend` and implement `stream_chat()`; the tool loop is shared.

## VRAM rules
- Sum of `est_vram_mb` over enabled modules must stay <= `system.vram_budget_mb` (5300 MB), else HTTP 409.
- `brain_ollama` (3950) + `tts_gsv_lite` (1300) = 5250 MB just fits. The avatar adds about 135 MB in the browser when the desktop renders on the RTX 4050, so watch live usage.
- NIM may coexist; the last brain enabled is active.
- Live GPU usage above budget is a telemetry warning, not a block.
- The server process must never touch CUDA. `sora/config.py` hides the GPU from it before torch can load; do not work around that.
- CUDA calls belong only in `sora/modules/tts_gsv_worker.py`, a child process whose exit returns all VRAM. `torch` may be imported only there and in `tts_pocket_cpu.py`.
- Never embed through Ollama: it evicts the chat model.

## No-leakage invariants
- SQLite `turns.content`: user text (plus `screen_vision.history_marker` if a screenshot was used) and assistant text without tags or think blocks. Emotions live only in `metadata_json`.
- Never persist RAG context, tool payloads, web evidence, thinking or `TurnPacket.images`.
- Subtitle/TTS text also loses markdown `* _ #` and braces. Chat text and history keep them, because code needs them.
- The system prompt is byte-stable within a day (date only). Clock time goes in the per-turn context block.
- `DELETE /api/memory` erases all turns and the ChromaDB `memory` collection; knowledge files and web caches stay. It ends running turns first so none can write itself back.
- ChromaDB `memory` holds only lasting statements about the user, never requests or passing remarks: a saved request makes the model repeat the action in every chat.
- News and volatile queries stay in `ephemeral_web_cache`; never in `web_knowledge` or ChromaDB.
- Interrupted turns keep only the heard clauses, with `"interrupted": true` in `metadata_json`, and create no memories. If no clause was heard, nothing is saved.

## Voice
- Server audio frame: `struct.pack("<II", turn_id, sample_rate)` + mono Int16 PCM. The browser drops frames whose `turn_id` is not active.
- Mic frames: raw 16 kHz mono Int16 PCM. VAD state is per connection (`VoiceSession`); the recognizer is shared.
- Interrupting Sora hands-free takes `voice.barge_in_debounce_ms` of continuous speech.
- Synthesized audio never touches the disk or a host audio device. Everything spoken goes through the TTS queue, cues included, so order is preserved.
- `emotions.json` holds placeholder transcripts. Real ones for your clips go in `models/voice/refs/refs.json` (git-ignored): voice licences often forbid sharing them.
- GSV: use the sync `infer_stream` and close it to cancel; the async version keeps generating.

## Avatar
- `web/avatar.js` renders `models/avatar/sora.vrm` (VRM 0.x or 1.0) and is imported only while `avatar_vrm` is on. `dispose()` must free the WebGL context.
- Motion is procedural and lives in `web/motion.js`, which must not import Three.js so Node can test it. Optional `models/avatar/anims/<emotion or idle>.vrma` clips take over the bones they animate.
- In voiced turns every `avatar_action` and `subtitle_chunk` goes through the TTS queue and reaches the browser, marked `timed`, just before the audio it belongs to; `Player.whenHeard` runs it when that audio is heard. Never send one straight to the client: text runs seconds ahead of speech.
- Libraries are vendored unmodified in `web/vendor/`. The page loads nothing from the internet.
- Avatar files are served by known name only, never by a path from the client.

## Screen vision
- `look_at_screen` is offered only when the message matches `ASKED`, so the model cannot look uninvited. Keep that gate.
- Captures stay in memory: one JPEG, sent to the brain for that turn, never stored or replayed.
- Live tests must fake `PIL.ImageGrab.grab`; do not capture the real screen.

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
`claw_engineer`, JS crawler.
