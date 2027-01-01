# Make her yours

Restart Sora after changing any of these files.

## Her personality and your name

Edit `PERSONA` in [`sora/modules/persona.py`](../sora/modules/persona.py). It calls the user **Veer** and "he"; change both to suit you. The name also appears in the hint in [`sora/tools/screen_vision.py`](../sora/tools/screen_vision.py).

Keep the **Tools** section last. With it anywhere else, the small model tends to say "done" without doing anything. Run `pytest` afterwards: a test checks the order.

## Her voice

Change `voice` under `pocket_tts` in `config.yaml`. Built-in female voices, from highest to lowest pitch: `cosette` (bubbly), `azelma` (composed, the default), `jane`, `anna`, `fantine`, `eve`, `mary`, `vera`.

Then record the two filler lines again so they match:

```bash
conda run -n sora python scripts/export_voice_states.py cue
conda run -n sora python scripts/export_voice_states.py cue --name looking --text "Let me take a look."
```

### A voice per emotion

Pocket TTS can copy a voice from a short clip. This needs access to the gated [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) model: accept its terms, then run `hf auth login`. Use only voices you have permission to use.

```bash
conda run -n sora python scripts/export_voice_states.py pocket happy path/to/clip.wav
```

The file names Sora looks for are listed as `pocket_voice_state` in `emotions.json`.

### GPT-SoVITS voices

`tts_gsv_lite` runs GPT-SoVITS v2ProPlus voices on the GPU, in a separate process.

1. Convert your checkpoints: `conda run -n sora python scripts/export_voice_states.py gsv voice.ckpt voice.pth`
2. Put a 3 to 10 second clip for each emotion in `models/voice/refs/`. Only `neutral.wav` is required.
3. Write what each clip says in `models/voice/refs/refs.json`:
   ```json
   { "neutral": { "gsv_ref_text": "The exact words in the clip.", "gsv_ref_lang": "en" } }
   ```
4. In the Switchboard, turn off `tts_pocket_cpu`, then turn on `tts_gsv_lite`.

It is budgeted at 1300 MB of VRAM, which is tight next to the local model. Turn the avatar off first and watch `nvidia-smi`.

## Her body

Replace `models/avatar/sora.vrm` with any VRM model, for example one you make in [VRoid Studio](https://vroid.com/en/studio). VRM 0.x is tested; VRM 1.0 is supported but less tested.

To replace the built-in movement, add `.vrma` animations to `models/avatar/anims/`, named `idle.vrma` or after an emotion, such as `happy2.vrma`.

Expressions and their strength for each emotion are in `emotions.json`; gestures are in `web/motion.js`.

## Apps and websites she may open

Add them to `config.yaml` under `modules: desktop_actions:`

```yaml
    allowed_sites:
      wikipedia: "https://en.wikipedia.org/w/index.php?search={q}"
    allowed_apps:
      steam: ["steam"]
```

She can open nothing that is not on these lists.

## Other useful settings in `config.yaml`

| Setting | What it does |
|---|---|
| `system.vram_budget_mb` | Modules that would push the estimated total above this are refused |
| `rag.memory_distance_threshold` | Lower means fewer but more relevant memories |
| `voice.barge_in_debounce_ms` | How long you must speak to interrupt her |
| `modules.screen_vision.max_width` | Higher reads small text better, lower is faster |
| `modules.<name>` | Whether a module starts switched on |
