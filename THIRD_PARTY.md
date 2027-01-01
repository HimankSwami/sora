# Third-party software and models

The MIT License in this repository covers Sora's own code. Everything below keeps its own terms.

## Included in this repository

| What | Where | License |
|---|---|---|
| three.js 0.188 | `web/vendor/three` | MIT |
| @pixiv/three-vrm 3.7 | `web/vendor/three-vrm` | MIT |
| @pixiv/three-vrm-animation 3.7 | `web/vendor/three-vrm-animation` | MIT |
| Filler cues, made with Kyutai Pocket TTS | `assets/cues` | model and voices: CC BY 4.0 |
| Pictures of AvatarSample_A by VRoid Project (pixiv) | `docs/images` | [VRoid sample terms](https://vroid.pixiv.help/hc/en-us/articles/4402394424089) |

## Downloaded when you set Sora up

| What | License |
|---|---|
| Qwen3.5 4B, through Ollama | Apache 2.0 |
| Kyutai Pocket TTS model and voices | CC BY 4.0 |
| BAAI bge-small-en-v1.5 | MIT |
| SenseVoice Small, sherpa-onnx export | see the [model page](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17) |
| Silero VAD | see the [project page](https://github.com/snakers4/silero-vad) |
| AvatarSample_A by VRoid Project | see the terms linked above |

## Python packages worth knowing about

Most dependencies in `requirements.txt` use MIT, BSD or Apache licenses. One does not:

- **PyMuPDF** (reads PDF files) is licensed under the **GNU AGPL 3.0**, or commercially by Artifex. Running Sora for yourself is fine. If you distribute Sora together with PyMuPDF, or offer it to others over a network, the AGPL's terms apply to that combination. To avoid it, remove `pymupdf` from `requirements.txt`; only PDF uploads stop working.

## Your own voice models

Voices you add for GSV-TTS are not part of Sora. Check their license before sharing anything made from them: some forbid passing on the recordings **and their transcripts**. That is why transcripts belong in `models/voice/refs/refs.json`, which git ignores.
