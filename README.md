<div align="center">

<img src="docs/images/banner.png" alt="Sora, an AI companion running on your own laptop" width="100%">

<br><br>

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3f7386?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/Ollama-qwen3.5:4b-3f7386?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Linux](https://img.shields.io/badge/Linux-X11-3f7386?style=for-the-badge&logo=linuxmint&logoColor=white)](docs/SETUP.md)
[![VRAM](https://img.shields.io/badge/GPU-6_GB_is_enough-3f7386?style=for-the-badge&logo=nvidia&logoColor=white)](#fits-on-a-6-gb-laptop-gpu)
[![License: MIT](https://img.shields.io/badge/License-MIT-efdccd?style=for-the-badge)](LICENSE)

**[Quick start](#quick-start)** · **[What she can do](#what-she-can-do)** · **[How it works](#how-it-works)** · **[Make her yours](docs/CUSTOMIZE.md)** · **[Roadmap](#roadmap)**

</div>

---

Sora is a desktop companion with a voice, a face and a memory. The language model, speech recognition, voice and avatar all run on your own machine, and the whole thing fits on a laptop with a 6 GB GPU.

<div align="center">
<img src="docs/images/interface.png" alt="The Sora interface: chat on the left, the 3D avatar in the middle, live system stats and module switches on the right" width="100%">
<br>
<sub>A real conversation. She read the code from a demo screen and found the typo.</sub>
</div>

## What she can do

<table>
<tr>
<td width="420"><img src="docs/images/talking.gif" alt="Sora talking, with lip-sync and expressions" width="400"></td>
<td>

### Talk with you, out loud
Speak hands-free or hold a key. She answers in about a second, and you can interrupt her mid-sentence. She remembers only the part you actually heard.

### Show how she feels
Her lips follow the audio, and each expression arrives with the sentence it belongs to. She blinks, breathes and follows your mouse.

### See your screen, only when asked
Say "what's wrong with this code?" and she takes one look. The screenshot stays in memory and is never saved.

</td>
</tr>
</table>

| Ask her to... | Try saying |
|---|---|
| Play music | "Play blinding lights on YouTube Music" · "Skip this song" |
| Control the desktop | "Open the terminal" · "Snap Firefox to the left" · "Set volume to 40" |
| Look things up | "Search the web for news about robots" |
| Read your screen | "Read this error" · "Look at my code" |
| Use your documents | Upload PDF, Word, Markdown or code files, then ask about them |
| Remember you | "Remember that my exam is on the 14th" |
| Check the machine | "How much VRAM is in use?" |

### Eight moods

<div align="center">
<img src="docs/images/emotions.png" alt="Sora showing eight emotions: neutral, happy, curious, thinking, teasing, surprised, sad and annoyed" width="85%">
</div>

## Quick start

You need Linux with an X11 session, an NVIDIA GPU with 6 GB or more, [Ollama](https://ollama.com/download) and [Conda](https://docs.conda.io/en/latest/miniconda.html). The full guide, with GPU tuning and fixes for common problems, is in **[docs/SETUP.md](docs/SETUP.md)**.

```bash
# 1. Desktop helpers and the language model
sudo apt install xdotool xclip wmctrl playerctl libnotify-bin pulseaudio-utils yt-dlp
ollama pull qwen3.5:4b

# 2. Sora
git clone https://github.com/HimankSwami/sora.git && cd sora
conda create -n sora python=3.12 -y
conda run -n sora pip install -r requirements.txt

# 3. Speech models (240 MB) and the avatar (15 MB)
conda run -n sora python scripts/download_models.py
conda run -n sora python scripts/download_models.py avatar

# 4. Say hello
conda run -n sora --no-capture-output python run.py
```

Open **http://127.0.0.1:8000**, type something, and turn on the mic when you are ready to talk.

## How it works

```mermaid
flowchart LR
    You([You]) -->|speech| STT[SenseVoice + Silero VAD]
    You -->|text| CTX
    STT --> CTX[Context<br>history, memory, documents]
    CTX --> LLM[Brain<br>qwen3.5:4b in Ollama]
    LLM <-->|tool calls| TOOLS[Tools<br>web, desktop, screen, system]
    LLM --> PARSE[Clause parser<br>splits text, reads emotion tags]
    PARSE --> TTS[Pocket TTS]
    TTS -->|audio + expressions in sync| UI[Browser<br>chat and 3D avatar]
    UI --> You
    PARSE -.->|afterwards| MEM[(Chats and memories)]
    MEM -.-> CTX
```

Every box is a module you can switch on or off while she is running. The details are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

### Fits on a 6 GB laptop GPU

Measured on an RTX 4050 Laptop GPU with an i5-12500H and 16 GB of RAM:

| | Result |
|---|---|
| Language model and desktop | about 4.3 GB of VRAM |
| Avatar, in the browser | about 135 MB of VRAM at 29 fps |
| Speech recognition, voice, memory search | 0 MB of VRAM, all on the CPU |
| Reply speed | about 50 tokens per second |
| Sentence ready to audio | about 0.1 s |
| Message to first spoken word | 0.8 to 1.1 s |

### Private by design

- The server listens only on your own machine and refuses requests from other websites.
- Chats, memories and documents stay in local files. **Clear memory** wipes every chat and memory.
- She can press buttons only from a fixed list of apps and sites. There is no way for her to run shell commands.
- Two things go online: web searches and YouTube lookups, and everything you say if you choose the optional cloud brain.

## Roadmap

**Done**
- [x] Modular core with live switches, memory, document search and web search
- [x] Natural voice conversation with interruptions
- [x] 3D avatar with lip-sync, expressions and hair physics
- [x] On-demand screen reading
- [x] YouTube Music, media keys, windows and volume control

**Now: polish**
- [ ] Smoother, faster and more reliable versions of everything above
- [ ] More dependable tool use from the small 4B model
- [ ] More tools for Sora to use

**Later**
- [ ] A coding helper that can edit and test projects
- [ ] Reading JavaScript-heavy websites
- [ ] Her own custom 3D model and animations

## Known limits

- Built and tested on Linux Mint with X11. Wayland, Windows and macOS are not supported.
- The 4B model sometimes says it will do something without doing it. Asking again usually works.
- Web search is slow without a free [Tavily](https://tavily.com/) key.
- Voice replies are in English.

## Documentation

| | |
|---|---|
| [Setup guide](docs/SETUP.md) | Step by step, GPU tuning, troubleshooting |
| [Customize](docs/CUSTOMIZE.md) | Your name, her voice, avatar, apps and sites |
| [Architecture](docs/ARCHITECTURE.md) | Modules, data flow, API, adding a tool |
| [Changelog](CHANGELOG.md) | What changed in each batch |
| [AGENTS.md](AGENTS.md) | Rules for anyone, human or AI, changing the code |

## Credits and license

Sora's own code is released under the [MIT License](LICENSE). Models and libraries keep their own terms, listed in [THIRD_PARTY.md](THIRD_PARTY.md).

The avatar is **AvatarSample_A** by pixiv's VRoid Project. Built on the work of [Ollama](https://ollama.com/), [Qwen](https://github.com/QwenLM), [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [three-vrm](https://github.com/pixiv/three-vrm), [GSV-TTS-Lite](https://github.com/chinokikiss/GSV-TTS-Lite) and [ChromaDB](https://github.com/chroma-core/chroma).

<div align="center"><br>

**Made by [HimankSwami](https://github.com/HimankSwami)**

</div>
