# Setup guide

From a fresh Linux install to a talking Sora. Plan for about 15 GB of free disk space: the GPU build of PyTorch and the language model are the big parts.

## 1. Check your machine

| | Needed | Tested with |
|---|---|---|
| System | Linux with an **X11** session | Linux Mint 22.3, Cinnamon |
| GPU | NVIDIA, 6 GB VRAM | RTX 4050 Laptop, driver 595 |
| RAM | 16 GB | 16 GB |
| Browser | Firefox or Chrome | both |

```bash
echo $XDG_SESSION_TYPE   # must print: x11
nvidia-smi               # must show your GPU
```

If the first command prints `wayland`, log out and choose an X11 (or "Xorg") session on the login screen.

## 2. Install the system tools

```bash
sudo apt install git xdotool xclip wmctrl playerctl libnotify-bin pulseaudio-utils yt-dlp
```

You also need [Miniconda](https://docs.conda.io/en/latest/miniconda.html) and [Ollama](https://ollama.com/download).

If playing songs by name stops working, your `yt-dlp` is probably too old; get a newer one from [its project page](https://github.com/yt-dlp/yt-dlp).

## 3. Tune Ollama for 6 GB

These settings keep the model on the GPU and shrink its memory use.

```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf >/dev/null <<'EOF'
[Service]
Environment="OLLAMA_HOST=127.0.0.1:11434"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_KEEP_ALIVE=-1"
Environment="OLLAMA_GPU_OVERHEAD=314572800"
EOF
sudo systemctl daemon-reload && sudo systemctl restart ollama
ollama pull qwen3.5:4b
```

## 4. Install Sora

```bash
git clone https://github.com/HimankSwami/sora.git
cd sora
conda create -n sora python=3.12 -y
conda run -n sora pip install -r requirements.txt
```

The last step downloads several gigabytes. Prefer `conda run -n sora ...` as shown, or run `conda activate sora` once and drop the prefix.

## 5. Download the models

```bash
conda run -n sora python scripts/download_models.py          # speech recognition, 240 MB
conda run -n sora python scripts/download_models.py avatar   # 3D avatar, 15 MB
```

The voice and the document search model download by themselves the first time you start Sora.

## 6. Optional: API keys

```bash
cp .env.example .env
```

| Key | What it adds |
|---|---|
| `TAVILY_API_KEY` | Fast, reliable web search. Without it Sora uses free search engines, which are slower and sometimes fail. |
| `NVIDIA_API_KEY` | An optional cloud brain. It sends your conversation to NVIDIA, so it stays off until you turn it on. |

## 7. Start

```bash
conda run -n sora --no-capture-output python run.py
```

Open http://127.0.0.1:8000. The first start takes longer because of the downloads, and the first reply waits for the model to load. Stop Sora with `Ctrl+C`; this also frees the GPU.

**To talk:** click **Mic off** to turn the microphone on and allow access. Use **Hands-free**, or **Push to talk** and hold the spacebar outside the text box. Headphones help if she hears herself.

## Check that it works

```bash
conda run -n sora pytest -q                      # all tests should pass
conda run -n sora python tests/check_static.py   # security and wiring checks
```

## Troubleshooting

| Problem | Fix |
|---|---|
| A module is off with an orange message | The message says what is missing. Fix it, then switch the module on. |
| "Cannot reach Ollama" | `systemctl status ollama`, then `ollama list` to check the model is there. |
| "Connecting..." never ends | Check that the server is still running in its terminal. In Firefox, wait a minute or restart the browser after long outages. |
| No avatar | Run `python scripts/download_models.py avatar`, then switch on `avatar_vrm`. |
| A song opens but stays silent | Allow autoplay for that site from the icon in Firefox's address bar. |
| She interrupts herself | Use headphones, or raise `barge_in_debounce_ms` in `config.yaml`. |
| VRAM warning | Turn off the avatar, or close other programs that use the GPU. On laptops with two GPUs, `sudo prime-select on-demand` and a reboot moves the desktop to the other one. |
| Web search fails | Add a Tavily key. |

## Updating

```bash
git pull
conda run -n sora pip install -r requirements.txt
```

## Backing up

Git does not hold your chats, models or keys. Copy these yourself: `data/`, `knowledge/`, `models/` and `.env`.
