"""Prepare voice files for Sora. Runs on the CPU and never needs the server.

Pocket TTS emotion states (clips of your own need access to the gated kyutai/pocket-tts
model: accept its licence on Hugging Face, then run `hf auth login`):
  python scripts/export_voice_states.py pocket happy models/voice/refs/happy.wav

GPT-SoVITS v2ProPlus checkpoints to safetensors folders (the first run downloads GSV's
pretrained helper models into models/voice/gsv/pretrained):
  python scripts/export_voice_states.py gsv my_voice.ckpt my_voice.pth

The filler cues played while slow tools run:
  python scripts/export_voice_states.py cue
  python scripts/export_voice_states.py cue --name looking --text "Let me take a look."
"""
import argparse
import os
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
VOICES = ROOT / "models" / "voice"


def pocket(name: str, clip: str) -> None:
    from pocket_tts import TTSModel, export_model_state
    target = VOICES / "pocket" / f"{name}.safetensors"
    target.parent.mkdir(parents=True, exist_ok=True)
    source = Path(clip) if Path(clip).exists() else clip  # a file, or a built-in voice such as "alba"
    export_model_state(TTSModel.load_model().get_state_for_audio_prompt(source), target)
    print(target)


def gsv(gpt: str, sovits: str) -> None:
    from gsv_tts import TTS
    tts = TTS(models_dir=str(VOICES / "gsv" / "pretrained"), device="cpu")
    for source, name in ((gpt, "gpt"), (sovits, "sovits")):
        tts.to_safetensors(source, str(VOICES / "gsv" / name))
        print(VOICES / "gsv" / name)


def cue(text: str, name: str) -> None:
    from pocket_tts import TTSModel
    from sora.config import load_config
    from sora.kernel.audio import to_pcm16
    settings = load_config()["pocket_tts"]
    model = TTSModel.load_model(language=settings["language"])
    audio = model.generate_audio(model.get_state_for_audio_prompt(settings["voice"]), text)
    target = ROOT / "assets" / "cues" / f"{name}.wav"
    with wave.open(str(target), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(model.sample_rate)
        f.writeframes(to_pcm16(audio.numpy()))
    print(target, f"{audio.shape[-1] / model.sample_rate:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pocket", help="export one emotion state")
    p.add_argument("name", help="file name used in emotions.json, e.g. happy")
    p.add_argument("clip", help="reference audio file or built-in voice name")
    p = commands.add_parser("gsv", help="convert GPT (.ckpt) and SoVITS (.pth) checkpoints")
    p.add_argument("gpt")
    p.add_argument("sovits")
    p = commands.add_parser("cue", help="generate a filler in assets/cues/")
    p.add_argument("--name", default="checking", choices=["checking", "looking"])
    p.add_argument("--text", default="Let me check that for you.")
    args = vars(parser.parse_args())
    globals()[args.pop("command")](**args)
