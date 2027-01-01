"""Fetch model files. Existing files are kept.

  python scripts/download_models.py           speech-to-text models into models/stt/
  python scripts/download_models.py avatar    a VRoid sample girl into models/avatar/sora.vrm
"""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
# The 2024-07-17 export keeps punctuation; the 2025-09-09 one drops it.
SENSEVOICE = "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/"
STT = {
    "model.int8.onnx": SENSEVOICE + "model.int8.onnx",
    "tokens.txt": SENSEVOICE + "tokens.txt",
    "silero_vad.onnx": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
}
# Official VRoid Studio sample by pixiv. Its own metadata allows use by everyone, commercial use included;
# terms: https://vroid.pixiv.help/hc/en-us/articles/4402394424089
AVATAR = "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/stable/AvatarSample_A.vrm"
AVATAR_SHA256 = "b86b0b8a66d48911431d6f920a5211a974226f83aa672eca3f3dfade58ac346e"


def fetch(url: str, target: Path, sha256: str = "") -> None:
    if target.exists():
        print(f"{target.name}: already present")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)
    if sha256 and hashlib.sha256(partial.read_bytes()).hexdigest() != sha256:
        partial.unlink()
        raise SystemExit(f"{target.name}: the download does not match the expected file; nothing was saved")
    partial.rename(target)
    print(f"{target.name}: {target.stat().st_size / 1e6:.1f} MB")


def stt() -> None:
    for name, url in STT.items():
        fetch(url, MODELS / "stt" / name)


def avatar() -> None:
    target = MODELS / "avatar" / "sora.vrm"
    others = [p for p in target.parent.glob("*.vrm") if p != target]
    if others and not target.exists():
        raise SystemExit(f"Found {others[0].name}. Rename it to sora.vrm to use it as the avatar.")
    fetch(AVATAR, target, AVATAR_SHA256)
    (target.parent / "anims").mkdir(exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", choices=["stt", "avatar"], default="stt")
    {"stt": stt, "avatar": avatar}[parser.parse_args().what]()
