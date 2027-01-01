"""Fetch the speech-to-text models into models/stt/. Existing files are kept."""
import shutil
import sys
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "models" / "stt"
# The 2024-07-17 export keeps punctuation; the 2025-09-09 one drops it.
SENSEVOICE = "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/"
FILES = {
    "model.int8.onnx": SENSEVOICE + "model.int8.onnx",
    "tokens.txt": SENSEVOICE + "tokens.txt",
    "silero_vad.onnx": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
}


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = DEST / name
        if target.exists():
            print(f"{name}: already present")
            continue
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.rename(target)
        print(f"{name}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
