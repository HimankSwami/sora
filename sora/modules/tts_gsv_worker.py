"""GSV-TTS child process: the only code in Sora allowed to use CUDA.

Runs as `python -m sora.modules.tts_gsv_worker`. Commands arrive on stdin as JSON lines;
replies leave on a private copy of stdout as frames: kind (1 byte), id, payload length, payload.
Ending the process returns all GPU memory, including PyTorch's own CUDA context.
"""
import json
import os
import queue
import struct
import sys
import threading
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Tuple

FRAME = struct.Struct("<cII")
READY, AUDIO, DONE, ERROR = b"R", b"A", b"D", b"E"
MIN_VERSION = (0, 4, 8)   # older releases unpickle untrusted checkpoints
CLIP_SECONDS = (3, 10)


def check_version(found: str) -> None:
    parts = tuple(int("".join(c for c in p if c.isdigit()) or 0) for p in found.split(".")[:3])
    if parts < MIN_VERSION:
        raise RuntimeError(f"gsv-tts-lite {found} is unsafe; install >= {'.'.join(map(str, MIN_VERSION))}")


class GsvEngine:
    def __init__(self, config: Dict[str, Any]):
        check_version(version("gsv-tts-lite"))
        sys.modules["sounddevice"] = None  # GSV would otherwise open the host's audio output
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to the GSV worker")
        from gsv_tts import TTS
        self.emotions = config["emotions"]
        self.tts = TTS(models_dir=config["pretrained_dir"], device="cuda", gpt_cache=[(1, 512), (1, 1024)])
        self.tts.load_gpt_model(config["gpt_path"])
        self.tts.load_sovits_model(config["sovits_path"])
        for name, ref in self.emotions.items():
            if ref["hot"]:
                self._cache(name)
        if not self._cache("neutral"):
            raise RuntimeError("the neutral reference clip is unusable; it must be 3 to 10 seconds long")

    def _cache(self, emotion: str) -> bool:
        """Cache a reference clip once. Returns False if it cannot be used."""
        ref = self.emotions.get(emotion)
        if not ref or not Path(ref["audio"]).is_file():
            return False
        if ref["audio"] in self.tts.prompt_audio_cache:
            return True
        import soundfile
        seconds = soundfile.info(ref["audio"]).duration
        if not CLIP_SECONDS[0] <= seconds <= CLIP_SECONDS[1]:
            print(f"reference for {emotion} is {seconds:.1f}s; it must be 3 to 10 seconds", file=sys.stderr)
            return False
        self.tts.cache_prompt_audio([ref["audio"]], [ref["text"]], prompt_language=ref["lang"])
        self.tts.cache_spk_audio(ref["audio"])
        return ref["audio"] in self.tts.prompt_audio_cache  # GSV can skip a clip without raising

    def stream(self, text: str, emotion: str) -> Iterator[Tuple[int, bytes]]:
        import numpy as np
        if not self._cache(emotion):
            emotion = "neutral"
        ref = self.emotions[emotion]
        for clip in self.tts.infer_stream(ref["audio"], ref["audio"], ref["text"], text,
                                          prompt_language=ref["lang"], debug=False):
            pcm = (np.clip(clip.audio_data, -1, 1) * 32767).astype("<i2").tobytes()
            yield clip.samplerate, pcm


def main(make_engine: Callable[[Dict[str, Any]], Any] = GsvEngine) -> None:
    # Before any heavy import: keep the real stdout for frames and send stray prints to stderr.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(kind: bytes, job: int = 0, payload: bytes = b"") -> None:
        out.write(FRAME.pack(kind, job, len(payload)) + payload)
        out.flush()

    jobs: "queue.Queue[Any]" = queue.Queue()
    stopped = set()

    def read_commands() -> None:
        for line in sys.stdin.buffer:
            command = json.loads(line)
            if command["op"] == "stop":
                stopped.add(command["id"])
            elif command["op"] == "quit":
                break
            else:
                jobs.put(command)
        os._exit(0)  # asked to quit, or the server died: leave at once, even mid-sentence

    config = json.loads(sys.stdin.buffer.readline())
    threading.Thread(target=read_commands, daemon=True).start()
    try:
        engine = make_engine(config)
    except Exception as exc:
        send(ERROR, 0, str(exc).encode())
        os._exit(1)  # a normal exit would fight the reader thread for stdin
    send(READY)
    while True:
        job = jobs.get()
        try:
            # infer_stream (not its async twin) because closing this generator really stops the GPU work.
            stream = engine.stream(job["text"], job["emotion"])
            try:
                if job["id"] not in stopped:
                    for rate, pcm in stream:
                        if job["id"] in stopped:
                            break
                        send(AUDIO, job["id"], struct.pack("<I", rate) + pcm)
            finally:
                stream.close()
            send(DONE, job["id"])
        except Exception as exc:
            send(ERROR, job["id"], str(exc).encode())
        stopped.discard(job["id"])


if __name__ == "__main__":
    main()
