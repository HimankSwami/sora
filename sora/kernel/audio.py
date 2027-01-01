"""In-memory PCM helpers: the binary frame format, sample conversion and the playback clock."""
import struct
import time
import wave
from functools import lru_cache
from typing import Any, Optional, Tuple

import numpy as np

HEADER = struct.Struct("<II")  # turn_id, sample_rate


def pack_frame(turn_id: int, sample_rate: int, pcm: bytes) -> bytes:
    return HEADER.pack(turn_id, sample_rate) + pcm


def unpack_frame(frame: bytes) -> Tuple[int, int, bytes]:
    turn_id, sample_rate = HEADER.unpack_from(frame)
    return turn_id, sample_rate, frame[HEADER.size:]


def to_pcm16(samples: Any) -> bytes:
    """Float samples in [-1, 1] to mono little-endian Int16."""
    return (np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1, 1) * 32767).astype("<i2").tobytes()


def from_pcm16(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768


def pcm_seconds(pcm: bytes, sample_rate: int) -> float:
    return len(pcm) / 2 / sample_rate


@lru_cache(maxsize=8)
def load_wav(path: str) -> Tuple[int, bytes]:
    """Sample rate and PCM of a mono Int16 file, read once."""
    with wave.open(path, "rb") as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise ValueError(f"{path} must be mono 16-bit PCM")
        return f.getframerate(), f.readframes(f.getnframes())


class PlaybackClock:
    """Mirrors the browser's audio queue, so the server knows what has been heard."""

    def __init__(self) -> None:
        self.end = 0.0

    def schedule(self, seconds: float, now: Optional[float] = None) -> float:
        """Queue audio and return its start time. Gaps between chunks do not accumulate."""
        now = time.perf_counter() if now is None else now
        start = max(now, self.end)
        self.end = start + seconds
        return start

    def remaining(self, now: Optional[float] = None) -> float:
        return max(0.0, self.end - (time.perf_counter() if now is None else now))
