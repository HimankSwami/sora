"""CPU speech input: Silero VAD per connection, one shared SenseVoice recognizer."""
import asyncio
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sora.config import resolve
from sora.kernel.audio import from_pcm16
from sora.kernel.types import BackendError, BaseModule, Stage, TurnPacket

SAMPLE_RATE = 16000
WINDOW = 512                     # Silero's fixed frame: 32 ms
WINDOW_MS = WINDOW * 1000 // SAMPLE_RATE
MIN_PTT_SAMPLES = SAMPLE_RATE // 4
MARKER = re.compile(r"<\|([^|]*)\|>")
EMOTIONS = {"HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL", "DISGUSTED", "SURPRISED"}
EVENTS = {"SPEECH", "LAUGHTER", "BGM", "APPLAUSE", "CRY", "COUGH", "SNEEZE", "BREATH"}


@dataclass
class Transcript:
    text: str
    emotion: Optional[str] = None
    event: Optional[str] = None
    stt_ms: float = 0.0


def parse_markers(raw: str) -> Transcript:
    """Split SenseVoice's <|...|> markers from the words."""
    marks = [m.upper() for m in MARKER.findall(raw)]
    pick = lambda allowed: next((m.lower() for m in marks if m in allowed), None)
    return Transcript(" ".join(MARKER.sub(" ", raw).split()), pick(EMOTIONS), pick(EVENTS))


class BargeInGate:
    """Requires sustained speech before interrupting, so echoes and clicks do not."""

    def __init__(self, debounce_ms: int):
        self.debounce_ms = debounce_ms
        self.reset()

    def reset(self) -> None:
        self._busy_ms = self._idle_ms = 0
        self._overlapped = self.fired = False

    def update(self, speech: bool, busy: bool) -> bool:
        """Feed one VAD window. True exactly once, when the interruption should fire."""
        if not speech:
            self._busy_ms = 0
            return False
        if not busy:
            self._idle_ms += WINDOW_MS
            return False
        self._overlapped = True
        self._busy_ms += WINDOW_MS
        if self.fired or self._busy_ms < self.debounce_ms:
            return False
        self.fired = True
        return True

    def accept(self) -> bool:
        """Whether the finished segment is the user rather than Sora's own voice."""
        ok = self.fired or not self._overlapped or self._idle_ms >= self.debounce_ms
        self.reset()
        return ok


class VoiceSession:
    """Microphone state of one client."""

    def __init__(self, stt: "SttSenseVoice", mode: str):
        self.stt = stt
        self.vad = stt.make_vad()
        self.gate = BargeInGate(stt.voice["barge_in_debounce_ms"])
        self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._pending = np.zeros(0, dtype=np.float32)
        self._ptt: Optional[List[np.ndarray]] = None
        self.vad.reset()
        self.gate.reset()

    async def feed(self, pcm: bytes, busy: bool) -> List[Tuple[str, Optional[Transcript]]]:
        """Consume mic audio. Returns ("barge_in", None) and ("utterance", Transcript) events."""
        samples = from_pcm16(pcm)
        if self.mode == "push_to_talk":
            if self._ptt is not None and sum(map(len, self._ptt)) < self.stt.settings["max_speech_sec"] * SAMPLE_RATE:
                self._ptt.append(samples)
            return []
        events: List[Tuple[str, Optional[Transcript]]] = []
        self._pending = np.concatenate([self._pending, samples])
        while len(self._pending) >= WINDOW:
            window, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            self.vad.accept_waveform(window)
            if self.gate.update(self.vad.is_speech_detected(), busy):
                events.append(("barge_in", None))
                busy = False
            while not self.vad.empty():
                segment = np.array(self.vad.front.samples, dtype=np.float32)
                self.vad.pop()
                if self.gate.accept():
                    await self._transcribe(segment, events)
        return events

    def ptt_start(self) -> None:
        self._ptt = []

    async def ptt_stop(self) -> List[Tuple[str, Optional[Transcript]]]:
        chunks, self._ptt = self._ptt, None
        events: List[Tuple[str, Optional[Transcript]]] = []
        if chunks and sum(map(len, chunks)) >= MIN_PTT_SAMPLES:
            await self._transcribe(np.concatenate(chunks), events)
        return events

    async def _transcribe(self, samples: np.ndarray, events: list) -> None:
        transcript = await self.stt.transcribe(samples)
        if re.search(r"\w", transcript.text):
            events.append(("utterance", transcript))


class SttSenseVoice(BaseModule):
    name = "stt_sensevoice"
    stage = Stage.PERCEPTION
    est_ram_mb = 256

    def __init__(self, settings: Dict[str, Any], voice: Dict[str, Any]):
        self.settings, self.voice = settings, voice
        self._recognizer: Any = None
        self._executor: Optional[ThreadPoolExecutor] = None

    def _open(self) -> Any:
        import sherpa_onnx
        folder = resolve(self.settings["model_dir"])
        missing = [n for n in ("model.int8.onnx", "tokens.txt", "silero_vad.onnx") if not (folder / n).is_file()]
        if missing:
            raise BackendError(f"missing {', '.join(missing)} in {folder}. Run: python scripts/download_models.py")
        return sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(folder / "model.int8.onnx"), tokens=str(folder / "tokens.txt"), provider="cpu",
            num_threads=self.settings["num_threads"], language=self.settings["language"],
            use_itn=True)  # keeps the punctuation the clause splitter relies on

    async def load(self) -> None:
        self._executor = ThreadPoolExecutor(1, "stt")
        self._recognizer = await asyncio.get_running_loop().run_in_executor(self._executor, self._open)

    async def unload(self) -> None:
        if self._executor:
            self._executor.shutdown(wait=False, cancel_futures=True)
        self._recognizer = self._executor = None

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        return packet  # audio is transcribed before a turn exists; see VoiceSession

    def make_vad(self) -> Any:
        import sherpa_onnx
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(resolve(self.settings["model_dir"]) / "silero_vad.onnx")
        config.silero_vad.threshold = self.settings["vad_threshold"]
        config.silero_vad.min_silence_duration = self.settings["min_silence_sec"]
        config.silero_vad.min_speech_duration = self.settings["min_speech_sec"]
        config.silero_vad.max_speech_duration = self.settings["max_speech_sec"]
        config.silero_vad.window_size = WINDOW
        config.sample_rate = SAMPLE_RATE
        return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=self.settings["max_speech_sec"] + 10)

    def session(self, mode: str) -> VoiceSession:
        return VoiceSession(self, mode)

    def _decode(self, samples: np.ndarray) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._recognizer.decode_stream(stream)
        r = stream.result
        return f"{r.emotion}{r.event}{r.text}"

    async def transcribe(self, samples: np.ndarray) -> Transcript:
        start = time.perf_counter()
        raw = await asyncio.get_running_loop().run_in_executor(self._executor, self._decode, samples)
        transcript = parse_markers(raw)
        transcript.stt_ms = round((time.perf_counter() - start) * 1000, 1)
        return transcript
