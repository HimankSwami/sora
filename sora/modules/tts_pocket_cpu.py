"""Zero-VRAM speech: Kyutai Pocket TTS on the CPU."""
import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Dict, Optional

from sora.config import resolve
from sora.kernel.audio import to_pcm16
from sora.modules.tts_base import TTSBase

log = logging.getLogger(__name__)


class TTSPocketCPU(TTSBase):
    name = "tts_pocket_cpu"
    est_ram_mb = 1200

    def __init__(self, settings: Dict[str, Any], emotions: Dict[str, Dict[str, Any]]):
        super().__init__()
        self.settings, self.emotions = settings, emotions
        self.est_ram_mb = settings.get("est_ram_mb", self.est_ram_mb)
        self._model: Any = None
        self._states: Dict[str, Any] = {}
        # The model is not thread-safe: every call goes through this one thread.
        self._executor: Optional[ThreadPoolExecutor] = None

    def _open(self) -> None:
        # The server hides the GPU before this import (sora/config.py), so torch stays on the CPU.
        from pocket_tts import TTSModel
        logging.getLogger("pocket_tts").setLevel(logging.WARNING)
        self._model = TTSModel.load_model(language=self.settings["language"])
        self.sample_rate = self._model.sample_rate
        default = self._model.get_state_for_audio_prompt(self.settings["voice"])
        for emotion, entry in self.emotions.items():
            path = resolve(entry.get("pocket_voice_state", ""))
            self._states[emotion] = default
            if path.is_file():
                try:
                    self._states[emotion] = self._model.get_state_for_audio_prompt(path)
                except Exception as exc:
                    log.warning("voice state %s ignored: %s", path.name, exc)
        for _ in self._model.generate_audio_stream(default, "Hello.", copy_state=True):
            pass  # warm-up: the first real clause should not pay for lazy initialization

    async def load(self) -> None:
        self._executor = ThreadPoolExecutor(1, "pocket-tts")
        await asyncio.get_running_loop().run_in_executor(self._executor, self._open)

    async def unload(self) -> None:
        await super().unload()
        if self._executor:
            # Stopped clauses end within a frame; wait so the model is idle before it is dropped.
            await asyncio.to_thread(self._executor.shutdown, True, cancel_futures=True)
        self._model = self._executor = None
        self._states.clear()

    async def synthesize(self, text: str, emotion: str, stop: threading.Event) -> AsyncIterator[bytes]:
        loop, chunks = asyncio.get_running_loop(), asyncio.Queue()
        state = self._states.get(emotion) or self._states["neutral"]

        def work() -> None:
            try:
                if not stop.is_set():
                    for chunk in self._model.generate_audio_stream(state, text, copy_state=True, stop=stop):
                        loop.call_soon_threadsafe(chunks.put_nowait, to_pcm16(chunk.numpy()))
                loop.call_soon_threadsafe(chunks.put_nowait, None)
            except Exception as exc:
                loop.call_soon_threadsafe(chunks.put_nowait, exc)

        self._executor.submit(work)
        while (item := await chunks.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item
