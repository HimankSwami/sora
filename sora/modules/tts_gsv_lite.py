"""Expressive GPU speech. All CUDA work happens in a child process (tts_gsv_worker.py)."""
import asyncio
import json
import logging
import struct
import sys
import threading
from importlib.metadata import PackageNotFoundError, version
from typing import Any, AsyncIterator, Dict, List, Optional

from sora.config import ROOT, gpu_environment, resolve
from sora.kernel.types import BackendError, Device
from sora.modules.tts_base import TTSBase
from sora.modules.tts_gsv_worker import AUDIO, ERROR, FRAME, READY, check_version

log = logging.getLogger(__name__)
PRETRAINED = ("chinese-hubert-base", "g2p", "sv")  # GSV would silently download these if absent


class TTSGsvLite(TTSBase):
    name = "tts_gsv_lite"
    device = Device.GPU
    est_vram_mb = 1300
    worker_command: List[str] = [sys.executable, "-m", "sora.modules.tts_gsv_worker"]

    def __init__(self, settings: Dict[str, Any], emotions: Dict[str, Dict[str, Any]]):
        super().__init__()
        self.settings, self.emotions = settings, emotions
        self.process: Optional[asyncio.subprocess.Process] = None
        self._reader: Optional[asyncio.Task] = None
        self._jobs: Dict[int, asyncio.Queue] = {}
        self._next_job = 1

    def _worker_config(self) -> Dict[str, Any]:
        """Validate everything the worker needs, so problems are reported instead of crashing it."""
        try:
            check_version(version("gsv-tts-lite"))
        except (PackageNotFoundError, RuntimeError) as exc:
            raise BackendError(str(exc)) from exc
        paths = {k: resolve(self.settings[k]) for k in ("gpt_path", "sovits_path", "pretrained_dir")}
        refs = {name: {"audio": str(resolve(e["gsv_ref_audio"])), "text": e["gsv_ref_text"],
                       "lang": e["gsv_ref_lang"], "hot": e["gsv_hot_cache"]}
                for name, e in self.emotions.items() if "gsv_ref_audio" in e}
        needed = [paths["gpt_path"], paths["sovits_path"], *(paths["pretrained_dir"] / n for n in PRETRAINED),
                  resolve(self.emotions["neutral"]["gsv_ref_audio"])]
        missing = [str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p) for p in needed if not p.exists()]
        if missing:
            raise BackendError(f"missing {', '.join(missing)}. See scripts/export_voice_states.py --help")
        return {**{k: str(v) for k, v in paths.items()}, "emotions": refs}

    async def load(self) -> None:
        config = self._worker_config()
        self.process = await asyncio.create_subprocess_exec(
            *self.worker_command, cwd=ROOT, env=gpu_environment(),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        self._send(config)
        try:
            kind, _, payload = await asyncio.wait_for(self._frame(), self.settings["start_timeout_sec"])
        except asyncio.IncompleteReadError as exc:
            raise BackendError("the GSV worker exited during startup; see the server log") from exc
        except asyncio.TimeoutError as exc:
            raise BackendError("the GSV worker did not start in time") from exc
        if kind != READY:
            raise BackendError(f"GSV worker: {payload.decode(errors='replace')}")
        self._reader = asyncio.create_task(self._dispatch())

    async def unload(self) -> None:
        await super().unload()
        if self._reader:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
        if self.process:
            try:
                self._send({"op": "quit"})
            except (BrokenPipeError, ConnectionResetError, RuntimeError):
                pass
            try:
                await asyncio.wait_for(self.process.wait(), self.settings["worker_timeout_sec"])
            except asyncio.TimeoutError:
                log.warning("GSV worker ignored quit; killing it")
                self.process.kill()
                await self.process.wait()  # reap: no zombie, all VRAM returned
        self.process = self._reader = None
        self._jobs.clear()

    def _send(self, command: Dict[str, Any]) -> None:
        self.process.stdin.write(json.dumps(command).encode() + b"\n")

    async def _frame(self):
        kind, job, size = FRAME.unpack(await self.process.stdout.readexactly(FRAME.size))
        return kind, job, await self.process.stdout.readexactly(size)

    async def _dispatch(self) -> None:
        try:
            while True:
                kind, job, payload = await self._frame()
                if job in self._jobs:
                    self._jobs[job].put_nowait((kind, payload))
        except asyncio.IncompleteReadError:
            log.error("the GSV worker died; toggle tts_gsv_lite to restart it")
            for frames in self._jobs.values():
                frames.put_nowait((ERROR, b"worker died"))

    async def synthesize(self, text: str, emotion: str, stop: threading.Event) -> AsyncIterator[bytes]:
        if self.process.returncode is not None or self._reader.done():
            raise BackendError("the GSV worker is not running")
        job, self._next_job = self._next_job, self._next_job + 1
        frames = self._jobs[job] = asyncio.Queue()
        finished = False
        try:
            self._send({"op": "say", "id": job, "text": text, "emotion": emotion})
            while True:
                kind, payload = await frames.get()
                if kind == AUDIO:
                    (self.sample_rate,) = struct.unpack_from("<I", payload)
                    yield payload[4:]
                    continue
                finished = True
                if kind == ERROR:
                    raise BackendError(f"GSV worker: {payload.decode(errors='replace')}")
                return
        finally:
            self._jobs.pop(job, None)
            if not finished and self.process and self.process.returncode is None:
                self._send({"op": "stop", "id": job})
