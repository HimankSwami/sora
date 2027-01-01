"""Local primary brain: streaming client for Ollama /api/chat."""
import asyncio
import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from sora.kernel.types import BackendError, BaseLLMBackend, Device, LLMDelta

log = logging.getLogger(__name__)


class BrainOllama(BaseLLMBackend):
    name = "brain_ollama"
    device = Device.GPU
    est_vram_mb = 3950
    exclusive_group = "local_brain"

    def __init__(self, settings: Dict[str, Any], tools: Any = None, max_iterations: int = 4,
                 transport: Optional[httpx.AsyncBaseTransport] = None):
        super().__init__(settings, tools, max_iterations)
        self.est_vram_mb = settings.get("est_vram_mb", self.est_vram_mb)
        self._transport = transport
        self._client: Optional[httpx.AsyncClient] = None
        self._preload: Optional[asyncio.Task] = None

    async def load(self) -> None:
        self._client = httpx.AsyncClient(base_url=self.settings["base_url"], transport=self._transport,
                                         timeout=httpx.Timeout(None, connect=5))
        if self.settings.get("preload"):
            self._preload = asyncio.create_task(self._warm())

    async def _warm(self) -> None:
        """Load weights ahead of the first turn, with the same num_ctx so nothing reloads later."""
        try:
            r = await self._client.post("/api/chat", json={
                "model": self.settings["model"], "messages": [], "keep_alive": self.settings["keep_alive"],
                "options": {"num_ctx": self.settings["num_ctx"]}})
            if r.status_code != 200:
                log.warning("Ollama preload: HTTP %s %s", r.status_code, r.text[:200])
        except httpx.HTTPError as exc:
            log.warning("Ollama preload skipped: %r", exc)

    async def unload(self) -> None:
        if self._preload:
            self._preload.cancel()
            await asyncio.gather(self._preload, return_exceptions=True)
        if self._client:
            try:  # keep_alive -1 would otherwise hold the weights in VRAM
                await self._client.post("/api/chat", timeout=5, json={
                    "model": self.settings["model"], "messages": [], "keep_alive": 0})
            except httpx.HTTPError as exc:
                log.info("Ollama eviction skipped: %r", exc)
            await self._client.aclose()
        self._client = self._preload = None

    async def supports_vision(self) -> bool:
        if not self._client:
            return False
        try:
            r = await self._client.post("/api/show", json={"model": self.settings["model"]}, timeout=5)
            return r.status_code == 200 and "vision" in r.json().get("capabilities", [])
        except httpx.HTTPError:
            return False

    @staticmethod
    def _wire(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for m in messages:
            m = {k: v for k, v in m.items() if k != "tool_call_id"}
            if m.get("tool_calls"):
                m["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                   for c in m["tool_calls"]]
            out.append(m)
        return out

    async def stream_chat(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                          think: bool, sampling: Dict[str, float]) -> AsyncIterator[LLMDelta]:
        body: Dict[str, Any] = {
            "model": self.settings["model"], "messages": self._wire(messages), "stream": True, "think": think,
            "keep_alive": self.settings["keep_alive"],
            "options": {"num_ctx": self.settings["num_ctx"], **sampling},
        }
        if tools:
            body["tools"] = tools
        try:
            async with self._client.stream("POST", "/api/chat", json=body) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")[:300]
                    raise BackendError(f"Ollama returned HTTP {response.status_code}: {detail}")
                calls = 0
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise BackendError(f"Ollama error: {data['error']}")
                    msg, delta = data.get("message", {}), LLMDelta()
                    delta.text, delta.thinking = msg.get("content") or "", msg.get("thinking") or ""
                    for call in msg.get("tool_calls") or []:
                        fn = call["function"]
                        delta.tool_calls.append({"id": call.get("id") or f"call_{calls}", "name": fn["name"],
                                                 "arguments": fn.get("arguments") or {}})
                        calls += 1
                    if data.get("done"):
                        delta.stats = {"tokens": data.get("eval_count", 0),
                                       "seconds": data.get("eval_duration", 0) / 1e9}
                    yield delta
        except httpx.HTTPError as exc:
            raise BackendError(f"Cannot reach Ollama at {self.settings['base_url']} ({exc!r}). "
                               "Check: systemctl status ollama") from exc
