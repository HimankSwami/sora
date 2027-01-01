"""Streaming client for OpenAI-compatible servers, shared by llama-server and NIM."""
import asyncio
import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx

from sora.kernel.types import BackendError, BaseLLMBackend, LLMDelta


def wire_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert normalized messages: multipart images, JSON-string tool arguments."""
    out = []
    for m in messages:
        if m.get("images"):
            parts = [{"type": "text", "text": m["content"]}]
            parts += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                      for b64 in m["images"]]
            out.append({"role": m["role"], "content": parts})
        elif m.get("tool_calls"):
            out.append({"role": "assistant", "content": m["content"], "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _arguments(raw: str) -> Any:
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return raw  # the tool registry answers non-objects with a structured error


class OpenAICompatBackend(BaseLLMBackend):
    max_retries = 0
    send_thinking = True
    extra_sampling = ("top_k",)   # non-standard parameters this server accepts

    def __init__(self, settings: Dict[str, Any], tools: Any = None, max_iterations: int = 4,
                 transport: Optional[httpx.AsyncBaseTransport] = None):
        super().__init__(settings, tools, max_iterations)
        self._transport = transport
        self._client: Optional[httpx.AsyncClient] = None

    def _headers(self) -> Dict[str, str]:
        return {}

    def unreachable_hint(self) -> str:
        return ""

    async def load(self) -> None:
        self._client = httpx.AsyncClient(base_url=self.settings["base_url"].rstrip("/") + "/",
                                         headers=self._headers(), transport=self._transport,
                                         timeout=httpx.Timeout(None, connect=5))

    async def unload(self) -> None:
        if self._client:
            await self._client.aclose()
        self._client = None

    async def stream_chat(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
                          think: bool, sampling: Dict[str, float]) -> AsyncIterator[LLMDelta]:
        body: Dict[str, Any] = {
            "model": self.settings["model"], "messages": wire_messages(messages), "stream": True,
            "stream_options": {"include_usage": True},
            **{k: v for k, v in sampling.items() if k != "top_k" or k in self.extra_sampling},
        }
        if tools:
            body["tools"] = tools
        if self.send_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": think}
        try:
            for attempt in range(self.max_retries + 1):
                async with self._client.stream("POST", "chat/completions", json=body) as response:
                    if response.status_code == 429 and attempt < self.max_retries:
                        pass
                    elif response.status_code != 200:
                        detail = (await response.aread()).decode(errors="replace")[:300]
                        raise BackendError(f"{self.name} returned HTTP {response.status_code}: {detail}")
                    else:
                        async for delta in self._parse(response):
                            yield delta
                        return
                await asyncio.sleep(2 ** attempt * 0.5)
        except httpx.HTTPError as exc:
            raise BackendError(f"Cannot reach {self.name} at {self.settings['base_url']} ({exc!r}). "
                               f"{self.unreachable_hint()}".rstrip()) from exc

    @staticmethod
    async def _parse(response: httpx.Response) -> AsyncIterator[LLMDelta]:
        calls: Dict[int, Dict[str, str]] = {}
        first = None
        stats: Dict[str, float] = {}
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            data = json.loads(payload)
            if data.get("error"):
                raise BackendError(f"Backend error: {data['error']}")
            first = first or time.perf_counter()
            for choice in data.get("choices") or []:
                d = choice.get("delta") or {}
                for c in d.get("tool_calls") or []:
                    slot = calls.setdefault(c.get("index", 0), {"id": "", "name": "", "arguments": ""})
                    fn = c.get("function") or {}
                    slot["id"] = c.get("id") or slot["id"]
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                if d.get("content") or d.get("reasoning_content"):
                    yield LLMDelta(text=d.get("content") or "", thinking=d.get("reasoning_content") or "")
            if data.get("usage"):
                stats = {"tokens": data["usage"].get("completion_tokens", 0),
                         "seconds": time.perf_counter() - first}
            if data.get("timings"):  # llama-server
                t = data["timings"]
                stats = {"tokens": t.get("predicted_n", 0), "seconds": t.get("predicted_ms", 0) / 1000,
                         "cache_n": t.get("cache_n", 0)}
        yield LLMDelta(stats=stats, tool_calls=[
            {"id": c["id"] or f"call_{i}", "name": c["name"], "arguments": _arguments(c["arguments"])}
            for i, c in sorted(calls.items())])
