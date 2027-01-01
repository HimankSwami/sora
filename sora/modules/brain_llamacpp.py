"""Local brain via llama-server, which can keep the vision projector in system RAM."""
import logging
from typing import Any, Dict
from urllib.parse import urlsplit

import httpx

from sora.kernel.types import Device, TurnPacket
from sora.modules.openai_compat import OpenAICompatBackend

log = logging.getLogger(__name__)


def server_command(settings: Dict[str, Any]) -> str:
    """The llama-server command that matches config.yaml."""
    port = urlsplit(settings["base_url"]).port
    return " ".join([
        "llama-server -m <model.gguf> --mmproj <mmproj.gguf>",
        *([] if settings["mmproj_offload"] else ["--no-mmproj-offload"]),   # vision projector stays in RAM
        f"--image-max-tokens {settings['image_max_tokens']} --reasoning-format {settings['reasoning_format']}",
        f"-ngl 99 -c {settings['num_ctx']} -fa on -ctk q8_0 -ctv q8_0 --jinja --host 127.0.0.1 --port {port}"])


class BrainLlamaCpp(OpenAICompatBackend):
    name = "brain_llamacpp"
    device = Device.GPU
    est_vram_mb = 3900
    est_ram_mb = 700
    exclusive_group = "local_brain"

    async def supports_vision(self) -> bool:
        if not self._client:
            return False
        try:  # /props sits at the server root, not under /v1
            r = await self._client.get(self._client.base_url.join("/props"), timeout=5)
            return r.status_code == 200 and bool(r.json().get("modalities", {}).get("vision"))
        except httpx.HTTPError:
            return False

    def unreachable_hint(self) -> str:
        return f"Start it with: {server_command(self.settings)}"

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        await super().execute(packet)
        log.info("prompt tokens reused from KV cache: %s", packet.timings.get("cache_n", "n/a"))
        return packet
