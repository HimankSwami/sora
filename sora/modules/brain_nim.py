"""Cloud brain on NVIDIA NIM. Opt-in only: it sends the conversation off this machine."""
import os
from typing import Any, Dict

from sora.kernel.types import BackendError
from sora.modules.openai_compat import OpenAICompatBackend


class BrainNIM(OpenAICompatBackend):
    name = "brain_nim"
    extra_sampling = ()

    def __init__(self, settings: Dict[str, Any], *args: Any, **kwargs: Any):
        super().__init__(settings, *args, **kwargs)
        self.max_retries = settings["max_retries"]
        self.send_thinking = settings["supports_thinking"]

    def _headers(self) -> Dict[str, str]:
        env = self.settings["api_key_env"]
        key = os.environ.get(env, "").strip()
        if not key:
            raise BackendError(f"{env} is not set. Add it to .env and restart Sora.")
        return {"Authorization": f"Bearer {key}"}

    async def supports_vision(self) -> bool:
        return self.settings["supports_vision"]
