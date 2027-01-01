"""Loads config.yaml, emotions.json and .env."""
import json
import os
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

# Hide the GPU from this process before torch can be imported: only the LLM server and the GSV
# child process may hold VRAM. NVML ignores this variable, so telemetry still sees the card.
_ORIGINAL_CUDA = os.environ.get("CUDA_VISIBLE_DEVICES")
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def gpu_environment() -> Dict[str, str]:
    """Environment for the one child process that is allowed to use the GPU."""
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    if _ORIGINAL_CUDA is not None:
        env["CUDA_VISIBLE_DEVICES"] = _ORIGINAL_CUDA
    return env


def load_config() -> Dict[str, Any]:
    """Read config.yaml, or the file named by SORA_CONFIG."""
    load_dotenv(ROOT / ".env")
    return yaml.safe_load(resolve(os.environ.get("SORA_CONFIG", "config.yaml")).read_text(encoding="utf-8"))


def load_emotions(path: str = "emotions.json") -> Dict[str, Dict[str, Any]]:
    return json.loads(resolve(path).read_text(encoding="utf-8"))


def resolve(path: str) -> Path:
    """Resolve a config path against the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def module_enabled(config: Dict[str, Any], name: str) -> bool:
    entry = config["modules"].get(name, False)
    return bool(entry.get("enabled", False)) if isinstance(entry, dict) else bool(entry)
