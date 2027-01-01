"""Loads config.yaml, emotions.json and .env."""
import json
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path = ROOT / "config.yaml") -> Dict[str, Any]:
    load_dotenv(ROOT / ".env")
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_emotions(path: str = "emotions.json") -> Dict[str, Dict[str, Any]]:
    return json.loads(resolve(path).read_text(encoding="utf-8"))


def resolve(path: str) -> Path:
    """Resolve a config path against the repo root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def module_enabled(config: Dict[str, Any], name: str) -> bool:
    entry = config["modules"].get(name, False)
    return bool(entry.get("enabled", False)) if isinstance(entry, dict) else bool(entry)
