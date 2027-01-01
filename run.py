"""Entrypoint: python run.py"""
import logging

import uvicorn

from sora.config import load_config

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    system = load_config()["system"]
    uvicorn.run("sora.server.app:create_app", factory=True, host=system["host"], port=system["port"])
