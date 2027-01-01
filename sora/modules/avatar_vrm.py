"""3D avatar. Rendering happens in the browser (web/avatar.js); this module serves its files."""
from pathlib import Path
from typing import Any, Dict, Iterable

from sora.kernel.types import BackendError, BaseModule, Device, Stage, TurnPacket


class AvatarVRM(BaseModule):
    name = "avatar_vrm"
    stage = Stage.OUTPUT
    device = Device.GPU      # the browser's WebGL context; no VRAM is held by the server

    def __init__(self, folder: Path, emotions: Iterable[str]):
        self.model = Path(folder) / "sora.vrm"
        self.anims = Path(folder) / "anims"
        self.names = ("idle", *emotions)

    async def load(self) -> None:
        if not self.model.is_file():
            raise BackendError("no avatar at models/avatar/sora.vrm. Run: python scripts/download_models.py avatar")

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        return packet  # driven by avatar_action events and reply audio

    def animations(self) -> Dict[str, Path]:
        """Optional .vrma files named after an emotion, or idle."""
        return {n: p for n in self.names if (p := self.anims / f"{n}.vrma").is_file()}

    def info(self) -> Dict[str, Any]:
        # The timestamps make browsers fetch a replaced file.
        url = lambda path, route: f"{route}?v={path.stat().st_mtime_ns}"
        return {"model": url(self.model, "/api/avatar/model"),
                "animations": {n: url(p, f"/api/avatar/anims/{n}") for n, p in self.animations().items()}}
