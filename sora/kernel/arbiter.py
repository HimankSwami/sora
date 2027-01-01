"""Hardware and host gating for module activation."""
import logging
import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Set

import psutil

from sora.kernel.types import BaseModule

log = logging.getLogger(__name__)
MB = 1024 * 1024
CONFLICT_HINTS = {
    "local_brain": ["Use brain_nim (0 MB VRAM)"],
    "tts": ["tts_pocket_cpu needs no VRAM", "tts_gsv_lite also needs brain_nim or a text-only brain_llamacpp"],
}


@dataclass
class Verdict:
    ok: bool
    status: int = 200
    code: str = ""
    reason: str = ""
    suggestions: List[str] = field(default_factory=list)


class ResourceArbiter:
    def __init__(self, vram_budget_mb: int = 5200):
        self.vram_budget_mb = vram_budget_mb
        self._nvml = self._gpu = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml, self._gpu = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception as exc:
            log.warning("NVML unavailable, reporting CPU only: %s", exc)
        psutil.cpu_percent(None)  # primes the non-blocking reading

    def close(self) -> None:
        if self._nvml:
            self._nvml.nvmlShutdown()
        self._nvml = self._gpu = None

    def readings(self) -> Dict[str, Any]:
        ram = psutil.virtual_memory()
        out: Dict[str, Any] = {
            "gpu_available": self._gpu is not None,
            "vram_used_mb": 0, "vram_total_mb": 0, "gpu_pct": 0,
            "vram_budget_mb": self.vram_budget_mb,
            "cpu_pct": psutil.cpu_percent(None),
            "ram_used_mb": (ram.total - ram.available) // MB,
            "ram_total_mb": ram.total // MB,
            "vram_warning": None,
        }
        if self._gpu is not None:
            try:
                # v2 excludes driver-reserved memory, matching nvidia-smi.
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._gpu, version=self._nvml.nvmlMemory_v2)
                out.update(vram_used_mb=mem.used // MB, vram_total_mb=mem.total // MB,
                           gpu_pct=self._nvml.nvmlDeviceGetUtilizationRates(self._gpu).gpu)
            except self._nvml.NVMLError as exc:
                log.warning("NVML read failed: %s", exc)
        if out["vram_used_mb"] > self.vram_budget_mb:
            out["vram_warning"] = (f"Live GPU usage is {out['vram_used_mb']} MB, above the "
                                   f"{self.vram_budget_mb} MB budget (includes desktop apps).")
        return out

    def check(self, target: BaseModule, enabled: Iterable[BaseModule], capabilities: Set[str]) -> Verdict:
        """Decide whether `target` may be enabled next to the already enabled modules."""
        others = [m for m in enabled if m is not target]

        for m in others:
            if target.exclusive_group and m.exclusive_group == target.exclusive_group:
                return Verdict(False, 409, "BACKEND_CONFLICT",
                               f"{target.name} and {m.name} cannot run together; only one {target.exclusive_group} "
                               "module may be enabled.", [f"Disable {m.name} first", *CONFLICT_HINTS[m.exclusive_group]])

        in_use = sum(m.est_vram_mb for m in others)
        projected = in_use + target.est_vram_mb
        if projected > self.vram_budget_mb:
            return Verdict(False, 409, "RESOURCE_OVERFLOW",
                           f"{target.name} needs {target.est_vram_mb} MB; with {in_use} MB already allocated the "
                           f"total of {projected} MB exceeds the {self.vram_budget_mb} MB VRAM budget.",
                           ["Use tts_pocket_cpu for voice (0 MB VRAM)",
                            "Switch to brain_nim or a text-only brain_llamacpp"])

        if target.requires_x11:
            session = os.environ.get("XDG_SESSION_TYPE", "").lower()
            if session != "x11":
                return Verdict(False, 400, "X11_REQUIRED",
                               f"{target.name} needs an X11 session; this one is '{session or 'unknown'}'.",
                               ["Log in with the default Cinnamon (X11) session"])

        missing = [b for b in target.required_binaries if not shutil.which(b)]
        if missing:
            return Verdict(False, 400, "MISSING_BINARY",
                           f"{target.name} needs missing command(s): {', '.join(missing)}.",
                           [f"sudo apt install {' '.join(missing)}"])

        lacking = [c for c in target.required_capabilities if c not in capabilities]
        if lacking:
            return Verdict(False, 400, "MISSING_CAPABILITY",
                           f"{target.name} needs an active brain with: {', '.join(lacking)}.",
                           ["Enable a vision-capable brain such as brain_llamacpp with an mmproj"])
        return Verdict(True)
