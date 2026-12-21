"""GPU queries via nvidia-smi and the environment of GPU stages. The service never loads torch."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    free_gb: float
    total_gb: float


def query(devices: str | None = None, *, timeout_s: float = 10.0) -> list[GpuInfo]:
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return []
    argv = [
        binary,
        "--query-gpu=index,name,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    if devices:
        argv += ["-i", devices]
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    if done.returncode != 0:
        return []
    found = []
    for line in done.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            found.append(GpuInfo(int(parts[0]), parts[1], float(parts[2]) / 1024.0, float(parts[3]) / 1024.0))
        except ValueError:
            continue
    return found


def stage_environment(devices: str | None) -> dict[str, str]:
    env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        # Several SAM3 workers share the GPU, so fragmentation is the usual OOM cause.
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
    }
    if devices:
        env["CUDA_VISIBLE_DEVICES"] = devices
    return env
