"""The job's event log (logs/00-events.log): what the runner did and why. Never raises."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

FILE_NAME = "00-events.log"


def path(logs: Path) -> Path:
    return logs / FILE_NAME


def append(logs: Path, text: str) -> None:
    stamp = datetime.now().isoformat(timespec="seconds")
    first, *rest = str(text).splitlines() or [""]
    lines = [f"{stamp} {first}", *(f"    {line}" for line in rest)]
    with contextlib.suppress(OSError):
        logs.mkdir(parents=True, exist_ok=True)
        with path(logs).open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


def _gpu_state() -> str | None:
    """Utilisation and memory of the first GPU, or why nvidia-smi cannot tell."""
    if not shutil.which("nvidia-smi"):
        return None
    argv = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return f"GPU not readable ({type(error).__name__})"
    lines = (done.stdout.strip() or done.stderr.strip()).splitlines()
    first = lines[0].strip() if lines else f"exit {done.returncode}"
    # A lost driver answers in prose on stdout, for example "Unable to determine the device handle".
    values = [v.strip() for v in first.split(",")]
    if done.returncode != 0 or len(values) != 3:
        return f"GPU not readable (nvidia-smi: {first[:200]})"
    util, used, total = values
    return f"GPU {util} %, {used}/{total} MiB"


def machine_state() -> str:
    parts: list[str] = []
    gpu = _gpu_state()
    if gpu:
        parts.append(gpu)
    with contextlib.suppress(OSError, ValueError, LookupError):
        info = {
            line.split(":")[0]: int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith(("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"))
        }
        parts.append(
            f"RAM {info['MemAvailable'] / 2**20:.1f} of {info['MemTotal'] / 2**20:.1f} GB free, "
            f"swap {(info['SwapTotal'] - info['SwapFree']) / 2**20:.1f} GB used"
        )
    return " · ".join(parts) or "machine state not readable"
