from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass, asdict

import torch


@dataclass
class HardwareInfo:
    operating_system: str
    machine: str
    cuda_available: bool
    cuda_device_count: int
    cuda_device_name: str | None
    cuda_vram_gb: float | None
    ffmpeg_available: bool
    ffmpeg_hwaccels: list[str]


def _get_ffmpeg_hwaccels() -> list[str]:
    if shutil.which("ffmpeg") is None:
        return []

    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except (subprocess.SubprocessError, OSError):
        return []

    lines = [line.strip() for line in result.stdout.splitlines()]

    return [
        line
        for line in lines
        if line
        and line.lower() != "hardware acceleration methods:"
    ]


def detect_hardware() -> HardwareInfo:
    cuda_available = torch.cuda.is_available()

    device_count = torch.cuda.device_count() if cuda_available else 0
    device_name = None
    vram_gb = None

    if cuda_available and device_count:
        device_name = torch.cuda.get_device_name(0)
        properties = torch.cuda.get_device_properties(0)
        vram_gb = round(properties.total_memory / (1024 ** 3), 2)

    return HardwareInfo(
        operating_system=platform.system(),
        machine=platform.machine(),
        cuda_available=cuda_available,
        cuda_device_count=device_count,
        cuda_device_name=device_name,
        cuda_vram_gb=vram_gb,
        ffmpeg_available=shutil.which("ffmpeg") is not None,
        ffmpeg_hwaccels=_get_ffmpeg_hwaccels(),
    )


if __name__ == "__main__":
    import json

    print(json.dumps(asdict(detect_hardware()), indent=2))
