from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import onnxruntime as ort
import torch


@dataclass
class BackendStatus:
    name: str
    available: bool
    validated: bool
    details: str


@dataclass
class DetectionRuntime:
    pytorch_cuda: BackendStatus
    onnx_tensorrt: BackendStatus
    onnx_cuda: BackendStatus
    onnx_cpu: BackendStatus
    selected_backend: str


def validate_pytorch_cuda() -> BackendStatus:
    if not torch.cuda.is_available():
        return BackendStatus(
            name="pytorch_cuda",
            available=False,
            validated=False,
            details="PyTorch does not report CUDA availability.",
        )

    try:
        device = torch.device("cuda:0")
        x = torch.randn((1024, 1024), device=device)
        y = torch.matmul(x, x)
        torch.cuda.synchronize()

        checksum = float(y[0, 0].item())

        return BackendStatus(
            name="pytorch_cuda",
            available=True,
            validated=True,
            details=(
                f"{torch.cuda.get_device_name(0)} | "
                f"CUDA {torch.version.cuda} | "
                f"validation checksum={checksum:.4f}"
            ),
        )

    except Exception as exc:
        return BackendStatus(
            name="pytorch_cuda",
            available=True,
            validated=False,
            details=f"CUDA validation failed: {exc}",
        )


def _provider_is_available(provider: str) -> bool:
    return provider in ort.get_available_providers()


def validate_onnx_provider(provider: str) -> BackendStatus:
    available = _provider_is_available(provider)

    if not available:
        return BackendStatus(
            name=provider,
            available=False,
            validated=False,
            details="Provider not advertised by ONNX Runtime.",
        )

    # Availability is not treated as validation.
    # A real model inference test will be attached to this provider later.
    return BackendStatus(
        name=provider,
        available=True,
        validated=False,
        details=(
            "Provider is advertised by ONNX Runtime but has not yet "
            "passed a real model inference validation."
        ),
    )


def choose_backend(
    pytorch_cuda: BackendStatus,
    onnx_tensorrt: BackendStatus,
    onnx_cuda: BackendStatus,
    onnx_cpu: BackendStatus,
) -> str:
    # For now, only select a backend after it has actually been validated.
    # Advertised ONNX providers are deliberately not trusted yet.

    if pytorch_cuda.validated:
        return "pytorch_cuda"

    if onnx_tensorrt.validated:
        return "onnx_tensorrt"

    if onnx_cuda.validated:
        return "onnx_cuda"

    if onnx_cpu.available:
        return "onnx_cpu"

    return "unavailable"


def detect_runtime() -> DetectionRuntime:
    pytorch_cuda = validate_pytorch_cuda()

    onnx_tensorrt = validate_onnx_provider(
        "TensorrtExecutionProvider"
    )

    onnx_cuda = validate_onnx_provider(
        "CUDAExecutionProvider"
    )

    onnx_cpu = BackendStatus(
        name="CPUExecutionProvider",
        available=_provider_is_available("CPUExecutionProvider"),
        validated=True,
        details="ONNX CPU fallback is available.",
    )

    selected = choose_backend(
        pytorch_cuda,
        onnx_tensorrt,
        onnx_cuda,
        onnx_cpu,
    )

    return DetectionRuntime(
        pytorch_cuda=pytorch_cuda,
        onnx_tensorrt=onnx_tensorrt,
        onnx_cuda=onnx_cuda,
        onnx_cpu=onnx_cpu,
        selected_backend=selected,
    )


if __name__ == "__main__":
    runtime = detect_runtime()
    print(json.dumps(asdict(runtime), indent=2))
