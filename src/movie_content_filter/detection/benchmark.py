from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from ultralytics import YOLO


MODEL_QUALITY = {
    "yolo11n.pt": 1,
    "yolo11s.pt": 2,
    "yolo11m.pt": 3,
    "yolo11l.pt": 4,
    "yolo11x.pt": 5,
}


@dataclass
class ModelBenchmark:
    model: str
    quality_rank: int
    successful: bool
    device: str
    precision: str
    input_size: int
    warmup_runs: int
    measured_runs: int
    parameter_count: int | None
    model_size_mb: float | None
    median_latency_ms: float | None
    mean_latency_ms: float | None
    minimum_latency_ms: float | None
    maximum_latency_ms: float | None
    frames_per_second: float | None
    peak_vram_mb: float | None
    detections_last_run: int | None
    error: str | None


@dataclass
class BenchmarkReport:
    generated_at_utc: str
    torch_version: str
    cuda_version: str | None
    cudnn_version: int | None
    cuda_available: bool
    device_name: str
    total_vram_gb: float | None
    source_image: str
    results: list[ModelBenchmark]
    selected_model: str | None
    selection_reason: str


def extract_movie_frame(
    movie: Path,
    timestamp: str,
    output: Path,
) -> None:
    if not movie.is_file():
        raise FileNotFoundError(f"Movie not found: {movie}")

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        timestamp,
        "-i",
        str(movie),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        "-y",
        str(output),
    ]

    subprocess.run(
        command,
        check=True,
        timeout=120,
    )

    if not output.is_file():
        raise RuntimeError(
            "FFmpeg did not create the benchmark frame."
        )


def clear_cuda_memory() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def model_parameter_count(model: YOLO) -> int | None:
    try:
        return sum(
            parameter.numel()
            for parameter in model.model.parameters()
        )
    except Exception:
        return None


def model_file_size_mb(model_name: str) -> float | None:
    path = Path(model_name)

    if not path.is_file():
        return None

    return round(path.stat().st_size / (1024 ** 2), 2)


def synchronize(device: str) -> None:
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def prepare_model_precision(
    model: YOLO,
    device: str,
) -> str:
    if device == "cpu":
        return "fp32"

    try:
        model.model.half()
        return "fp16"
    except Exception:
        model.model.float()
        return "fp32"


def benchmark_model(
    model_name: str,
    image_path: Path,
    image_size: int,
    warmup_runs: int,
    measured_runs: int,
    device: str,
) -> ModelBenchmark:
    quality_rank = MODEL_QUALITY.get(model_name, 0)

    clear_cuda_memory()

    model = None

    try:
        model = YOLO(model_name)

        precision = prepare_model_precision(
            model=model,
            device=device,
        )

        parameters = model_parameter_count(model)

        prediction_arguments = {
            "source": str(image_path),
            "imgsz": image_size,
            "device": device,
            "verbose": False,
            "save": False,
        }

        for _ in range(warmup_runs):
            model.predict(**prediction_arguments)
            synchronize(device)

        if device != "cpu":
            torch.cuda.reset_peak_memory_stats()

        latencies: list[float] = []
        detections_last_run = 0

        for _ in range(measured_runs):
            synchronize(device)
            started = time.perf_counter()

            results = model.predict(**prediction_arguments)

            synchronize(device)

            elapsed_ms = (
                time.perf_counter() - started
            ) * 1000

            latencies.append(elapsed_ms)

            detections_last_run = sum(
                len(result.boxes)
                for result in results
                if result.boxes is not None
            )

        median_ms = statistics.median(latencies)
        mean_ms = statistics.mean(latencies)

        peak_vram_mb = None

        if device != "cpu":
            peak_vram_mb = round(
                torch.cuda.max_memory_allocated()
                / (1024 ** 2),
                2,
            )

        return ModelBenchmark(
            model=model_name,
            quality_rank=quality_rank,
            successful=True,
            device=device,
            precision=precision,
            input_size=image_size,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            parameter_count=parameters,
            model_size_mb=model_file_size_mb(model_name),
            median_latency_ms=round(median_ms, 2),
            mean_latency_ms=round(mean_ms, 2),
            minimum_latency_ms=round(
                min(latencies),
                2,
            ),
            maximum_latency_ms=round(
                max(latencies),
                2,
            ),
            frames_per_second=round(
                1000 / median_ms,
                2,
            ),
            peak_vram_mb=peak_vram_mb,
            detections_last_run=detections_last_run,
            error=None,
        )

    except Exception as exc:
        return ModelBenchmark(
            model=model_name,
            quality_rank=quality_rank,
            successful=False,
            device=device,
            precision="unknown",
            input_size=image_size,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            parameter_count=None,
            model_size_mb=model_file_size_mb(model_name),
            median_latency_ms=None,
            mean_latency_ms=None,
            minimum_latency_ms=None,
            maximum_latency_ms=None,
            frames_per_second=None,
            peak_vram_mb=None,
            detections_last_run=None,
            error=f"{type(exc).__name__}: {exc}",
        )

    finally:
        if model is not None:
            del model

        clear_cuda_memory()


def select_model(
    results: list[ModelBenchmark],
    minimum_fps: float,
    vram_safety_fraction: float,
    total_vram_mb: float | None,
) -> tuple[str | None, str]:
    eligible: list[ModelBenchmark] = []

    for result in results:
        if not result.successful:
            continue

        if result.frames_per_second is None:
            continue

        if result.frames_per_second < minimum_fps:
            continue

        if (
            total_vram_mb is not None
            and result.peak_vram_mb is not None
            and result.peak_vram_mb
            > total_vram_mb * vram_safety_fraction
        ):
            continue

        eligible.append(result)

    if eligible:
        selected = max(
            eligible,
            key=lambda item: (
                item.quality_rank,
                item.frames_per_second or 0,
            ),
        )

        return (
            selected.model,
            "Selected the highest quality-ranked model "
            "that passed throughput and VRAM limits.",
        )

    successful = [
        result
        for result in results
        if result.successful
    ]

    if not successful:
        return (
            None,
            "No candidate model completed inference "
            "successfully.",
        )

    fallback = max(
        successful,
        key=lambda item: item.frames_per_second or 0,
    )

    return (
        fallback.model,
        "No model met every operating threshold. "
        f"Selected fastest successful fallback: "
        f"{fallback.model}.",
    )


def run_benchmark(
    image_path: Path,
    model_names: list[str],
    image_size: int,
    warmup_runs: int,
    measured_runs: int,
    minimum_fps: float,
) -> BenchmarkReport:
    cuda_available = torch.cuda.is_available()
    device = "0" if cuda_available else "cpu"

    device_name = (
        torch.cuda.get_device_name(0)
        if cuda_available
        else "CPU"
    )

    total_vram_gb = None
    total_vram_mb = None

    if cuda_available:
        total_memory = (
            torch.cuda
            .get_device_properties(0)
            .total_memory
        )

        total_vram_gb = round(
            total_memory / (1024 ** 3),
            2,
        )

        total_vram_mb = (
            total_memory / (1024 ** 2)
        )

    results: list[ModelBenchmark] = []

    for model_name in model_names:
        print(
            f"Benchmarking {model_name}...",
            flush=True,
        )

        result = benchmark_model(
            model_name=model_name,
            image_path=image_path,
            image_size=image_size,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
            device=device,
        )

        results.append(result)

        if result.successful:
            print(
                f"  PASS | {result.precision} | "
                f"{result.frames_per_second} FPS | "
                f"{result.peak_vram_mb} MB peak VRAM",
                flush=True,
            )
        else:
            print(
                f"  FAIL | {result.error}",
                flush=True,
            )

    selected, reason = select_model(
        results=results,
        minimum_fps=minimum_fps,
        vram_safety_fraction=0.80,
        total_vram_mb=total_vram_mb,
    )

    return BenchmarkReport(
        generated_at_utc=time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(),
        ),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        cudnn_version=(
            torch.backends.cudnn.version()
            if cuda_available
            else None
        ),
        cuda_available=cuda_available,
        device_name=device_name,
        total_vram_gb=total_vram_gb,
        source_image=str(image_path),
        results=results,
        selected_model=selected,
        selection_reason=reason,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark real vision models "
            "on local hardware."
        )
    )

    source = parser.add_mutually_exclusive_group(
        required=True
    )

    source.add_argument(
        "--image",
        type=Path,
    )

    source.add_argument(
        "--movie",
        type=Path,
    )

    parser.add_argument(
        "--timestamp",
        default="00:10:00",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "yolo11n.pt",
            "yolo11s.pt",
            "yolo11m.pt",
            "yolo11l.pt",
            "yolo11x.pt",
        ],
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--measured-runs",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--minimum-fps",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "benchmark-results.json"
        ),
    )

    args = parser.parse_args()

    with tempfile.TemporaryDirectory(
        prefix="movie-filter-benchmark-"
    ) as temporary_directory:

        if args.movie:
            image_path = (
                Path(temporary_directory)
                / "benchmark-frame.jpg"
            )

            extract_movie_frame(
                movie=args.movie,
                timestamp=args.timestamp,
                output=image_path,
            )
        else:
            image_path = args.image

        report = run_benchmark(
            image_path=image_path,
            model_names=args.models,
            image_size=args.image_size,
            warmup_runs=args.warmup_runs,
            measured_runs=args.measured_runs,
            minimum_fps=args.minimum_fps,
        )

        args.output.write_text(
            json.dumps(
                asdict(report),
                indent=2,
            ),
            encoding="utf-8",
        )

        print()
        print(
            json.dumps(
                asdict(report),
                indent=2,
            )
        )

        print()
        print(
            "Report saved to: "
            f"{args.output.resolve()}"
        )


if __name__ == "__main__":
    main()
