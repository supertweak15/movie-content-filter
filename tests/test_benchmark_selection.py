from movie_content_filter.detection.benchmark import (
    ModelBenchmark,
    select_model,
)


def candidate(
    model: str,
    rank: int,
    fps: float,
    vram: float,
    successful: bool = True,
) -> ModelBenchmark:
    return ModelBenchmark(
        model=model,
        quality_rank=rank,
        successful=successful,
        device="0",
        precision="fp16",
        input_size=640,
        warmup_runs=2,
        measured_runs=8,
        parameter_count=None,
        model_size_mb=None,
        median_latency_ms=None,
        mean_latency_ms=None,
        minimum_latency_ms=None,
        maximum_latency_ms=None,
        frames_per_second=fps,
        peak_vram_mb=vram,
        detections_last_run=None,
        error=None,
    )


def test_highest_quality_eligible_model_wins():
    results = [
        candidate("small.pt", 1, 50, 500),
        candidate("medium.pt", 2, 30, 1000),
        candidate("large.pt", 3, 15, 2000),
    ]

    selected, _ = select_model(
        results=results,
        minimum_fps=5,
        vram_safety_fraction=0.8,
        total_vram_mb=4096,
    )

    assert selected == "large.pt"


def test_model_below_fps_threshold_is_rejected():
    results = [
        candidate("medium.pt", 2, 20, 1000),
        candidate("large.pt", 3, 4, 1500),
    ]

    selected, _ = select_model(
        results=results,
        minimum_fps=5,
        vram_safety_fraction=0.8,
        total_vram_mb=4096,
    )

    assert selected == "medium.pt"


def test_model_over_vram_limit_is_rejected():
    results = [
        candidate("medium.pt", 2, 20, 1000),
        candidate("large.pt", 3, 15, 3500),
    ]

    selected, _ = select_model(
        results=results,
        minimum_fps=5,
        vram_safety_fraction=0.8,
        total_vram_mb=4096,
    )

    assert selected == "medium.pt"


def test_failed_model_is_never_selected():
    results = [
        candidate("medium.pt", 2, 20, 1000),
        candidate(
            "large.pt",
            3,
            50,
            1000,
            successful=False,
        ),
    ]

    selected, _ = select_model(
        results=results,
        minimum_fps=5,
        vram_safety_fraction=0.8,
        total_vram_mb=4096,
    )

    assert selected == "medium.pt"


def test_fastest_successful_model_is_fallback():
    results = [
        candidate("slow.pt", 3, 2, 1000),
        candidate("fast.pt", 1, 4, 500),
    ]

    selected, reason = select_model(
        results=results,
        minimum_fps=5,
        vram_safety_fraction=0.8,
        total_vram_mb=4096,
    )

    assert selected == "fast.pt"
    assert "fallback" in reason.lower()


def test_no_successful_model_returns_none():
    results = [
        candidate(
            "broken.pt",
            5,
            0,
            0,
            successful=False,
        )
    ]

    selected, reason = select_model(
        results=results,
        minimum_fps=5,
        vram_safety_fraction=0.8,
        total_vram_mb=4096,
    )

    assert selected is None
    assert "no candidate model" in reason.lower()
