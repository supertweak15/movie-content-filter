from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class Window:
    start: float
    end: float
    classes: list[str]
    hit_count: int


@dataclass
class SegmentResult:
    index: int
    start: float
    end: float
    duration: float
    processed: bool
    output: str
    elapsed_seconds: float


@dataclass
class ReviewResult:
    start_seconds: float
    end_seconds: float
    reason: str
    evidence_count: int
    maximum_confidence: float
    action: str
    segment_index: int


def run(command: list[str], description: str, timeout: int | None = None) -> None:
    print(f"\n[{description}]", flush=True)
    result = subprocess.run(command, check=False, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"{description} failed with exit code {result.returncode}")


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Report not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def merge_windows(items: list[dict[str, Any]], maximum_gap: float, duration: float) -> list[Window]:
    windows = [
        Window(
            start=max(0.0, float(item["start_seconds"])),
            end=min(duration, float(item["end_seconds"])),
            classes=[str(value) for value in item.get("classes", [])],
            hit_count=int(item.get("hit_count", 0)),
        )
        for item in items
    ]
    windows.sort(key=lambda item: item.start)
    merged: list[Window] = []
    for window in windows:
        if not merged or window.start - merged[-1].end > maximum_gap:
            merged.append(window)
            continue
        previous = merged[-1]
        previous.end = max(previous.end, window.end)
        previous.classes = sorted(set(previous.classes) | set(window.classes))
        previous.hit_count += window.hit_count
    return merged


def build_segments(windows: list[Window], duration: float) -> list[tuple[float, float, bool]]:
    segments: list[tuple[float, float, bool]] = []
    cursor = 0.0
    for window in windows:
        if window.start > cursor:
            segments.append((cursor, window.start, False))
        segments.append((window.start, window.end, True))
        cursor = window.end
    if cursor < duration:
        segments.append((cursor, duration, False))
    return [segment for segment in segments if segment[1] - segment[0] >= 0.04]


def extract_candidate(ffmpeg: str, source: Path, start: float, end: float, output: Path) -> None:
    duration = end - start
    run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(source),
            "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "ffv1", "-level", "3", "-c:a", "copy",
            "-avoid_negative_ts", "make_zero", str(output),
        ],
        f"Extract candidate {start:.3f}-{end:.3f}",
    )


def encode_unchanged(ffmpeg: str, source: Path, start: float, end: float, output: Path) -> None:
    duration = end - start
    run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(source),
            "-map", "0:v:0", "-map", "0:a?", "-map", "0:s?",
            "-c:v", "hevc_nvenc", "-preset", "p6", "-cq", "20",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "640k",
            "-c:s", "copy", "-avoid_negative_ts", "make_zero", str(output),
        ],
        f"Encode unchanged segment {start:.3f}-{end:.3f}",
    )


def concat_segments(ffmpeg: str, segments: list[Path], output: Path, workdir: Path) -> None:
    concat_file = workdir / "concat.txt"
    concat_file.write_text(
        "".join(f"file '{path.as_posix()}'\n" for path in segments),
        encoding="utf-8",
    )
    run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-c", "copy", str(output),
        ],
        "Assemble final movie",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end candidate-window movie censorship orchestrator."
    )
    parser.add_argument("movie", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/movie-output/censored-movie.mkv"))
    parser.add_argument("--report", type=Path, default=Path("reports/movie-output/censored-movie-report.json"))
    parser.add_argument("--candidate-report", type=Path, default=Path("movie-candidate-windows.json"))
    parser.add_argument("--merge-gap", type=float, default=2.0)
    parser.add_argument("--flow-scale", type=float, default=0.375)
    parser.add_argument("--review-spatial-radius", type=float, default=2.0)
    parser.add_argument("--review-pre-roll", type=float, default=1.0)
    parser.add_argument("--review-post-roll", type=float, default=2.0)
    parser.add_argument("--review-merge-gap", type=float, default=2.0)
    parser.add_argument("--keep-workdir", action="store_true")
    parser.add_argument("--skip-coarse-scan", action="store_true")
    args = parser.parse_args()

    if not args.movie.is_file():
        raise FileNotFoundError(f"Movie not found: {args.movie}")

    python = sys.executable
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe must be on PATH")

    project = Path.cwd()
    candidate_scanner = project / "src/movie_content_filter/detection/movie_candidate_scanner.py"
    dense_scanner = project / "src/movie_content_filter/detection/erax_lowlight_scanner.py"
    renderer = project / "src/movie_content_filter/rendering/optimized_dense_nipple_renderer_gpu_sequential.py"
    review_reporter = project / "src/movie_content_filter/detection/erax_review_window_reporter.py"
    for script in (candidate_scanner, dense_scanner, renderer, review_reporter):
        if not script.is_file():
            raise FileNotFoundError(f"Required script not found: {script}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.candidate_report.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    if not args.skip_coarse_scan:
        run(
            [
                python, str(candidate_scanner), str(args.movie),
                "--output", str(args.candidate_report),
            ],
            "Coarse full-movie scan",
        )

    candidate_data = load_json(args.candidate_report)
    duration = float(candidate_data["duration_seconds"])
    windows = merge_windows(
        candidate_data.get("candidate_windows", []),
        args.merge_gap,
        duration,
    )
    segments = build_segments(windows, duration)

    print("\nMovie processing plan")
    print("=" * 78)
    print(f"Movie: {args.movie.resolve()}")
    print(f"Duration: {duration:.3f} sec")
    print(f"Merged candidate windows: {len(windows)}")
    print(f"Segments to assemble: {len(segments)}")
    for index, window in enumerate(windows, start=1):
        print(
            f"Candidate {index:02}: {window.start:.3f}->{window.end:.3f} sec | "
            f"hits={window.hit_count} | classes={','.join(window.classes)}"
        )

    temporary = Path(tempfile.mkdtemp(prefix="movie-filter-orchestrator-"))
    results: list[SegmentResult] = []
    outputs: list[Path] = []
    review_required: list[ReviewResult] = []

    try:
        for index, (start, end, processed) in enumerate(segments, start=1):
            segment_started = time.perf_counter()
            output = temporary / f"segment-{index:04}.mkv"
            if not processed:
                encode_unchanged(ffmpeg, args.movie, start, end, output)
            else:
                duration = end - start
                candidate_clip = temporary / f"candidate-{index:04}.mkv"
                dense_report = temporary / f"dense-{index:04}.json"
                extract_candidate(ffmpeg, args.movie, start, end, candidate_clip)
                run(
                    [
                        python, str(dense_scanner), str(candidate_clip),
                        "--movie-offset", f"{start:.6f}",
                        "--output", str(dense_report),
                    ],
                    f"Dense scan candidate {index:04}",
                )
                review_report = temporary / f"review-{index:04}.json"
                run(
                    [
                        python, str(review_reporter), str(dense_report),
                        "--spatial-radius", f"{args.review_spatial_radius:.6f}",
                        "--pre-roll", f"{args.review_pre_roll:.6f}",
                        "--post-roll", f"{args.review_post_roll:.6f}",
                        "--merge-gap", f"{args.review_merge_gap:.6f}",
                        "--output", str(review_report),
                    ],
                    f"Review analysis candidate {index:04}",
                )
                review_data = load_json(review_report)
                for item in review_data.get("review_windows", []):
                    review_required.append(
                        ReviewResult(
                            start_seconds=round(float(item["start_seconds"]), 3),
                            end_seconds=round(float(item["end_seconds"]), 3),
                            reason=str(item["reason"]),
                            evidence_count=int(item["evidence_count"]),
                            maximum_confidence=float(item["maximum_confidence"]),
                            action=str(item.get("action", "REVIEW")),
                            segment_index=index,
                        )
                    )

                run(
                    [
                        python, str(renderer), str(candidate_clip),
                        "--detections", str(dense_report),
                        "--movie-offset", f"{start:.6f}",
                        "--scene-start", "0",
                        "--scene-end", f"{duration:.6f}",
                        "--flow-scale", f"{args.flow_scale:.6f}",
                        "--output", str(output),
                        "--report", str(temporary / f"render-{index:04}.json"),
                    ],
                    f"Render candidate {index:04}",
                )
            outputs.append(output)
            results.append(
                SegmentResult(
                    index=index,
                    start=round(start, 3),
                    end=round(end, 3),
                    duration=round(end - start, 3),
                    processed=processed,
                    output=str(output),
                    elapsed_seconds=round(time.perf_counter() - segment_started, 3),
                )
            )

        concat_segments(ffmpeg, outputs, args.output, temporary)
        total = time.perf_counter() - started
        payload = {
            "movie": str(args.movie.resolve()),
            "output": str(args.output.resolve()),
            "duration_seconds": duration,
            "flow_scale": args.flow_scale,
            "merge_gap_seconds": args.merge_gap,
            "candidate_windows": [asdict(window) for window in windows],
            "auto_censored_windows": [asdict(window) for window in windows],
            "review_required_windows": [asdict(item) for item in review_required],
            "segments": [asdict(result) for result in results],
            "elapsed_seconds": round(total, 3),
            "processing_fps_equivalent": round(duration * 24 / max(total, 1e-9), 3),
        }
        args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        print("\nFull movie processing complete")
        print("=" * 78)
        print(f"Automatic censorship windows: {len(windows)}")
        print(f"Manual review windows:         {len(review_required)}")
        for review_index, item in enumerate(review_required, start=1):
            print(
                f"REVIEW {review_index:02}: {item.start_seconds:.3f} -> "
                f"{item.end_seconds:.3f} sec | reason={item.reason} | "
                f"evidence={item.evidence_count} | max_conf={item.maximum_confidence:.4f}"
            )
        print(f"Output: {args.output.resolve()}")
        print(f"Report: {args.report.resolve()}")
        print(f"Elapsed: {total:.2f} sec")
        print(f"Equivalent 24 FPS throughput: {payload['processing_fps_equivalent']:.2f} FPS")
    finally:
        if args.keep_workdir:
            print(f"Work directory retained: {temporary}")
        else:
            shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()
