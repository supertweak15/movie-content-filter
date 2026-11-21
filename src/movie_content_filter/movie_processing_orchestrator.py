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
    spatial_detection_count: int | None = None
    renderer_skipped: bool = False
    skip_reason: str | None = None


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
    """Extract an exact candidate window without depending on a distant keyframe seek.

    Use a short fast-seek pre-roll, then an accurate output-side trim. Reset video
    PTS to zero so OpenCV sees a contiguous local timeline. Audio is re-encoded
    only in this temporary analysis/render clip so timestamps stay aligned.
    """
    duration = end - start
    preroll = min(15.0, start)
    fast_seek = max(0.0, start - preroll)
    accurate_seek = start - fast_seek
    run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-ss", f"{fast_seek:.6f}", "-i", str(source),
            "-ss", f"{accurate_seek:.6f}", "-t", f"{duration:.6f}",
            "-map", "0:v:0", "-map", "0:a?",
            "-vf", "setpts=PTS-STARTPTS",
            "-af", "asetpts=PTS-STARTPTS",
            "-c:v", "ffv1", "-level", "3",
            "-c:a", "aac", "-b:a", "320k",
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


def concat_segments(
    ffmpeg: str,
    segments: list[Path],
    results: list[SegmentResult],
    output: Path,
    workdir: Path,
    target_duration: float,
) -> None:
    if len(segments) != len(results):
        raise RuntimeError(
            "Segment output count does not match checkpoint result count."
        )

    concat_file = workdir / "concat-duration-fixed.txt"
    concat_lines: list[str] = []

    # Let FFmpeg derive each segment duration from the media itself.  Supplying
    # concat-demuxer duration directives here can shift timestamps when a
    # segment's container duration differs slightly from the planned window.
    for path in segments:
        concat_lines.append(f"file '{path.as_posix()}'\n")

    concat_file.write_text(
        "".join(concat_lines),
        encoding="utf-8",
    )
    run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-fflags", "+genpts",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-map", "0", "-c", "copy",
            "-t", f"{target_duration:.6f}",
            "-avoid_negative_ts", "make_zero",
            str(output),
        ],
        "Assemble final movie",
    )


def probe_duration(ffprobe: str, movie: Path) -> float:
    result = subprocess.run(
        [
            ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(movie),
        ],
        check=False, capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe duration check failed:\n{result.stderr}")
    return float(result.stdout.strip())


def validate_candidate_report(
    candidate_data: dict[str, Any], movie: Path, ffprobe: str, tolerance: float
) -> None:
    report_duration = float(candidate_data["duration_seconds"])
    actual_duration = probe_duration(ffprobe, movie)
    delta = abs(report_duration - actual_duration)
    if delta > tolerance:
        raise RuntimeError(
            "Candidate report does not match this movie duration: "
            f"report={report_duration:.3f}s, movie={actual_duration:.3f}s, "
            f"difference={delta:.3f}s, tolerance={tolerance:.3f}s"
        )
    report_video = candidate_data.get("video")
    if report_video and Path(str(report_video)).name.lower() != movie.name.lower():
        raise RuntimeError(
            "Candidate report source filename does not match this movie: "
            f"report={Path(str(report_video)).name!r}, movie={movie.name!r}"
        )
    print(
        f"Reusing candidate report: {report_duration:.3f}s report vs "
        f"{actual_duration:.3f}s movie (delta {delta:.3f}s)", flush=True,
    )



def detection_time_seconds(item: dict[str, Any], movie_offset: float, fps: float | None) -> float | None:
    # The dense EraX reports store the authoritative absolute movie position here.
    value = item.get("movie_seconds")
    if isinstance(value, (int, float)):
        return float(value)
    for key in ("movie_timestamp_seconds", "absolute_time_seconds", "timestamp_seconds", "time_seconds", "timestamp", "time"):
        value = item.get(key)
        if isinstance(value, (int, float)):
            value = float(value)
            return value if value >= movie_offset - 1.0 else movie_offset + value
    for key in ("frame_index", "frame", "frame_number"):
        value = item.get(key)
        if isinstance(value, (int, float)) and fps and fps > 0:
            return movie_offset + float(value) / fps
    return None


def collect_blur_events(dense_data: dict[str, Any], movie_offset: float, segment_index: int) -> list[dict[str, Any]]:
    fps_value = dense_data.get("fps") or dense_data.get("source_fps") or dense_data.get("video_fps")
    fps = float(fps_value) if isinstance(fps_value, (int, float)) else None
    spatial = {"NIPPLE_EXPOSED", "MALE_GENITALIA_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "ANUS_EXPOSED", "BUTTOCKS_EXPOSED"}
    points = []
    for item in dense_data.get("detections", []):
        if not isinstance(item, dict): continue
        if item.get("spatial_candidate") is not True:
            continue
        label = str(item.get("normalized_class") or item.get("class") or item.get("label") or "")
        if label not in spatial:
            continue
        stamp = detection_time_seconds(item, movie_offset, fps)
        if stamp is None: continue
        score_value = item.get("confidence") or item.get("score") or item.get("probability")
        score = float(score_value) if isinstance(score_value, (int, float)) else None
        points.append((stamp, label, score))
    points.sort()
    events: list[dict[str, Any]] = []
    for stamp, label, score in points:
        if not events or stamp - events[-1]["end_seconds"] > 1.0:
            events.append({"segment_index": segment_index, "start_seconds": round(stamp,3), "end_seconds": round(stamp,3), "classes":[label], "detection_count":1, "max_confidence":score})
        else:
            event=events[-1]; event["end_seconds"]=round(stamp,3); event["classes"]=sorted(set(event["classes"])|{label}); event["detection_count"]+=1
            if score is not None: event["max_confidence"] = score if event["max_confidence"] is None else max(event["max_confidence"], score)
    pad=1.0/fps if fps and fps>0 else 0.042
    for event in events:
        if event["end_seconds"] <= event["start_seconds"]: event["end_seconds"] = round(event["start_seconds"]+pad,3)
        event["duration_seconds"] = round(event["end_seconds"]-event["start_seconds"],3)
    return events

def spatial_detection_count(dense_report: dict[str, Any]) -> int:
    explicit_count = dense_report.get("spatial_detection_count")
    if explicit_count is not None:
        return int(explicit_count)
    spatial_classes = {
        "NIPPLE_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
        "FEMALE_GENITALIA_EXPOSED",
        "ANUS_EXPOSED",
        "BUTTOCKS_EXPOSED",
    }
    return sum(
        1
        for item in dense_report.get("detections", [])
        if str(item.get("normalized_class", "")) in spatial_classes
    )


def probe_media(ffprobe: str, path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.stat().st_size <= 0:
        return None
    result = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        check=False, capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    return payload if any(x.get("codec_type") == "video" for x in payload.get("streams", [])) else None


def write_checkpoint(path: Path, result: SegmentResult) -> None:
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    partial.replace(path)


def load_checkpoint(path: Path) -> SegmentResult:
    return SegmentResult(**load_json(path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end candidate-window movie censorship orchestrator."
    )
    parser.add_argument("movie", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/movie-output/censored-movie.mkv"))
    parser.add_argument("--report", type=Path, default=Path("reports/movie-output/censored-movie-report.json"))
    parser.add_argument("--candidate-report", type=Path, default=Path("movie-candidate-windows.json"))
    parser.add_argument("--merge-gap", type=float, default=2.0)
    parser.add_argument("--flow-scale", type=float, default=0.25)
    parser.add_argument("--keep-workdir", action="store_true")
    parser.add_argument("--workdir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-coarse-scan", action="store_true")
    parser.add_argument("--reuse-candidate-report", action="store_true")
    parser.add_argument("--candidate-duration-tolerance", type=float, default=1.0)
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
    dense_scanner = project / "src/movie_content_filter/detection/erax_progressive_scanner_v2.py"
    renderer = project / "src/movie_content_filter/rendering/erax_production_renderer.py"
    yolo26_scanner = project / "yolo26_breast_candidate_scanner.py"
    spatial_merger = project / "merge_spatial_reports.py"
    yolo26_model = project / "models/v2/yolo26s-nsfw_v2.pt"
    for script in (candidate_scanner, dense_scanner, renderer, yolo26_scanner, spatial_merger):
        if not script.is_file():
            raise FileNotFoundError(f"Required script not found: {script}")
    if not yolo26_model.is_file():
        raise FileNotFoundError(f"YOLO26 model not found: {yolo26_model}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.candidate_report.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    reuse_candidate_report = args.reuse_candidate_report or args.skip_coarse_scan
    if reuse_candidate_report:
        candidate_data = load_json(args.candidate_report)
        validate_candidate_report(
            candidate_data, args.movie, ffprobe, args.candidate_duration_tolerance
        )
    else:
        run(
            [
                python, str(candidate_scanner), str(args.movie),
                "--output", str(args.candidate_report),
            ],
            "Coarse full-movie scan",
        )
        candidate_data = load_json(args.candidate_report)

    movie_duration = float(candidate_data["duration_seconds"])
    windows = merge_windows(
        candidate_data.get("candidate_windows", []),
        args.merge_gap,
        movie_duration,
    )
    segments = build_segments(windows, movie_duration)

    print("\nMovie processing plan")
    print("=" * 78)
    print(f"Movie: {args.movie.resolve()}")
    print(f"Duration: {movie_duration:.3f} sec")
    print(f"Merged candidate windows: {len(windows)}")
    print(f"Segments to assemble: {len(segments)}")
    for index, window in enumerate(windows, start=1):
        print(
            f"Candidate {index:02}: {window.start:.3f}->{window.end:.3f} sec | "
            f"hits={window.hit_count} | classes={','.join(window.classes)}"
        )

    if args.workdir:
        temporary = args.workdir.resolve()
        temporary.mkdir(parents=True, exist_ok=True)
        persistent_workdir = True
    else:
        temporary = Path(tempfile.mkdtemp(prefix="movie-filter-orchestrator-"))
        persistent_workdir = False
    manifest = {
        "movie": str(args.movie.resolve()),
        "duration_seconds": movie_duration,
        "candidate_report": str(args.candidate_report.resolve()),
        "merge_gap_seconds": args.merge_gap,
        "flow_scale": args.flow_scale,
    }
    manifest_path = temporary / "manifest.json"
    if args.resume and manifest_path.exists():
        if load_json(manifest_path) != manifest:
            raise RuntimeError("Resume workdir manifest does not match this movie/configuration")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    results: list[SegmentResult] = []
    outputs: list[Path] = []
    blur_events: list[dict[str, Any]] = []

    try:
        for index, (start, end, processed) in enumerate(segments, start=1):
            segment_started = time.perf_counter()
            output = temporary / f"segment-{index:04}.mkv"
            checkpoint = temporary / f"segment-{index:04}.complete.json"
            if args.resume and checkpoint.is_file() and probe_media(ffprobe, output):
                saved = load_checkpoint(checkpoint)
                print(f"[Resume segment {index:04}] Reusing validated output: {output.name}", flush=True)
                outputs.append(output)
                results.append(saved)
                continue
            checkpoint.unlink(missing_ok=True)
            output.unlink(missing_ok=True)
            segment_spatial_count: int | None = None
            renderer_skipped = False
            skip_reason: str | None = None
            if not processed:
                encode_unchanged(ffmpeg, args.movie, start, end, output)
            else:
                segment_duration = end - start
                candidate_clip = temporary / f"candidate-{index:04}.mkv"
                dense_report = temporary / f"dense-{index:04}.json"
                yolo26_report = temporary / f"yolo26-{index:04}.json"
                merged_report = temporary / f"dense-merged-{index:04}.json"
                if not (args.resume and probe_media(ffprobe, candidate_clip)):
                    candidate_clip.unlink(missing_ok=True)
                    extract_candidate(ffmpeg, args.movie, start, end, candidate_clip)
                else:
                    print(f"[Resume candidate {index:04}] Reusing extracted clip", flush=True)
                if not (args.resume and dense_report.is_file()):
                    run(
                        [
                            python, str(dense_scanner), str(candidate_clip),
                            "--movie-offset", f"{start:.6f}",
                            "--output", str(dense_report),
                        ],
                        f"Dense scan candidate {index:04}",
                    )
                else:
                    print(f"[Resume candidate {index:04}] Reusing dense report", flush=True)
                if not (args.resume and yolo26_report.is_file()):
                    run([python, str(yolo26_scanner), str(candidate_clip), "--model", str(yolo26_model), "--movie-offset", f"{start:.6f}", "--output", str(yolo26_report)], f"YOLO26 breast scan candidate {index:04}")
                if not (args.resume and merged_report.is_file()):
                    run([python, str(spatial_merger), "--erax", str(dense_report), "--yolo26", str(yolo26_report), "--output", str(merged_report)], f"Merge spatial detections candidate {index:04}")
                dense_data = load_json(merged_report)
                segment_spatial_count = spatial_detection_count(dense_data)
                blur_events.extend(collect_blur_events(dense_data, start, index))
                if segment_spatial_count == 0:
                    renderer_skipped = True
                    skip_reason = "no_spatial_detections"
                    print(
                        f"[Skip renderer candidate {index:04}] "
                        "Dense EraX found 0 spatial detections; encoding unchanged.",
                        flush=True,
                    )
                    encode_unchanged(ffmpeg, candidate_clip, 0.0, segment_duration, output)
                else:
                    run(
                        [
                            python, str(renderer), str(candidate_clip),
                            "--detections", str(merged_report),
                            "--movie-offset", f"{start:.6f}",
                            "--scene-start", "0",
                            "--scene-end", f"{segment_duration:.6f}",
                            "--flow-scale", f"{args.flow_scale:.6f}",
                            "--flow-workers", "10",
                            "--max-flow-seconds", "0.5",
                            "--nipple-max-flow-seconds", "3",
                            "--flow-chunk-seconds", "60",
                            "--flow-overlap-seconds", "3",
                            "--sam-multi-box-per-frame",
                            "--output", str(output),
                            "--report", str(temporary / f"render-{index:04}.json"),
                        ],
                        f"Render candidate {index:04}",
                    )
            if not probe_media(ffprobe, output):
                raise RuntimeError(f"Segment validation failed: {output}")
            segment_result = SegmentResult(
                index=index,
                start=round(start, 3),
                end=round(end, 3),
                duration=round(end - start, 3),
                processed=processed,
                output=str(output),
                elapsed_seconds=round(time.perf_counter() - segment_started, 3),
                spatial_detection_count=segment_spatial_count,
                renderer_skipped=renderer_skipped,
                skip_reason=skip_reason,
            )
            write_checkpoint(checkpoint, segment_result)
            outputs.append(output)
            results.append(segment_result)

        concat_segments(
            ffmpeg,
            outputs,
            results,
            args.output,
            temporary,
            movie_duration,
        )

        assembled_duration = probe_duration(ffprobe, args.output)
        assembled_delta = abs(assembled_duration - movie_duration)
        if assembled_delta > 1.0:
            raise RuntimeError(
                "Final output duration mismatch: "
                f"source={movie_duration:.3f}s output={assembled_duration:.3f}s "
                f"delta={assembled_delta:.3f}s tolerance=1.000s"
            )

        total = time.perf_counter() - started
        payload = {
            "movie": str(args.movie.resolve()),
            "output": str(args.output.resolve()),
            "duration_seconds": movie_duration,
            "flow_scale": args.flow_scale,
            "candidate_report_reused": reuse_candidate_report,
            "candidate_report": str(args.candidate_report.resolve()),
            "workdir": str(temporary),
            "resume_enabled": args.resume,
            "merge_gap_seconds": args.merge_gap,
            "candidate_windows": [asdict(window) for window in windows],
            "segments": [asdict(result) for result in results],
            "blur_events": blur_events,
            "blur_event_count": len(blur_events),
            "elapsed_seconds": round(total, 3),
            "processing_fps_equivalent": round(movie_duration * 24 / max(total, 1e-9), 3),
        }
        args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        print("\nFull movie processing complete")
        print("=" * 78)
        skipped = sum(result.renderer_skipped for result in results)
        rendered = sum(result.processed and not result.renderer_skipped for result in results)
        print(f"Candidates rendered:            {rendered}")
        print(f"Candidates skipped (0 spatial): {skipped}")
        print(f"Output: {args.output.resolve()}")
        print(f"Report: {args.report.resolve()}")
        print(f"Elapsed: {total:.2f} sec")
        print(f"Equivalent 24 FPS throughput: {payload['processing_fps_equivalent']:.2f} FPS")
    finally:
        if persistent_workdir or args.keep_workdir:
            print(f"Work directory retained: {temporary}")
        else:
            shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()

