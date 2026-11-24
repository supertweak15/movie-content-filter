from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def emit_progress(percent: float, stage: str, **details: Any) -> None:
    payload = {"percent": round(max(0.0, min(100.0, percent)), 1), "stage": stage, **details}
    print("SAFEVISION_PROGRESS " + json.dumps(payload, separators=(",", ":")), flush=True)

SHADOW_FILTER_VERSION = "transient-v1"

def classify_shadow_event(event: dict[str, Any]) -> dict[str, Any]:
    duration = float(event.get("duration_seconds") or 0.0)
    detection_count = int(event.get("detection_count") or 0)
    max_confidence = float(event.get("max_confidence") or 0.0)
    would_suppress = (
        duration <= 0.10
        and detection_count <= 2
        and max_confidence < 0.50
    )
    return {
        "rule_version": SHADOW_FILTER_VERSION,
        "decision": "would_suppress" if would_suppress else "keep",
        "reason": "transient_low_evidence" if would_suppress else "does_not_match_transient_rule",
    }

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

VIDEO_ENCODE: dict[str, Any] = {"bitrate": None, "factor": 1.0}


def probe_source_video_bitrate(ffprobe: str, movie: Path) -> int | None:
    """Estimate source video bitrate from physical size and duration.

    Stream bitrate tags in remuxed/re-encoded media can describe an upstream
    encode rather than the bytes actually present in this file.  Treat the
    measured whole-file bitrate as the hard ceiling and subtract measured or
    conservative audio estimates to obtain a realistic video target.
    """
    result = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries",
            "format=duration,size,bit_rate:stream=index,codec_type,bit_rate:stream_tags=BPS,BPS-eng",
            "-of", "json", str(movie),
        ],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None

    def positive_int(value: Any) -> int | None:
        try:
            parsed = int(value)
            return parsed if parsed > 0 else None
        except (TypeError, ValueError):
            return None

    def stream_rate(stream: dict[str, Any]) -> int | None:
        tags = stream.get("tags") or {}
        for value in (stream.get("bit_rate"), tags.get("BPS"), tags.get("BPS-eng")):
            parsed = positive_int(value)
            if parsed:
                return parsed
        return None

    fmt = payload.get("format", {})
    try:
        duration = float(fmt.get("duration") or 0.0)
        size = int(fmt.get("size") or movie.stat().st_size)
    except (TypeError, ValueError, OSError):
        return None
    if duration <= 0 or size <= 0:
        return None

    measured_total = int(size * 8 / duration)
    streams = payload.get("streams", [])
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    audio_total = 0
    for stream in audio_streams:
        tagged = stream_rate(stream)
        # Never let stale metadata claim more than half of the physical file for
        # one audio track.  Unknown tracks use a conservative 384 kb/s estimate.
        audio_total += min(tagged, measured_total // 2) if tagged else 384_000

    # Preserve at least half the measured bitrate for video on unusual files,
    # while reserving a small 1% allowance for container overhead.
    overhead = max(32_000, int(measured_total * 0.01))
    estimated_video = measured_total - audio_total - overhead
    target = max(estimated_video, measured_total // 2)
    return min(target, measured_total)


def video_encode_args() -> list[str]:
    bitrate = VIDEO_ENCODE["bitrate"]
    if not bitrate:
        return ["-c:v", "hevc_nvenc", "-preset", "p6", "-cq", "20"]
    target = int(bitrate * VIDEO_ENCODE["factor"])
    return [
        "-c:v", "hevc_nvenc", "-preset", "p6", "-tune", "hq",
        "-rc", "vbr", "-multipass", "fullres",
        "-b:v", str(target), "-maxrate", str(int(target * 1.5)), "-bufsize", str(target * 2),
    ]


def encode_unchanged(ffmpeg: str, source: Path, start: float, end: float, output: Path) -> None:
    """Video-only re-encode of an unchanged stretch at the source's bitrate.

    Audio and subtitles are no longer re-encoded per segment: the final
    assembly copies them untouched from the original movie.
    """
    duration = end - start
    run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(source),
            "-map", "0:v:0", "-an", "-sn",
            *video_encode_args(),
            "-pix_fmt", "yuv420p",
            "-avoid_negative_ts", "make_zero", str(output),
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
    source: Path,
) -> None:
    if len(segments) != len(results):
        raise RuntimeError(
            "Segment output count does not match checkpoint result count."
        )

    concat_file = workdir / "concat-duration-fixed.txt"
    # The encoded HEVC files may contain a small amount of padded media beyond
    # the authoritative segment boundary.  If the concat demuxer derives duration
    # from the physical files, those small overages accumulate and the rebuilt
    # video drifts late against the untouched source audio.  Pin every concat
    # entry to the planned checkpoint duration instead.
    concat_lines: list[str] = []
    planned_total = 0.0
    for path, result in zip(segments, results, strict=True):
        planned = float(result.end) - float(result.start)
        if planned <= 0:
            raise RuntimeError(
                f"Invalid planned duration for segment {result.index}: {planned:.6f}s"
            )
        planned_total += planned
        concat_lines.append(f"file '{path.as_posix()}'\n")
        concat_lines.append(f"duration {planned:.6f}\n")
    planned_delta = abs(planned_total - target_duration)
    if planned_delta > 0.050:
        raise RuntimeError(
            "Planned segment timeline does not match source duration: "
            f"segments={planned_total:.6f}s source={target_duration:.6f}s "
            f"delta={planned_delta:.6f}s tolerance=0.050s"
        )
    concat_file.write_text("".join(concat_lines), encoding="utf-8")
    print(
        f"Concat timeline: {len(results)} segment(s), planned={planned_total:.3f}s, "
        f"source={target_duration:.3f}s, delta={planned_delta:.3f}s",
        flush=True,
    )
    # Video comes from the processed segments; audio, subtitles, chapters and
    # metadata are copied untouched from the original movie, so audio size and
    # quality match the source exactly.
    run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-fflags", "+genpts",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-i", str(source),
            "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?",
            "-map_metadata", "1", "-map_chapters", "1",
            "-c", "copy",
            "-t", f"{target_duration:.6f}",
            "-avoid_negative_ts", "make_zero",
            str(output),
        ],
        "Assemble final movie (video from segments, audio/subtitles copied from source)",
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

def parse_time_value(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    parts = [float(part) for part in str(value).strip().split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def load_reviewed_clear(path: Path | None) -> list[dict[str, Any]]:
    """Time ranges a person has watched and confirmed contain no nudity.

    Only ranges listed here are ever un-blurred. Nothing is cleared automatically.
    """
    if path is None:
        return []
    if not path.is_file():
        raise FileNotFoundError(f"Reviewed-clear file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    ranges = []
    for item in payload.get("ranges", []):
        start, end = parse_time_value(item["start"]), parse_time_value(item["end"])
        if end <= start:
            raise ValueError(f"Reviewed-clear range ends before it starts: {item}")
        ranges.append({"start": round(start, 3), "end": round(end, 3), "note": str(item.get("note", ""))})
    ranges.sort(key=lambda item: item["start"])
    return ranges


def overlapping_clear_ranges(ranges: list[dict[str, Any]], start: float, end: float) -> list[dict[str, Any]]:
    return [item for item in ranges if item["end"] >= start and item["start"] <= end]


def apply_reviewed_clear(
    dense_data: dict[str, Any], ranges: list[dict[str, Any]], movie_offset: float
) -> tuple[dict[str, Any], int]:
    """Drop detections whose time falls inside a reviewed-clear range."""
    fps_value = dense_data.get("fps") or dense_data.get("source_fps") or dense_data.get("video_fps")
    fps = float(fps_value) if isinstance(fps_value, (int, float)) else None
    kept, removed = [], 0
    for item in dense_data.get("detections", []):
        stamp = detection_time_seconds(item, movie_offset, fps) if isinstance(item, dict) else None
        if stamp is not None and any(r["start"] <= stamp <= r["end"] for r in ranges):
            removed += 1
            continue
        kept.append(item)
    filtered = dict(dense_data)
    filtered["detections"] = kept
    filtered["spatial_detection_count"] = sum(
        1 for item in kept if isinstance(item, dict) and item.get("spatial_candidate") is True
    )
    filtered["reviewed_clear"] = {"ranges": ranges, "detections_removed": removed}
    return filtered, removed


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


def spatial_detection_points(report: dict[str, Any]) -> list[tuple[float, dict[str, Any]]]:
    spatial = {
        "NIPPLE_EXPOSED", "MALE_GENITALIA_EXPOSED", "FEMALE_GENITALIA_EXPOSED",
        "ANUS_EXPOSED", "BUTTOCKS_EXPOSED",
    }
    fps_value = report.get("fps") or report.get("source_fps") or report.get("video_fps")
    fps = float(fps_value) if isinstance(fps_value, (int, float)) else None
    points: list[tuple[float, dict[str, Any]]] = []
    for item in report.get("detections", []):
        if not isinstance(item, dict):
            continue
        if str(item.get("normalized_class") or "") not in spatial:
            continue
        stamp = detection_time_seconds(item, 0.0, fps)
        if stamp is not None:
            points.append((stamp, item))
    return sorted(points, key=lambda value: value[0])

def recovery_spans(
    report: dict[str, Any], candidate_start: float, candidate_end: float,
    tail_start: float = 0.50, maximum_extension: float = 3.0,
) -> list[tuple[float, float]]:
    points = spatial_detection_points(report)
    if not points:
        return []
    clusters: list[list[float]] = [[points[0][0]]]
    for stamp, _ in points[1:]:
        if stamp - clusters[-1][-1] <= tail_start:
            clusters[-1].append(stamp)
        else:
            clusters.append([stamp])
    spans: list[tuple[float, float]] = []
    for cluster in clusters:
        start = max(candidate_start, cluster[-1] + tail_start)
        end = min(candidate_end, cluster[-1] + maximum_extension)
        if end - start >= 0.25:
            spans.append((start, end))
    return spans

def append_conditional_gap_recovery(
    *, python: str, ffmpeg: str, dense_scanner: Path, candidate_clip: Path,
    dense_report: Path, candidate_start: float, candidate_end: float,
    temporary: Path, segment_index: int,
) -> int:
    dense_data = load_json(dense_report)
    if (dense_data.get("conditional_gap_recovery") or {}).get("enabled") is True:
        return 0
    spans = recovery_spans(dense_data, candidate_start, candidate_end)
    if not spans:
        return 0
    base_times = [stamp for stamp, _ in spatial_detection_points(dense_data)]
    recovered: list[dict[str, Any]] = []
    fps_value = dense_data.get("fps") or dense_data.get("source_fps") or dense_data.get("video_fps") or 24.0
    fps = float(fps_value)
    spatial = {
        "NIPPLE_EXPOSED", "MALE_GENITALIA_EXPOSED", "FEMALE_GENITALIA_EXPOSED",
        "ANUS_EXPOSED", "BUTTOCKS_EXPOSED",
    }
    for recovery_index, (absolute_start, absolute_end) in enumerate(spans, start=1):
        local_start = absolute_start - candidate_start
        local_end = absolute_end - candidate_start
        recovery_clip = temporary / f"recovery-{segment_index:04}-{recovery_index:02}.mkv"
        recovery_report = temporary / f"recovery-{segment_index:04}-{recovery_index:02}.json"
        extract_candidate(ffmpeg, candidate_clip, local_start, local_end, recovery_clip)
        run(
            [
                python, str(dense_scanner), str(recovery_clip),
                "--movie-offset", f"{absolute_start:.6f}",
                "--minimum-confidence", "0.05",
                "--inference-resolution", "1280",
                "--recovery-resolution", "1280",
                "--gamma", "0.55",
                "--output", str(recovery_report),
            ],
            f"Conditional gap recovery candidate {segment_index:04} span {recovery_index:02}",
        )
        for item in load_json(recovery_report).get("detections", []):
            if not isinstance(item, dict):
                continue
            label = str(item.get("normalized_class") or "")
            confidence = float(item.get("confidence") or 0.0)
            stamp = detection_time_seconds(item, absolute_start, fps)
            if label not in spatial or confidence < 0.18 or stamp is None:
                continue
            if not any(abs(stamp - base_time) <= 3.0 for base_time in base_times):
                continue
            adjusted = dict(item)
            local_frame = int(item.get("frame_number") or 0)
            adjusted["frame_number"] = int(round(local_start * fps)) + local_frame
            adjusted["clip_seconds"] = local_start + float(item.get("clip_seconds") or local_frame / fps)
            adjusted["conditional_gap_recovery"] = True
            recovered.append(adjusted)
    if recovered:
        dense_data["detections"] = sorted(
            [*dense_data.get("detections", []), *recovered],
            key=lambda item: (int(item.get("frame_number") or 0), str(item.get("normalized_class") or "")),
        )
        dense_data["conditional_gap_recovery"] = {
            "enabled": True,
            "rule": "extend_existing_positive_scene_only",
            "minimum_confidence": 0.18,
            "inference_resolution": 1280,
            "gamma": 0.55,
            "detections_added": len(recovered),
        }
        dense_report.write_text(json.dumps(dense_data, indent=2), encoding="utf-8")
    return len(recovered)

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
    parser.add_argument("--video-bitrate-factor", type=float, default=1.0,
                        help="Unchanged-segment video bitrate as a multiple of the source video bitrate")
    parser.add_argument("--unchanged-workers", type=int, default=1,
                        help="Background workers encoding unchanged segments while candidates are processed (0 = old inline behaviour)")
    parser.add_argument("--reviewed-clear", type=Path, default=None,
                        help="JSON of time ranges a person has watched and confirmed contain no nudity; detections there are not blurred")
    args = parser.parse_args()

    if not args.movie.is_file():
        raise FileNotFoundError(f"Movie not found: {args.movie}")

    python = sys.executable
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe must be on PATH")

    VIDEO_ENCODE["bitrate"] = probe_source_video_bitrate(ffprobe, args.movie)
    VIDEO_ENCODE["factor"] = args.video_bitrate_factor
    if VIDEO_ENCODE["bitrate"]:
        print(
            f"Measured source video target: {VIDEO_ENCODE['bitrate'] / 1e6:.2f} Mb/s -> "
            f"unchanged segments target {VIDEO_ENCODE['bitrate'] * args.video_bitrate_factor / 1e6:.2f} Mb/s",
            flush=True,
        )
    else:
        print("Source video bitrate unknown; unchanged segments use constant-quality mode.", flush=True)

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

    reviewed_clear = load_reviewed_clear(args.reviewed_clear)
    if reviewed_clear:
        print(f"Reviewed-clear ranges: {len(reviewed_clear)} (from {args.reviewed_clear})", flush=True)
        for item in reviewed_clear:
            print(f"  {item['start']:.3f}->{item['end']:.3f} sec  {item['note']}", flush=True)
    clear_summary: list[dict[str, Any]] = []

    started = time.perf_counter()
    emit_progress(1.0, "initializing")
    reuse_candidate_report = args.reuse_candidate_report or args.skip_coarse_scan
    if reuse_candidate_report:
        candidate_data = load_json(args.candidate_report)
        validate_candidate_report(
            candidate_data, args.movie, ffprobe, args.candidate_duration_tolerance
        )
    else:
        emit_progress(5.0, "coarse scan")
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
    emit_progress(18.0, "processing plan ready", segments=len(segments), candidates=len(windows))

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
        "coarse_profile": "recall-safe-1152-bgr24-fp16-chunk32-v1",
        "conditional_gap_recovery": "1280-gamma055-conf018-existing-positive-only-v1",
        "generic_max_flow_seconds": 1.0,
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

    results_by_index: dict[int, SegmentResult] = {}
    stage_seconds: dict[str, float] = {}
    stage_lock = threading.Lock()

    def add_stage(name: str, seconds: float) -> None:
        with stage_lock:
            stage_seconds[name] = stage_seconds.get(name, 0.0) + seconds

    def timed(name: str, action) -> None:
        stage_started = time.perf_counter()
        try:
            action()
        finally:
            add_stage(name, time.perf_counter() - stage_started)

    def finish_segment(
        index: int, start: float, end: float, processed: bool, output: Path,
        checkpoint: Path, segment_started: float,
        segment_spatial_count: int | None = None,
        renderer_skipped: bool = False, skip_reason: str | None = None,
    ) -> None:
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
        results_by_index[index] = segment_result
        completed_segments = len(results_by_index)
        segment_percent = 18.0 + (72.0 * completed_segments / max(1, len(segments)))
        emit_progress(segment_percent, "processing segments", completed=completed_segments, total=len(segments))

    def unchanged_job(
        index: int, source: Path, source_start: float, source_end: float,
        start: float, end: float, processed: bool, output: Path, checkpoint: Path,
        segment_spatial_count: int | None = None,
        renderer_skipped: bool = False, skip_reason: str | None = None,
    ) -> None:
        segment_started = time.perf_counter()
        timed("unchanged_encode", lambda: encode_unchanged(ffmpeg, source, source_start, source_end, output))
        finish_segment(
            index, start, end, processed, output, checkpoint, segment_started,
            segment_spatial_count, renderer_skipped, skip_reason,
        )

    background_workers = max(0, args.unchanged_workers)
    executor = ThreadPoolExecutor(max_workers=background_workers, thread_name_prefix="unchanged") if background_workers else None
    futures: list[Future] = []

    def schedule_unchanged(*job_args, **job_kwargs) -> None:
        if executor is None:
            unchanged_job(*job_args, **job_kwargs)
        else:
            futures.append(executor.submit(unchanged_job, *job_args, **job_kwargs))

    def raise_background_failures() -> None:
        for future in futures:
            if future.done() and future.exception() is not None:
                raise RuntimeError("Background unchanged-segment encode failed") from future.exception()

    def segment_paths(index: int) -> tuple[Path, Path]:
        return temporary / f"segment-{index:04}.mkv", temporary / f"segment-{index:04}.complete.json"

    def try_resume(index: int) -> bool:
        output, checkpoint = segment_paths(index)
        if args.resume and checkpoint.is_file() and probe_media(ffprobe, output):
            results_by_index[index] = load_checkpoint(checkpoint)
            print(f"[Resume segment {index:04}] Reusing validated output: {output.name}", flush=True)
            return True
        checkpoint.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
        return False

    try:
        # Pass 1: queue every unchanged gap right away. These depend only on the
        # coarse-scan windows, so the GPU video encoder can work on them while
        # the dense scan / YOLO26 / renderer handle the candidates below.
        queued = 0
        for index, (start, end, processed) in enumerate(segments, start=1):
            if processed or try_resume(index):
                continue
            output, checkpoint = segment_paths(index)
            schedule_unchanged(index, args.movie, start, end, start, end, False, output, checkpoint)
            queued += 1
        if executor is not None:
            print(f"\n[Background] Queued {queued} unchanged segment(s) on {background_workers} worker(s)", flush=True)

        # Pass 2: candidates, in order.
        for index, (start, end, processed) in enumerate(segments, start=1):
            if not processed:
                continue
            raise_background_failures()
            output, checkpoint = segment_paths(index)
            clear_here = overlapping_clear_ranges(reviewed_clear, start, end)
            clear_signature = json.dumps(clear_here, sort_keys=True)
            clear_sidecar = temporary / f"segment-{index:04}.clear.json"
            previous_signature = clear_sidecar.read_text(encoding="utf-8") if clear_sidecar.is_file() else "[]"
            if previous_signature != clear_signature and checkpoint.is_file():
                print(f"[Reviewed-clear candidate {index:04}] Cleared ranges changed; rendering this candidate again", flush=True)
                checkpoint.unlink(missing_ok=True)
                output.unlink(missing_ok=True)
            merged_report = temporary / f"dense-merged-{index:04}.json"
            if try_resume(index):
                if merged_report.is_file():
                    resumed_data = load_json(merged_report)
                    if clear_here:
                        resumed_data, _ = apply_reviewed_clear(resumed_data, clear_here, start)
                    blur_events.extend(collect_blur_events(resumed_data, start, index))
                continue
            segment_started = time.perf_counter()
            segment_duration = end - start
            candidate_clip = temporary / f"candidate-{index:04}.mkv"
            dense_report = temporary / f"dense-{index:04}.json"
            yolo26_report = temporary / f"yolo26-{index:04}.json"
            merged_report = temporary / f"dense-merged-{index:04}.json"
            if not (args.resume and probe_media(ffprobe, candidate_clip)):
                candidate_clip.unlink(missing_ok=True)
                timed("candidate_extract", lambda: extract_candidate(ffmpeg, args.movie, start, end, candidate_clip))
            else:
                print(f"[Resume candidate {index:04}] Reusing extracted clip", flush=True)
            if not (args.resume and dense_report.is_file()):
                timed("dense_scan", lambda: run(
                    [
                        python, str(dense_scanner), str(candidate_clip),
                        "--movie-offset", f"{start:.6f}",
                        "--output", str(dense_report),
                    ],
                    f"Dense scan candidate {index:04}",
                ))
            else:
                print(f"[Resume candidate {index:04}] Reusing dense report", flush=True)
            recovery_started = time.perf_counter()
            recovery_added = append_conditional_gap_recovery(
                python=python, ffmpeg=ffmpeg, dense_scanner=dense_scanner,
                candidate_clip=candidate_clip, dense_report=dense_report,
                candidate_start=start, candidate_end=end, temporary=temporary, segment_index=index,
            )
            add_stage("conditional_gap_recovery", time.perf_counter() - recovery_started)
            if recovery_added:
                print(f"[Conditional recovery candidate {index:04}] Added {recovery_added} spatial anchor(s)", flush=True)
                merged_report.unlink(missing_ok=True)
            if not (args.resume and yolo26_report.is_file()):
                timed("yolo26_scan", lambda: run([python, str(yolo26_scanner), str(candidate_clip), "--model", str(yolo26_model), "--movie-offset", f"{start:.6f}", "--output", str(yolo26_report)], f"YOLO26 breast scan candidate {index:04}"))
            if not (args.resume and merged_report.is_file()):
                timed("spatial_merge", lambda: run([python, str(spatial_merger), "--erax", str(dense_report), "--yolo26", str(yolo26_report), "--output", str(merged_report)], f"Merge spatial detections candidate {index:04}"))
            dense_data = load_json(merged_report)
            render_detections = merged_report
            if clear_here:
                dense_data, removed = apply_reviewed_clear(dense_data, clear_here, start)
                render_detections = temporary / f"dense-reviewed-{index:04}.json"
                render_detections.write_text(json.dumps(dense_data, indent=2), encoding="utf-8")
                clear_summary.append({"segment_index": index, "detections_removed": removed,
                                      "spatial_remaining": dense_data["spatial_detection_count"]})
                print(f"[Reviewed-clear candidate {index:04}] Removed {removed} detection(s) inside reviewed-clear ranges; "
                      f"{dense_data['spatial_detection_count']} spatial remain", flush=True)
            clear_sidecar.write_text(clear_signature, encoding="utf-8")
            segment_spatial_count = spatial_detection_count(dense_data)
            blur_events.extend(collect_blur_events(dense_data, start, index))
            if segment_spatial_count == 0:
                print(
                    f"[Skip renderer candidate {index:04}] "
                    + ("No spatial detections left after reviewed-clear" if clear_here else "Dense EraX found 0 spatial detections")
                    + "; encoding unchanged"
                    + (" in background." if executor is not None else "."),
                    flush=True,
                )
                schedule_unchanged(
                    index, candidate_clip, 0.0, segment_duration, start, end, True,
                    output, checkpoint, segment_spatial_count, True,
                    "reviewed_clear" if clear_here else "no_spatial_detections",
                )
                continue
            timed("render", lambda: run(
                [
                    python, str(renderer), str(candidate_clip),
                    "--detections", str(render_detections),
                    "--movie-offset", f"{start:.6f}",
                    "--scene-start", "0",
                    "--scene-end", f"{segment_duration:.6f}",
                    "--flow-scale", f"{args.flow_scale:.6f}",
                    "--flow-workers", "10",
                    "--max-flow-seconds", "1.0",
                    "--nipple-max-flow-seconds", "3",
                    "--flow-chunk-seconds", "60",
                    "--flow-overlap-seconds", "3",
                    "--sam-multi-box-per-frame",
                    *(["--video-bitrate", str(int(VIDEO_ENCODE["bitrate"] * VIDEO_ENCODE["factor"]))] if VIDEO_ENCODE["bitrate"] else []),
                    "--output", str(output),
                    "--report", str(temporary / f"render-{index:04}.json"),
                ],
                f"Render candidate {index:04}",
            ))
            finish_segment(index, start, end, True, output, checkpoint, segment_started, segment_spatial_count)

        if executor is not None:
            pending = sum(not future.done() for future in futures)
            if pending:
                print(f"\n[Background] Waiting for {pending} unchanged segment encode(s) to finish...", flush=True)
            wait_started = time.perf_counter()
            for future in futures:
                future.result()  # re-raises any background failure
            add_stage("waiting_for_background_encodes", time.perf_counter() - wait_started)

        missing = [index for index in range(1, len(segments) + 1) if index not in results_by_index]
        if missing:
            raise RuntimeError(f"Segments missing after processing: {missing[:10]}")
        results.extend(results_by_index[index] for index in range(1, len(segments) + 1))
        outputs.extend(segment_paths(index)[0] for index in range(1, len(segments) + 1))

        emit_progress(92.0, "assembling final movie")
        timed("assemble", lambda: concat_segments(
            ffmpeg,
            outputs,
            results,
            args.output,
            temporary,
            movie_duration,
            args.movie,
        ))

        emit_progress(96.0, "validating assembled movie")
        assembled_duration = probe_duration(ffprobe, args.output)
        assembled_delta = abs(assembled_duration - movie_duration)
        if assembled_delta > 0.500:
            raise RuntimeError(
                "Final output duration mismatch: "
                f"source={movie_duration:.3f}s output={assembled_duration:.3f}s "
                f"delta={assembled_delta:.3f}s tolerance=0.500s"
            )

        blur_events.sort(key=lambda event: event["start_seconds"])
        for event in blur_events:
            event["shadow_filter"] = classify_shadow_event(event)
        shadow_suppressed = [
            event for event in blur_events
            if event["shadow_filter"]["decision"] == "would_suppress"
        ]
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
            "shadow_filter": {
                "enabled": True,
                "enforcement": False,
                "rule_version": SHADOW_FILTER_VERSION,
                "actual_blur_events": len(blur_events),
                "would_keep": len(blur_events) - len(shadow_suppressed),
                "would_suppress": len(shadow_suppressed),
                "rendering_changed": False,
                "rule": {
                    "duration_seconds_lte": 0.10,
                    "detection_count_lte": 2,
                    "max_confidence_lt": 0.50,
                },
            },
            "reviewed_clear": {
                "path": str(args.reviewed_clear.resolve()) if args.reviewed_clear else None,
                "ranges": reviewed_clear,
                "segments": clear_summary,
            },
            "unchanged_workers": background_workers,
            "source_video_bitrate": VIDEO_ENCODE["bitrate"],
            "video_bitrate_factor": VIDEO_ENCODE["factor"],
            "stage_seconds": {name: round(value, 3) for name, value in sorted(stage_seconds.items())},
            "elapsed_seconds": round(total, 3),
            "processing_fps_equivalent": round(movie_duration * 24 / max(total, 1e-9), 3),
        }
        args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        emit_progress(100.0, "movie processing complete", blurs=len(blur_events))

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
        print(
            f"Shadow filter {SHADOW_FILTER_VERSION}: "
            f"would keep {len(blur_events) - len(shadow_suppressed)}/{len(blur_events)}, "
            f"would suppress {len(shadow_suppressed)}; rendering changed: NO"
        )
        print("Stage time (background encodes overlap other stages):")
        for name, value in sorted(stage_seconds.items(), key=lambda item: -item[1]):
            print(f"  {name:<32} {value:8.1f} sec")
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        if persistent_workdir or args.keep_workdir:
            print(f"Work directory retained: {temporary}")
        else:
            shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()

