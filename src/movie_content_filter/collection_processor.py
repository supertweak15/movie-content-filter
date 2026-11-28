from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import traceback
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".webm"}

LOGGER = logging.getLogger("safevision.collection")

def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "calculating..."
    total = int(round(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours:
        return f"{hours:02d}h {minutes:02d}m {secs:02d}s"
    return f"{minutes:02d}m {secs:02d}s"

def setup_logging(project: Path) -> Path:
    log_dir = project / "reports" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = log_dir / f"collection-{stamp}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOGGER.handlers.clear()
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    return path

def render_progress(position: int, total: int, title: str, movie_percent: float, run_started: float, stage: str = "processing") -> None:
    fraction = max(0.0, min(1.0, movie_percent / 100.0))
    units_done = (position - 1) + fraction
    overall = (units_done / total * 100.0) if total else 100.0
    elapsed = time.perf_counter() - run_started
    eta = None if units_done <= 0.02 else elapsed / units_done * max(0.0, total - units_done)
    width = 24
    filled = max(0, min(width, int(round(width * fraction))))
    bar = "█" * filled + "░" * (width - filled)
    stage_text = stage.strip() or "processing"
    line = f"[{bar}] {movie_percent:5.1f}% | ETA {format_duration(eta)} | {stage_text}"
    print("\r" + line.ljust(120), end="", flush=True)

def run_streaming(command: list[str], description: str, cwd: Path | None = None, progress=None) -> None:
    LOGGER.info("START %s | cwd=%s | command=%s", description, cwd, subprocess.list2cmdline(command))
    process = subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    assert process.stdout is not None
    for raw in process.stdout:
        line = raw.rstrip("\r\n")
        LOGGER.info("%s | %s", description, line)
        if line.startswith("SAFEVISION_MEMORY "):
            LOGGER.info("%s | %s", description, line)
            continue
        if line.startswith("SAFEVISION_PROGRESS ") and progress is not None:
            try:
                payload = json.loads(line[len("SAFEVISION_PROGRESS "):])
                progress(float(payload.get("percent", 0.0)), str(payload.get("stage", "processing")))
            except Exception:
                LOGGER.exception("Could not parse orchestrator progress line: %s", line)
    returncode = process.wait()
    LOGGER.info("END %s | exit_code=%s", description, returncode)
    if returncode != 0:
        raise RuntimeError(f"{description} failed with exit code {returncode}")


@dataclass
class QueueItem:
    title: str
    year: int | None
    rating_key: str
    source: str | None
    status: str
    reason: str | None = None
    output: str | None = None
    started_at: float | None = None
    completed_at: float | None = None


def load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def run(command: list[str], description: str, cwd: Path | None = None) -> None:
    LOGGER.info("START %s | cwd=%s | command=%s", description, cwd, subprocess.list2cmdline(command))
    result = subprocess.run(command, cwd=cwd, check=False, capture_output=True, text=True)
    if result.stdout:
        LOGGER.info("%s stdout:\n%s", description, result.stdout.rstrip())
    if result.stderr:
        LOGGER.warning("%s stderr:\n%s", description, result.stderr.rstrip())
    if result.returncode != 0:
        raise RuntimeError(f"{description} failed with exit code {result.returncode}")


def read_kometa_plex_credentials(config_path: Path) -> tuple[str, str]:
    text = config_path.read_text(encoding="utf-8")
    env = os.environ
    url = env.get("PLEX_URL")
    token = env.get("PLEX_TOKEN")

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text) or {}
        plex = data.get("plex", {})
        url = url or str(plex.get("url", "")).strip()
        token = token or str(plex.get("token", "")).strip()
    except ImportError:
        pass

    if not url:
        match = re.search(r"(?ms)^plex:\s*$.*?^\s+url:\s*['\"]?([^'\"\r\n#]+)", text)
        if match:
            url = match.group(1).strip()
    if not token:
        match = re.search(r"(?ms)^plex:\s*$.*?^\s+token:\s*['\"]?([^'\"\r\n#]+)", text)
        if match:
            token = match.group(1).strip()

    if not url or not token or token.lower() in {"none", "null"}:
        raise RuntimeError(
            "Could not read Plex URL/token from Kometa config. Set PLEX_URL and PLEX_TOKEN environment variables."
        )
    return url.rstrip("/"), token


def plex_xml(url: str, token: str, path: str, params: dict[str, str] | None = None) -> ET.Element:
    query = dict(params or {})
    query["X-Plex-Token"] = token
    endpoint = f"{url}{path}?{urllib.parse.urlencode(query)}"
    with urllib.request.urlopen(endpoint, timeout=120) as response:
        return ET.fromstring(response.read())


def find_library_key(url: str, token: str, library_name: str) -> str:
    root = plex_xml(url, token, "/library/sections")
    for directory in root.findall("Directory"):
        if directory.get("title", "").casefold() == library_name.casefold():
            return str(directory.get("key"))
    available = [directory.get("title", "") for directory in root.findall("Directory")]
    raise RuntimeError(f"Plex library {library_name!r} not found. Available: {available}")


def scan_me_items(url: str, token: str, library_key: str, label: str) -> list[QueueItem]:
    root = plex_xml(
        url,
        token,
        f"/library/sections/{library_key}/all",
        {"type": "1", "label": label, "includeGuids": "1"},
    )
    items: list[QueueItem] = []
    for video in root.findall("Video"):
        source: str | None = None
        for part in video.findall("./Media/Part"):
            candidate = part.get("file")
            if candidate:
                source = candidate
                break
        year_text = video.get("year")
        items.append(
            QueueItem(
                title=video.get("title", "Untitled"),
                year=int(year_text) if year_text and year_text.isdigit() else None,
                rating_key=video.get("ratingKey", ""),
                source=source,
                status="queued",
            )
        )
    return items


def has_censored_marker(path: Path) -> bool:
    return "censored" in path.stem.casefold()


def censored_sibling_exists(source: Path) -> Path | None:
    for candidate in source.parent.iterdir():
        if not candidate.is_file() or candidate.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if "censored" not in candidate.stem.casefold():
            continue
        if ".partial" in candidate.stem.casefold():
            continue
        return candidate
    return None


def safe_slug(title: str, year: int | None) -> str:
    value = f"{title} ({year})" if year else title
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return value[:120] or "movie"


def output_path_for(source: Path) -> Path:
    return source.with_name(f"{source.stem} censored.mkv")


def ensure_archived_original(source: Path, archive_root: Path) -> Path:
    archive_root.mkdir(parents=True, exist_ok=True)
    archived = archive_root / source.name
    if archived.is_file():
        if archived.stat().st_size != source.stat().st_size:
            raise RuntimeError(
                f"Archive collision with different size: {archived}"
            )
        return archived
    partial = archived.with_suffix(archived.suffix + ".partial")
    partial.unlink(missing_ok=True)
    shutil.copy2(source, partial)
    if partial.stat().st_size != source.stat().st_size:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Archived source size validation failed: {archived}")
    partial.replace(archived)
    return archived


def probe_media(ffprobe: str, path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}:\n{result.stderr}")
    return json.loads(result.stdout)



def validate_source_integrity(ffmpeg: str, ffprobe: str, path: Path) -> dict[str, Any]:
    probe = probe_media(ffprobe, path)
    advertised_duration = float(probe["format"]["duration"])
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-v", "error", "-xerror", "-i", str(path),
         "-map", "0:v:0", "-f", "rawvideo", "NUL"],
        check=False, capture_output=True, text=True,
    )
    stderr = (result.stderr or "").strip()
    if result.returncode != 0:
        detail = stderr[-2000:] if stderr else f"ffmpeg exit code {result.returncode}"
        raise RuntimeError(
            f"Source integrity check failed for {path}. "
            f"Container advertises {advertised_duration:.3f}s but FFmpeg could not read it cleanly to EOF:\n{detail}"
        )
    return {"advertised_duration": round(advertised_duration, 3), "ffmpeg_raw_decode_to_eof": True}

def validate_output_decode(ffmpeg: str, ffprobe: str, path: Path, prefer_gpu: bool = True) -> dict[str, Any]:
    """Decode every video frame of OUR OWN output to prove it is readable.

    Uses the RTX video decoder (frames stay on the GPU) to keep the CPU free.
    If the GPU decode fails for any reason, the strict CPU decode runs
    instead, so a damaged file still fails. Source files always use the CPU
    check (validate_source_integrity) because they guard the originals.
    """
    if prefer_gpu:
        started = time.perf_counter()
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-v", "error", "-xerror",
             "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
             "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
            check=False, capture_output=True, text=True,
        )
        if result.returncode == 0 and not (result.stderr or "").strip():
            probe = probe_media(ffprobe, path)
            return {"advertised_duration": round(float(probe["format"]["duration"]), 3),
                    "ffmpeg_raw_decode_to_eof": True, "decoder": "gpu",
                    "decode_seconds": round(time.perf_counter() - started, 1)}
        detail = (result.stderr or "").strip()[-500:] or f"exit code {result.returncode}"
        print(f"GPU decode check did not pass cleanly ({detail}); running the strict CPU check instead", flush=True)
    started = time.perf_counter()
    validation = validate_source_integrity(ffmpeg, ffprobe, path)
    validation["decoder"] = "cpu"
    validation["decode_seconds"] = round(time.perf_counter() - started, 1)
    return validation


def run_source_policy(project: Path, slug: str, title: str, year: int | None, audit_dir: Path) -> dict[str, Any] | None:
    """Report-only outside-source policy. Never fails the movie."""
    try:
        sys.path.insert(0, str(project / "src/movie_content_filter"))
        import source_policy  # noqa: PLC0415
        result = source_policy.evaluate(project / "reports/collection" / slug, title, year, audit_dir=audit_dir)
        source_policy.print_summary(result)
        return {"mode": result["mode"], "counts": result["counts"],
                "sceneradar": result["sources"]["sceneradar"]["status"],
                "cringemdb": result["sources"]["cringemdb"]["status"]}
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: outside-source policy report skipped: {exc}", flush=True)
        return {"error": str(exc)}


def validate_output(ffprobe: str, source: Path, output: Path, tolerance: float) -> dict[str, Any]:
    source_probe = probe_media(ffprobe, source)
    output_probe = probe_media(ffprobe, output)
    source_duration = float(source_probe["format"]["duration"])
    output_duration = float(output_probe["format"]["duration"])
    delta = abs(source_duration - output_duration)
    streams = output_probe.get("streams", [])
    if not any(stream.get("codec_type") == "video" for stream in streams):
        raise RuntimeError("Output has no video stream")
    if not any(stream.get("codec_type") == "audio" for stream in streams):
        raise RuntimeError("Output has no audio stream")
    if delta > tolerance:
        raise RuntimeError(
            f"Output duration mismatch: source={source_duration:.3f}s output={output_duration:.3f}s "
            f"delta={delta:.3f}s tolerance={tolerance:.3f}s"
        )
    return {
        "source_duration": round(source_duration, 3),
        "output_duration": round(output_duration, 3),
        "duration_delta": round(delta, 3),
    }



def format_timestamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    hours, rem = divmod(ms, 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\arial.ttf"),
    Path(r"C:\Windows\Fonts\segoeui.ttf"),
    Path(r"C:\Windows\Fonts\consola.ttf"),
    Path(r"C:\Windows\Fonts\calibri.ttf"),
]


def resolve_audit_font(requested: Path | None) -> Path | None:
    """Return a TrueType font for drawtext.

    Windows FFmpeg builds without a fontconfig config crash (0xC0000005)
    when drawtext has no fontfile, so always pass an explicit font.
    """
    candidates = [requested] if requested else []
    candidates += FONT_CANDIDATES
    for candidate in candidates:
        if candidate and candidate.is_file():
            return candidate
    return None


def drawtext_font_option(font: Path | None) -> str:
    if font is None:
        return ""
    # drawtext wants forward slashes and an escaped drive colon: C\:/Windows/...
    value = font.as_posix().replace(":", r"\:").replace("'", r"\'")
    return f"fontfile='{value}':"


def create_audit_artifacts(ffmpeg: str, source: Path, report: Path, movie_folder: Path, output_name: str, font: Path | None = None) -> dict[str, Any]:
    data = load_json(report, {})
    events = data.get("blur_events", [])
    audit_dir = movie_folder / "SafeVision Audit"
    shots_dir = movie_folder / "SafeVision Screenshots"
    audit_dir.mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    screenshot_failures: list[str] = []
    font_option = drawtext_font_option(font)
    for number, event in enumerate(events, 1):
        start, end = float(event["start_seconds"]), float(event["end_seconds"])
        midpoint = start + max(0.0, end - start) / 2
        stamp = format_timestamp(midpoint)
        name = stamp.replace(":", "-") + ".jpg"
        screenshot = shots_dir / name
        # FFmpeg drawtext treats ':' as option separators. Escape timestamp
        # colons so text= receives the complete HH:MM:SS.mmm value.
        escaped_stamp = stamp.replace(":", r"\:")
        drawtext = f"drawtext={font_option}text='{escaped_stamp}':x=20:y=h-th-20:fontsize=36:fontcolor=white:box=1:boxcolor=black@0.7"
        base_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{midpoint:.3f}", "-i", str(source), "-frames:v", "1"]
        label = f"Audit screenshot {number}/{len(events)}"
        try:
            run([*base_cmd, "-vf", drawtext, "-q:v", "2", str(screenshot)], label)
        except RuntimeError as exc:
            # A missing picture must never discard a finished censored movie.
            # Retry once without the timestamp overlay, then record a warning.
            print(f"WARNING: {exc}; retrying without timestamp overlay", flush=True)
            try:
                run([*base_cmd, "-q:v", "2", str(screenshot)], f"{label} (no overlay)")
            except RuntimeError as exc2:
                print(f"WARNING: {exc2}; continuing without this screenshot", flush=True)
                screenshot_failures.append(name)
                name = ""
        confidences = [float(v) for v in event.get("confidences", []) if isinstance(v, (int, float))]
        if confidences:
            min_confidence = round(min(confidences), 4)
            avg_confidence = round(sum(confidences) / len(confidences), 4)
            max_confidence = round(max(confidences), 4)
        else:
            max_value = event.get("max_confidence")
            max_confidence = round(float(max_value), 4) if isinstance(max_value, (int, float)) else ""
            min_confidence = event.get("min_confidence", "")
            avg_confidence = event.get("avg_confidence", "")
        if isinstance(max_confidence, (int, float)):
            review_priority = "HIGH" if max_confidence < 0.25 else "MEDIUM" if max_confidence < 0.50 else "LOW"
        else:
            review_priority = "UNKNOWN"
        rows.append({"event": number, "start": format_timestamp(start), "end": format_timestamp(end), "duration_seconds": round(max(0.0, end-start), 3), "classes": ";".join(event.get("classes", [])), "detection_count": event.get("detection_count", ""), "min_confidence": min_confidence, "avg_confidence": avg_confidence, "max_confidence": max_confidence, "review_priority": review_priority, "segment_index": event.get("segment_index", ""), "screenshot": name})
    csv_path = audit_dir / "blur-audit.csv"
    fields = ["event", "start", "end", "duration_seconds", "classes", "detection_count", "min_confidence", "avg_confidence", "max_confidence", "review_priority", "segment_index", "screenshot"]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    shutil.copy2(report, audit_dir / "processing-report.json")
    summary = {"movie_output": output_name, "blur_event_count": len(rows), "audit_csv": str(csv_path), "screenshots_folder": str(shots_dir), "audit_font": str(font) if font else None, "screenshot_failures": screenshot_failures}
    write_json(audit_dir / "audit-summary.json", summary)
    return summary

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sequentially process Plex movies labeled Scan Me through movie-content-filter."
    )
    parser.add_argument("--project", type=Path, default=Path(r"E:\movie-content-filter"))
    parser.add_argument("--kometa-dir", type=Path, default=Path(r"C:\SafeVision\Kometa"))
    parser.add_argument("--kometa-config", type=Path, default=Path(r"C:\SafeVision\Kometa\config\config.yml"))
    parser.add_argument("--plex-library", default="Movies")
    parser.add_argument("--plex-label", default="Scan Me")
    parser.add_argument(
        "--original-archive",
        type=Path,
        default=Path(r"E:\Original unblurred movies"),
        help="Archive that must contain a clean source copy before D: is replaced.",
    )
    parser.add_argument("--skip-kometa", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Process movies. Without this flag, print a dry-run queue.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of movies to process; zero means all.")
    parser.add_argument("--duration-tolerance", type=float, default=1.0)
    parser.add_argument("--flow-scale", type=float, default=0.333)
    parser.add_argument("--merge-gap", type=float, default=2.0)
    parser.add_argument("--only", default="", help="Process only queue items whose title contains this text (case-insensitive).")
    parser.add_argument("--audit-font", type=Path, default=None, help="TrueType font for screenshot timestamps (default: Arial).")
    parser.add_argument("--no-reuse-partial", action="store_true", help="Always re-run censoring even when a valid .partial output exists.")
    parser.add_argument("--cpu-decode-check", action="store_true", help="Check the finished output with the CPU decoder instead of the GPU.")
    parser.add_argument("--no-source-policy", action="store_true", help="Skip the report-only SceneRadar/CringeMDb policy report.")
    args = parser.parse_args()

    args.project = args.project.resolve()
    args.original_archive = args.original_archive.resolve()
    log_path = setup_logging(args.project)
    LOGGER.info("SafeVision collection run started | argv=%s", sys.argv)
    orchestrator = args.project / "src/movie_content_filter/movie_processing_orchestrator.py"
    if not orchestrator.is_file():
        raise FileNotFoundError(orchestrator)
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe must be on PATH")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg must be on PATH")
    audit_font = resolve_audit_font(args.audit_font)
    if audit_font is None:
        print("WARNING: no TrueType font found; audit screenshots will have no timestamp overlay")

    if not args.skip_kometa:
        kometa_python = args.kometa_dir / "venv/Scripts/python.exe"
        if not kometa_python.is_file():
            kometa_python = Path(sys.executable)
        run(
            [str(kometa_python), "kometa.py", "--run", "--config", str(args.kometa_config)],
            "Run Kometa nudity labeling",
            cwd=args.kometa_dir,
        )

    plex_url, plex_token = read_kometa_plex_credentials(args.kometa_config)
    library_key = find_library_key(plex_url, plex_token, args.plex_library)
    queue = scan_me_items(plex_url, plex_token, library_key, args.plex_label)

    state_path = args.project / "reports/collection-processing-state.json"
    state = load_json(state_path, {"movies": {}})
    movies_state: dict[str, Any] = state.setdefault("movies", {})

    processable: list[QueueItem] = []
    for item in queue:
        source = Path(item.source) if item.source else None
        state_key = item.rating_key or f"{item.title}-{item.year}"
        prior = movies_state.get(state_key, {})
        prior_status = prior.get("status")
        prior_output_text = prior.get("output")
        prior_output = Path(prior_output_text) if prior_output_text else None
        if prior_status == "completed" and prior_output is not None and prior_output.is_file():
            item.status = "skipped_completed_state"
            item.reason = "state file records successful completion and validated output exists"
            item.output = str(prior_output)
        elif source is None or not source.is_file():
            item.status = "failed"
            item.reason = "Plex media path is unavailable on this computer"
        elif has_censored_marker(source):
            item.status = "skipped_already_censored"
            item.reason = "source filename already contains censored"
        else:
            existing = censored_sibling_exists(source)
            if existing:
                item.status = "skipped_already_censored"
                item.reason = f"censored sibling exists: {existing.name}"
                item.output = str(existing)
            elif prior_status == "completed":
                item.status = "failed"
                item.reason = "state says completed but recorded output is missing"
            elif prior_status == "failed_source_integrity":
                item.status = "skipped_failed_source_integrity"
                item.reason = prior.get("reason") or "source previously failed full decode integrity validation"
            else:
                processable.append(item)
        # Dry-run status is display-only for durable terminal states.
        # Never overwrite a previously completed/integrity-failed record with
        # skipped_* or queued state just because we are inspecting the queue.
        prior_status = movies_state.get(state_key, {}).get("status")
        if prior_status not in {"completed", "failed_source_integrity"}:
            movies_state[state_key] = asdict(item)
        LOGGER.info("QUEUE | %s (%s) | %s | %s | %s", item.title, item.year or "unknown", item.status, item.source or "NO PATH", item.reason or "")

    write_json(state_path, state)
    if not args.execute:
        print("SafeVision Queue Review")
        print("=" * 60)
        print(f"Movies with Plex label: {len(queue)}")
        print(f"Movies to process:      {len(processable)}")
        print(f"Log: {log_path}")
        print("\nRun with --execute after reviewing the queue.")
        return

    if args.only:
        needle = args.only.casefold()
        processable = [item for item in processable if needle in item.title.casefold()]
        LOGGER.info("--only %r selected %d movie(s)", args.only, len(processable))
    if args.limit > 0:
        processable = processable[: args.limit]
    total_movies = len(processable)
    run_started = time.perf_counter()
    run_completed = 0
    run_failed = 0
    total_blurs = 0
    print("SafeVision Production Run")
    print("=" * 60)
    print(f"Movies to process: {total_movies}")
    print(f"Run log: {log_path}")
    print("=" * 60)
    if not total_movies:
        print("Nothing needs processing.")
        return
    for position, item in enumerate(processable, start=1):
        state_key = item.rating_key or f"{item.title}-{item.year}"
        source = Path(str(item.source))
        slug = safe_slug(item.title, item.year)
        library_root = Path(r"D:\Movies")
        movie_folder = source.parent if source.parent != library_root else library_root / f"{item.title} ({item.year})"
        movie_folder.mkdir(parents=True, exist_ok=True)
        output = movie_folder / f"{source.stem} censored.mkv"
        report_root = args.project / "reports/collection" / slug
        workdir = report_root / "work"
        candidate_report = report_root / "candidate-windows.json"
        report = report_root / "processing-report.json"
        temporary_output = output.with_name(output.stem + ".partial" + output.suffix)

        item.status = "processing"
        item.started_at = time.time()
        item.output = str(output)
        movies_state[state_key] = asdict(item)
        write_json(state_path, state)

        display_title = f"{item.title} ({item.year or 'unknown'})"
        movie_started = time.perf_counter()
        print(f"\n[{position}/{total_movies}] {display_title}")
        displayed_percent = 0.0
        render_progress(position, total_movies, display_title, displayed_percent, run_started, "starting")
        def progress_update(percent: float, stage: str) -> None:
            nonlocal displayed_percent
            displayed_percent = max(displayed_percent, max(0.0, min(100.0, percent)))
            render_progress(position, total_movies, display_title, displayed_percent, run_started, stage)
            LOGGER.info("PROGRESS | %s | %.1f%% | %s", display_title, displayed_percent, stage)
        try:
            integrity = validate_source_integrity(ffmpeg, ffprobe, source)
            LOGGER.info("Source integrity passed: %s (%.3fs, readable to EOF)", source.name, integrity["advertised_duration"])
            progress_update(2.0, "source integrity validated")
            archived_source = ensure_archived_original(
                source,
                args.original_archive,
            )
            LOGGER.info("Clean original archived: %s", archived_source)
            progress_update(4.0, "original archived")
            reused_partial = False
            if not args.no_reuse_partial and temporary_output.is_file() and report.is_file():
                try:
                    validate_output(ffprobe, source, temporary_output, args.duration_tolerance)
                    reused_partial = True
                    LOGGER.info("Reusing finished censored output: %s", temporary_output)
                    progress_update(90.0, "reusing completed partial output")
                except Exception as exc:
                    LOGGER.warning("Existing partial output is not usable (%s); censoring again", exc)
            if not reused_partial:
              run_streaming(
                  [
                      sys.executable,
                      str(orchestrator),
                      str(source),
                      "--output",
                      str(temporary_output),
                      "--report",
                      str(report),
                      "--candidate-report",
                      str(candidate_report),
                      *(["--reuse-candidate-report"] if candidate_report.is_file() else []),
                      "--workdir",
                      str(workdir),
                      "--resume",
                      "--keep-workdir",
                      "--merge-gap",
                      str(args.merge_gap),
                      "--flow-scale",
                      str(args.flow_scale),
                  ],
                  f"Censor {item.title}",
                  cwd=args.project,
                  progress=progress_update,
              )
            validation = validate_output(ffprobe, source, temporary_output, args.duration_tolerance)
            decode_validation = validate_output_decode(ffmpeg, ffprobe, temporary_output, prefer_gpu=not args.cpu_decode_check)
            LOGGER.info("Output decode check passed on %s in %ss", decode_validation["decoder"].upper(), decode_validation["decode_seconds"])
            progress_update(96.0, "output validated")
            audit = create_audit_artifacts(ffmpeg, temporary_output, report, movie_folder, output.name, audit_font)
            if not args.no_source_policy:
                audit["source_policy"] = run_source_policy(args.project, slug, item.title, item.year, movie_folder / "SafeVision Audit")
            temporary_output.replace(output)
            source.unlink(missing_ok=True)
            item.status = "completed"
            validation["archived_original"] = str(archived_source)
            validation["full_decode_validation"] = decode_validation
            validation["audit"] = audit
            validation["reused_partial"] = reused_partial
            item.reason = json.dumps(validation)
            item.completed_at = time.time()
            blur_count = int(audit.get("blur_event_count", 0))
            total_blurs += blur_count
            run_completed += 1
            render_progress(position, total_movies, display_title, 100.0, run_started)
            print()
            print(f"COMPLETED | {display_title} | Blurs: {blur_count} | Time: {format_duration(time.perf_counter() - movie_started)}")
            LOGGER.info("COMPLETED | %s | blurs=%d | output=%s", display_title, blur_count, output)
        except Exception as exc:
            message = str(exc)
            if message.startswith("Source integrity check failed for"):
                item.status = "failed_source_integrity"
            else:
                item.status = "failed"
            item.reason = message
            run_failed += 1
            print()
            print(f"FAILED | {display_title} | See log: {log_path}", file=sys.stderr)
            LOGGER.error("FAILED | %s | %s\n%s", display_title, exc, traceback.format_exc())
        movies_state[state_key] = asdict(item)
        write_json(state_path, state)

    elapsed = time.perf_counter() - run_started
    print("\nSafeVision Run Complete")
    print("=" * 60)
    print(f"Processed successfully: {run_completed}")
    print(f"Failed:                 {run_failed}")
    print(f"Total blurs:            {total_blurs}")
    print(f"Total run time:         {format_duration(elapsed)}")
    print(f"State: {state_path}")
    print(f"Log:   {log_path}")
    LOGGER.info("RUN COMPLETE | completed=%d failed=%d blurs=%d elapsed=%.3fs", run_completed, run_failed, total_blurs, elapsed)


if __name__ == "__main__":
    main()
