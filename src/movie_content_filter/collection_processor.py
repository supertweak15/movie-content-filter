from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VIDEO_EXTENSIONS = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".webm"}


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
    print(f"\n[{description}]", flush=True)
    print(" ".join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, check=False)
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
    args = parser.parse_args()

    args.project = args.project.resolve()
    args.original_archive = args.original_archive.resolve()
    orchestrator = args.project / "src/movie_content_filter/movie_processing_orchestrator.py"
    if not orchestrator.is_file():
        raise FileNotFoundError(orchestrator)
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe must be on PATH")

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

    print(f"\nPlex label queue: {len(queue)} movie(s) with {args.plex_label!r}")
    processable: list[QueueItem] = []
    for item in queue:
        source = Path(item.source) if item.source else None
        state_key = item.rating_key or f"{item.title}-{item.year}"
        if source is None or not source.is_file():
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
            elif movies_state.get(state_key, {}).get("status") == "completed":
                item.status = "skipped_completed_state"
                item.reason = "state file already records successful completion"
            else:
                processable.append(item)
        movies_state[state_key] = asdict(item)
        print(f"- {item.title} ({item.year or 'unknown'}): {item.status} | {item.source or 'NO PATH'}")

    write_json(state_path, state)
    if not args.execute:
        print(f"\nDry run only. Processable movies: {len(processable)}")
        print("Re-run with --execute after reviewing the queue.")
        return

    if args.limit > 0:
        processable = processable[: args.limit]

    for position, item in enumerate(processable, start=1):
        state_key = item.rating_key or f"{item.title}-{item.year}"
        source = Path(str(item.source))
        output = output_path_for(source)
        slug = safe_slug(item.title, item.year)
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

        print(f"\n[{position}/{len(processable)}] Processing {item.title} ({item.year or 'unknown'})")
        try:
            archived_source = ensure_archived_original(
                source,
                args.original_archive,
            )
            print(f"Clean original archived: {archived_source}")
            run(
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
            )
            validation = validate_output(ffprobe, source, temporary_output, args.duration_tolerance)
            source.unlink()
            temporary_output.replace(output)
            item.status = "completed"
            validation["archived_original"] = str(archived_source)
            item.reason = json.dumps(validation)
            item.completed_at = time.time()
            print(f"Completed and validated: {output}")
        except Exception as exc:
            item.status = "failed"
            item.reason = str(exc)
            print(f"FAILED: {item.title}: {exc}", file=sys.stderr)
        movies_state[state_key] = asdict(item)
        write_json(state_path, state)

    completed = sum(value.get("status") == "completed" for value in movies_state.values())
    failed = sum(value.get("status") == "failed" for value in movies_state.values())
    print(f"\nCollection run finished. Completed={completed} Failed={failed}")
    print(f"State: {state_path}")


if __name__ == "__main__":
    main()
