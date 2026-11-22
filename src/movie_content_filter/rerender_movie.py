"""Re-render an already-censored movie using its saved detections.

Use after adding reviewed-clear ranges (time ranges you have watched and
confirmed contain no nudity). Scanning is NOT repeated: the saved coarse scan,
dense EraX, YOLO26 and merged detections are reused. Only candidates whose
reviewed-clear ranges changed are rendered again.

Steps:
  1. copy the clean original from the archive back next to the censored copy
     (same path as the first run, so saved work matches)
  2. run the orchestrator with --resume and --reviewed-clear
  3. validate duration/streams and decode the new output to the end
  4. move the old audit + report to reports\\collection\\<slug>\\previous-<time>
  5. write a new audit and screenshots, then replace the censored copy
  6. delete the temporary original copy from D: (the archive keeps it)

Dry run (default) only prints the plan. Add --execute to do it.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collection_processor import (  # noqa: E402
    create_audit_artifacts,
    load_json,
    resolve_audit_font,
    run,
    run_source_policy,
    validate_output,
    validate_output_decode,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-render a censored movie from saved detections with reviewed-clear ranges")
    parser.add_argument("--slug", required=True, help=r"Folder name under reports\collection, e.g. Blue-Valentine-2010")
    parser.add_argument("--movie-folder", type=Path, required=True, help=r"Plex movie folder on D:, e.g. D:\Movies\Blue Valentine (2010) [1080p]")
    parser.add_argument("--original-name", help="Original file name (default: the censored file name without ' censored')")
    parser.add_argument("--project", type=Path, default=Path(r"E:\movie-content-filter"))
    parser.add_argument("--original-archive", type=Path, default=Path(r"E:\Original unblurred movies"))
    parser.add_argument("--reviewed-clear", type=Path, help=r"Default: reports\collection\<slug>\reviewed-clear.json")
    parser.add_argument("--merge-gap", type=float, default=2.0)
    parser.add_argument("--flow-scale", type=float, default=0.333)
    parser.add_argument("--duration-tolerance", type=float, default=1.0)
    parser.add_argument("--audit-font", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--title", help="Movie title for SceneRadar/CringeMDb (default: from the folder name)")
    parser.add_argument("--year", type=int)
    parser.add_argument("--cpu-decode-check", action="store_true", help="Check the output with the CPU decoder instead of the GPU")
    parser.add_argument("--no-source-policy", action="store_true", help="Skip the report-only outside-source policy")
    args = parser.parse_args()

    project = args.project.resolve()
    report_root = project / "reports" / "collection" / args.slug
    workdir = report_root / "work"
    candidate_report = report_root / "candidate-windows.json"
    report = report_root / "processing-report.json"
    reviewed_clear = (args.reviewed_clear or report_root / "reviewed-clear.json").resolve()
    orchestrator = project / "src/movie_content_filter/movie_processing_orchestrator.py"
    folder = args.movie_folder

    censored = [p for p in folder.iterdir() if p.is_file() and p.stem.endswith(" censored") and p.suffix.lower() == ".mkv"]
    if len(censored) != 1:
        raise RuntimeError(f"Expected exactly one '* censored.mkv' in {folder}, found {[p.name for p in censored]}")
    censored_path = censored[0]
    original_name = args.original_name or censored_path.name.replace(" censored.mkv", ".mkv")
    archived = args.original_archive / original_name
    source = folder / original_name
    partial = censored_path.with_name(censored_path.stem + ".partial" + censored_path.suffix)

    problems = []
    for label, path in (("archived original", archived), ("saved coarse scan", candidate_report),
                        ("saved work folder", workdir), ("reviewed-clear list", reviewed_clear),
                        ("orchestrator", orchestrator)):
        if not path.exists():
            problems.append(f"missing {label}: {path}")
    if (workdir / "manifest.json").is_file():
        manifest_movie = load_json(workdir / "manifest.json", {}).get("movie")
        if manifest_movie and Path(manifest_movie) != source.resolve():
            problems.append(f"saved work was made from {manifest_movie}, not {source}")

    ranges = load_json(reviewed_clear, {}).get("ranges", []) if reviewed_clear.is_file() else []
    print("Re-render plan")
    print("=" * 78)
    print(f"Censored copy:      {censored_path}")
    print(f"Clean original:     {archived}")
    print(f"Temporary copy:     {source}")
    print(f"Saved work:         {workdir}")
    print(f"Reviewed-clear:     {reviewed_clear} ({len(ranges)} range(s))")
    for item in ranges:
        print(f"  {item.get('start')} - {item.get('end')}  {item.get('note', '')}")
    if problems:
        for problem in problems:
            print(f"PROBLEM: {problem}")
        return 2
    if not args.execute:
        print("\nDry run only. Add --execute to re-render.")
        return 0

    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe must be on PATH")
    started = time.time()

    if not source.is_file() or source.stat().st_size != archived.stat().st_size:
        print(f"\nCopying clean original to {source} ...", flush=True)
        temp_copy = source.with_name(source.name + ".copying")
        shutil.copy2(archived, temp_copy)
        if temp_copy.stat().st_size != archived.stat().st_size:
            temp_copy.unlink(missing_ok=True)
            raise RuntimeError("Copy of the original failed size check")
        temp_copy.replace(source)
    partial.unlink(missing_ok=True)

    run([
        sys.executable, str(orchestrator), str(source),
        "--output", str(partial),
        "--report", str(report),
        "--candidate-report", str(candidate_report),
        "--reuse-candidate-report",
        "--workdir", str(workdir),
        "--resume", "--keep-workdir",
        "--merge-gap", str(args.merge_gap),
        "--flow-scale", str(args.flow_scale),
        "--reviewed-clear", str(reviewed_clear),
    ], "Re-render with reviewed-clear ranges", cwd=project)

    validation = validate_output(ffprobe, source, partial, args.duration_tolerance)
    validation["full_decode_validation"] = validate_output_decode(ffmpeg, ffprobe, partial, prefer_gpu=not args.cpu_decode_check)
    decoded = validation["full_decode_validation"]
    print(f"Validated new output: delta {validation['duration_delta']}s, decoded to end on "
          f"{decoded['decoder'].upper()} in {decoded['decode_seconds']}s", flush=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    previous = report_root / f"previous-{stamp}"
    previous.mkdir(parents=True, exist_ok=True)
    for name in ("SafeVision Audit", "SafeVision Screenshots"):
        old = folder / name
        if old.is_dir():
            shutil.move(str(old), str(previous / name))
    print(f"Previous audit moved to {previous}", flush=True)

    audit = create_audit_artifacts(ffmpeg, partial, report, folder, censored_path.name, resolve_audit_font(args.audit_font))
    if not args.no_source_policy:
        title, year = args.title, args.year
        if not title:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from source_policy import guess_title_year  # noqa: PLC0415
            title, guessed_year = guess_title_year(folder.name)
            year = year or guessed_year
        audit["source_policy"] = run_source_policy(project, args.slug, title, year, folder / "SafeVision Audit")
    partial.replace(censored_path)
    source.unlink(missing_ok=True)

    state_path = project / "reports/collection-processing-state.json"
    state = load_json(state_path, {"movies": {}})
    for record in state.get("movies", {}).values():
        if record.get("output") and Path(record["output"]) == censored_path:
            try:
                reason = json.loads(record.get("reason") or "{}")
            except json.JSONDecodeError:
                reason = {"previous_reason": record.get("reason")}
            reason.update({"rerendered_at": stamp, "reviewed_clear": str(reviewed_clear),
                           "rerender_validation": validation, "audit": audit})
            record["reason"] = json.dumps(reason)
    write_json(state_path, state)

    print(f"\nRe-render complete in {time.time() - started:.0f} sec")
    print(f"Censored copy: {censored_path} ({censored_path.stat().st_size:,} bytes)")
    print(f"Blur events now: {audit['blur_event_count']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
