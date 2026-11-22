"""How much of the Plex "Scan Me" queue has scene timestamps on SceneRadar / CringeMDb.

Read-only: queries Plex for the labelled movies, looks each one up on both
sites (one visit per site per movie, cached under reports\\collection\\<slug>\\),
and writes reports\\source-coverage.csv.

Run from E:\\movie-content-filter:
  python .\\src\\movie_content_filter\\source_coverage.py
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sceneradar_client as sr  # noqa: E402
import source_policy as sp  # noqa: E402
from collection_processor import find_library_key, plex_xml, read_kometa_plex_credentials, safe_slug  # noqa: E402


def queue_with_durations(url: str, token: str, key: str, label: str) -> list[dict]:
    root = plex_xml(url, token, f"/library/sections/{key}/all", {"type": "1", "label": label})
    movies = []
    for video in root.findall("Video"):
        year = video.get("year")
        duration = video.get("duration")
        movies.append({
            "title": video.get("title", "Untitled"),
            "year": int(year) if year and year.isdigit() else None,
            "duration_seconds": int(duration) / 1000 if duration and duration.isdigit() else None,
        })
    return sorted(movies, key=lambda m: (m["title"].casefold(), m["year"] or 0))


def check_movie(project: Path, movie: dict, refresh: bool) -> dict:
    title, year = movie["title"], movie["year"]
    root = project / "reports" / "collection" / safe_slug(title, year)
    row = {"title": title, "year": year or "", "plex_runtime": sr.seconds_to_hms(movie["duration_seconds"]) if movie["duration_seconds"] else ""}

    try:
        radar = sr.load_or_fetch(root / "sceneradar.json", title, year, refresh=refresh)
    except Exception as exc:  # noqa: BLE001
        radar = {"status": "error", "error": str(exc), "scenes": []}
    sex = [s for s in radar.get("scenes", []) if s.get("category") == "sex"]
    strong = [s for s in sex if s.get("level") in ("medium", "extreme")]
    runtime = radar.get("runtime_seconds")
    runtime_ok = bool(runtime and movie["duration_seconds"] and abs(runtime - movie["duration_seconds"]) <= 300)
    row.update({
        "sceneradar": radar.get("status"),
        "sr_sex_scenes": len(sex) if radar.get("status") == "found" else "",
        "sr_medium_extreme": len(strong) if radar.get("status") == "found" else "",
        "sr_runtime": sr.seconds_to_hms(runtime) if runtime else "",
        "sr_runtime_matches": ("yes" if runtime_ok else "no") if radar.get("status") == "found" else "",
        "sr_url": radar.get("url", "") if radar.get("status") == "found" else "",
    })

    try:
        cringe = sp.load_or_fetch_cringe(root / "cringemdb.json", title, year, refresh=refresh)
    except Exception as exc:  # noqa: BLE001
        cringe = {"status": "error", "error": str(exc), "scenes": []}
    sexual = [s for s in cringe.get("scenes", []) if s.get("category") in sp.CRINGE_SEXUAL]
    row.update({
        "cringemdb": cringe.get("status"),
        "cm_sexual_scenes": len(sexual) if cringe.get("status") == "found" else "",
        "cm_url": cringe.get("url", "") if cringe.get("status") == "found" else "",
        "cm_flag_sex": (cringe.get("flags") or {}).get("sex_scene", ""),
        "cm_flag_nudity": (cringe.get("flags") or {}).get("nudity", ""),
        "cm_no_times_yet": ("yes" if cringe.get("no_scene_times_yet") else "") if cringe.get("status") == "found" else "",
    })

    if radar.get("status") == "found" and strong and runtime_ok:
        policy = "inside + outside (higher bar outside)"
    elif sex or sexual:
        policy = "inside only (lower bar in listed scenes)"
    elif "yes" in (row["cm_flag_sex"], row["cm_flag_nudity"]):
        policy = "on site, sex/nudity flagged but not timestamped"
    elif radar.get("status") == "found" or cringe.get("status") == "found":
        policy = "listed, but no sex/nudity scenes"
    else:
        policy = "generic rules"
    row["policy_available"] = policy
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="SceneRadar / CringeMDb coverage of the Plex Scan Me queue")
    parser.add_argument("--project", type=Path, default=Path(r"E:\movie-content-filter"))
    parser.add_argument("--kometa-config", type=Path, default=Path(r"C:\SafeVision\Kometa\config\config.yml"))
    parser.add_argument("--plex-library", default="Movies")
    parser.add_argument("--plex-label", default="Scan Me")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--refresh", action="store_true", help="Look every movie up again instead of using saved results")
    parser.add_argument("--output", type=Path, help=r"Default: reports\source-coverage.csv")
    args = parser.parse_args()

    project = args.project.resolve()
    url, token = read_kometa_plex_credentials(args.kometa_config)
    movies = queue_with_durations(url, token, find_library_key(url, token, args.plex_library), args.plex_label)
    if args.limit:
        movies = movies[: args.limit]
    print(f"Plex movies labelled {args.plex_label!r}: {len(movies)}", flush=True)

    rows, started = [], time.perf_counter()
    for number, movie in enumerate(movies, 1):
        row = check_movie(project, movie, args.refresh)
        rows.append(row)
        print(f"[{number}/{len(movies)}] {row['title']} ({row['year']}): SceneRadar={row['sceneradar']}"
              f"{' ' + str(row['sr_sex_scenes']) + ' sex' if row['sr_sex_scenes'] != '' else ''}"
              f"  CringeMDb={row['cringemdb']}"
              f"{' ' + str(row['cm_sexual_scenes']) + ' sexual' if row['cm_sexual_scenes'] != '' else ''}"
              f"  -> {row['policy_available']}", flush=True)

    output = args.output or project / "reports" / "source-coverage.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["title"])
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows) or 1
    def count(test) -> int:
        return sum(1 for r in rows if test(r))
    on_sr = count(lambda r: r["sceneradar"] == "found")
    on_cm = count(lambda r: r["cringemdb"] == "found")
    either = count(lambda r: "found" in (r["sceneradar"], r["cringemdb"]))
    errors = count(lambda r: "error" in (r["sceneradar"], r["cringemdb"]))
    print("\nCoverage summary")
    print("=" * 78)
    print(f"Movies checked:                    {len(rows)}")
    print(f"On SceneRadar:                     {on_sr} ({on_sr / total:.0%})")
    print(f"On CringeMDb:                      {on_cm} ({on_cm / total:.0%})")
    print(f"On either site:                    {either} ({either / total:.0%})")
    for label in ("inside + outside (higher bar outside)", "inside only (lower bar in listed scenes)",
                  "on site, sex/nudity flagged but not timestamped", "listed, but no sex/nudity scenes",
                  "generic rules"):
        n = count(lambda r, label=label: r["policy_available"] == label)
        print(f"  {label:<48} {n} ({n / total:.0%})")
    usable = count(lambda r: r["policy_available"].startswith(("inside", )))
    print(f"With usable sex/nudity timestamps:  {usable} ({usable / total:.0%})  - the rest use generic rules")
    if errors:
        print(f"Lookups that failed (network/site error, re-run to retry): {errors}")
    print(f"Elapsed: {time.perf_counter() - started:.0f}s")
    print(f"Details: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
