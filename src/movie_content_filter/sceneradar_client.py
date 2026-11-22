"""SceneRadar.com scene-alert fetcher and blur-audit cross-check.

Looks up a movie on SceneRadar.com, saves its scene alerts (time ranges,
category, level, description) to JSON, and optionally marks every event in a
SafeVision blur-audit.csv as inside / outside a listed nudity/sex scene.

This module never changes what gets blurred. It only produces data and a
review list.

Examples (run from E:\\movie-content-filter):
  python .\\src\\movie_content_filter\\sceneradar_client.py --title "Blue Valentine" --year 2010 --out reports\\collection\\Blue-Valentine-2010\\sceneradar.json
  python .\\src\\movie_content_filter\\sceneradar_client.py --title "Blue Valentine" --year 2010 --out ...\\sceneradar.json --audit-csv "D:\\Movies\\...\\SafeVision Audit\\blur-audit.csv"
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://sceneradar.com"
USER_AGENT = "movie-content-filter/1.0 (personal Plex library tool; one request per title, cached)"
REQUEST_PAUSE_SECONDS = 2.0
SCHEMA_VERSION = 1
LEVEL_RANK = {"light": 1, "medium": 2, "extreme": 3}

_last_request = 0.0


# ---------------------------------------------------------------- HTTP

def http_get(url: str, timeout: float = 30.0) -> str:
    """GET a page politely: identifying user agent, pause between requests, one retry."""
    global _last_request
    wait = REQUEST_PAUSE_SECONDS - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                _last_request = time.monotonic()
                return response.read().decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            _last_request = time.monotonic()
            if attempt == 0:
                time.sleep(5)
    raise RuntimeError(f"SceneRadar request failed: {url}: {last_error}")


# ---------------------------------------------------------------- parsing

def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def normalize_title(title: str) -> str:
    text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    text = text.lower().replace("&", " and ")
    text = re.sub(r"^(the|a|an)\s+", "", text)
    return re.sub(r"[^a-z0-9]+", "", text)


def parse_search_results(page: str) -> list[dict]:
    """Return [{url, title, year}] from a SceneRadar search results page."""
    results = []
    pattern = re.compile(
        r'<a href="(/m/[^"]+)">(.*?)</a>\s*<small class="text-muted">\((\d{4})\)</small>',
        re.S,
    )
    for match in pattern.finditer(page):
        href, inner, year = match.groups()
        inner = inner.rsplit("</svg>", 1)[-1]
        results.append({"url": BASE_URL + href, "title": _clean(inner), "year": int(year)})
    return results


def parse_runtime_seconds(page: str) -> int | None:
    match = re.search(r'legend[^"]*normal">\s*(\d+)h(\d+)m\s*</div>', page)
    if not match:
        return None
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60


def parse_movie_page(page: str) -> dict:
    """Return {title, year, runtime_seconds, scenes[]} from a SceneRadar movie page."""
    title_match = re.search(r"<title>\s*SceneRadar\.com - (.*?) scene alerts\s*</title>", page, re.S)
    year_match = re.search(r'\((?:<a[^>]*>)?\s*(\d{4})\s*(?:</a>)?\)', page)
    scenes = []
    block_pattern = re.compile(
        r'<div class="mb-4 scene-div type-(\w+) level-(\w+)" id="scene-(\d+)"\s*>(.*?)(?=<div class="mb-4 scene-div|\Z)',
        re.S,
    )
    for match in block_pattern.finditer(page):
        category, level, scene_id, body = match.groups()
        timing = re.search(r'data-start="(\d+)" data-duration="(\d+)"', body)
        if not timing:
            continue
        start, duration = int(timing.group(1)), int(timing.group(2))
        description = ""
        parts = body.split('class="d-md-none"', 1)
        if len(parts) == 2:
            desc_match = re.search(r"</span>\s*</span>\s*(.*?)</div>", parts[1], re.S)
            if desc_match:
                description = _clean(desc_match.group(1))
        scenes.append({
            "id": int(scene_id),
            "category": category,
            "level": level,
            "start_seconds": start,
            "end_seconds": start + duration,
            "start": seconds_to_hms(start),
            "end": seconds_to_hms(start + duration),
            "description": description,
        })
    if not scenes and "scene-list" not in page:
        raise ValueError("Page does not look like a SceneRadar movie page (layout may have changed)")
    return {
        "title": _clean(title_match.group(1)) if title_match else None,
        "year": int(year_match.group(1)) if year_match else None,
        "runtime_seconds": parse_runtime_seconds(page),
        "scenes": scenes,
    }


# ---------------------------------------------------------------- lookup

def find_movie_url(title: str, year: int | None) -> tuple[str | None, list[dict]]:
    query = urllib.parse.urlencode({"q": title})
    results = parse_search_results(http_get(f"{BASE_URL}/search?{query}"))
    wanted = normalize_title(title)
    exact = [r for r in results if normalize_title(r["title"]) == wanted]
    if year:
        same_year = [r for r in exact if r["year"] == year]
        near_year = [r for r in exact if abs(r["year"] - year) <= 1]
        chosen = same_year or near_year
    else:
        chosen = exact if len(exact) == 1 else []
    return (chosen[0]["url"] if chosen else None), results


def fetch_movie(title: str, year: int | None, url: str | None = None, html_file: Path | None = None) -> dict:
    searched: list[dict] = []
    if html_file:
        page = html_file.read_text(encoding="utf-8", errors="replace")
        url = url or f"file:{html_file}"
    else:
        if not url:
            url, searched = find_movie_url(title, year)
        if not url:
            return {
                "schema_version": SCHEMA_VERSION,
                "status": "not_found",
                "query": {"title": title, "year": year},
                "search_results": searched,
                "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "scenes": [],
            }
        page = http_get(url)
    parsed = parse_movie_page(page)
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "found",
        "source": "sceneradar.com",
        "url": url,
        "query": {"title": title, "year": year},
        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **parsed,
    }


def load_or_fetch(out_path: Path, title: str, year: int | None, refresh: bool = False,
                  url: str | None = None, html_file: Path | None = None) -> dict:
    if out_path.exists() and not refresh and not html_file:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        if data.get("schema_version") == SCHEMA_VERSION:
            data["_from_cache"] = True
            return data
    data = fetch_movie(title, year, url=url, html_file=html_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


# ---------------------------------------------------------------- audit cross-check

def seconds_to_hms(value: float) -> str:
    value = max(0.0, float(value))
    hours, rest = divmod(value, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{int(hours)}:{int(minutes):02d}:{int(seconds):02d}"


def hms_to_seconds(text: str) -> float:
    parts = [float(p) for p in text.strip().split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def nudity_ranges(data: dict, margin: float, offset: float, min_level: str = "light") -> list[dict]:
    floor = LEVEL_RANK.get(min_level, 1)
    ranges = []
    for scene in data.get("scenes", []):
        if scene["category"] != "sex" or LEVEL_RANK.get(scene["level"], 1) < floor:
            continue
        ranges.append({
            **scene,
            "range_start": scene["start_seconds"] + offset - margin,
            "range_end": scene["end_seconds"] + offset + margin,
        })
    return ranges


def cross_check_audit(audit_csv: Path, data: dict, margin: float, offset: float, out_csv: Path) -> dict:
    with audit_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ranges = nudity_ranges(data, margin, offset)
    summary = {"events": len(rows), "inside_extreme": 0, "inside_medium": 0, "inside_light": 0, "outside": 0}
    for row in rows:
        start, end = hms_to_seconds(row["start"]), hms_to_seconds(row["end"])
        hits = [r for r in ranges if end >= r["range_start"] and start <= r["range_end"]]
        if hits:
            best = max(hits, key=lambda r: LEVEL_RANK.get(r["level"], 1))
            row["sceneradar_match"] = f"inside_{best['level']}"
            row["sceneradar_scene"] = f"{best['start']}-{best['end']} {best['level']}: {best['description']}"
            row["review_hint"] = "listed scene" if best["level"] != "light" else "listed as light - check"
        else:
            row["sceneradar_match"] = "outside"
            row["sceneradar_scene"] = ""
            row["review_hint"] = "NOT on SceneRadar - review"
        summary[row["sceneradar_match"]] = summary.get(row["sceneradar_match"], 0) + 1
    fields = list(rows[0].keys()) if rows else []
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary["outside_events"] = [r.get("event") or r.get("\ufeffevent") for r in rows if r["sceneradar_match"] == "outside"]
    return summary


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch SceneRadar scene alerts and cross-check a blur audit")
    parser.add_argument("--title", required=True)
    parser.add_argument("--year", type=int)
    parser.add_argument("--out", type=Path, required=True, help="Where to save sceneradar.json (reused on later runs)")
    parser.add_argument("--url", help="Use this SceneRadar movie URL instead of searching")
    parser.add_argument("--html-file", type=Path, help="Parse a saved movie page instead of downloading")
    parser.add_argument("--refresh", action="store_true", help="Download again even if --out exists")
    parser.add_argument("--audit-csv", type=Path, help="blur-audit.csv to cross-check")
    parser.add_argument("--audit-out", type=Path, help="Cross-checked CSV (default: <audit>-sceneradar.csv)")
    parser.add_argument("--margin", type=float, default=60.0, help="Seconds added before/after each listed scene")
    parser.add_argument("--offset", type=float, default=0.0, help="Seconds to add to SceneRadar times for this copy")
    args = parser.parse_args(argv)

    data = load_or_fetch(args.out, args.title, args.year, refresh=args.refresh, url=args.url, html_file=args.html_file)
    if data["status"] != "found":
        print(f"SceneRadar: no match for {args.title} ({args.year}).")
        for result in data.get("search_results", [])[:10]:
            print(f"  candidate: {result['title']} ({result['year']})  {result['url']}")
        print(f"Saved: {args.out}")
        return 2

    cached = " (from saved copy)" if data.get("_from_cache") else ""
    print(f"SceneRadar: {data.get('title')} ({data.get('year')}){cached}  {data.get('url')}")
    if data.get("runtime_seconds"):
        print(f"Listed runtime: {seconds_to_hms(data['runtime_seconds'])}")
    for scene in data["scenes"]:
        print(f"  {scene['start']:>8} - {scene['end']:<8} {scene['category']:<9} {scene['level']:<8} {scene['description'][:70]}")
    print(f"Saved: {args.out}")

    if args.audit_csv:
        out_csv = args.audit_out or args.audit_csv.with_name(args.audit_csv.stem + "-sceneradar.csv")
        summary = cross_check_audit(args.audit_csv, data, args.margin, args.offset, out_csv)
        print(f"\nAudit cross-check (margin {args.margin:g}s, offset {args.offset:g}s): {summary['events']} events")
        for key in ("inside_extreme", "inside_medium", "inside_light", "outside"):
            print(f"  {key:<15} {summary.get(key, 0)}")
        print(f"  Outside events: {', '.join(summary['outside_events']) or 'none'}")
        print(f"Review list: {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
