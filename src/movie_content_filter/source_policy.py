"""Outside-source scene ranges + REPORT-ONLY confidence policy.

Sources:
  * SceneRadar.com  - human-entered ranges (sceneradar_client.py)
  * CringeMDb.com   - ranges generated from subtitles (often too narrow/early)

Policy being evaluated (nothing here changes what gets blurred):
  * Inside any listed sex/nudity scene (+ margin): lower bar - detections
    from 0.12 are reported as "would keep", and listed strong scenes not
    covered by a candidate window are reported as "would force-scan".
  * Outside every listed scene: higher bar (default 0.50) - ONLY when
    SceneRadar lists at least one medium/extreme sex scene and the listed
    runtime matches this copy. Detections below the bar are reported as
    "would remove".
  * Otherwise: generic rules (nothing would change).

Reviewed-clear ranges (ranges a person watched) are used to grade the
report: a "would remove" event inside a cleared range is a confirmed false
positive; one outside is either confirmed real (if the movie was fully
reviewed) or unreviewed.

Standalone use (from E:\\movie-content-filter):
  python .\\src\\movie_content_filter\\source_policy.py --slug Blue-Valentine-2010 --title "Blue Valentine" --year 2010
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import unicodedata
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sceneradar_client as sr  # noqa: E402

CRINGE_BASE = "https://cringemdb.com"
SCHEMA_VERSION = 1
SPATIAL = {"NIPPLE_EXPOSED", "MALE_GENITALIA_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "ANUS_EXPOSED", "BUTTOCKS_EXPOSED"}
CRINGE_SEXUAL = {"sex", "nudity", "sexual_violence", "suggestive"}


# ------------------------------------------------------------------ CringeMDb

def cringe_slug(title: str, year: int | None) -> str:
    text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    text = text.replace("&", " and ").replace("'", "")
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return f"{text}-{year}" if year else text


def parse_cringe_page(page: str) -> dict[str, Any]:
    scenes = []
    for match in re.finditer(r'<article class="sg-scene" id="scene-(\d+)">(.*?)</article>', page, re.S):
        scene_id, body = match.groups()
        start = re.search(r'<div class="sg-time">\s*<strong>([\d:]+)</strong>', body)
        end = re.search(r'<span>\s*to\s*([\d:]+)\s*</span>', body)
        kind = re.search(r'<i class="sg-dot ([\w-]+)"', body)
        level = re.search(r'</i>[^<]*<small>\s*([^<]+?)\s*</small>', body)
        desc = re.search(r'<p>(.*?)</p>', body, re.S)
        if not start:
            continue
        start_s = sr.hms_to_seconds(start.group(1))
        end_s = sr.hms_to_seconds(end.group(1)) if end else start_s + 30
        scenes.append({
            "id": int(scene_id),
            "category": kind.group(1) if kind else "unknown",
            "level": (level.group(1).lower() if level else ""),
            "start_seconds": start_s,
            "end_seconds": end_s,
            "start": sr.seconds_to_hms(start_s),
            "end": sr.seconds_to_hms(end_s),
            "description": sr._clean(desc.group(1)) if desc else "",
            "subtitle_generated": "Added by CringeMDb" in body,
        })
    runtime = re.search(r"from a subtitle for the (\d+)h (\d+)m release", page)
    title = re.search(r"<title>\s*(.*?)\s*Sexual Content", page, re.S)
    flags = {}
    for name, value in re.findall(r'<div class="content-flag">\s*<h3>([^<]+)</h3>\s*<h4>(.*?)</h4>', page, re.S):
        key = re.sub(r"[^a-z]+", "_", name.strip().lower()).strip("_")
        flags[key] = "yes" if "YES" in value.upper() else ("no" if "NO" in value.upper() else "")
    return {
        "title": sr._clean(title.group(1)) if title else None,
        "flags": flags,
        "no_scene_times_yet": "No scene times yet" in page,
        "runtime_seconds": int(runtime.group(1)) * 3600 + int(runtime.group(2)) * 60 if runtime else None,
        "scenes": scenes,
        "has_scene_guide": 'id="scene-guide"' in page,
    }


def cringe_override(out_path: Path, title: str, year: int | None) -> str | None:
    """reports\\cringemdb-overrides.json: {"The Terminator (1984)": "https://cringemdb.com/movie/...", "X (1999)": "none"}"""
    try:
        path = out_path.parents[2] / "cringemdb-overrides.json"
        table = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    except (OSError, ValueError, IndexError):
        return None
    value = table.get(f"{title} ({year})") if year else None
    value = value or table.get(title)
    if not value:
        return None
    value = value.strip()
    if value.lower() == "none":
        return "none"
    return value if value.startswith("http") else f"{CRINGE_BASE}/movie/{value.strip('/')}"


def load_or_fetch_cringe(out_path: Path, title: str, year: int | None, refresh: bool = False,
                         html_file: Path | None = None) -> dict[str, Any]:
    if out_path.exists() and not refresh and not html_file:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        stale_not_found = data.get("status") == "not_found" and "years_tried" not in data
        stale_found = data.get("status") == "found" and "flags" not in data and not data.get("override")
        wanted = cringe_override(out_path, title, year)
        if (wanted or None) != (data.get("override") or None):
            stale_found = True  # override added, changed or removed: look it up again
        if not stale_found and data.get("schema_version") == SCHEMA_VERSION and data.get("status") != "error" and not stale_not_found:
            data["_from_cache"] = True
            return data
    years = [year] if not year or html_file else [year, year - 1, year + 1]
    override = cringe_override(out_path, title, year)
    if override == "none":
        data = {"schema_version": SCHEMA_VERSION, "source": "cringemdb.com", "url": None, "status": "not_found",
                "override": "none", "scenes": [], "years_tried": [], "query": {"title": title, "year": year}}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data
    urls = [override] if override else [f"{CRINGE_BASE}/movie/{cringe_slug(title, y)}" for y in years]
    data: dict[str, Any] = {}
    for url in urls:
        data = {"schema_version": SCHEMA_VERSION, "source": "cringemdb.com", "url": url,
                "query": {"title": title, "year": year},
                "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        try:
            page = html_file.read_text(encoding="utf-8", errors="replace") if html_file else sr.http_get(url)
            data.update(parse_cringe_page(page))
            data["status"] = "found"
            if override:
                data["override"] = override
            break
        except RuntimeError as exc:
            cause = exc.__cause__ or exc
            not_found = "404" in str(exc) or (isinstance(cause, urllib.error.HTTPError) and cause.code == 404)
            data.update({"status": "not_found" if not_found else "error", "error": str(exc), "scenes": [],
                         "years_tried": years})
            if not not_found:
                break
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


# ------------------------------------------------------------------ ranges

def listed_ranges(radar: dict, cringe: dict, margin: float, offset: float) -> list[dict[str, Any]]:
    ranges = []
    if radar.get("status") == "found":
        for s in radar.get("scenes", []):
            if s["category"] == "sex":
                ranges.append({"source": "sceneradar", "level": s["level"], "start": s["start_seconds"] + offset,
                               "end": s["end_seconds"] + offset, "description": s["description"],
                               "strong": s["level"] in ("medium", "extreme")})
    if cringe.get("status") == "found":
        for s in cringe.get("scenes", []):
            if s["category"] in CRINGE_SEXUAL:
                ranges.append({"source": "cringemdb", "level": s["level"], "start": s["start_seconds"] + offset,
                               "end": s["end_seconds"] + offset, "description": s["description"],
                               "strong": s["category"] in ("sex", "nudity", "sexual_violence")})
    for r in ranges:
        r["range_start"], r["range_end"] = r["start"] - margin, r["end"] + margin
    return ranges


def inside(ranges: list[dict], t0: float, t1: float | None = None) -> list[dict]:
    t1 = t0 if t1 is None else t1
    return [r for r in ranges if t1 >= r["range_start"] and t0 <= r["range_end"]]


def load_cleared(path: Path) -> list[tuple[float, float]]:
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return [(sr.hms_to_seconds(str(r["start"])), sr.hms_to_seconds(str(r["end"]))) for r in data.get("ranges", [])]


# ------------------------------------------------------------------ detections

def load_spatial_detections(workdir: Path) -> list[dict[str, Any]]:
    points = []
    for path in sorted(workdir.glob("dense-merged-*.json")):
        segment = int(re.search(r"(\d{4})", path.name).group(1))
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("detections", []):
            if not isinstance(item, dict) or item.get("spatial_candidate") is not True:
                continue
            label = str(item.get("normalized_class") or "")
            if label not in SPATIAL or not isinstance(item.get("movie_seconds"), (int, float)):
                continue
            points.append({"t": float(item["movie_seconds"]), "class": label,
                           "conf": float(item.get("confidence") or 0.0), "segment": segment,
                           "source": item.get("detection_source", "erax")})
    points.sort(key=lambda p: p["t"])
    return points


def group_events(points: list[dict], gap: float = 1.0) -> list[list[dict]]:
    events: list[list[dict]] = []
    for p in points:
        if events and p["t"] - events[-1][-1]["t"] <= gap:
            events[-1].append(p)
        else:
            events.append([p])
    return events


def uncovered_seconds(start: float, end: float, windows: list[tuple[float, float]]) -> float:
    covered, cursor = 0.0, start
    for ws, we in sorted(windows):
        if we < cursor or ws > end:
            continue
        a, b = max(ws, cursor), min(we, end)
        if b > a:
            covered += b - a
            cursor = b
    return max(0.0, (end - start) - covered)


# ------------------------------------------------------------------ policy

def evaluate(report_root: Path, title: str, year: int | None, movie_duration: float | None = None,
             outside_conf: float = 0.50, inside_floor: float = 0.12, margin: float = 60.0,
             offset: float = 0.0, runtime_tolerance: float = 300.0, refresh: bool = False,
             audit_dir: Path | None = None) -> dict[str, Any]:
    workdir = report_root / "work"
    radar = sr.load_or_fetch(report_root / "sceneradar.json", title, year, refresh=refresh)
    cringe = load_or_fetch_cringe(report_root / "cringemdb.json", title, year, refresh=refresh)
    cleared = load_cleared(report_root / "reviewed-clear.json")

    candidate_path = report_root / "candidate-windows.json"
    windows: list[tuple[float, float]] = []
    if candidate_path.is_file():
        cdata = json.loads(candidate_path.read_text(encoding="utf-8"))
        movie_duration = movie_duration or cdata.get("duration_seconds")
        windows = [(float(w["start_seconds"]), float(w["end_seconds"])) for w in cdata.get("candidate_windows", [])
                   if "start_seconds" in w and "end_seconds" in w]

    ranges = listed_ranges(radar, cringe, margin, offset)
    radar_strong = [r for r in ranges if r["source"] == "sceneradar" and r["strong"]]
    runtime = radar.get("runtime_seconds")
    runtime_ok = bool(runtime and movie_duration and abs(runtime - movie_duration) <= runtime_tolerance)
    if radar.get("status") != "found":
        mode, reason = "generic", "SceneRadar has no page for this movie"
    elif not radar_strong:
        mode, reason = "inside_only", "SceneRadar lists no medium/extreme sex scene"
    elif not runtime_ok:
        mode, reason = "inside_only", f"SceneRadar runtime {runtime}s does not match this copy ({movie_duration}s)"
    else:
        mode, reason = "inside_and_outside", "SceneRadar lists medium/extreme scenes and runtime matches"
    if mode == "generic" and cringe.get("status") == "found" and ranges:
        mode, reason = "inside_only", "Only CringeMDb has ranges (too imprecise to raise the bar outside)"

    points = load_spatial_detections(workdir) if workdir.is_dir() else []
    rows, counts = [], {"events": 0, "would_remove": 0, "would_trim": 0, "kept": 0,
                        "would_remove_confirmed_false_positive": 0, "would_remove_not_cleared": 0,
                        "would_trim_not_cleared": 0,
                        "low_confidence_inside_would_keep": 0}
    for number, ev in enumerate(group_events(points), 1):
        t0, t1 = ev[0]["t"], ev[-1]["t"]
        hits = inside(ranges, t0, t1)
        max_conf = max(p["conf"] for p in ev)
        is_cleared = any(t1 >= a and t0 <= b for a, b in cleared)
        if hits:
            low = sum(inside_floor <= p["conf"] < 0.25 for p in ev)
            counts["low_confidence_inside_would_keep"] += low
            action = "kept (inside listed scene)"
        elif mode == "inside_and_outside":
            below = [p for p in ev if p["conf"] < outside_conf]
            if len(below) == len(ev):
                action = "WOULD REMOVE"
                counts["would_remove"] += 1
                counts["would_remove_confirmed_false_positive" if is_cleared else "would_remove_not_cleared"] += 1
            elif below:
                action = f"would trim {len(below)}/{len(ev)} detections"
                counts["would_trim"] += 1
                if not is_cleared:
                    counts["would_trim_not_cleared"] += 1
            else:
                action = f"kept (confidence {max_conf:.2f} >= {outside_conf})"
        else:
            action = "kept (generic rules)"
        if action.startswith("kept"):
            counts["kept"] += 1
        counts["events"] += 1
        best = max(hits, key=lambda r: (r["strong"], r["source"] == "sceneradar")) if hits else None
        rows.append({
            "event": number, "start": sr.seconds_to_hms(t0) + f".{int(round((t0 % 1) * 1000)):03d}",
            "end": sr.seconds_to_hms(t1) + f".{int(round((t1 % 1) * 1000)):03d}",
            "classes": ";".join(sorted({p['class'] for p in ev})), "detections": len(ev),
            "max_confidence": round(max_conf, 4),
            "listed_scene": f"{best['source']} {sr.seconds_to_hms(best['start'])}-{sr.seconds_to_hms(best['end'])} {best['level']}: {best['description'][:80]}" if best else "",
            "policy_action": action,
            "reviewed_clear": "yes" if is_cleared else "",
        })

    force_scan = []
    for r in ranges:
        if not r["strong"]:
            continue
        gap = uncovered_seconds(r["start"], r["end"], windows)
        if gap > 0:
            force_scan.append({"source": r["source"], "start": sr.seconds_to_hms(r["start"]),
                               "end": sr.seconds_to_hms(r["end"]), "uncovered_seconds": round(gap, 1)})

    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "report_only": True,
        "mode": mode, "mode_reason": reason,
        "settings": {"outside_confidence": outside_conf, "inside_floor": inside_floor,
                     "margin_seconds": margin, "offset_seconds": offset},
        "sources": {
            "sceneradar": {"status": radar.get("status"), "url": radar.get("url"), "runtime_seconds": runtime,
                           "sex_scenes": sum(1 for r in ranges if r["source"] == "sceneradar")},
            "cringemdb": {"status": cringe.get("status"), "url": cringe.get("url"),
                          "sexual_scenes": sum(1 for r in ranges if r["source"] == "cringemdb")},
        },
        "movie_duration_seconds": movie_duration,
        "reviewed_clear_ranges": len(cleared),
        "counts": counts,
        "would_force_scan": force_scan,
        "events": rows,
    }
    (report_root / "source-policy-report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    csv_targets = [report_root / "source-policy.csv"] + ([audit_dir / "source-policy.csv"] if audit_dir else [])
    for target in csv_targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["event"])
            writer.writeheader()
            writer.writerows(rows)
    return result


def print_summary(result: dict[str, Any]) -> None:
    c = result["counts"]
    print("\nOutside-source policy (REPORT ONLY - nothing was changed)")
    print("=" * 78)
    for name, info in result["sources"].items():
        print(f"{name:<11} {info['status']:<10} {info.get('url') or ''}")
    print(f"Mode: {result['mode']} - {result['mode_reason']}")
    print(f"Detection events: {c['events']}  kept: {c['kept']}  would remove: {c['would_remove']}  would trim: {c['would_trim']}")
    if result["reviewed_clear_ranges"]:
        print(f"  would remove, inside your reviewed-clear ranges (confirmed false positives): {c['would_remove_confirmed_false_positive']}")
        print(f"  would remove, NOT in reviewed-clear ranges (check these):                  {c['would_remove_not_cleared']}")
        print(f"  would trim,   NOT in reviewed-clear ranges (check these):                  {c['would_trim_not_cleared']}")
    print(f"Detections 0.12-0.25 inside listed scenes (would always be kept; today only corroborated ones are): {c['low_confidence_inside_would_keep']}")
    for item in result["would_force_scan"]:
        print(f"Would force-scan {item['source']} {item['start']}-{item['end']}: {item['uncovered_seconds']}s not covered by the coarse scan")
    for row in result["events"]:
        if (row["policy_action"] == "WOULD REMOVE" or row["policy_action"].startswith("would trim")) and not row["reviewed_clear"]:
            print(f"  CHECK: {row['start']} - {row['end']}  {row['classes']}  max {row['max_confidence']}")


def guess_title_year(folder_name: str) -> tuple[str, int | None]:
    match = re.match(r"^(.*?)\s*\((\d{4})\)", folder_name)
    return (match.group(1).strip(), int(match.group(2))) if match else (folder_name, None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report-only outside-source confidence policy")
    parser.add_argument("--slug", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--year", type=int)
    parser.add_argument("--project", type=Path, default=Path(r"E:\movie-content-filter"))
    parser.add_argument("--audit-dir", type=Path, help="Also write source-policy.csv here")
    parser.add_argument("--outside-confidence", type=float, default=0.50)
    parser.add_argument("--margin", type=float, default=60.0)
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--refresh", action="store_true", help="Download both sites again")
    args = parser.parse_args(argv)
    report_root = args.project / "reports" / "collection" / args.slug
    result = evaluate(report_root, args.title, args.year, outside_conf=args.outside_confidence,
                      margin=args.margin, offset=args.offset, refresh=args.refresh, audit_dir=args.audit_dir)
    print_summary(result)
    print(f"\nReport: {report_root / 'source-policy-report.json'}")
    print(f"Event list: {report_root / 'source-policy.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
