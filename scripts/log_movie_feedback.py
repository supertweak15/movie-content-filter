#!/usr/bin/env python3
"""One-command local feedback logger for SafeVision v2.9.

Parses pasted movie audit feedback (stdin, --file, or --text), enriches each
event from the queue + per-movie SQLite cache, updates tp-fp-baseline.json,
writes reports/<slug>-v29-feedback.md, and prints a compact summary.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"E:\movie-content-filter")
QUEUE_DB = ROOT / "cache" / "v2-metadata" / "safevision-v2-full-library-queue.sqlite"
LEDGER_PATH = ROOT / "reports" / "v2-full-library" / "tp-fp-baseline.json"
REPORTS_DIR = ROOT / "reports"

_EVENT_RE = re.compile(
    r"^\s*(?:\d+\s*[\.\)]\s*)?"
    r"(?P<s_ts>\d{1,2}:\d{2}:\d{2})\s*[-–]\s*(?P<e_ts>\d{1,2}:\d{2}:\d{2})"
    r"(?:\s*\((?P<frames>\d+)\s*frames?\))?"
    r"\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
_MOVIE_RE = re.compile(r"^\s*(?:Movie\s*:\s*)(?P<title>.+?)\s*$", re.IGNORECASE)
_YEAR_RE = re.compile(r"^(?P<name>.+?)\s*\((?P<year>\d{4})\)\s*$")


def _ts_to_sec(ts: str) -> int:
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def _norm_ts(ts: str) -> str:
    sec = _ts_to_sec(ts)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def _slugify(title: str) -> str:
    base = _YEAR_RE.sub(r"\g<name>", title).strip().lower()
    base = re.sub(r"[^a-z0-9]+", "-", base).strip("-")
    return base or "movie"


def _infer_verdict(rest: str) -> tuple[str | None, str]:
    txt = rest.strip()
    if not txt:
        return None, ""
    low = txt.lower()
    has_partial = "partial" in low or (
        re.search(r"\btp\b", low) and (re.search(r"\bfp\b", low) or "missed" in low or "mostly" in low)
    )
    if re.search(r"\boptional\b", low):
        return "OPTIONAL", txt
    if has_partial:
        return "PARTIAL", txt
    if re.match(r"^tp\b", low) or (re.search(r"\btp\b", low) and not re.search(r"\bfp\b", low)):
        return "TP", txt
    if re.match(r"^fp\b", low) or (re.search(r"\bfp\b", low) and not re.search(r"\btp\b", low)):
        return "FP", txt
    return None, txt


def parse_feedback(raw_text: str, title_override: str | None = None) -> tuple[str, list[dict], list[str]]:
    title = title_override or ""
    events: list[dict] = []
    extra_notes: list[str] = []

    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        m_mov = _MOVIE_RE.match(s)
        if m_mov and not title:
            title = m_mov.group("title").strip()
            continue
        m_ev = _EVENT_RE.match(s)
        if m_ev:
            s_ts = _norm_ts(m_ev.group("s_ts"))
            e_ts = _norm_ts(m_ev.group("e_ts"))
            frames = int(m_ev.group("frames") or 0)
            verdict, notes = _infer_verdict(m_ev.group("rest") or "")
            events.append(
                {
                    "start_ts": s_ts,
                    "end_ts": e_ts,
                    "start_sec": _ts_to_sec(s_ts),
                    "end_sec": _ts_to_sec(e_ts),
                    "frames": frames,
                    "verdict": verdict,
                    "notes": notes,
                }
            )
            continue
        # Non-event note line (e.g. "Missed TP ..." or movie title on first line)
        if not title and not events and len(s) < 90 and not s.lower().startswith("log "):
            title = s
        elif not s.lower().startswith(("log this", "log each")):
            extra_notes.append(s)

    if not title:
        raise ValueError("Could not determine movie title; pass --title or include 'Movie: Title (Year)'.")
    return title, events, extra_notes


def find_queue_job(title: str) -> dict | None:
    if not QUEUE_DB.exists():
        return None
    m_yr = _YEAR_RE.match(title)
    base_title = m_yr.group("name").strip() if m_yr else title.strip()
    year = m_yr.group("year") if m_yr else None

    con = sqlite3.connect(str(QUEUE_DB))
    cols = [c[1] for c in con.execute("PRAGMA table_info(full_library_jobs)").fetchall()]
    if year:
        rows = con.execute(
            "SELECT * FROM full_library_jobs WHERE LOWER(title)=LOWER(?) AND CAST(year AS TEXT)=? ORDER BY job_id DESC",
            (base_title, year),
        ).fetchall()
    else:
        rows = []
    if not rows:
        rows = con.execute(
            "SELECT * FROM full_library_jobs WHERE LOWER(title)=LOWER(?) ORDER BY job_id DESC",
            (base_title,),
        ).fetchall()
    if not rows:
        rows = con.execute(
            "SELECT * FROM full_library_jobs WHERE LOWER(title) LIKE LOWER(?) ORDER BY job_id DESC LIMIT 5",
            (f"%{base_title}%",),
        ).fetchall()
    con.close()
    if not rows:
        return None
    # Prefer row with an existing cache_db_path
    dicts = [dict(zip(cols, r)) for r in rows]
    for d in dicts:
        if d.get("cache_db_path") and os.path.exists(d["cache_db_path"]):
            return d
    return dicts[0]


def enrich_event_from_cache(db: sqlite3.Connection | None, rid: str | None, fps: float, ev: dict) -> dict:
    s0, s1 = ev["start_sec"], ev["end_sec"]
    if db is not None and rid:
        dets = db.execute(
            "SELECT frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1 "
            "FROM nudity_detections WHERE run_id=? AND timestamp_sec BETWEEN ? AND ? ORDER BY confidence DESC",
            (rid, s0 - 2.0, s1 + 2.0),
        ).fetchall()
        if dets:
            peak = dets[0]
            confs = [float(d[4]) for d in dets]
            return {
                "labels": sorted({d[3] for d in dets}),
                "peak_class": peak[3],
                "min_conf": round(min(confs), 3),
                "avg_conf": round(sum(confs) / len(confs), 3),
                "max_conf": round(max(confs), 3),
                "det_count": len(dets),
                "peak_frame": int(peak[0]),
                "peak_box": [round(float(peak[i]), 1) for i in (5, 6, 7, 8)],
            }
        trs = db.execute(
            "SELECT class_name, max_confidence, keyframe_count, start_frame FROM nudity_tracks "
            "WHERE run_id=? AND end_frame >= ? AND start_frame <= ? ORDER BY max_confidence DESC",
            (rid, int((s0 - 2) * fps), int((s1 + 2) * fps)),
        ).fetchall()
        if trs:
            max_c = round(float(trs[0][1]), 3)
            min_c = round(min(float(t[1]) for t in trs), 3)
            return {
                "labels": sorted({t[0] for t in trs}),
                "peak_class": trs[0][0],
                "min_conf": min_c,
                "avg_conf": max_c,
                "max_conf": max_c,
                "det_count": sum(int(t[2]) for t in trs),
                "peak_frame": int(trs[0][3]),
                "peak_box": [0.0, 0.0, 0.0, 0.0],
            }
    return {
        "labels": ["NIPPLE_EXPOSED"],
        "peak_class": "NIPPLE_EXPOSED",
        "min_conf": 0.0,
        "avg_conf": 0.0,
        "max_conf": 0.0,
        "det_count": 0,
        "peak_frame": int(s0 * fps),
        "peak_box": [0.0, 0.0, 0.0, 0.0],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Log SafeVision movie feedback to ledger + markdown report.")
    ap.add_argument("--title", help="Override movie title (e.g. 'Drive (2011)')")
    ap.add_argument("--file", help="Path to text file with pasted feedback")
    ap.add_argument("--text", help="Inline feedback text")
    ap.add_argument("--dry-run", action="store_true", help="Parse and preview without writing files")
    args = ap.parse_args()

    if args.file:
        raw = Path(args.file).read_text(encoding="utf-8")
    elif args.text:
        raw = args.text
    else:
        raw = sys.stdin.read()

    title, events, extra_notes = parse_feedback(raw, title_override=args.title)
    job = find_queue_job(title)
    media_id = (job or {}).get("media_id") or f"movie_{_slugify(title)}"
    display_title = (
        f"{job['title']} ({job['year']})" if job and job.get("year") and f"({job['year']})" not in title else title
    )
    cache_db_path = (job or {}).get("cache_db_path")
    p2_exists = None
    db = None
    rid = None
    fw, fh, fps = 1920, 1080, 24000 / 1001.0

    if cache_db_path and os.path.exists(cache_db_path):
        cdir = Path(cache_db_path).parent
        p2_exists = (cdir / "v29_phase2_state.json").exists()
        db = sqlite3.connect(cache_db_path)
        rrow = db.execute("SELECT run_id FROM analysis_runs ORDER BY rowid DESC LIMIT 1").fetchone()
        rid = rrow[0] if rrow else None
        mcols = [c[1] for c in db.execute("PRAGMA table_info(movies)").fetchall()]
        mrow_t = db.execute("SELECT * FROM movies LIMIT 1").fetchone()
        if mrow_t:
            mrow = dict(zip(mcols, mrow_t))
            fw = int(mrow.get("width") or 1920)
            fh = int(mrow.get("height") or 1080)
            fps = float(mrow.get("fps_num") or 24000) / float(mrow.get("fps_den") or 1001)

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    recs = ledger["records"]
    by_id = {r["record_id"]: i for i, r in enumerate(recs)}
    now = datetime.now(timezone.utc).isoformat()

    added = updated = pending = 0
    enriched_rows: list[tuple[dict, dict]] = []
    for ev in events:
        meta = enrich_event_from_cache(db, rid, fps, ev)
        enriched_rows.append((ev, meta))
        if ev["verdict"] is None:
            pending += 1
            continue
        rec_id = f"{media_id}|{ev['start_ts']}-{ev['end_ts']}|{meta['peak_class']}"
        note_str = ev["notes"] or f"User-confirmed {ev['verdict']}"
        if p2_exists is False and "p1-only" not in note_str.lower():
            note_str = f"{note_str} (p1-only run)"
        rec = {
            "record_id": rec_id,
            "media_id": media_id,
            "title": display_title,
            "verdict": ev["verdict"],
            "labels": meta["labels"],
            "peak_class": meta["peak_class"],
            "min_conf": meta["min_conf"],
            "avg_conf": meta["avg_conf"],
            "max_conf": meta["max_conf"],
            "det_count": meta["det_count"],
            "frames": ev["frames"],
            "start_sec": float(ev["start_sec"]),
            "end_sec": float(ev["end_sec"]),
            "start_ts": ev["start_ts"],
            "end_ts": ev["end_ts"],
            "peak_frame": meta["peak_frame"],
            "peak_box": meta["peak_box"],
            "frame_width": fw,
            "frame_height": fh,
            "erax_max": 0.0,
            "y26_max": 0.0,
            "n640_max": 0.0,
            "clip_tight_female": None,
            "clip_tight_male": None,
            "clip_tight_clothed": None,
            "clip_wide_female": None,
            "clip_wide_male": None,
            "clip_wide_clothed": None,
            "context_labels": [],
            "notes": note_str,
            "recorded_utc": now,
        }
        if rec_id in by_id:
            recs[by_id[rec_id]] = rec
            updated += 1
        else:
            by_id[rec_id] = len(recs)
            recs.append(rec)
            added += 1

    if db is not None:
        db.close()

    counts = dict(Counter(r["verdict"] for r in recs))
    pos_count = counts.get("TP", 0) + counts.get("PARTIAL", 0)
    movies_count = len({r["title"] for r in recs})
    report_path = REPORTS_DIR / f"{_slugify(display_title)}-v29-feedback.md"

    if not args.dry_run:
        ledger["counts"] = counts
        ledger["updated_utc"] = now
        LEDGER_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

        md_lines = [
            f"# {display_title} — v2.9 Visual Audit Feedback",
            "",
            f"**Date:** {now[:10]} | **Job ID:** `{(job or {}).get('job_id', 'n/a')}` (`{media_id}`) | "
            f"**Status:** `{(job or {}).get('status', 'n/a')}` | **Phase 2 Complete:** `{p2_exists}`",
            "",
        ]
        if extra_notes:
            md_lines.append("## Notes")
            for n in extra_notes:
                md_lines.append(f"- {n}")
            md_lines.append("")
        md_lines.extend(
            [
                f"## Events ({len(events)} total; {added} added, {updated} updated, {pending} pending)",
                "| # | Window | Frames | Verdict | Peak Class / Conf | Notes |",
                "|---|---|---|---|---|---|",
            ]
        )
        for i, (ev, meta) in enumerate(enriched_rows, 1):
            v_str = f"**{ev['verdict']}**" if ev["verdict"] else "*(pending)*"
            md_lines.append(
                f"| {i} | `{ev['start_ts']} - {ev['end_ts']}` | {ev['frames']} | {v_str} | "
                f"`{meta['peak_class']}` {meta['max_conf']:.3f} ({meta['det_count']} dets) | {ev['notes']} |"
            )
        report_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Compact summary (minimal token footprint!)
    print(f"MOVIE: {display_title} | job={(job or {}).get('job_id')} status={(job or {}).get('status')} p2_complete={p2_exists}")
    print(f"EVENTS: total={len(events)} added={added} updated={updated} pending={pending} dry_run={args.dry_run}")
    print(f"LEDGER: {len(recs)} records ({pos_count} protected pos: {counts.get('TP',0)} TP + {counts.get('PARTIAL',0)} PARTIAL, {counts.get('FP',0)} FP, {counts.get('OPTIONAL',0)} OPT) across {movies_count} movies")
    print(f"REPORT: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
