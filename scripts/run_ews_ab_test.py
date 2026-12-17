"""Isolated End-to-End v2.8 A/B Test Runner for Eyes Wide Shut (1999).

Strictly isolated:
  - Reads untouched original from E:\\Original unblurred movies\\...
  - Writes ALL cache, telemetry, VLM veto logs, and rendered MP4 to C:\\SafeVisionTemp\\v28-ab-test\\ews_v28\\
  - Zero modifications to D:\\Movies, Plex, or production SQLite state.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

# Enable v2.8 features before importing pipeline modules
os.environ["SAFEVISION_ENABLE_VLM_GATE"] = "1"
os.environ["SAFEVISION_SAM_BF16"] = "1"
os.environ["SAFEVISION_AUTO_UPDATE_MODELS"] = "0"

from movie_content_filter.v2.full_movie_qualifier import run_full_movie_qualification
from movie_content_filter.v2.library_deployer import render_full_edited_media


def _fmt_ts(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _extract_blur_segments(cache_db: Path, run_id: str, gap_sec: float = 2.0) -> list[dict[str, Any]]:
    con = sqlite3.connect(str(cache_db))
    rows = con.execute(
        "SELECT frame_pts_ms FROM frame_masks WHERE run_id=? ORDER BY frame_pts_ms",
        (run_id,),
    ).fetchall()
    n_tracks = con.execute(
        "SELECT COUNT(*) FROM nudity_tracks WHERE run_id=?",
        (run_id,),
    ).fetchone()[0]
    con.close()
    if not rows:
        return []
    segs: list[dict[str, Any]] = []
    cur_start = rows[0][0] / 1000.0
    cur_end = cur_start
    cur_frames = 1
    for (pts_ms,) in rows[1:]:
        t = pts_ms / 1000.0
        if t - cur_end <= gap_sec:
            cur_end = t
            cur_frames += 1
        else:
            segs.append(
                {
                    "start_sec": round(cur_start, 2),
                    "end_sec": round(cur_end, 2),
                    "start_ts": _fmt_ts(cur_start),
                    "end_ts": _fmt_ts(cur_end),
                    "frames": cur_frames,
                }
            )
            cur_start = t
            cur_end = t
            cur_frames = 1
    segs.append(
        {
            "start_sec": round(cur_start, 2),
            "end_sec": round(cur_end, 2),
            "start_ts": _fmt_ts(cur_start),
            "end_ts": _fmt_ts(cur_end),
            "frames": cur_frames,
        }
    )
    return segs


def main() -> int:
    movie_path = Path(
        r"E:\Original unblurred movies\Eyes Wide Shut (1999) [1080p]\Eyes.Wide.Shut.1999.1080p.BluRay.x264.YIFY.mp4"
    )
    out_dir = Path(r"C:\SafeVisionTemp\v28-ab-test\ews_v28")
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered_mp4 = out_dir / "Eyes.Wide.Shut.1999.v28_ab_test.mp4"

    t_wall0 = time.perf_counter()
    print(f"[EWS A/B] Starting isolated v2.8 analysis on {movie_path.name} -> {out_dir}", flush=True)
    qual = run_full_movie_qualification(
        movie_path=movie_path,
        qual_dir=out_dir,
        enable_clip_male_veto=True,
        enable_clip_screen_recovery=True,
        run_profanity=True,
        run_nudity_blur=True,
        skip_if_no_hits=False,
        skip_streaming_validation=True,
    )
    analysis_sec = time.perf_counter() - t_wall0
    run_id = str(qual["run_id"])
    cache_db = Path(str(qual["cache_db"]))
    print(
        f"[EWS A/B] Analysis complete in {analysis_sec/60.0:.2f} min "
        f"(blurred_frames={qual['counters']['total_blurred_frames']}, "
        f"profanity={qual['counters']['total_profanity_events']})",
        flush=True,
    )

    t_ren0 = time.perf_counter()
    print(f"[EWS A/B] Rendering isolated output -> {rendered_mp4}", flush=True)
    render_res = render_full_edited_media(
        movie_path=movie_path,
        cache_db_path=cache_db,
        run_id=run_id,
        output_path=rendered_mp4,
        prefer_nvdec=True,
        prefer_nvenc=True,
        use_smart_segment_copy=True,
    )
    render_sec = time.perf_counter() - t_ren0
    total_sec = time.perf_counter() - t_wall0
    print(f"[EWS A/B] Render complete in {render_sec/60.0:.2f} min (total={total_sec/60.0:.2f} min)", flush=True)

    # Compare against all 31 audited Eyes Wide Shut TPs in master-blur-ledger.json
    ledger = json.loads(Path(r"E:\movie-content-filter\reports\v2-full-library\master-blur-ledger.json").read_text(encoding="utf-8"))
    ews_entry = next(m for m in ledger["movies"] if "Eyes Wide Shut" in m.get("title", ""))
    audited_tps = [e for e in ews_entry.get("events", []) if str(e.get("verdict", "")).upper() in ("TRUE", "TP", "PARTIAL")]

    v28_segs = _extract_blur_segments(cache_db, run_id)
    tp_hits = []
    tp_misses = []
    for tp in audited_tps:
        ts0, ts1 = float(tp["start_sec"]), float(tp["end_sec"])
        matched = any(seg["start_sec"] <= ts1 + 1.0 and seg["end_sec"] >= ts0 - 1.0 for seg in v28_segs)
        rec = {"start_ts": tp["start_ts"], "end_ts": tp["end_ts"], "start_sec": ts0, "end_sec": ts1, "verdict": tp["verdict"]}
        if matched:
            tp_hits.append(rec)
        else:
            tp_misses.append(rec)

    vlm_veto_path = out_dir / "vlm-vetoed-tracks.json"
    vlm_vetoed = json.loads(vlm_veto_path.read_text(encoding="utf-8")) if vlm_veto_path.is_file() else {"count": 0, "tracks": []}

    summary = {
        "movie": movie_path.name,
        "output_video": str(rendered_mp4),
        "output_size_bytes": rendered_mp4.stat().st_size if rendered_mp4.is_file() else 0,
        "run_id": run_id,
        "timings_sec": {
            "analysis_sec": round(analysis_sec, 2),
            "render_sec": round(render_sec, 2),
            "total_sec": round(total_sec, 2),
            "total_min": round(total_sec / 60.0, 2),
            "stage_seconds": qual.get("stage_seconds", {}),
        },
        "v28_counts": {
            "blurred_frames": qual["counters"]["total_blurred_frames"],
            "blur_segments": len(v28_segs),
            "profanity_events": qual["counters"]["total_profanity_events"],
            "vlm_vetoed_count": vlm_vetoed.get("count", 0),
        },
        "v274_ledger_baseline": {
            "elapsed_min": ews_entry.get("elapsed_min"),
            "blurred_frames": ews_entry.get("blurred_frames"),
            "blur_events_count": ews_entry.get("blur_events_count"),
            "profanity_mutes": ews_entry.get("profanity_mutes"),
        },
        "audited_tp_verification": {
            "tp_total": len(audited_tps),
            "tp_caught": len(tp_hits),
            "tp_missed": len(tp_misses),
            "missed_details": tp_misses,
        },
        "vlm_vetoed_tracks": vlm_vetoed.get("tracks", []),
        "render_result": render_res,
    }
    summary_path = out_dir / "ab-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[EWS A/B] Summary saved to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
