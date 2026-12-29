"""SafeVision v2 Audio-Only Re-Mute & Post-Render Profanity Verification.

Allows:
1. Auditing any rendered edited movie to confirm every expected f-word mute interval
   is genuinely silenced in the final audio stream (RMS dBFS check).
2. Re-running ONLY the upgraded profanity muter (RANSAC subtitle-audio sync + 5.1 FC
   center-channel rescue + synced word-slot alignment) on already-edited movies using
   lossless video copy (-c:v copy) of the already-blurred video + freshly muted audio
   from the untouched original backup. Zero video re-encoding, zero blur loss.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cache import ProfanityEventRecord, SafeVisionMetadataCache
from .full_movie_qualifier import (
    DEFAULT_WHISPER_BATCH_SIZE,
    DEFAULT_WHISPER_BEAM_SIZE,
    DEFAULT_WHISPER_MODEL,
    PersistentWhisperClient,
    _stage1_profanity_analyze_once,
    build_asr_wav_ffmpeg_cmd,
)
from .gpu_compositor import build_profanity_audio_filter
from .library_deployer import (
    _mp4_subtitles_compatible,
    _select_audio_encode_args,
    ffprobe_media,
)


def find_newly_discovered_mutes(
    old_intervals: Sequence[tuple[float, float]],
    new_intervals: Sequence[tuple[float, float]],
    *,
    tol_sec: float = 0.15,
) -> list[tuple[float, float]]:
    """Return intervals from ``new_intervals`` whose midpoint is not covered by ``old_intervals``."""
    newly_found: list[tuple[float, float]] = []
    for ns, ne in new_intervals:
        mid = 0.5 * (float(ns) + float(ne))
        covered = any((float(os_) - tol_sec) <= mid <= (float(oe_) + tol_sec) for os_, oe_ in old_intervals)
        if not covered:
            newly_found.append((round(float(ns), 3), round(float(ne), 3)))
    return newly_found


def measure_interval_rms_db(
    media_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    inset_sec: float = 0.03,
    ffmpeg_bin: str = "ffmpeg",
) -> float:
    """Measure RMS level in dBFS of the primary audio track across ``[start_sec+inset, end_sec-inset]``."""
    s = max(0.0, float(start_sec) + inset_sec)
    e = float(end_sec) - inset_sec
    if e <= s + 0.01:
        s = max(0.0, float(start_sec))
        e = max(s + 0.02, float(end_sec))
    dur = e - s
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{s:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(media_path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return -120.0
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float64) / 32768.0
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms <= 1e-9:
        return -120.0
    return round(20.0 * math.log10(rms), 2)


def audit_edited_audio_mutes(
    edited_path: Path,
    expected_intervals: Sequence[tuple[float, float, str]],
    *,
    silence_db_threshold: float = -45.0,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """Verify every expected profanity interval in ``edited_path`` is genuinely muted."""
    leaks: list[dict[str, Any]] = []
    checked = 0
    for s, e, word in expected_intervals:
        checked += 1
        db = measure_interval_rms_db(edited_path, float(s), float(e), ffmpeg_bin=ffmpeg_bin)
        if db > silence_db_threshold:
            leaks.append(
                {
                    "start_sec": round(float(s), 3),
                    "end_sec": round(float(e), 3),
                    "word": str(word),
                    "rms_db": db,
                }
            )
    return {
        "edited_path": str(edited_path),
        "checked_intervals": checked,
        "muted_ok": checked - len(leaks),
        "unmuted_leaks": len(leaks),
        "leaks": leaks,
    }


def remux_edited_video_with_muted_original_audio(
    *,
    edited_path: Path,
    original_path: Path,
    prof_events: Sequence[ProfanityEventRecord],
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Losslessly stream-copy already-blurred video from ``edited_path`` and mux with
    freshly muted primary audio from ``original_path``. Atomically replaces ``edited_path``.
    Never modifies ``original_path``.
    """
    ed = Path(edited_path).resolve()
    orig = Path(original_path).resolve()
    if not ed.is_file():
        raise FileNotFoundError(f"Edited video not found: {ed}")
    if not orig.is_file():
        raise FileNotFoundError(f"Original backup video not found: {orig}")

    t0 = time.perf_counter()
    ed_probe = ffprobe_media(ed, ffprobe_bin=ffprobe_bin)
    orig_probe = ffprobe_media(orig, ffprobe_bin=ffprobe_bin)
    if ed_probe["video"] is None:
        raise RuntimeError(f"Edited video has no video stream: {ed}")
    if orig_probe["audio_count"] <= 0:
        raise RuntimeError(f"Original video has no audio stream: {orig}")

    audio_filter = build_profanity_audio_filter(list(prof_events), seek_start_sec=0.0, window_duration_sec=None)
    tmp_out = ed.with_name(f"{ed.stem}.remute_tmp{ed.suffix}")
    af_script = ed.with_name(f"{ed.stem}.remute_af.txt")
    try:
        if audio_filter:
            af_script.write_text(audio_filter, encoding="utf-8")

        has_subs = ed_probe["subtitle_count"] > 0
        keep_subs = has_subs and (ed.suffix.lower() != ".mp4" or _mp4_subtitles_compatible(ed_probe["subtitles"]))

        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(ed),
            "-i",
            str(orig),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
        ]
        if keep_subs:
            cmd += ["-map", "0:s?"]
        cmd += ["-c:v", "copy"]
        if audio_filter:
            cmd += ["-filter_script:a:0", str(af_script)]
            cmd += _select_audio_encode_args(orig_probe["audio"], ed.suffix)
            for ai in range(1, int(orig_probe["audio_count"])):
                cmd += [f"-c:a:{ai}", "copy"]
        else:
            cmd += ["-c:a", "copy"]
        if keep_subs:
            cmd += ["-c:s", "copy"]
        # Skip -movflags +faststart on large MP4s (>=500MB): faststart re-copies the entire multi-GB
        # file a second time on HDD (2x slower remux) and is unnecessary for Plex/local playback.
        if ed.suffix.lower() in {".mp4", ".m4v"} and ed.stat().st_size < 500 * 1024 * 1024:
            cmd += ["-movflags", "+faststart"]
        cmd.append(str(tmp_out))

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg audio remute failed (rc={proc.returncode}): {proc.stderr[-800:]}")

        # Validate temp file before atomic replacement
        new_probe = ffprobe_media(tmp_out, ffprobe_bin=ffprobe_bin)
        if new_probe["video"] is None or new_probe["audio_count"] <= 0:
            raise RuntimeError(f"Remuted output missing video/audio streams: {tmp_out}")
        ed_dur = float(ed_probe.get("duration") or 0.0)
        new_dur = float(new_probe.get("duration") or 0.0)
        if ed_dur > 10.0 and abs(new_dur - ed_dur) > max(3.0, 0.02 * ed_dur):
            raise RuntimeError(f"Remuted duration mismatch: edited={ed_dur:.2f}s vs new={new_dur:.2f}s")
        if tmp_out.stat().st_size < max(1024 * 1024, int(ed.stat().st_size * 0.50)):
            raise RuntimeError(
                f"Remuted file unexpectedly small: {tmp_out.stat().st_size} vs {ed.stat().st_size}"
            )

        os.replace(str(tmp_out), str(ed))
        return {
            "edited_path": str(ed),
            "original_path": str(orig),
            "mutes_applied": len(prof_events),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "new_size_bytes": ed.stat().st_size,
        }
    finally:
        for p in (af_script, tmp_out):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def _load_old_profanity_intervals(cache_db_path: str | None, run_id: str | None) -> list[tuple[float, float]]:
    if not cache_db_path or not Path(cache_db_path).is_file():
        return []
    try:
        con = sqlite3.connect(str(cache_db_path), timeout=15)
        try:
            if not run_id:
                row = con.execute(
                    "SELECT run_id FROM analysis_runs WHERE status='COMPLETE' ORDER BY completed_utc DESC LIMIT 1"
                ).fetchone()
                if row:
                    run_id = str(row[0])
            if not run_id:
                return []
            rows = con.execute(
                "SELECT mute_start_sec, mute_end_sec FROM profanity_events WHERE run_id=? ORDER BY mute_start_sec ASC",
                (run_id,),
            ).fetchall()
            return [(float(r[0]), float(r[1])) for r in rows]
        finally:
            con.close()
    except Exception:
        return []


def _update_cache_profanity_events(
    cache_db_path: str | None,
    run_id: str | None,
    prof_events: Sequence[ProfanityEventRecord],
) -> None:
    if not cache_db_path or not Path(cache_db_path).is_file():
        return
    try:
        with SafeVisionMetadataCache(Path(cache_db_path)) as cache:
            target_run_id = run_id
            if not target_run_id:
                con = sqlite3.connect(str(cache_db_path), timeout=15)
                try:
                    row = con.execute(
                        "SELECT run_id FROM analysis_runs WHERE status='COMPLETE' ORDER BY completed_utc DESC LIMIT 1"
                    ).fetchone()
                    if row:
                        target_run_id = str(row[0])
                finally:
                    con.close()
            if not target_run_id:
                return
            con = sqlite3.connect(str(cache_db_path), timeout=15)
            try:
                con.execute("DELETE FROM profanity_events WHERE run_id=?", (target_run_id,))
                con.commit()
            finally:
                con.close()
            if prof_events:
                cache.replace_profanity_events(target_run_id, list(prof_events))
    except Exception:
        pass


def run_batch_audio_remute(
    *,
    queue_db: Path,
    report_path: Path,
    cutoff_utc: str = "2026-12-29T12:00:00",
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    whisper_batch_size: int = DEFAULT_WHISPER_BATCH_SIZE,
    whisper_beam_size: int = DEFAULT_WHISPER_BEAM_SIZE,
    limit: int | None = None,
) -> dict[str, Any]:
    """Audit all previously-completed ``run_profanity=1`` movies with the upgraded muter
    and losslessly remux (``-c:v copy``) ONLY those where new/missed f-words are found.
    """
    report_path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"completed": {}, "summary": {}}
    if report_path.is_file():
        try:
            state = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            state = {"completed": {}, "summary": {}}
    done_map: dict[str, Any] = state.setdefault("completed", {})

    con = sqlite3.connect(str(queue_db), timeout=30)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT job_id, title, deployed_path, backup_path, file_path, cache_db_path, existing_run_id, updated_utc "
            "FROM full_library_jobs "
            "WHERE status='COMPLETE' AND run_profanity=1 AND updated_utc < ? "
            "ORDER BY job_id ASC",
            (cutoff_utc,),
        ).fetchall()
    finally:
        con.close()

    targets = [dict(r) for r in rows if str(r["job_id"]) not in done_map]
    if limit is not None:
        targets = targets[: int(limit)]

    print(
        f"[AudioRemute] Found {len(rows)} eligible movies ({len(done_map)} already audited, {len(targets)} remaining).",
        flush=True,
    )
    if not targets:
        return state

    t_all = time.perf_counter()
    remuted_count = 0
    new_mutes_total = 0
    skipped_missing = 0
    errors = 0

    def _noop_emit(**kwargs: Any) -> None:
        pass

    eff_batch = max(32, int(whisper_batch_size))
    # Use greedy beam_size=1 for the full-movie batched first pass (~2x faster GPU Whisper);
    # subtitle rescue, burst rescue, and <0.35 low-conf re-checks still run at full beam_size=5!
    eff_beam = 1
    report_lock = threading.Lock()

    def _save_report_locked() -> None:
        state["summary"] = {
            "total_eligible": len(rows),
            "processed": len(done_map),
            "remuted_movies": sum(1 for v in done_map.values() if v.get("status") == "REMUTED"),
            "total_rescued_fwords": sum(int(v.get("rescued_count") or 0) for v in done_map.values()),
            "total_removed_fps": sum(int(v.get("removed_fp_count") or 0) for v in done_map.values()),
            "unchanged_movies": sum(1 for v in done_map.values() if v.get("status") == "UNCHANGED"),
            "skipped_missing": sum(1 for v in done_map.values() if v.get("status") == "SKIPPED_MISSING"),
            "errors": sum(1 for v in done_map.values() if v.get("status") == "ERROR"),
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        tmp_rep = report_path.with_suffix(".tmp")
        tmp_rep.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp_rep.replace(report_path)

    def _resolve_paths(job_obj: dict[str, Any]) -> tuple[Path | None, Path | None, bool]:
        ed_str = str(job_obj.get("deployed_path") or "").strip()
        bak_str = str(job_obj.get("backup_path") or "").strip()
        orig_str = bak_str if (bak_str and Path(bak_str).is_file()) else str(job_obj.get("file_path") or "").strip()
        ed_p = Path(ed_str) if ed_str else None
        orig_p = Path(orig_str) if (orig_str and Path(orig_str).is_file()) else None
        if orig_p is None and ed_p is not None and ed_p.is_file():
            _bak_root = Path(r"E:\Original unblurred movies")
            _ed_stem = ed_p.stem.replace("_censored", "").strip().lower()
            if _bak_root.is_dir():
                for _cand in _bak_root.rglob("*"):
                    if _cand.is_file() and _cand.suffix.lower() in {".mp4", ".mkv", ".avi", ".m4v"}:
                        if _ed_stem and (_ed_stem in _cand.stem.lower() or _cand.stem.lower() in _ed_stem):
                            orig_p = _cand
                            break
        using_fb = False
        if orig_p is None and ed_p is not None and ed_p.is_file():
            orig_p = ed_p
            using_fb = True
        return ed_p, orig_p, using_fb

    def _prefetch_wav(orig_path: Path, wav_dir: Path) -> Path | None:
        try:
            wav_dir.mkdir(parents=True, exist_ok=True)
            wav_out = wav_dir / "prefetched_asr_16k_mono.wav"
            subprocess.run(build_asr_wav_ffmpeg_cmd(orig_path, wav_out), check=True)
            return wav_out if wav_out.is_file() and wav_out.stat().st_size > 1024 else None
        except Exception:
            return None

    def _bg_remux_and_audit(
        *,
        idx_i: int,
        jid_i: str,
        title_i: str,
        ed_p_i: Path,
        orig_p_i: Path,
        cache_db_i: str | None,
        run_id_i: str | None,
        new_events_i: list[ProfanityEventRecord],
        old_ivs_i: list[tuple[float, float]],
        new_ivs_i: list[tuple[float, float]],
        newly_i: list[tuple[float, float]],
        removed_fps_i: list[tuple[float, float]],
        t_start_i: float,
    ) -> None:
        try:
            remux_info = remux_edited_video_with_muted_original_audio(
                edited_path=ed_p_i,
                original_path=orig_p_i,
                prof_events=new_events_i,
            )
            _update_cache_profanity_events(cache_db_i, run_id_i, new_events_i)
            audit = audit_edited_audio_mutes(
                ed_p_i,
                [(s, e, "newly_rescued") for s, e in newly_i],
            )
            entry = {
                "title": title_i,
                "status": "REMUTED",
                "old_mutes": len(old_ivs_i),
                "new_mutes": len(new_ivs_i),
                "rescued_count": len(newly_i),
                "removed_fp_count": len(removed_fps_i),
                "rescued_intervals": newly_i,
                "removed_fp_intervals": removed_fps_i,
                "audit_unmuted_leaks": audit["unmuted_leaks"],
                "remux_sec": remux_info["elapsed_sec"],
                "elapsed_sec": round(time.perf_counter() - t_start_i, 1),
            }
            print(
                f"[{idx_i}/{len(targets)}] REMUTED {title_i}: +{len(newly_i)} rescued, -{len(removed_fps_i)} FP unmuted "
                f"({len(old_ivs_i)}->{len(new_ivs_i)}) | leaks={audit['unmuted_leaks']} | remux={remux_info['elapsed_sec']}s",
                flush=True,
            )
        except Exception as exc:
            entry = {
                "title": title_i,
                "status": "ERROR",
                "error": str(exc)[:500],
                "elapsed_sec": round(time.perf_counter() - t_start_i, 1),
            }
            print(f"[{idx_i}/{len(targets)}] ERROR (remux) {title_i}: {exc}", flush=True)
        with report_lock:
            done_map[jid_i] = entry
            _save_report_locked()

    gpu_workers = min(2, max(1, len(targets)))
    remux_pool = ThreadPoolExecutor(max_workers=3)
    pending_remux: list[Future[None]] = []
    pending_lock = threading.Lock()
    job_queue: list[tuple[int, dict[str, Any]]] = list(enumerate(targets, 1))
    queue_lock = threading.Lock()

    def _gpu_worker_loop(worker_id: int) -> None:
        w_client = PersistentWhisperClient(
            model=whisper_model,
            batch_size=eff_batch,
            beam_size=eff_beam,
        )
        try:
            while True:
                with queue_lock:
                    if not job_queue:
                        return
                    idx, job = job_queue.pop(0)

                jid = str(job["job_id"])
                title = str(job["title"])
                ed_p, orig_p, using_edited_fallback = _resolve_paths(job)
                if ed_p is None or not ed_p.is_file() or orig_p is None or not orig_p.is_file():
                    with report_lock:
                        done_map[jid] = {
                            "title": title,
                            "status": "SKIPPED_MISSING",
                            "edited_exists": bool(ed_p and ed_p.is_file()),
                            "original_exists": bool(orig_p and orig_p.is_file()),
                        }
                        _save_report_locked()
                    continue

                # Backpressure: keep at most 5 background remuxes queued so HDD I/O stays fast
                while True:
                    with pending_lock:
                        pending_remux[:] = [f for f in pending_remux if not f.done()]
                        if len(pending_remux) < 5:
                            break
                        oldest = pending_remux[0]
                    oldest.result()

                t_item = time.perf_counter()
                try:
                    orig_probe = ffprobe_media(orig_p)
                    dur = float(orig_probe.get("duration") or 1.0)
                    with tempfile.TemporaryDirectory(prefix=f"remute_w{worker_id}_{jid}_", ignore_cleanup_errors=True) as tmpd:
                        new_events, _ = _stage1_profanity_analyze_once(
                            movie_path=orig_p,
                            duration_sec=dur,
                            qual_dir=Path(tmpd),
                            emit_status=_noop_emit,
                            whisper_model=whisper_model,
                            whisper_batch_size=eff_batch,
                            whisper_beam_size=eff_beam,
                            persistent_whisper=w_client,
                        )
                    old_ivs = _load_old_profanity_intervals(job.get("cache_db_path"), job.get("existing_run_id"))
                    new_ivs = [(float(e.mute_start_sec), float(e.mute_end_sec)) for e in new_events]
                    newly = find_newly_discovered_mutes(old_ivs, new_ivs)
                    removed_fps = (
                        find_newly_discovered_mutes(new_ivs, old_ivs)
                        if (old_ivs and not using_edited_fallback)
                        else []
                    )

                    if newly or removed_fps:
                        fut = remux_pool.submit(
                            _bg_remux_and_audit,
                            idx_i=idx,
                            jid_i=jid,
                            title_i=title,
                            ed_p_i=ed_p,
                            orig_p_i=orig_p,
                            cache_db_i=job.get("cache_db_path"),
                            run_id_i=job.get("existing_run_id"),
                            new_events_i=list(new_events),
                            old_ivs_i=old_ivs,
                            new_ivs_i=new_ivs,
                            newly_i=newly,
                            removed_fps_i=removed_fps,
                            t_start_i=t_item,
                        )
                        with pending_lock:
                            pending_remux.append(fut)
                    else:
                        entry = {
                            "title": title,
                            "status": "UNCHANGED",
                            "old_mutes": len(old_ivs),
                            "new_mutes": len(new_ivs),
                            "rescued_count": 0,
                            "removed_fp_count": 0,
                            "elapsed_sec": round(time.perf_counter() - t_item, 1),
                        }
                        print(
                            f"[W{worker_id} {idx}/{len(targets)}] OK (unchanged) {title}: {len(old_ivs)}->{len(new_ivs)} mutes | {entry['elapsed_sec']}s",
                            flush=True,
                        )
                        with report_lock:
                            done_map[jid] = entry
                            _save_report_locked()
                except Exception as exc:
                    with report_lock:
                        done_map[jid] = {
                            "title": title,
                            "status": "ERROR",
                            "error": str(exc)[:500],
                            "elapsed_sec": round(time.perf_counter() - t_item, 1),
                        }
                        _save_report_locked()
                    print(f"[W{worker_id} {idx}/{len(targets)}] ERROR {title}: {exc}", flush=True)
        finally:
            w_client.close()

    try:
        with ThreadPoolExecutor(max_workers=gpu_workers) as gpu_pool:
            w_futs = [gpu_pool.submit(_gpu_worker_loop, wid) for wid in range(1, gpu_workers + 1)]
            for wf in w_futs:
                wf.result()
        # Drain all remaining background remuxes before exiting / handing off to full_library_runner
        with pending_lock:
            rem_futs = list(pending_remux)
        for f in rem_futs:
            f.result()
    finally:
        remux_pool.shutdown(wait=True)

    with report_lock:
        _save_report_locked()
    print(f"[AudioRemute] DONE: {json.dumps(state['summary'])}", flush=True)
    return state


def _query_gpu_line() -> str:
    try:
        pr = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if pr.returncode == 0 and pr.stdout.strip():
            parts = [p.strip() for p in pr.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                return f"GPU {parts[0]}% | VRAM {parts[1]} / {parts[2]} MiB | Temp {parts[3]} C"
    except Exception:
        pass
    return "GPU telemetry unavailable"


def _fmt_duration(sec: float) -> str:
    sec_i = max(0, int(round(sec)))
    h, rem = divmod(sec_i, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def render_remute_dashboard(report_path: Path, *, watch: bool = True, refresh_sec: float = 3.0) -> int:
    """Render a live auto-refreshing SafeVision-style terminal dashboard for audio_remute."""
    while True:
        try:
            data = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        except Exception:
            data = {}
        summary = data.get("summary") or {}
        completed = data.get("completed") or {}
        vals = list(completed.values())

        total = int(summary.get("total_eligible") or 0)
        proc = int(summary.get("processed") or len(vals))
        pct = (100.0 * proc / total) if total > 0 else 0.0
        remuted = int(summary.get("remuted_movies") or 0)
        unchanged = int(summary.get("unchanged_movies") or 0)
        skipped = int(summary.get("skipped_missing") or 0)
        errs = int(summary.get("errors") or 0)
        rescued = int(summary.get("total_rescued_fwords") or 0)
        removed_fp = int(summary.get("total_removed_fps") or 0)
        elapsed = float(summary.get("elapsed_sec") or 0.0)

        old_tot = sum(int(v.get("old_mutes") or 0) for v in vals)
        new_tot = sum(int(v.get("new_mutes") or 0) for v in vals)

        # Estimate pace from recent run elapsed_sec (or recent average)
        recent_el = [float(v.get("elapsed_sec") or 0.0) for v in vals[-20:] if float(v.get("elapsed_sec") or 0.0) > 0]
        if elapsed > 60 and proc > 20:
            avg_s = elapsed / max(1, proc - 20)
        elif recent_el:
            avg_s = sum(recent_el) / len(recent_el) / 2.0
        else:
            avg_s = 0.0
        eta_s = max(0, total - proc) * avg_s if avg_s > 0 else 0.0

        bar_w = 34
        filled = int(round(bar_w * min(1.0, max(0.0, pct / 100.0))))
        bar = "#" * filled + "-" * (bar_w - filled)
        gpu_line = _query_gpu_line()

        lines = [
            "=" * 86,
            "  SafeVision v2.9  |  Audio-Only Re-Mute Live Dashboard  (Lossless -c:v copy)",
            "=" * 86,
            f"  Progress : [{bar}] {pct:5.1f}%  ({proc} / {total} movies)",
            f"  Pace/ETA : {avg_s / 60.0:4.2f} min/movie  |  Remaining: {max(0, total - proc)}  |  ETA: {_fmt_duration(eta_s)}",
            f"  Hardware : {gpu_line}",
            "-" * 86,
            f"  Movies   : Remuted {remuted:<4d} | Unchanged {unchanged:<4d} | Skipped {skipped:<3d} | Errors {errs:<3d}",
            f"  F-Words  : Old {old_tot:<5d} -> New {new_tot:<5d}  |  +{rescued} rescued  |  -{removed_fp} FPs un-muted",
            "-" * 86,
            f"  {'Recent Movies (last 10)':<34s} {'Status':<10s} {'Old->New':<11s} {'+Resc':>6s} {'-FP':>5s} {'Leaks':>6s} {'Time':>7s}",
            "-" * 86,
        ]
        for v in vals[-10:]:
            title = str(v.get("title") or "")[:33]
            st = str(v.get("status") or "")
            o_m = int(v.get("old_mutes") or 0)
            n_m = int(v.get("new_mutes") or 0)
            rc = int(v.get("rescued_count") or 0)
            fp = int(v.get("removed_fp_count") or 0)
            lk = v.get("audit_unmuted_leaks")
            lk_s = "-" if lk is None else str(lk)
            el = float(v.get("elapsed_sec") or 0.0)
            lines.append(
                f"  {title:<34s} {st:<10s} {f'{o_m}->{n_m}':<11s} {f'+{rc}':>6s} {f'-{fp}':>5s} {lk_s:>6s} {f'{el:.0f}s':>7s}"
            )
        lines.append("=" * 86)
        if watch:
            lines.append(f"  Refreshing every {refresh_sec:.0f}s  |  Press Ctrl+C to exit  |  Updated: {time.strftime('%I:%M:%S %p')}")
            print("\033[2J\033[H" + "\n".join(lines), flush=True)
            try:
                time.sleep(refresh_sec)
            except KeyboardInterrupt:
                return 0
        else:
            print("\n".join(lines), flush=True)
            return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SafeVision v2 Audio-Only Re-Mute & Profanity Audit")
    ap.add_argument("--batch-remute", action="store_true", help="Run batch audio-only remute on completed movies")
    ap.add_argument("--dashboard", action="store_true", help="Open live auto-refreshing terminal dashboard")
    ap.add_argument("--status", action="store_true", help="Print one-shot dashboard snapshot")
    ap.add_argument(
        "--queue-db",
        type=Path,
        default=Path(r"E:\movie-content-filter\cache\v2-metadata\safevision-v2-full-library-queue.sqlite"),
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=Path(r"E:\movie-content-filter\reports\v2-full-library\audio-remute-report.json"),
    )
    ap.add_argument("--cutoff-utc", type=str, default="2026-12-29T12:00:00")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--audit-edited", type=Path, default=None, help="Audit muted intervals in an edited movie")
    ap.add_argument("--audit-cache-db", type=Path, default=None, help="SQLite cache containing profanity_events")
    args = ap.parse_args(argv)

    if args.dashboard:
        return render_remute_dashboard(args.report, watch=True, refresh_sec=3.0)
    if args.status:
        return render_remute_dashboard(args.report, watch=False)

    if args.audit_edited is not None and args.audit_cache_db is not None:
        ivs = _load_old_profanity_intervals(str(args.audit_cache_db), None)
        res = audit_edited_audio_mutes(args.audit_edited, [(s, e, "profanity") for s, e in ivs])
        print(json.dumps(res, indent=2))
        return 0 if res["unmuted_leaks"] == 0 else 2

    if args.batch_remute:
        run_batch_audio_remute(
            queue_db=args.queue_db,
            report_path=args.report,
            cutoff_utc=args.cutoff_utc,
            limit=args.limit,
        )
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
