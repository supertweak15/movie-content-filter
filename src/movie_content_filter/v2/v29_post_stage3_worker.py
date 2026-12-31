"""SafeVision v2.9 2-Process VRAM-Isolated Worker for Full-Library Batch Runner.

Splits every nudity-blur movie/episode into two clean OS processes so 12 GB GPUs
(e.g., RTX 5070) NEVER spill VRAM between Stage 1-3 (TRT/SAM/PyTorch) and
Post-Stage-3 Qwen3-VL-8B (--parallel 2):

  Phase 1 (--phase 1):
    Stage 1-3 (C4_fp_filtered + Whisper) -> Tiled BUTTOCKS TRT 640m ->
    Sequential R_CockAndBallYolo8x_v1 @1280 -> save v29_phase1_state.json -> EXIT.

  Phase 2 (--phase 2):
    Fresh process (100% VRAM free) -> Qwen3-VL-8B-Instruct-abliterated-v2 (--parallel 2) ->
      1. Buttocks VLM verify (512px composite)
      2. Buttocks-triggered VLM grounding
      3. R_CB8x genitalia VLM verify (dark-enhanced 768px + overlap + same-shot pan tracking)
      4. Zoom8B active-scene occlusion recovery (--parallel 2 + static skip)
      5. VLM Prune (±10s guard + weak-blip >=0.98 cross-cut veto)
    -> save v29_phase2_state.json -> EXIT.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

_BUTTOCKS_LIMB_FP_RE = re.compile(r"\b(knees?|kneecaps?|shins?|elbows?)\b", re.IGNORECASE)
_BUTTOCKS_LIMB_NUDE_GUARD_RE = re.compile(r"\b(breast|nipple|areola|genital|vulva|penis|buttock)\b", re.IGNORECASE)


def _extract_buttocks_limb_veto_spans(bver: dict[str, Any] | None) -> list[tuple[float, float]]:
    """Return veto spans for high-certainty non-nude limb rejections (e.g. 'only knees visible')
    from Buttocks VLM so Zoom8B never hallucinates genitalia on the same knees 1 second later."""
    spans: list[tuple[float, float]] = []
    for ev in (bver or {}).get("events") or []:
        if str(ev.get("status") or "").lower() != "rejected":
            continue
        if float(ev.get("vlm_conf") or 0.0) < 0.95:
            continue
        reason = str(ev.get("vlm_reason") or "")
        if not _BUTTOCKS_LIMB_FP_RE.search(reason) or _BUTTOCKS_LIMB_NUDE_GUARD_RE.search(reason):
            continue
        if "start_sec" in ev and "end_sec" in ev:
            spans.append((max(0.0, float(ev["start_sec"]) - 1.0), float(ev["end_sec"]) + 1.0))
    return spans


def _write_worker_progress(qual_dir: Path, phase: int, stage: str, percent: float, latest_action: str) -> None:
    """Write lightweight atomic progress JSON for FullLibraryRunner dashboard relay."""
    payload = {
        "phase": int(phase),
        "stage": str(stage),
        "percent": round(max(0.0, min(100.0, float(percent))), 1),
        "latest_action": str(latest_action),
        "timestamp": time.time(),
    }
    tmp = qual_dir / "v29_worker_progress.json.tmp"
    dst = qual_dir / "v29_worker_progress.json"
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(dst)
    except OSError:
        pass


def _run_phase1(args: argparse.Namespace) -> int:
    os.environ["SAFEVISION_SAM_BF16"] = "1"
    os.environ["SAFEVISION_AUTO_UPDATE_MODELS"] = "0"
    os.environ["SAFEVISION_ENABLE_VLM_GATE"] = "0"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from .full_movie_qualifier import (
        DEFAULT_WHISPER_BATCH_SIZE,
        DEFAULT_WHISPER_BEAM_SIZE,
        DEFAULT_WHISPER_MODEL,
        run_full_movie_qualification,
    )
    from .vlm_verifier import (
        post_stage3_combined_buttocks_and_rcb8x_scan,
    )
    from .v29_second_opinion import post_stage3_rotated_supine_scan

    movie_path = Path(args.movie)
    qual_dir = Path(args.qual_dir)
    qual_dir.mkdir(parents=True, exist_ok=True)
    state_path = qual_dir / "v29_phase1_state.json"

    # Stage active per-movie SQLite DB on C:\SafeVisionTemp NVMe SSD (turns ~176s USB WAL writes into <0.5s!)
    final_db_path = qual_dir / "safevision-v2-metadata.sqlite"
    nvme_db_path: Path | None = None
    try:
        import shutil as _shutil
        nvme_root = Path(r"C:\SafeVisionTemp")
        if _shutil.disk_usage("C:\\").free >= 40 * 1024 * 1024 * 1024:
            nvme_root.mkdir(parents=True, exist_ok=True)
            nvme_db_path = nvme_root / f"sv_db_{qual_dir.name}.sqlite"
            if final_db_path.is_file() and not nvme_db_path.is_file():
                _shutil.copy2(str(final_db_path), str(nvme_db_path))
    except OSError:
        nvme_db_path = None

    t0 = time.perf_counter()
    analysis_res = run_full_movie_qualification(
        movie_path=movie_path,
        qual_dir=qual_dir,
        enable_clip_male_veto=True,
        enable_clip_screen_recovery=True,
        run_profanity=bool(args.run_profanity),
        run_nudity_blur=True,
        skip_if_no_hits=True,
        skip_streaming_validation=True,
        whisper_model=DEFAULT_WHISPER_MODEL,
        whisper_batch_size=DEFAULT_WHISPER_BATCH_SIZE,
        whisper_beam_size=DEFAULT_WHISPER_BEAM_SIZE,
        prefetched_wav_path=Path(args.prefetched_wav) if args.prefetched_wav else None,
        cache_db_override=nvme_db_path,
    )
    stage1_3_sec = round(time.perf_counter() - t0, 2)

    if analysis_res.get("qualification_status") == "SKIPPED_NO_CONTENT" or not analysis_res.get("processed", True):
        state = {
            "skipped": True,
            "reason": str(analysis_res.get("reason") or "0 f-words and 0 nudity hits"),
            "stage1_3_sec": stage1_3_sec,
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return 0

    cache_db = Path(str(analysis_res["sqlite_cache_path"]))
    run_id = str(analysis_res["sqlite_cache_run_id"])

    cand_windows: list[tuple[float, float]] = []
    cw_file = qual_dir / "candidate-windows.json"
    if cw_file.is_file():
        try:
            cw_data = json.loads(cw_file.read_text(encoding="utf-8"))
            raw_w = (
                cw_data
                if isinstance(cw_data, list)
                else (cw_data.get("chunks") or cw_data.get("windows") or cw_data.get("candidate_windows") or [])
            )
            for w in raw_w:
                if isinstance(w, dict) and "start_sec" in w and "end_sec" in w:
                    cand_windows.append((float(w["start_sec"]), float(w["end_sec"])))
                elif isinstance(w, (list, tuple)) and len(w) >= 2:
                    cand_windows.append((float(w[0]), float(w[1])))
        except Exception:
            pass

    _write_worker_progress(
        qual_dir,
        1,
        "NVDEC Combined Buttocks + R_CB8x TRT",
        92.0,
        f"Single-pass NVDEC 2 FPS scan ({len(cand_windows)} windows + genitalia)",
    )
    bscan, rcb = post_stage3_combined_buttocks_and_rcb8x_scan(
        movie_path=movie_path,
        cache_db=cache_db,
        run_id=run_id,
        candidate_windows=cand_windows,
        stride_sec=0.5,
        buttocks_conf=0.22,
        rcb_conf=0.72,
        rcb_imgsz=1280,
    )
    _write_worker_progress(
        qual_dir,
        1,
        "Rotated Supine TRT Scan (90/180/270)",
        97.0,
        "Scanning dark-enhanced 90/180/270-deg rotated active scenes + +-60s tails",
    )
    supine_scan = post_stage3_rotated_supine_scan(
        movie_path=movie_path,
        cache_db=cache_db,
        run_id=run_id,
        extra_seed_timestamps=[float(h["timestamp_sec"]) for h in (bscan.get("buttocks_hits") or [])],
        tail_expand_sec=35.0,
        stride_sec=2.0,
    )
    ass_buttocks = supine_scan.get("assdetailer_buttocks_hits") or []
    if ass_buttocks:
        bscan.setdefault("buttocks_hits", []).extend(ass_buttocks)
    _write_worker_progress(
        qual_dir,
        1,
        "Phase 1 Complete",
        100.0,
        f"Buttocks={len(bscan.get('buttocks_hits', []))}, R_CB8x={len(rcb.get('candidates', []))}, Supine={len(supine_scan.get('candidates', []))} ({bscan.get('elapsed_sec', 0)}s)",
    )

    state: dict[str, Any] = {
        "skipped": False,
        "sqlite_cache_path": str(final_db_path),
        "nvme_sqlite_cache_path": str(cache_db),
        "final_sqlite_cache_path": str(final_db_path),
        "sqlite_cache_run_id": run_id,
        "cand_windows": [list(w) for w in cand_windows],
        "bscan": bscan,
        "rcb": rcb,
        "supine": supine_scan,
        "stage1_3_sec": stage1_3_sec,
        "phase1_total_sec": round(time.perf_counter() - t0, 2),
    }
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(
        f"[v2.9 P1] Done in {state['phase1_total_sec']}s | "
        f"ButtocksTRT={len(bscan.get('buttocks_hits', []))} | R_CB8x={len(rcb.get('candidates', []))} cands",
        flush=True,
    )
    return 0


def _run_phase2(args: argparse.Namespace) -> int:
    from .vlm_verifier import (
        LlamaServerVlmVerifier,
        _ReusedAvFrameReader,
        _resolve_post_stage3_vlm_paths,
        post_stage3_buttocks_triggered_vlm_ground,
        post_stage3_prescreen_genitalia_candidates_4b,
        post_stage3_targeted_vlm_recovery,
        post_stage3_verify_and_blur_buttocks,
        post_stage3_verify_genitalia_candidates,
        post_stage3_vlm_prune,
        seal_blur_event_tails_cut_aware,
    )
    from .v29_second_opinion import (
        post_stage3_gemma12b_second_opinion,
        post_stage3_verify_rotated_supine,
    )

    movie_path = Path(args.movie)
    qual_dir = Path(args.qual_dir)
    p1 = json.loads((qual_dir / "v29_phase1_state.json").read_text(encoding="utf-8"))
    if p1.get("skipped"):
        return 0

    db = Path(p1.get("nvme_sqlite_cache_path") or p1["sqlite_cache_path"])
    rid = str(p1["sqlite_cache_run_id"])
    cand_windows = [tuple(w) for w in p1.get("cand_windows", [])]

    t0 = time.perf_counter()
    mp8, mmp8 = _resolve_post_stage3_vlm_paths(prefer_8b=True)
    mp4, mmp4 = _resolve_post_stage3_vlm_paths(prefer_8b=False)
    rcb_all_p1 = (p1.get("rcb") or {}).get("candidates", [])
    # Skip booting Qwen3-VL-4B on normal movies (<=60 R_CB8x candidates -> saves ~110-150s server load!),
    # but keep fast 4B pre-screen on extreme candidate outliers (>60, e.g. The Town's 256 R_CB8x cands).
    use_hybrid_4b = (mp4 != mp8) and mp4.is_file() and mmp4.is_file() and (len(rcb_all_p1) > 60)
    prune4: dict[str, Any] = {"checked": 0, "vetoed": 0}

    with _ReusedAvFrameReader(movie_path) as reader:
        if use_hybrid_4b:
            # Fast pass (Qwen3-VL-4B --parallel 6): R_CB8x pre-screen + bright high-certainty VLM Prune!
            # Only vetoes bright (luma>=65) tracks with >=0.96 4B certainty; all dark/uncertain/<0.96 go to 8B!
            rcb_all = p1["rcb"].get("candidates", [])
            rcb_escalated, rcb_4b_dropped = rcb_all, 0
            _write_worker_progress(
                qual_dir, 2, "Loading Qwen3-VL-4B (--parallel 6)", 5.0, "Starting fast 4B VLM for R_CB8x + Bright FP Pre-Prune"
            )
            with LlamaServerVlmVerifier(
                model_path=mp4,
                mmproj_path=mmp4,
                n_gpu_layers=99,
                offload_mmproj=True,
                ctx_size=1024,
                parallel=12,
            ) as vlm4:
                if rcb_all:
                    _write_worker_progress(
                        qual_dir,
                        2,
                        "R_CB8x Fast Pre-Screen (4B)",
                        15.0,
                        f"Pre-screening {len(rcb_all)} genitalia candidates with Qwen3-VL-4B (--parallel 8)",
                    )
                    rcb_escalated, rcb_4b_dropped = post_stage3_prescreen_genitalia_candidates_4b(
                        candidates=rcb_all,
                        vlm4=vlm4,
                        reader=reader,
                        reject_min_conf=0.92,
                    )
                _write_worker_progress(
                    qual_dir,
                    2,
                    "Bright FP Pre-Prune (4B)",
                    26.0,
                    "Pre-pruning high-certainty bright clothed/male FPs with Qwen3-VL-4B",
                )
                prune4 = post_stage3_vlm_prune(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    out_json=qual_dir / "vlm-vetoed-tracks-4b.json",
                    min_veto_confidence=0.96,
                    vlm=vlm4,
                    reader=reader,
                    bright_only_min_luma=65.0,
                    enable_weak_singleton_veto=False,
                )

            # Precision pass (Qwen3-VL-8B --parallel 6, ctx=1280): Buttocks Verify + Grounding + R_CB8x + VLM Prune + Zoom8B
            _write_worker_progress(
                qual_dir,
                2,
                "Loading Qwen3-VL-8B (--parallel 6)",
                38.0,
                f"4B dropped {rcb_4b_dropped}/{len(rcb_all)} R_CB8x & {prune4['vetoed']}/{prune4['checked']} bright FPs; starting 8B VLM",
            )
            with LlamaServerVlmVerifier(
                model_path=mp8,
                mmproj_path=mmp8,
                n_gpu_layers=99,
                offload_mmproj=True,
                ctx_size=1024,
                parallel=12,
            ) as vlm8:
                if hasattr(vlm8, "_ensure_started") and not vlm8._ensure_started():
                    raise RuntimeError("Qwen3-VL-8B llama-server failed to start in Phase 2 (aborting to prevent un-pruned FPs / missed genitalia)")
                _write_worker_progress(
                    qual_dir,
                    2,
                    "Buttocks VLM Verify (8B)",
                    44.0,
                    f"Verifying {len(p1['bscan'].get('buttocks_hits', []))} buttocks candidates with Qwen3-VL-8B",
                )
                bver = post_stage3_verify_and_blur_buttocks(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    buttocks_hits=p1["bscan"].get("buttocks_hits", []),
                    vlm=vlm8,
                    reader=reader,
                    out_json=qual_dir / "buttocks-vlm-verified.json",
                )
                confirmed_buttocks_ts = bver.get("confirmed_ts", [])
                _write_worker_progress(
                    qual_dir,
                    2,
                    "Buttocks VLM Grounding (8B)",
                    52.0,
                    f"Grounding {len(confirmed_buttocks_ts)} confirmed buttocks timestamps",
                )
                bgnd = post_stage3_buttocks_triggered_vlm_ground(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    buttocks_timestamps=confirmed_buttocks_ts,
                    vlm=vlm8,
                    reader=reader,
                    out_json=qual_dir / "vlm-buttocks-grounding.json",
                )
                _write_worker_progress(
                    qual_dir,
                    2,
                    "R_CB8x Genitalia VLM Verify (8B)",
                    60.0,
                    f"Verifying {len(rcb_escalated)} escalated genitalia candidates (of {len(rcb_all)})",
                )
                gver = post_stage3_verify_genitalia_candidates(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    candidates=rcb_escalated,
                    vlm=vlm8,
                    reader=reader,
                    out_json=qual_dir / "rcb8x-vlm-verified.json",
                )
                # Run VLM Prune on 8B (prevents 4B mis-pruning dark close-ups like Mulholland Drive 01:40:58!)
                _write_worker_progress(
                    qual_dir, 2, "VLM Prune FP Tracks (8B)", 70.0, "Pruning false-positive tracks with Qwen3-VL-8B"
                )
                prune = post_stage3_vlm_prune(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    out_json=qual_dir / "vlm-vetoed-tracks.json",
                    min_veto_confidence=0.85,
                    vlm=vlm8,
                    reader=reader,
                )
                _write_worker_progress(
                    qual_dir,
                    2,
                    "Zoom8B Occlusion Recovery (8B)",
                    80.0,
                    f"Pruned {prune['vetoed']}/{prune['checked']} tracks; running dark-zoom recovery",
                )
                vetoed_spans = [
                    (float(t["start_sec"]), float(t["end_sec"]))
                    for t in ((prune4.get("tracks") or []) + (prune.get("tracks") or []))
                    if "start_sec" in t and "end_sec" in t
                ] + _extract_buttocks_limb_veto_spans(bver)
                supine_ver = post_stage3_verify_rotated_supine(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    candidates=(p1.get("supine") or {}).get("candidates", []),
                    vlm=vlm8,
                    reader=reader,
                    out_json=qual_dir / "supine-vlm-verified.json",
                )
                trec = post_stage3_targeted_vlm_recovery(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    candidate_windows=cand_windows,
                    vlm=vlm8,
                    reader=reader,
                    active_scene_stride_sec=1.0,
                    genitalia_window_stride_sec=0.0,
                    genitalia_global_stride_sec=0.0,
                    vetoed_intervals=vetoed_spans,
                    extra_seed_timestamps=(p1.get("bscan") or {}).get("macro_breast_ts") or (),
                    out_json=qual_dir / "vlm-targeted-recovery.json",
                )
        else:
            _write_worker_progress(qual_dir, 2, "Loading Qwen3-VL-8B (--parallel 6)", 5.0, "Starting llama-server for Phase 2 VLM")
            with LlamaServerVlmVerifier(
                model_path=mp8,
                mmproj_path=mmp8,
                n_gpu_layers=99,
                offload_mmproj=True,
                ctx_size=1024,
                parallel=12,
            ) as vlm:
                _write_worker_progress(
                    qual_dir,
                    2,
                    "Buttocks VLM Verify",
                    15.0,
                    f"Verifying {len(p1['bscan'].get('buttocks_hits', []))} buttocks candidates",
                )
                bver = post_stage3_verify_and_blur_buttocks(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    buttocks_hits=p1["bscan"].get("buttocks_hits", []),
                    vlm=vlm,
                    reader=reader,
                    out_json=qual_dir / "buttocks-vlm-verified.json",
                )
                confirmed_buttocks_ts = bver.get("confirmed_ts", [])
                _write_worker_progress(
                    qual_dir,
                    2,
                    "Buttocks VLM Grounding",
                    30.0,
                    f"Grounding {len(confirmed_buttocks_ts)} confirmed buttocks timestamps",
                )
                bgnd = post_stage3_buttocks_triggered_vlm_ground(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    buttocks_timestamps=confirmed_buttocks_ts,
                    vlm=vlm,
                    reader=reader,
                    out_json=qual_dir / "vlm-buttocks-grounding.json",
                )
                _write_worker_progress(
                    qual_dir,
                    2,
                    "R_CB8x Genitalia VLM Verify",
                    45.0,
                    f"Verifying {len(p1['rcb'].get('candidates', []))} genitalia candidates",
                )
                gver = post_stage3_verify_genitalia_candidates(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    candidates=p1["rcb"].get("candidates", []),
                    vlm=vlm,
                    reader=reader,
                    out_json=qual_dir / "rcb8x-vlm-verified.json",
                )
                _write_worker_progress(qual_dir, 2, "VLM Prune FP Tracks", 60.0, "Pruning false-positive tracks with Qwen3-VL-8B")
                prune = post_stage3_vlm_prune(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    out_json=qual_dir / "vlm-vetoed-tracks.json",
                    min_veto_confidence=0.85,
                    vlm=vlm,
                    reader=reader,
                )
                _write_worker_progress(
                    qual_dir,
                    2,
                    "Zoom8B Occlusion Recovery",
                    80.0,
                    f"Pruned {prune['vetoed']}/{prune['checked']} tracks; running dark-zoom recovery",
                )
                vetoed_spans = [
                    (float(t["start_sec"]), float(t["end_sec"]))
                    for t in ((prune4.get("tracks") or []) + (prune.get("tracks") or []))
                    if "start_sec" in t and "end_sec" in t
                ] + _extract_buttocks_limb_veto_spans(bver)
                supine_ver = post_stage3_verify_rotated_supine(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    candidates=(p1.get("supine") or {}).get("candidates", []),
                    vlm=vlm,
                    reader=reader,
                    out_json=qual_dir / "supine-vlm-verified.json",
                )
                trec = post_stage3_targeted_vlm_recovery(
                    movie_path=movie_path,
                    cache_db=db,
                    run_id=rid,
                    candidate_windows=cand_windows,
                    vlm=vlm,
                    reader=reader,
                    active_scene_stride_sec=1.0,
                    genitalia_window_stride_sec=0.0,
                    genitalia_global_stride_sec=0.0,
                    vetoed_intervals=vetoed_spans,
                    extra_seed_timestamps=(p1.get("bscan") or {}).get("macro_breast_ts") or (),
                    out_json=qual_dir / "vlm-targeted-recovery.json",
                )
        # Gemma-3-12B-it-abliterated second-opinion audit (runs ONLY after Qwen3-VL-8B unloads -> 100% VRAM free!)
        _write_worker_progress(
            qual_dir,
            2,
            "Gemma-3-12B Second-Opinion Audit",
            92.0,
            "Checking surviving NIPPLE_EXPOSED cleavage & disputed active-scene gender vetoes",
        )
        gemma_res = post_stage3_gemma12b_second_opinion(
            movie_path=movie_path,
            cache_db=db,
            run_id=rid,
            reader=reader,
            disputed_male_vetoes=prune.get("disputed_male_vetoes") or [],
            disputed_clothed_vetoes=prune.get("disputed_clothed_vetoes") or [],
            out_json=qual_dir / "gemma12b-second-opinion.json",
        )
        # Seal short 1-26 frame pre-cut tails at the end of surviving blur events (zero cross-cut bleed!)
        seal_res = seal_blur_event_tails_cut_aware(
            cache_db=db,
            run_id=rid,
            reader=reader,
            max_seal_frames=26,
        )
    # Flush NVMe-staged SQLite DB cleanly back to final qual_dir path on E: (single sequential copy!)
    final_db = Path(p1.get("final_sqlite_cache_path") or (qual_dir / "safevision-v2-metadata.sqlite"))
    if db.resolve() != final_db.resolve() and db.is_file():
        import shutil as _shutil
        try:
            _con_chk = sqlite3.connect(str(db), timeout=30)
            _con_chk.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            _con_chk.close()
        except Exception:
            pass
        final_db.parent.mkdir(parents=True, exist_ok=True)
        tmp_final = final_db.with_suffix(".sqlite.tmp")
        _shutil.copy2(str(db), str(tmp_final))
        tmp_final.replace(final_db)
        # Only unlink the NVMe temp DB if full_library_runner already points to final_db (prevents
        # FileNotFoundError for any in-flight Phase 1 job started before this fix!).
        if str(p1.get("sqlite_cache_path") or "") == str(final_db):
            for suf in ("", "-wal", "-shm"):
                Path(str(db) + suf).unlink(missing_ok=True)
        db = final_db
        p1["sqlite_cache_path"] = str(final_db)
        (qual_dir / "v29_phase1_state.json").write_text(json.dumps(p1, indent=2), encoding="utf-8")
    mp = mp8
    _write_worker_progress(qual_dir, 2, "Phase 2 Complete", 100.0, f"Zoom8B +{trec['frames_added']}f; syncing final masks")

    p2_sec = round(time.perf_counter() - t0, 2)
    summary = {
        "vlm_model": mp.name,
        "phase2_vlm_sec": p2_sec,
        "buttocks_vlm": {"checked": bver["events_checked"], "confirmed": bver["confirmed"], "frames_added": bver["frames_added"]},
        "buttocks_ground": {"hits": bgnd["vlm_hits"], "frames_added": bgnd["frames_added"]},
        "rcb8x_vlm": {"checked": gver["checked"], "confirmed": gver["confirmed"], "frames_added": gver["frames_added"]},
        "zoom8b": {"hits": trec["hits"], "frames_added": trec["frames_added"]},
        "supine_vlm": {"checked": supine_ver["checked"], "confirmed": supine_ver["confirmed"], "frames_added": supine_ver["frames_added"]},
        "gemma12b": {
            "checked_cleavage": gemma_res.get("checked_cleavage", 0),
            "vetoed_cleavage": gemma_res.get("vetoed_cleavage", 0),
            "checked_male_rescue": gemma_res.get("checked_male_rescue", 0),
            "rescued_female": gemma_res.get("rescued_female", 0),
            "checked_clothed_rescue": gemma_res.get("checked_clothed_rescue", 0),
            "rescued_clothed": gemma_res.get("rescued_clothed", 0),
        },
        "vlm_prune": {"checked": prune["checked"], "vetoed": prune["vetoed"]},
    }
    (qual_dir / "v29_phase2_state.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Sync final post-Phase-2 frame_masks into full-movie-qualification-report.json so Blur Timestamps.txt
    # always reflects Phase-2 additions (Buttocks, R_CB8x, Zoom8B) and VLM-pruned removals!
    rep_json = qual_dir / "full-movie-qualification-report.json"
    if rep_json.is_file() and db.is_file():
        try:
            con = sqlite3.connect(str(db), timeout=30)
            ts_rows = [
                float(r[0])
                for r in con.execute(
                    "SELECT timestamp_sec FROM frame_masks WHERE run_id=? ORDER BY timestamp_sec ASC", (rid,)
                ).fetchall()
            ]
            prof_cnt = int(con.execute("SELECT COUNT(*) FROM profanity_events WHERE run_id=?", (rid,)).fetchone()[0])
            con.close()
            final_evs: list[dict[str, Any]] = []
            for t_val in ts_rows:
                if not final_evs or (t_val - final_evs[-1]["end_sec"]) > 2.0:
                    final_evs.append({"start_sec": round(t_val, 3), "end_sec": round(t_val, 3), "frames": 1})
                else:
                    final_evs[-1]["end_sec"] = round(t_val, 3)
                    final_evs[-1]["frames"] += 1
            rj = json.loads(rep_json.read_text(encoding="utf-8"))
            rj["total_blurred_frames"] = len(ts_rows)
            rj["total_blur_events"] = len(final_evs)
            rj["total_profanity_events"] = prof_cnt
            rj.setdefault("validation", {})["blur_events"] = final_evs
            rep_json.write_text(json.dumps(rj, indent=2), encoding="utf-8")
        except Exception:
            pass

    print(
        f"[v2.9 P2] VLM done in {p2_sec}s | Buttocks={bver['confirmed']}/{bver['events_checked']} | "
        f"ButtocksGround={bgnd['vlm_hits']} | R_CB8x={gver['confirmed']}/{gver['checked']} | "
        f"Zoom8B={trec['hits']} (+{trec['frames_added']}f) | Prune={prune['vetoed']}/{prune['checked']}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SafeVision v2.9 2-process VRAM-isolated worker")
    ap.add_argument("--phase", type=int, choices=(1, 2), required=True)
    ap.add_argument("--movie", required=True)
    ap.add_argument("--qual-dir", required=True)
    ap.add_argument("--run-profanity", action="store_true")
    ap.add_argument("--prefetched-wav", default="")
    args = ap.parse_args(argv)
    return _run_phase1(args) if args.phase == 1 else _run_phase2(args)


if __name__ == "__main__":
    raise SystemExit(main())
