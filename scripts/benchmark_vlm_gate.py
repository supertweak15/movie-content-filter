"""Offline & Live VLM FP Gate Benchmark against tp-fp-baseline.json.

Mode 1 (default): Analyzes which surviving tracks in ``tp-fp-baseline.json`` are fast-passed
by dual-detector consensus vs. routed to the local llama.cpp VLM FP Gate.

Mode 2 (``--run-live``): Extracts the exact peak frame from each movie's untouched backup
(via ``master-blur-ledger.json``) for every ambiguous surviving track, queries the local
``llama-server.exe`` (Qwen2.5-VL-3B-Instruct Q4_K_M), and reports exact TP recall, FP
reduction across confidence thresholds, latency, and any TP/FP verdicts.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import av
import numpy as np

from movie_content_filter.v2.fp_filter import FPFilterConfig
from movie_content_filter.v2.tp_fp_store import (
    DEFAULT_BASELINE_PATH,
    DEFAULT_LEDGER_PATH,
    DEFAULT_TUNED_CONFIG_PATH,
    DetectionRecord,
    TPFPBaselineStore,
    evaluate_config,
    evaluate_record,
)
from movie_content_filter.v2.vlm_verifier import LlamaServerVlmVerifier


def is_vlm_fastpass_record(rec: DetectionRecord, cfg: FPFilterConfig) -> bool:
    """Return True if a surviving baseline record bypasses the VLM via strong consensus."""
    if (
        (rec.erax_max >= cfg.vlm_bypass_dual_erax_conf and rec.y26_max >= cfg.vlm_bypass_dual_y26_conf)
        or (rec.erax_max >= cfg.vlm_bypass_dual_erax_conf and rec.n640_max >= cfg.vlm_bypass_n640_conf)
        or (rec.y26_max >= cfg.vlm_bypass_dual_y26_conf and rec.n640_max >= cfg.vlm_bypass_n640_conf)
    ):
        return True
    if rec.det_count >= 5 and rec.clip_tight_female is not None and rec.clip_tight_female >= 0.85:
        return True
    return False


def _extract_frame_at_sec(video_path: Path, target_sec: float) -> np.ndarray | None:
    try:
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            seek_ts = int(max(0.0, target_sec - 0.5) / float(stream.time_base))
            container.seek(seek_ts, stream=stream, backward=True, any_frame=False)
            best_frame: np.ndarray | None = None
            best_diff = 1e9
            for frame in container.decode(video=0):
                if frame.pts is None:
                    continue
                t_sec = float(frame.pts * stream.time_base)
                diff = abs(t_sec - target_sec)
                if diff < best_diff:
                    best_diff = diff
                    best_frame = frame.to_ndarray(format="bgr24")
                if t_sec > target_sec + 0.5:
                    break
            return best_frame
    except Exception:
        return None


def analyze_routing(baseline_path: Path, config_path: Path) -> tuple[dict[str, Any], list[DetectionRecord], FPFilterConfig]:
    cfg = FPFilterConfig.load_json(config_path)
    records = TPFPBaselineStore(baseline_path).load()
    base_eval = evaluate_config(cfg, records)

    tp_fastpass = tp_ambiguous = 0
    fp_fastpass = fp_ambiguous = 0
    ambiguous_recs: list[DetectionRecord] = []
    for rec in records:
        if rec.is_optional:
            continue
        kept, _ = evaluate_record(rec, cfg)
        if not kept:
            continue
        fp_flag = is_vlm_fastpass_record(rec, cfg)
        if rec.is_positive:
            if fp_flag:
                tp_fastpass += 1
            else:
                tp_ambiguous += 1
                ambiguous_recs.append(rec)
        else:
            if fp_flag:
                fp_fastpass += 1
            else:
                fp_ambiguous += 1
                ambiguous_recs.append(rec)

    summary = {
        "baseline_eval": base_eval.to_dict(),
        "vlm_routing": {
            "tp_fastpass": tp_fastpass,
            "tp_ambiguous": tp_ambiguous,
            "fp_fastpass": fp_fastpass,
            "fp_ambiguous": fp_ambiguous,
            "total_routed_to_vlm": tp_ambiguous + fp_ambiguous,
            "fp_share_of_vlm_queue": round(fp_ambiguous / max(1, tp_ambiguous + fp_ambiguous), 4),
        },
    }
    return summary, ambiguous_recs, cfg


def run_live_benchmark(
    *,
    baseline_path: Path,
    ledger_path: Path,
    config_path: Path,
    server_exe: Path,
    model_path: Path,
    mmproj_path: Path,
    json_out: Path | None = None,
) -> dict[str, Any]:
    summary, ambiguous_recs, cfg = analyze_routing(baseline_path, config_path)
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    media_to_path: dict[str, Path] = {}
    for m in ledger.get("movies", []):
        mid = str(m.get("media_id") or "")
        bp = str(m.get("backup_path") or m.get("deployed_path") or "")
        if mid and bp and Path(bp).is_file():
            media_to_path[mid] = Path(bp)

    per_record: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    t0 = time.perf_counter()

    with LlamaServerVlmVerifier(
        server_exe=server_exe,
        model_path=model_path,
        mmproj_path=mmproj_path,
    ) as vlm:
        if not vlm.is_available():
            raise RuntimeError(f"VLM runtime not available: {server_exe}, {model_path}, {mmproj_path}")
        for idx, rec in enumerate(ambiguous_recs, 1):
            vpath = media_to_path.get(rec.media_id)
            if vpath is None or len(rec.peak_box) != 4:
                per_record.append({"record_id": rec.record_id, "verdict": rec.verdict, "skipped": True})
                continue
            target_sec = 0.5 * (rec.start_sec + rec.end_sec)
            frame = _extract_frame_at_sec(vpath, target_sec)
            if frame is None:
                per_record.append({"record_id": rec.record_id, "verdict": rec.verdict, "skipped": True})
                continue
            v = vlm.verify_frame(frame, rec.peak_box, det_class=rec.peak_class, conf=rec.max_conf)
            latencies_ms.append(v.elapsed_ms)
            per_record.append(
                {
                    "record_id": rec.record_id,
                    "title": rec.title,
                    "verdict": rec.verdict,
                    "is_positive": rec.is_positive,
                    "peak_class": rec.peak_class,
                    "max_conf": rec.max_conf,
                    "exposed_female_breast": v.exposed_female_breast,
                    "exposed_genitalia": v.exposed_genitalia,
                    "is_shirtless_male": v.is_shirtless_male,
                    "is_clothed_or_non_nude": v.is_clothed_or_non_nude,
                    "confidence": v.confidence,
                    "reason": v.reason,
                    "error": v.error,
                    "elapsed_ms": round(v.elapsed_ms, 1),
                }
            )
            if idx % 20 == 0 or idx == len(ambiguous_recs):
                print(f"[VLM Benchmark] {idx}/{len(ambiguous_recs)} scored ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Evaluate threshold sweep
    base_tp_total = summary["baseline_eval"]["tp_total"]
    base_fp_total = summary["baseline_eval"]["fp_total"]
    base_fp_kept = summary["baseline_eval"]["fp_kept"]
    sweep: dict[str, Any] = {}
    for thr in (0.75, 0.80, 0.85, 0.90, 0.95):
        tp_vetoed: list[dict[str, Any]] = []
        fp_vetoed = 0
        for row in per_record:
            if row.get("skipped") or row.get("error"):
                continue
            veto = (
                not row["exposed_female_breast"]
                and not row["exposed_genitalia"]
                and (row["is_shirtless_male"] or row["is_clothed_or_non_nude"])
                and float(row["confidence"]) >= thr
            )
            if veto:
                if row["is_positive"]:
                    tp_vetoed.append({"record_id": row["record_id"], "title": row["title"], "conf": row["confidence"], "reason": row["reason"]})
                else:
                    fp_vetoed += 1
        new_fp_kept = base_fp_kept - fp_vetoed
        sweep[f"{thr:.2f}"] = {
            "tp_kept": base_tp_total - len(tp_vetoed),
            "tp_total": base_tp_total,
            "tp_dropped": len(tp_vetoed),
            "tp_recall": round((base_tp_total - len(tp_vetoed)) / max(1, base_tp_total), 4),
            "fp_vetoed_by_vlm": fp_vetoed,
            "fp_kept_after_vlm": new_fp_kept,
            "total_fp_reduction_rate": round((base_fp_total - new_fp_kept) / max(1, base_fp_total), 4),
            "vetoed_tps": tp_vetoed,
        }

    summary["live_vlm_benchmark"] = {
        "scored_count": len(latencies_ms),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_ms_per_frame": round(sum(latencies_ms) / max(1, len(latencies_ms)), 1),
        "threshold_sweep": sweep,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps({"summary": summary, "records": per_record}, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark VLM FP gate routing & live recall on tp-fp-baseline.json")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_TUNED_CONFIG_PATH)
    parser.add_argument("--run-live", action="store_true")
    parser.add_argument("--server-exe", type=Path, default=Path(r"E:\movie-content-filter\tools\llama-cpp\llama-server.exe"))
    parser.add_argument("--model-path", type=Path, default=Path(r"E:\movie-content-filter\models\vlm\Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"))
    parser.add_argument("--mmproj-path", type=Path, default=Path(r"E:\movie-content-filter\models\vlm\mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"))
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.run_live:
        summary = run_live_benchmark(
            baseline_path=args.baseline,
            ledger_path=args.ledger,
            config_path=args.config,
            server_exe=args.server_exe,
            model_path=args.model_path,
            mmproj_path=args.mmproj_path,
            json_out=args.json_out,
        )
    else:
        summary, _, _ = analyze_routing(args.baseline, args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
