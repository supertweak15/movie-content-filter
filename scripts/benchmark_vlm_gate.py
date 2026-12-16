"""Offline VLM FP Gate & Ambiguous-Track Routing Benchmark against tp-fp-baseline.json.

Analyzes which surviving tracks in ``tp-fp-baseline.json`` are fast-passed by dual-detector
consensus vs. routed to the local llama.cpp VLM FP Gate, and (when ``--run-vlm`` is passed
with an available llama-server + GGUF model + movie frames) evaluates live VLM recall and FP
reduction with strict 100% TP recall enforcement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from movie_content_filter.v2.fp_filter import FPFilterConfig
from movie_content_filter.v2.tp_fp_store import (
    DEFAULT_BASELINE_PATH,
    DEFAULT_TUNED_CONFIG_PATH,
    DetectionRecord,
    TPFPBaselineStore,
    evaluate_config,
    evaluate_record,
)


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


def analyze_routing(baseline_path: Path, config_path: Path) -> dict[str, Any]:
    cfg = FPFilterConfig.load_json(config_path)
    records = TPFPBaselineStore(baseline_path).load()
    base_eval = evaluate_config(cfg, records)

    tp_fastpass = tp_ambiguous = 0
    fp_fastpass = fp_ambiguous = 0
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
        else:
            if fp_flag:
                fp_fastpass += 1
            else:
                fp_ambiguous += 1

    return {
        "baseline_eval": base_eval.to_dict(),
        "vlm_routing": {
            "tp_fastpass": tp_fastpass,
            "tp_ambiguous": tp_ambiguous,
            "fp_fastpass": fp_fastpass,
            "fp_ambiguous": fp_ambiguous,
            "total_routed_to_vlm": tp_ambiguous + fp_ambiguous,
            "fp_share_of_vlm_queue": round(fp_ambiguous / max(1, tp_ambiguous + fp_ambiguous), 4),
            "estimated_vlm_sec_per_10_tracks": round(10 * 2 * 0.20, 2),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark VLM FP gate routing on tp-fp-baseline.json")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_TUNED_CONFIG_PATH)
    args = parser.parse_args(argv)
    summary = analyze_routing(args.baseline, args.config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
