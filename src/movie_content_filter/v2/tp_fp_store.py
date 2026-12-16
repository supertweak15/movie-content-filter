"""TP/FP Detection Persistence, Baseline Evaluation & Zero-TP-Loss Threshold Tuning.

Persists confirmed True Positives (TP), Partial True Positives (PARTIAL), and False
Positives (FP) with confidence scores, labels, timestamps, frame/box context, multi-detector
scores, and OpenCLIP context into a clean machine-readable JSON baseline store
(``reports/v2-full-library/tp-fp-baseline.json``).

Provides:
  - ``TPFPBaselineStore``: atomic load/save, individual detection logging, and sync from
    ``master-blur-ledger.json``.
  - ``evaluate_config``: evaluates any ``FPFilterConfig`` against the stored TP/FP baseline.
  - ``tune_config_for_zero_tp_loss``: searches safe threshold tightenings that minimize FPs
    while strictly preserving 100% recall on all logged TP + PARTIAL detections.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .fp_filter import FPFilterConfig, PROJECT_ROOT

DEFAULT_LEDGER_PATH = PROJECT_ROOT / "reports" / "v2-full-library" / "master-blur-ledger.json"
DEFAULT_BASELINE_PATH = PROJECT_ROOT / "reports" / "v2-full-library" / "tp-fp-baseline.json"
DEFAULT_TUNED_CONFIG_PATH = PROJECT_ROOT / "config" / "fp_filter_tuned.json"

PROTECTED_VERDICTS = frozenset({"TP", "TRUE", "PARTIAL"})
OPTIONAL_VERDICTS = frozenset({"OPTIONAL", "SHEER"})
GENITALIA_CLASSES = frozenset({"FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_EXPOSED"})


def _normalize_verdict(verdict: str) -> str:
    v = str(verdict or "").strip().upper()
    if v in ("TRUE", "TP"):
        return "TP"
    if v == "PARTIAL":
        return "PARTIAL"
    if v == "FP":
        return "FP"
    if v in OPTIONAL_VERDICTS:
        return "OPTIONAL"
    raise ValueError(f"Unsupported verdict {verdict!r}; expected TP/TRUE, PARTIAL, FP, or OPTIONAL")


@dataclass(frozen=True)
class DetectionRecord:
    """Persisted TP/FP detection event with confidence, labels, timestamps, and frame context."""

    record_id: str
    media_id: str
    title: str
    verdict: str  # "TP" | "PARTIAL" | "FP"
    labels: list[str]
    peak_class: str
    min_conf: float
    avg_conf: float
    max_conf: float
    det_count: int
    frames: int
    start_sec: float
    end_sec: float
    start_ts: str
    end_ts: str
    peak_frame: int
    peak_box: list[float]
    frame_width: int = 1920
    frame_height: int = 1080
    erax_max: float = 0.0
    y26_max: float = 0.0
    n640_max: float = 0.0
    clip_tight_female: float | None = None
    clip_tight_male: float | None = None
    clip_tight_clothed: float | None = None
    clip_wide_female: float | None = None
    clip_wide_male: float | None = None
    clip_wide_clothed: float | None = None
    context_labels: list[str] = field(default_factory=list)
    notes: str = ""
    recorded_utc: str = ""

    @property
    def is_positive(self) -> bool:
        return self.verdict in PROTECTED_VERDICTS

    @property
    def is_optional(self) -> bool:
        return self.verdict in OPTIONAL_VERDICTS

    @property
    def box_area_frac(self) -> float:
        if len(self.peak_box) != 4:
            return 0.0
        bw = max(0.0, float(self.peak_box[2]) - float(self.peak_box[0]))
        bh = max(0.0, float(self.peak_box[3]) - float(self.peak_box[1]))
        area = max(1.0, float(self.frame_width) * float(self.frame_height))
        return (bw * bh) / area

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DetectionRecord":
        data = dict(raw)
        data["verdict"] = _normalize_verdict(str(data.get("verdict", "")))
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass(frozen=True)
class EvaluationResult:
    """Summary of evaluating an FPFilterConfig against a stored TP/FP baseline."""

    tp_total: int
    tp_kept: int
    tp_dropped: int
    fp_total: int
    fp_kept: int
    fp_dropped: int
    dropped_tp_ids: list[str] = field(default_factory=list)
    dropped_fp_ids: list[str] = field(default_factory=list)
    drop_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def tp_recall(self) -> float:
        return 1.0 if self.tp_total == 0 else self.tp_kept / self.tp_total

    @property
    def fp_reduction_rate(self) -> float:
        return 0.0 if self.fp_total == 0 else self.fp_dropped / self.fp_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "tp_total": self.tp_total,
            "tp_kept": self.tp_kept,
            "tp_dropped": self.tp_dropped,
            "tp_recall": round(self.tp_recall, 4),
            "fp_total": self.fp_total,
            "fp_kept": self.fp_kept,
            "fp_dropped": self.fp_dropped,
            "fp_reduction_rate": round(self.fp_reduction_rate, 4),
            "dropped_tp_ids": list(self.dropped_tp_ids),
            "drop_reasons": dict(sorted(self.drop_reasons.items(), key=lambda kv: -kv[1])),
        }


class TPFPBaselineStore:
    """Persistent JSON store for confirmed TP/PARTIAL and FP detection records."""

    def __init__(self, path: Path = DEFAULT_BASELINE_PATH) -> None:
        self.path = Path(path)

    def load(self) -> list[DetectionRecord]:
        if not self.path.is_file():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        items = raw.get("records", []) if isinstance(raw, dict) else raw
        return [DetectionRecord.from_dict(item) for item in items]

    def save(self, records: Sequence[DetectionRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(records, key=lambda r: (r.title.lower(), r.start_sec, r.record_id))
        tp_cnt = sum(1 for r in ordered if r.verdict == "TP")
        part_cnt = sum(1 for r in ordered if r.verdict == "PARTIAL")
        fp_cnt = sum(1 for r in ordered if r.verdict == "FP")
        opt_cnt = sum(1 for r in ordered if r.verdict == "OPTIONAL")
        payload = {
            "schema_version": 1,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "counts": {
                "tp": tp_cnt,
                "partial": part_cnt,
                "protected_positives": tp_cnt + part_cnt,
                "fp": fp_cnt,
                "optional": opt_cnt,
                "total": len(ordered),
            },
            "records": [r.to_dict() for r in ordered],
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def record_detection(self, record: DetectionRecord) -> DetectionRecord:
        """Upsert one TP/PARTIAL/FP detection record into the baseline store."""
        norm = replace(
            record,
            verdict=_normalize_verdict(record.verdict),
            recorded_utc=record.recorded_utc or datetime.now(timezone.utc).isoformat(),
        )
        existing = {r.record_id: r for r in self.load()}
        existing[norm.record_id] = norm
        self.save(list(existing.values()))
        return norm

    def sync_from_ledger(self, ledger_path: Path = DEFAULT_LEDGER_PATH) -> tuple[int, int]:
        """Import/update all confirmed TRUE/PARTIAL/FP events from master-blur-ledger.json.

        Returns ``(imported_count, total_records_in_store)``.
        """
        ledger_p = Path(ledger_path)
        if not ledger_p.is_file():
            raise FileNotFoundError(f"Master blur ledger not found: {ledger_p}")
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        existing = {r.record_id: r for r in self.load()}
        imported = 0
        now_utc = datetime.now(timezone.utc).isoformat()

        for movie in ledger.get("movies", []):
            media_id = str(movie.get("media_id") or "")
            title = str(movie.get("title") or "")
            res = str(movie.get("resolution") or "1920x1080")
            try:
                fw_s, fh_s = res.lower().split("x", 1)
                fw, fh = int(fw_s), int(fh_s)
            except Exception:
                fw, fh = 1920, 1080

            for ev in movie.get("events", []):
                raw_v = str(ev.get("verdict") or "UNVERIFIED").upper()
                if raw_v not in ("TRUE", "TP", "PARTIAL", "FP", "OPTIONAL", "SHEER"):
                    continue
                verdict = _normalize_verdict(raw_v)
                start_ts = str(ev.get("start_ts") or "00:00:00")
                end_ts = str(ev.get("end_ts") or start_ts)
                peak_cls = str(ev.get("peak_class") or "UNKNOWN")
                rid = f"{media_id}|{start_ts}-{end_ts}|{peak_cls}"

                probe = ev.get("probe") or {}
                clip = probe.get("clip") or {}
                rec = DetectionRecord(
                    record_id=rid,
                    media_id=media_id,
                    title=title,
                    verdict=verdict,
                    labels=list(ev.get("classes") or ([peak_cls] if peak_cls else [])),
                    peak_class=peak_cls,
                    min_conf=float(ev.get("min_conf", 0.0)),
                    avg_conf=float(ev.get("avg_conf", 0.0)),
                    max_conf=float(ev.get("max_conf", 0.0)),
                    det_count=int(ev.get("det_count", 0)),
                    frames=int(ev.get("frames", 0)),
                    start_sec=float(ev.get("start_sec", 0.0)),
                    end_sec=float(ev.get("end_sec", 0.0)),
                    start_ts=start_ts,
                    end_ts=end_ts,
                    peak_frame=int(ev.get("peak_frame", 0)),
                    peak_box=[float(x) for x in (ev.get("peak_box") or [])],
                    frame_width=fw,
                    frame_height=fh,
                    erax_max=float(probe.get("erax_max", 0.0)),
                    y26_max=float(probe.get("y26_max", 0.0)),
                    n640_max=float(probe.get("n640_max", 0.0)),
                    clip_tight_female=float(clip["tight_f"]) if "tight_f" in clip else None,
                    clip_tight_male=float(clip["tight_m"]) if "tight_m" in clip else None,
                    clip_tight_clothed=float(clip["tight_c"]) if "tight_c" in clip else None,
                    clip_wide_female=float(clip["wide_f"]) if "wide_f" in clip else None,
                    clip_wide_male=float(clip["wide_m"]) if "wide_m" in clip else None,
                    clip_wide_clothed=float(clip["wide_c"]) if "wide_c" in clip else None,
                    context_labels=list(probe.get("ctx") or []),
                    notes=str(ev.get("notes") or ""),
                    recorded_utc=now_utc,
                )
                existing[rid] = rec
                imported += 1

        self.save(list(existing.values()))
        return imported, len(existing)


def evaluate_record(record: DetectionRecord, cfg: FPFilterConfig) -> tuple[bool, str]:
    """Return ``(kept, reason)`` when applying ``cfg`` gating rules to ``record``."""
    if (
        record.clip_tight_clothed is not None
        and record.clip_tight_clothed >= cfg.clip_clothed_veto_min
        and (record.clip_tight_female is None or record.clip_tight_female < cfg.clip_clothed_veto_max_female)
    ):
        return False, "CLIP_TIGHT_CLOTHED_VETO"

    if (
        record.clip_wide_clothed is not None
        and record.clip_wide_clothed >= cfg.clip_wide_clothed_veto_min
        and (record.clip_wide_female is None or record.clip_wide_female < cfg.clip_wide_clothed_max_female)
    ):
        return False, "CLIP_WIDE_CLOTHED_VETO"

    if record.box_area_frac > cfg.oversized_box_area_frac and record.det_count <= cfg.oversized_box_max_dets:
        return False, "OVERSIZED_LOW_DET_BOX"

    if (
        record.peak_class == "NIPPLE_EXPOSED"
        and record.clip_tight_male is not None
        and record.clip_wide_male is not None
        and record.clip_tight_male >= 0.995
        and (record.clip_tight_female is None or record.clip_tight_female <= 0.005)
        and record.clip_wide_male >= 0.995
        and (record.clip_wide_female is None or record.clip_wide_female <= 0.005)
    ):
        return False, "CLIP_DOUBLE_EXTREME_MALE_VETO"

    if (
        "FEMALE_BREAST_COVERED" in record.context_labels
        and record.erax_max < cfg.covered_breast_veto_erax_max
        and record.n640_max < cfg.covered_breast_veto_640m_max
        and not (record.clip_tight_female is not None and record.clip_tight_female >= cfg.clip_safety_female_min)
    ):
        return False, "COVERED_BREAST_CONTEXT_VETO"

    if (
        record.erax_max == 0.0
        and record.y26_max == 0.0
        and record.n640_max == 0.0
        and record.max_conf < cfg.zero_fullframe_max_conf
        and not (
            record.det_count >= 5
            and record.clip_tight_female is not None
            and record.clip_tight_female >= cfg.zero_fullframe_clip_female_rescue
        )
        and not (cfg.recall_first_mode and record.det_count >= 3 and record.max_conf >= 0.60)
    ):
        return False, "ZERO_FULLFRAME_UNCONFIRMED"

    if (
        record.peak_class == "NIPPLE_EXPOSED"
        and record.n640_max > 0.0
        and record.clip_tight_male is not None
        and record.clip_tight_male >= cfg.clip_extreme_male_min_prob
        and (record.clip_tight_female is None or record.clip_tight_female < cfg.clip_extreme_male_max_female_prob)
        and record.max_conf < cfg.clip_extreme_male_max_track_conf
    ):
        return False, "CLIP_EXTREME_TIGHT_MALE_VETO"

    if (
        record.peak_class == "NIPPLE_EXPOSED"
        and record.det_count <= cfg.low_det_unconfirmed_max_dets
        and record.erax_max == 0.0
        and record.n640_max == 0.0
        and record.max_conf < cfg.low_det_unconfirmed_max_conf
        and record.clip_wide_male is not None
        and record.clip_wide_male >= cfg.low_det_unconfirmed_wide_male_min
        and (record.clip_wide_female is None or record.clip_wide_female < cfg.low_det_unconfirmed_wide_female_max)
    ):
        return False, "LOW_DET_UNCONFIRMED_WIDE_MALE_VETO"

    if (
        record.erax_max < cfg.unconfirmed_erax_floor
        and record.y26_max < cfg.unconfirmed_yolo26_floor
        and record.n640_max < cfg.nudenet_640m_exposed_min_conf
        and record.max_conf < cfg.unconfirmed_weak_track_max_conf
        and not (
            record.det_count >= 5
            and record.clip_tight_female is not None
            and record.clip_tight_female >= cfg.zero_fullframe_clip_female_rescue
        )
        and not (
            cfg.recall_first_mode
            and (
                (record.det_count >= 3 and record.max_conf >= 0.60)
                or (
                    record.det_count >= 10
                    and record.clip_tight_female is not None
                    and record.clip_tight_female >= cfg.clip_safety_female_min
                )
            )
        )
    ):
        return False, "WEAK_UNCONFIRMED_TRACK"

    if (
        record.peak_class in GENITALIA_CLASSES
        and record.erax_max == 0.0
        and record.n640_max < cfg.nudenet_640m_genitalia_min_conf
        and not (cfg.recall_first_mode and record.y26_max >= cfg.recall_first_yolo26_genitalia_min_conf)
    ):
        return False, "UNCONFIRMED_GENITALIA_NO_ERAX_640M"

    return True, "KEPT"


def evaluate_config(cfg: FPFilterConfig, records: Sequence[DetectionRecord]) -> EvaluationResult:
    """Evaluate ``cfg`` across all stored TP/PARTIAL and FP records."""
    tp_total = tp_kept = tp_dropped = 0
    fp_total = fp_kept = fp_dropped = 0
    dropped_tp_ids: list[str] = []
    dropped_fp_ids: list[str] = []
    reasons: dict[str, int] = {}

    for rec in records:
        if rec.is_optional:
            continue
        kept, reason = evaluate_record(rec, cfg)
        if rec.is_positive:
            tp_total += 1
            if kept:
                tp_kept += 1
            else:
                tp_dropped += 1
                dropped_tp_ids.append(rec.record_id)
                reasons[reason] = reasons.get(reason, 0) + 1
        else:
            fp_total += 1
            if kept:
                fp_kept += 1
            else:
                fp_dropped += 1
                dropped_fp_ids.append(rec.record_id)
                reasons[reason] = reasons.get(reason, 0) + 1

    return EvaluationResult(
        tp_total=tp_total,
        tp_kept=tp_kept,
        tp_dropped=tp_dropped,
        fp_total=fp_total,
        fp_kept=fp_kept,
        fp_dropped=fp_dropped,
        dropped_tp_ids=dropped_tp_ids,
        dropped_fp_ids=dropped_fp_ids,
        drop_reasons=reasons,
    )


def tune_config_for_zero_tp_loss(
    base_cfg: FPFilterConfig,
    records: Sequence[DetectionRecord],
) -> tuple[FPFilterConfig, EvaluationResult]:
    """Adapt ``FPFilterConfig`` thresholds to minimize FPs while keeping 100% of logged TPs.

    If ``base_cfg`` already drops any TP (e.g. after a model weight update shifts score
    distributions), thresholds are first relaxed to restore 100% TP recall, then tightened
    via coordinate search only where zero TPs are lost.
    """
    if not records:
        return base_cfg, evaluate_config(base_cfg, records)

    # Start from a relaxed safe baseline if base_cfg drops any TP
    current_cfg = base_cfg
    current_eval = evaluate_config(current_cfg, records)
    if current_eval.tp_dropped > 0:
        current_cfg = replace(
            base_cfg,
            clip_clothed_veto_min=0.98,
            clip_clothed_veto_max_female=0.05,
            clip_wide_clothed_veto_min=0.98,
            clip_wide_clothed_max_female=0.05,
            oversized_box_area_frac=0.95,
            oversized_box_max_dets=0,
            covered_breast_veto_erax_max=0.0,
            covered_breast_veto_640m_max=0.0,
            unconfirmed_erax_floor=0.0,
            unconfirmed_yolo26_floor=0.0,
            unconfirmed_weak_track_max_conf=0.0,
            zero_fullframe_max_conf=0.0,
            nudenet_640m_exposed_min_conf=0.10,
            nudenet_640m_genitalia_min_conf=0.10,
            clip_extreme_male_min_prob=1.01,
            clip_extreme_male_max_female_prob=0.0,
            clip_extreme_male_max_track_conf=0.0,
            low_det_unconfirmed_max_dets=0,
            low_det_unconfirmed_max_conf=0.0,
        )
        current_eval = evaluate_config(current_cfg, records)

    # Coupled rule-group search ordered most-conservative -> tighter so ties retain widest safety margin.
    coupled_search_space: list[tuple[tuple[str, ...], list[tuple[Any, ...]]]] = [
        (
            ("clip_clothed_veto_min", "clip_clothed_veto_max_female"),
            [(0.90, 0.10), (0.80, 0.20), (0.65, 0.25), (0.55, 0.30)],
        ),
        (
            ("clip_wide_clothed_veto_min", "clip_wide_clothed_max_female"),
            [(0.70, 0.25), (0.60, 0.40), (0.50, 0.50), (0.45, 0.55)],
        ),
        (
            ("oversized_box_area_frac", "oversized_box_max_dets"),
            [(0.30, 1), (0.25, 2), (0.20, 3), (0.15, 3)],
        ),
        (
            ("covered_breast_veto_erax_max", "covered_breast_veto_640m_max"),
            [(0.10, 0.30), (0.15, 0.40), (0.20, 0.50)],
        ),
        (
            ("zero_fullframe_max_conf",),
            [(0.65,), (0.75,), (0.85,)],
        ),
        (
            ("unconfirmed_erax_floor", "unconfirmed_yolo26_floor", "unconfirmed_weak_track_max_conf"),
            [(0.15, 0.30, 0.55), (0.20, 0.35, 0.65), (0.20, 0.40, 0.75)],
        ),
        (
            ("nudenet_640m_exposed_min_conf", "nudenet_640m_genitalia_min_conf"),
            [(0.25, 0.28), (0.30, 0.33), (0.35, 0.40)],
        ),
        (
            ("clip_extreme_male_min_prob", "clip_extreme_male_max_female_prob", "clip_extreme_male_max_track_conf"),
            [(0.98, 0.02, 0.65), (0.95, 0.05, 0.72), (0.92, 0.08, 0.75)],
        ),
        (
            ("low_det_unconfirmed_max_dets", "low_det_unconfirmed_max_conf", "low_det_unconfirmed_wide_male_min", "low_det_unconfirmed_wide_female_max"),
            [(2, 0.62, 0.85, 0.10), (3, 0.65, 0.80, 0.15)],
        ),
    ]

    for _pass in range(2):
        improved = False
        for field_names, candidates in coupled_search_space:
            best_cfg = current_cfg
            best_eval = current_eval
            for vals in candidates:
                trial_cfg = replace(current_cfg, **dict(zip(field_names, vals)))
                trial_eval = evaluate_config(trial_cfg, records)
                if trial_eval.tp_dropped == 0 and trial_eval.fp_kept < best_eval.fp_kept:
                    best_cfg = trial_cfg
                    best_eval = trial_eval
                    improved = True
            current_cfg = best_cfg
            current_eval = best_eval
        if not improved:
            break

    return current_cfg, current_eval
