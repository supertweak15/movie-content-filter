"""Targeted tests for TP/FP baseline persistence, zero-TP-loss tuning, and model auto-updater."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from movie_content_filter.v2.clip_verifier import ChestClipScore
from movie_content_filter.v2.fp_filter import FPFilterConfig, filter_window_detections
from movie_content_filter.v2.model_updater import ModelSpec, RemoteMeta, check_and_update_models
from movie_content_filter.v2.tp_fp_store import (
    DEFAULT_LEDGER_PATH,
    DetectionRecord,
    TPFPBaselineStore,
    evaluate_config,
    tune_config_for_zero_tp_loss,
)


def _sample_record(
    rid: str,
    verdict: str,
    *,
    max_conf: float = 0.70,
    det_count: int = 5,
    erax_max: float = 0.40,
    y26_max: float = 0.70,
    n640_max: float = 0.55,
    tight_c: float = 0.02,
    tight_f: float = 0.90,
    wide_c: float = 0.05,
    wide_f: float = 0.85,
    peak_box: list[float] | None = None,
    ctx: list[str] | None = None,
) -> DetectionRecord:
    return DetectionRecord(
        record_id=rid,
        media_id="movie_test",
        title="Test Movie (2025)",
        verdict=verdict,
        labels=["NIPPLE_EXPOSED"],
        peak_class="NIPPLE_EXPOSED",
        min_conf=0.25,
        avg_conf=0.50,
        max_conf=max_conf,
        det_count=det_count,
        frames=30,
        start_sec=10.0,
        end_sec=11.5,
        start_ts="00:00:10",
        end_ts="00:00:11",
        peak_frame=250,
        peak_box=peak_box or [400.0, 300.0, 560.0, 460.0],
        frame_width=1920,
        frame_height=1080,
        erax_max=erax_max,
        y26_max=y26_max,
        n640_max=n640_max,
        clip_tight_female=tight_f,
        clip_tight_male=0.05,
        clip_tight_clothed=tight_c,
        clip_wide_female=wide_f,
        clip_wide_male=0.05,
        clip_wide_clothed=wide_c,
        context_labels=ctx or [],
    )


def test_tp_fp_store_persists_and_tunes_with_zero_tp_loss(tmp_path: Path) -> None:
    store = TPFPBaselineStore(tmp_path / "tp-fp-baseline.json")
    tp = _sample_record("tp_1", "TRUE")
    fp_clothed = _sample_record("fp_clothed", "FP", wide_c=0.75, wide_f=0.05)
    fp_weak = _sample_record("fp_weak", "FP", max_conf=0.45, erax_max=0.0, y26_max=0.0, n640_max=0.0)
    fp_oversized = _sample_record("fp_big", "FP", det_count=2, peak_box=[0.0, 0.0, 900.0, 600.0])

    for rec in (tp, fp_clothed, fp_weak, fp_oversized):
        store.record_detection(rec)

    loaded = store.load()
    assert len(loaded) == 4
    assert sum(1 for r in loaded if r.verdict == "TP") == 1
    assert sum(1 for r in loaded if r.verdict == "FP") == 3

    legacy_cfg = FPFilterConfig(
        clip_clothed_veto_min=0.90,
        clip_clothed_veto_max_female=0.10,
        clip_wide_clothed_veto_min=0.70,
        clip_wide_clothed_max_female=0.25,
        oversized_box_area_frac=0.95,
        oversized_box_max_dets=0,
        covered_breast_veto_erax_max=0.0,
        covered_breast_veto_640m_max=0.0,
        unconfirmed_erax_floor=0.0,
        unconfirmed_yolo26_floor=0.0,
        unconfirmed_weak_track_max_conf=0.0,
        zero_fullframe_max_conf=0.0,
    )
    before = evaluate_config(legacy_cfg, loaded)
    assert before.tp_kept == 1 and before.fp_kept == 2

    tuned_cfg, after = tune_config_for_zero_tp_loss(legacy_cfg, loaded)
    assert after.tp_recall == 1.0
    assert after.tp_dropped == 0
    assert after.fp_kept == 0
    assert tuned_cfg.oversized_box_max_dets >= 2


def test_real_master_blur_ledger_zero_tp_loss_and_fp_reduction(tmp_path: Path) -> None:
    if not DEFAULT_LEDGER_PATH.is_file():
        return
    store = TPFPBaselineStore(tmp_path / "baseline.json")
    imported, total = store.sync_from_ledger(DEFAULT_LEDGER_PATH)
    assert imported > 0 and imported == total
    records = store.load()

    tuned_cfg, res = tune_config_for_zero_tp_loss(FPFilterConfig(), records)
    assert res.tp_dropped == 0
    assert res.tp_recall == 1.0
    assert res.fp_dropped >= 18  # Cuts >=18 of 25 logged FPs while keeping 100% of TPs/PARTIALs
    assert tuned_cfg.clip_wide_clothed_veto_min <= 0.50


def test_fp_filter_v25_covered_breast_and_oversized_low_det_veto() -> None:
    dummy_frames = [np.zeros((800, 1920, 3), dtype=np.uint8) for _ in range(20)]

    # Oversized >15% frame-area blob with only 2 detections -> rejected
    big_dets = [
        {
            "frame_number": 4,
            "clip_seconds": 0.16,
            "movie_seconds": 0.16,
            "source_class": "FEMALE_BREAST_EXPOSED",
            "normalized_class": "NIPPLE_EXPOSED",
            "confidence": 0.90,
            "box": [200, 50, 900, 650],  # 700x600 / (1920*800) = 27.3%
            "variants": ["yolo26_fullframe"],
            "variant_count": 1,
            "spatial_candidate": True,
        },
        {
            "frame_number": 6,
            "clip_seconds": 0.25,
            "movie_seconds": 0.25,
            "source_class": "FEMALE_BREAST_EXPOSED",
            "normalized_class": "NIPPLE_EXPOSED",
            "confidence": 0.88,
            "box": [205, 55, 905, 655],
            "variants": ["yolo26_fullframe"],
            "variant_count": 1,
            "spatial_candidate": True,
        },
    ]
    kept_big, stats_big = filter_window_detections(
        detections=big_dets,
        yolo26_context_by_frame={4: [], 6: []},
        frames=dummy_frames,
        verifier_fn=lambda _f: [("FEMALE_BREAST_EXPOSED", 0.60, [200.0, 50.0, 900.0, 650.0])],
        cfg=FPFilterConfig(nipple_max_area_frac=0.50),
    )
    assert kept_big == []
    assert stats_big.veto_reason_counts.get("OVERSIZED_LOW_DET_BOX") == 1

    # Covered breast context with weak EraX (0.0) and moderate 640m (<0.50) -> rejected
    cov_dets = [
        {
            "frame_number": 4,
            "clip_seconds": 0.16,
            "movie_seconds": 0.16,
            "source_class": "FEMALE_BREAST_EXPOSED",
            "normalized_class": "NIPPLE_EXPOSED",
            "confidence": 0.72,
            "box": [500, 300, 660, 440],
            "variants": ["yolo26_fullframe"],
            "variant_count": 1,
            "spatial_candidate": True,
        },
        {
            "frame_number": 6,
            "clip_seconds": 0.25,
            "movie_seconds": 0.25,
            "source_class": "FEMALE_BREAST_EXPOSED",
            "normalized_class": "NIPPLE_EXPOSED",
            "confidence": 0.70,
            "box": [504, 302, 662, 442],
            "variants": ["yolo26_fullframe"],
            "variant_count": 1,
            "spatial_candidate": True,
        },
    ]
    kept_cov, stats_cov = filter_window_detections(
        detections=cov_dets,
        yolo26_context_by_frame={
            4: [("FEMALE_BREAST_COVERED", 0.55, [800.0, 300.0, 940.0, 440.0])],
            6: [("FEMALE_BREAST_COVERED", 0.58, [800.0, 300.0, 940.0, 440.0])],
        },
        frames=dummy_frames,
        verifier_fn=lambda _f: [("FEMALE_BREAST_EXPOSED", 0.42, [500.0, 300.0, 660.0, 440.0])],
    )
    assert kept_cov == []
    assert stats_cov.veto_reason_counts.get("COVERED_BREAST_CONTEXT_VETO") == 1


def test_model_updater_downloads_adapts_and_rolls_back_on_tp_loss(tmp_path: Path) -> None:
    model_p = tmp_path / "models" / "640m.onnx"
    trt_p = tmp_path / "models" / "trt" / "nudenet_640m.engine"
    model_p.parent.mkdir(parents=True)
    trt_p.parent.mkdir(parents=True)
    model_p.write_bytes(b"old-weights-v1")
    trt_p.write_bytes(b"old-trt-engine")

    baseline_p = tmp_path / "tp-fp-baseline.json"
    store = TPFPBaselineStore(baseline_p)
    store.save(
        [
            _sample_record("tp_ok", "TP"),
            _sample_record("fp_drop", "FP", wide_c=0.80, wide_f=0.05),
        ]
    )

    state_p = tmp_path / "model_versions.json"
    tuned_p = tmp_path / "fp_filter_tuned.json"
    spec = ModelSpec(
        name="nudenet_640m",
        local_path=model_p,
        remote_url="https://example.invalid/640m.onnx",
        trt_engine_path=trt_p,
    )

    # 1. Newer remote model -> downloads, invalidates stale TRT, adapts & saves tuned config
    rep = check_and_update_models(
        specs=[spec],
        state_path=state_p,
        baseline_path=baseline_p,
        tuned_config_path=tuned_p,
        force=True,
        head_fn=lambda _u, _t: RemoteMeta(etag="etag-v2", content_length=18),
        download_fn=lambda _u, dest, _t: dest.write_bytes(b"new-weights-v2-bin"),
    )
    assert rep.any_updated is True
    assert rep.rolled_back is False
    assert model_p.read_bytes() == b"new-weights-v2-bin"
    assert not trt_p.is_file() and trt_p.with_suffix(".engine.stale").is_file()
    assert tuned_p.is_file()
    assert rep.evaluation is not None and rep.evaluation["tp_recall"] == 1.0 and rep.evaluation["fp_kept"] == 0

    # 2. Subsequent startup check within 24h interval is skipped instantly
    rep_skip = check_and_update_models(
        specs=[spec],
        state_path=state_p,
        baseline_path=baseline_p,
        tuned_config_path=tuned_p,
        min_interval_hours=24.0,
        force=False,
        head_fn=lambda _u, _t: (_ for _ in ()).throw(AssertionError("Should not hit network within interval")),
    )
    assert rep_skip.skipped_interval is True

    # 3. Simulate a broken v3 model that drops TP recall even after adaptation -> automatic rollback!
    rep_rb = check_and_update_models(
        specs=[spec],
        state_path=state_p,
        baseline_path=baseline_p,
        tuned_config_path=tuned_p,
        force=True,
        head_fn=lambda _u, _t: RemoteMeta(etag="etag-v3-broken", content_length=20),
        download_fn=lambda _u, dest, _t: dest.write_bytes(b"broken-weights-v3-xx"),
        rescore_fn=lambda recs: [
            replace(r, clip_tight_clothed=0.99, clip_tight_female=0.0) if r.is_positive else r for r in recs
        ],
    )
    assert rep_rb.rolled_back is True
    assert rep_rb.models[0].status == "rolled_back"
    assert model_p.read_bytes() == b"new-weights-v2-bin"


def test_optional_verdicts_excluded_from_strict_tp_guard(tmp_path: Path) -> None:
    store = TPFPBaselineStore(tmp_path / "opt-baseline.json")
    tp = _sample_record("tp_keep", "TRUE")
    opt_sheer = _sample_record("opt_sheer", "OPTIONAL", max_conf=0.31, erax_max=0.0, y26_max=0.0, n640_max=0.0, tight_f=0.06)
    fp_male = replace(
        _sample_record("fp_male", "FP", max_conf=0.59, det_count=10, erax_max=0.0, y26_max=0.56, n640_max=0.39, tight_f=0.01),
        clip_tight_male=0.99,
    )
    fp_lowdet = replace(
        _sample_record("fp_lowdet", "FP", max_conf=0.61, det_count=2, erax_max=0.0, y26_max=0.62, n640_max=0.0, tight_f=0.76, wide_f=0.07),
        clip_wide_male=0.85,
    )
    for rec in (tp, opt_sheer, fp_male, fp_lowdet):
        store.record_detection(rec)

    loaded = store.load()
    res = evaluate_config(FPFilterConfig(recall_first_mode=True), loaded)
    assert res.tp_total == 1 and res.tp_dropped == 0
    assert res.fp_total == 2 and res.fp_dropped == 2
    assert res.drop_reasons.get("CLIP_EXTREME_TIGHT_MALE_VETO") == 1
    assert res.drop_reasons.get("LOW_DET_UNCONFIRMED_WIDE_MALE_VETO") == 1


def test_fp_filter_extreme_tight_male_overrides_640m_bypass_when_moderate_conf() -> None:
    dummy_frames = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(12)]
    dets = [
        {
            "frame_number": f,
            "clip_seconds": f / 24.0,
            "movie_seconds": f / 24.0,
            "source_class": "FEMALE_BREAST_EXPOSED",
            "normalized_class": "NIPPLE_EXPOSED",
            "confidence": 0.56,
            "box": [315, 378, 387, 472],
            "variants": ["yolo26_fullframe"],
            "variant_count": 1,
            "spatial_candidate": True,
        }
        for f in (2, 4, 6)
    ]

    class _FakeExtremeMaleClip:
        def verify_chest_region(self, _frame, _box):
            return ChestClipScore(male_prob=0.99, female_breast_prob=0.01, clothed_other_prob=0.00)

    def _fake_640m(_frame):
        return [("FEMALE_BREAST_EXPOSED", 0.39, [315, 378, 387, 472])]

    cfg = FPFilterConfig(recall_first_mode=True, enable_clip_male_veto=True)
    kept, stats = filter_window_detections(
        detections=dets,
        yolo26_context_by_frame={},
        frames=dummy_frames,
        verifier_fn=_fake_640m,
        clip_verifier=_FakeExtremeMaleClip(),
        cfg=cfg,
    )
    assert kept == []
    assert stats.tracks_rejected_clip_male_chest == 1
