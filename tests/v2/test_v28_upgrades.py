"""Unit tests for SafeVision v2.8 upgrades: VLM FP gate, 4K tiling, half deprecation fix, and TP/FP parity."""

from __future__ import annotations

import numpy as np

from movie_content_filter.v2.fp_filter import FPFilterConfig, filter_window_detections
from movie_content_filter.v2.recall_upgrade import _fp16_predict_kwargs, make_640m_tiles, make_zoom_tiles
from movie_content_filter.v2.tp_fp_store import DetectionRecord, evaluate_record
from movie_content_filter.v2.vlm_verifier import (
    VlmFrameVerdict,
    VlmTrackDecision,
    build_vlm_composite_jpeg,
    parse_vlm_json_response,
)


def test_4k_tiling_has_zero_blind_spots_and_1080p_stays_3x2() -> None:
    frame_1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tiles_1080 = make_640m_tiles(frame_1080)
    assert len(tiles_1080) == 6  # 3x2 exact parity

    frame_4k = np.zeros((2160, 3840, 3), dtype=np.uint8)
    for fn in (make_640m_tiles, make_zoom_tiles):
        tiles = fn(frame_4k)
        assert len(tiles) >= 12
        cov = np.zeros((2160, 3840), dtype=np.uint8)
        for x1, y1, crop in tiles:
            ch, cw = crop.shape[:2]
            cov[y1 : y1 + ch, x1 : x1 + cw] = 1
        assert int(cov.min()) == 1, f"{fn.__name__} left blind spots on 4K frame"


def test_fp16_predict_kwargs_avoids_deprecated_half_on_ultralytics_84() -> None:
    kw = _fp16_predict_kwargs()
    assert kw == {"quantize": 16} or kw == {"half": True}
    # On installed ultralytics 8.4.215+, quantize=16 must be selected
    from ultralytics.cfg import DEFAULT_CFG_DICT

    if "quantize" in DEFAULT_CFG_DICT:
        assert kw == {"quantize": 16}


def test_vlm_composite_and_failopen_json_parser() -> None:
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    jpg = build_vlm_composite_jpeg(frame, [400, 200, 520, 340])
    assert jpg[:2] == b"\xff\xd8" and len(jpg) > 1000

    # Malformed output -> fail-open (never vetoes)
    bad = parse_vlm_json_response("Sorry, I cannot determine.")
    assert bad.is_exposed is True
    assert bad.supports_veto(0.85) is False

    # Confident shirtless male -> supports veto
    male = parse_vlm_json_response(
        '{"exposed_female_breast": false, "exposed_genitalia": false, '
        '"is_shirtless_male": true, "is_clothed_or_non_nude": false, "confidence": 0.94, "reason": "male chest"}'
    )
    assert male.is_exposed is False
    assert male.supports_veto(0.85) is True
    assert male.supports_veto(0.98) is False


def test_fp_filter_vlm_gate_fastpasses_dual_consensus_and_vetoes_ambiguous_fp() -> None:
    dummy_frames = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(12)]
    calls: list[int] = []

    class _FakeVlm:
        def verify_track(self, samples, *, det_class="NIPPLE_EXPOSED", min_veto_confidence=0.85):
            calls.append(len(samples))
            v = VlmFrameVerdict(False, False, True, False, 0.95, reason="shirtless man")
            return VlmTrackDecision(vetoed=True, reason="VLM_SHIRTLESS_MALE_VETO", frame_verdicts=(v,))

    # Ambiguous single-detector (EraX-only, 0.35 conf, unconfirmed by 640m) track -> routed to VLM and vetoed
    ambig_dets = [
        {
            "frame_number": f,
            "clip_seconds": f / 24.0,
            "movie_seconds": f / 24.0,
            "source_class": "nipple",
            "normalized_class": "NIPPLE_EXPOSED",
            "confidence": 0.35,
            "box": [400, 300, 480, 390],
            "variants": ["erax_raw"],
            "variant_count": 1,
            "spatial_candidate": True,
        }
        for f in (2, 4, 6)
    ]
    cfg = FPFilterConfig(recall_first_mode=True, enable_vlm_fp_gate=True, enable_640m_verifier=True)
    kept, stats = filter_window_detections(
        detections=ambig_dets,
        yolo26_context_by_frame={},
        frames=dummy_frames,
        verifier_fn=lambda _f: [],
        vlm_verifier=_FakeVlm(),
        cfg=cfg,
    )
    assert kept == []
    assert stats.tracks_rejected_vlm_gate == 1
    assert len(calls) == 1

    # Strong dual-detector consensus (EraX >= 0.55 + 640m >= 0.60) -> fast-passed (0 VLM calls!)
    calls.clear()
    strong_dets = [
        {
            "frame_number": f,
            "clip_seconds": f / 24.0,
            "movie_seconds": f / 24.0,
            "source_class": "nipple",
            "normalized_class": "NIPPLE_EXPOSED",
            "confidence": 0.72,
            "box": [400, 300, 480, 390],
            "variants": ["erax_raw"],
            "variant_count": 1,
            "spatial_candidate": True,
        }
        for f in (2, 4, 6)
    ]
    kept2, stats2 = filter_window_detections(
        detections=strong_dets,
        yolo26_context_by_frame={},
        frames=dummy_frames,
        verifier_fn=lambda _f: [("FEMALE_BREAST_EXPOSED", 0.75, [400.0, 300.0, 480.0, 390.0])],
        vlm_verifier=_FakeVlm(),
        cfg=cfg,
    )
    assert len(kept2) == 3
    assert stats2.tracks_bypassed_vlm_fastpass == 1
    assert len(calls) == 0


def test_evaluate_record_double_extreme_male_parity() -> None:
    cfg = FPFilterConfig(recall_first_mode=True)
    rec = DetectionRecord(
        record_id="m|00:01:00-00:01:02|NIPPLE_EXPOSED",
        media_id="m",
        title="Test",
        verdict="FP",
        labels=["NIPPLE_EXPOSED"],
        peak_class="NIPPLE_EXPOSED",
        min_conf=0.80,
        avg_conf=0.85,
        max_conf=0.90,
        det_count=10,
        frames=10,
        start_sec=60.0,
        end_sec=62.0,
        start_ts="00:01:00",
        end_ts="00:01:02",
        peak_frame=1440,
        peak_box=[400, 300, 480, 390],
        erax_max=0.80,
        clip_tight_male=0.998,
        clip_tight_female=0.002,
        clip_wide_male=0.999,
        clip_wide_female=0.001,
    )
    kept, reason = evaluate_record(rec, cfg)
    assert kept is False
    assert reason == "CLIP_DOUBLE_EXTREME_MALE_VETO"


def test_sam_bf16_default_enabled_unless_disabled(monkeypatch) -> None:
    import inspect
    from movie_content_filter.v2.tournament import _create_sam_keyframes_persistent

    src = inspect.getsource(_create_sam_keyframes_persistent)
    assert 'SAFEVISION_SAM_BF16", "1"' in src

