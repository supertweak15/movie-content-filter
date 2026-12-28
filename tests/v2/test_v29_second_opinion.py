"""Unit tests for v2.9 Gemma-3-12B second-opinion verifier & rotation-invariant supine recovery."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from movie_content_filter.v2.v29_second_opinion import (
    _build_two_panel_macro_jpeg,
    inverse_rotate_box,
    post_stage3_gemma12b_second_opinion,
    post_stage3_verify_rotated_supine,
    rotate_frame_cw,
)
from movie_content_filter.v2.vlm_verifier import VlmFrameVerdict


def test_rotate_and_inverse_rotate_box_roundtrip_all_angles() -> None:
    orig_w, orig_h = 1920, 1080
    img = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    # Paint a bright marker rectangle at [300, 200, 420, 280]
    ox1, oy1, ox2, oy2 = 300, 200, 420, 280
    img[oy1:oy2, ox1:ox2] = 255

    for deg in (0, 90, 180, 270):
        rot = rotate_frame_cw(img, deg)
        ys, xs = np.where(rot[:, :, 0] > 128)
        rot_box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        inv = inverse_rotate_box(rot_box, orig_w, orig_h, deg)
        assert abs(inv[0] - ox1) <= 2.0
        assert abs(inv[1] - oy1) <= 2.0
        assert abs(inv[2] - ox2) <= 2.0
        assert abs(inv[3] - oy2) <= 2.0


def test_build_two_panel_macro_jpeg_valid() -> None:
    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    jpg = _build_two_panel_macro_jpeg(frame, [500.0, 300.0, 580.0, 380.0], panel_size=384)
    assert jpg is not None
    assert jpg[:2] == b"\xff\xd8"


def _make_v29_db(tmp_path: Path) -> Path:
    db = tmp_path / "cache.sqlite"
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE movies (movie_id TEXT, width INTEGER, height INTEGER, fps REAL)")
    con.execute("CREATE TABLE analysis_runs (run_id TEXT, movie_id TEXT)")
    con.execute(
        "CREATE TABLE nudity_detections (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, frame_index INTEGER, "
        "timestamp_sec REAL, detector TEXT, class_name TEXT, confidence REAL, x0 REAL, y0 REAL, x1 REAL, y1 REAL, track_id INTEGER)"
    )
    con.execute(
        "CREATE TABLE frame_masks (run_id TEXT, frame_index INTEGER, pts_ms INTEGER, timestamp_sec REAL, "
        "mask_width INTEGER, mask_height INTEGER, mask_encoding TEXT, mask_zlib_bits BLOB, "
        "union_x0 REAL, union_y0 REAL, union_x1 REAL, union_y1 REAL, blur_kernel INTEGER, "
        "safety_dilation INTEGER, feather INTEGER, track_ids_csv TEXT)"
    )
    con.execute("INSERT INTO movies VALUES ('m1', 1920, 1080, 24.0)")
    con.execute("INSERT INTO analysis_runs VALUES ('r1', 'm1')")
    con.commit()
    con.close()
    return db


def test_gemma12b_second_opinion_vetoes_cleavage_and_rescues_short_hair_female(tmp_path: Path, monkeypatch) -> None:
    import movie_content_filter.v2.v29_second_opinion as mod

    db = _make_v29_db(tmp_path)
    con = sqlite3.connect(str(db))
    # Track 1 (100s): Renaissance gown cleavage FP -> Gemma says clothed_cleavage -> MUST VETO
    con.execute("INSERT INTO nudity_detections (run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id) VALUES ('r1', 2400, 100.0, 'c4_fp_filtered', 'NIPPLE_EXPOSED', 0.84, 500, 400, 600, 500, 1)")
    con.execute("INSERT INTO frame_masks VALUES ('r1', 2400, 100000, 100.0, 320, 180, 'zlib_packbits', X'00', 0, 0, 10, 10, 401, 18, 12, '1')")
    # Track 2 (200s): Real bare breast TP -> Gemma says visible_nipple -> MUST SURVIVE
    con.execute("INSERT INTO nudity_detections (run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id) VALUES ('r1', 4800, 200.0, 'c4_fp_filtered', 'NIPPLE_EXPOSED', 0.81, 500, 400, 600, 500, 2)")
    con.execute("INSERT INTO frame_masks VALUES ('r1', 4800, 200000, 200.0, 320, 180, 'zlib_packbits', X'00', 0, 0, 10, 10, 401, 18, 12, '2')")
    con.commit()
    con.close()

    class _FakeReader:
        def grab(self, ts: float):
            img = np.full((1080, 1920, 3), 100, dtype=np.uint8)
            img[0, 0, 0] = int(round(ts)) % 255
            return img

    responses = [
        # Track 1 (100s) cleavage FP
        {"visible_nipple_or_areola": False, "is_clothed_cleavage_or_non_nude": True, "is_shirtless_male": False, "confidence": 0.96, "reason": "clothed Renaissance gown cleavage"},
        # Track 2 (200s) real TP
        {"visible_nipple_or_areola": True, "is_clothed_cleavage_or_non_nude": False, "is_shirtless_male": False, "confidence": 0.95, "reason": "bare female breast and nipple visible"},
        # Disputed male veto rescue (300s, Rosemary's Baby short-haired supine female)
        {"is_adult_female": True, "visible_nipple_or_areola": True, "is_shirtless_male": False, "confidence": 0.91, "reason": "short-haired woman lying supine"},
    ]
    idx = {"i": 0}

    def fake_query(vlm, jpg, sys_p, usr_p):
        r = responses[idx["i"]]
        idx["i"] += 1
        return r

    monkeypatch.setattr(mod, "_query_vlm_json", fake_query)

    res = post_stage3_gemma12b_second_opinion(
        movie_path=tmp_path / "dummy.mp4",
        cache_db=db,
        run_id="r1",
        reader=_FakeReader(),
        vlm=object(),
        disputed_male_vetoes=[
            {"start_sec": 300.0, "end_sec": 301.0, "peak_sec": 300.5, "peak_box": [600.0, 400.0, 720.0, 520.0], "max_conf": 0.72}
        ],
    )
    assert res["vetoed_cleavage"] == 1
    assert res["rescued_female"] == 1

    con = sqlite3.connect(str(db))
    rem_dets = [r[0] for r in con.execute("SELECT timestamp_sec FROM nudity_detections ORDER BY timestamp_sec").fetchall()]
    rem_masks = [r[0] for r in con.execute("SELECT frame_index FROM frame_masks ORDER BY frame_index").fetchall()]
    con.close()
    assert 100.0 not in rem_dets
    assert 200.0 in rem_dets
    assert 300.5 in rem_dets
    assert 2400 not in rem_masks
    assert 4800 in rem_masks
    assert any(fi >= 7190 for fi in rem_masks)


def test_verify_rotated_supine_writes_masks_on_vlm_confirm(tmp_path: Path) -> None:
    db = _make_v29_db(tmp_path)

    class _FakeReader:
        def grab(self, ts: float):
            return np.full((1080, 1920, 3), 80, dtype=np.uint8)

    class _FakeVlm:
        def verify_frame(self, frame_bgr, box, *, det_class="NIPPLE_EXPOSED", conf=0.5):
            # Confirm frame was rotated 90 deg (height=1920, width=1080)
            assert frame_bgr.shape[:2] == (1920, 1080)
            return VlmFrameVerdict(
                exposed_female_breast=True,
                exposed_genitalia=False,
                is_shirtless_male=False,
                is_clothed_or_non_nude=False,
                confidence=0.93,
                reason="bare female breast visible on supine woman",
            )

    res = post_stage3_verify_rotated_supine(
        movie_path=tmp_path / "dummy.mp4",
        cache_db=db,
        run_id="r1",
        candidates=[
            {
                "start_sec": 2853.0,
                "end_sec": 2853.0,
                "peak": {
                    "timestamp_sec": 2853.0,
                    "rot_deg": 90,
                    "class_name": "NIPPLE_EXPOSED",
                    "conf": 0.61,
                    "rot_box": [400.0, 500.0, 520.0, 620.0],
                    "orig_box": [500.0, 560.0, 620.0, 680.0],
                },
                "hits": [
                    {
                        "timestamp_sec": 2853.0,
                        "rot_deg": 90,
                        "class_name": "NIPPLE_EXPOSED",
                        "conf": 0.61,
                        "rot_box": [400.0, 500.0, 520.0, 620.0],
                        "orig_box": [500.0, 560.0, 620.0, 680.0],
                    }
                ],
            }
        ],
        vlm=_FakeVlm(),
        reader=_FakeReader(),
    )
    assert res["confirmed"] == 1
    assert res["frames_added"] > 20


def test_housemaid_active_scene_skin_curve_not_vetoed_and_clothed_top_regex(tmp_path: Path, monkeypatch) -> None:
    import movie_content_filter.v2.v29_second_opinion as mod
    from movie_content_filter.v2.vlm_verifier import _ZOOM_CLOTHED_TOP_FP_RE

    for phrase in (
        "A woman in a low-cut top with visible bare breasts.",
        "A woman in a light-colored top with visible bare breasts.",
        "A woman in a lace bra with visible bare breasts and nipples.",
        "A woman in a torn white top with visible bare breasts",
    ):
        assert _ZOOM_CLOTHED_TOP_FP_RE.search(phrase), f"Expected match on: {phrase}"

    db = _make_v29_db(tmp_path)
    con = sqlite3.connect(str(db))
    # Active VLM anchor at 3375s (00:56:15), and side-profile bare breast at 3366s (00:56:06)
    con.execute("INSERT INTO nudity_detections (run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id) VALUES ('r1', 81000, 3375.0, 'qwen3_vl_targeted_recovery', 'NIPPLE_EXPOSED', 0.90, 500, 400, 600, 500, 10)")
    con.execute("INSERT INTO nudity_detections (run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id) VALUES ('r1', 80784, 3366.0, 'c4_fp_filtered', 'NIPPLE_EXPOSED', 0.87, 1500, 500, 1900, 900, 11)")
    con.execute("INSERT INTO frame_masks VALUES ('r1', 80784, 3366000, 3366.0, 320, 180, 'zlib_packbits', X'00', 0, 0, 10, 10, 401, 18, 12, '11')")
    con.commit()
    con.close()

    class _FakeReader:
        def grab(self, ts: float):
            return np.full((1080, 1920, 3), 80, dtype=np.uint8)

    monkeypatch.setattr(
        mod,
        "_query_vlm_json",
        lambda *a, **kw: {
            "visible_nipple_or_areola": False,
            "is_clothed_cleavage_or_non_nude": True,
            "is_shirtless_male": False,
            "confidence": 0.95,
            "reason": "clear skin and curve",
        },
    )
    res = post_stage3_gemma12b_second_opinion(
        movie_path=tmp_path / "dummy.mp4",
        cache_db=db,
        run_id="r1",
        reader=_FakeReader(),
        vlm=object(),
    )
    # MUST NOT veto 3366s (active-scene side-profile bare breast with no clothing reason!)
    assert res["vetoed_cleavage"] == 0


def test_verity_knees_buttocks_rejection_vetoes_zoom8b_span() -> None:
    from movie_content_filter.v2.v29_post_stage3_worker import _extract_buttocks_limb_veto_spans

    bver = {
        "events": [
            {
                "start_sec": 3579.0,
                "end_sec": 3579.0,
                "vlm_conf": 0.98,
                "vlm_reason": "only knees visible, no bare adult nudity",
                "status": "rejected",
            },
            {
                "start_sec": 3600.0,
                "end_sec": 3601.0,
                "vlm_conf": 0.98,
                "vlm_reason": "bare breasts visible, not buttocks",
                "status": "rejected",
            },
            {
                "start_sec": 2399.0,
                "end_sec": 2401.5,
                "vlm_conf": 0.98,
                "vlm_reason": "bare buttocks visible",
                "status": "confirmed",
            },
        ]
    }
    spans = _extract_buttocks_limb_veto_spans(bver)
    assert spans == [(3578.0, 3580.0)]


def test_troy_true_romance_underworld_self_contradiction_fp_guards() -> None:
    from movie_content_filter.v2.vlm_verifier import (
        _GENITALIA_LOWER_BODY_GUARD_RE,
        _GENITALIA_UPPER_BODY_FP_RE,
        _ZOOM_CLOTHED_TOP_FP_RE,
        _ZOOM_MALE_CHEST_FP_RE,
    )

    for phrase in (
        "A woman in ornate clothing with a visible bare breast.",
        "A woman in a leopard-print top with visible bare chest and nipples.",
        "A woman in a leopard-print jacket with a red top revealing bare breast",
        "A woman lies on the floor in a green top with her breasts exposed",
    ):
        assert _ZOOM_CLOTHED_TOP_FP_RE.search(phrase), f"Expected match on: {phrase}"

    assert _ZOOM_MALE_CHEST_FP_RE.search("A man with bare chest and visible nipples")
    assert not _ZOOM_MALE_CHEST_FP_RE.search("A woman with bare chest and visible nipples")

    for bad_gen in (
        "Bare male genitalia visible on the upper body of the man.",
        "Bare male genitalia visible on a muscular torso",
    ):
        assert _GENITALIA_UPPER_BODY_FP_RE.search(bad_gen)
        assert not _GENITALIA_LOWER_BODY_GUARD_RE.search(bad_gen)

    # Real lower-body genitalia must NOT be caught by upper-body guard
    real_gen = "Bare uncovered male genitalia visible between legs"
    assert not _GENITALIA_UPPER_BODY_FP_RE.search(real_gen)



