"""Regression tests for v2.9 root-cause fixes (Devil's Advocate audit)."""

from __future__ import annotations

from movie_content_filter.v2.vlm_verifier import (
    _NON_NUDE_DESC_RE,
    _is_infant_or_child_reason,
    parse_vlm_json_response,
)


def test_infant_child_exclusion_blocks_baby_buttocks() -> None:
    raw = (
        '{"category": "exposed_female_buttocks", "confidence": 0.98, '
        '"reason": "The box contains the bare buttocks of a child, with no clothing covering the area."}'
    )
    verdict = parse_vlm_json_response(raw)
    assert verdict.exposed_female_buttocks is False
    assert verdict.is_exposed is False
    assert verdict.is_clothed_or_non_nude is True


def test_infant_child_reason_matcher() -> None:
    assert _is_infant_or_child_reason("bare buttocks of a baby")
    assert _is_infant_or_child_reason("child's bare chest visible")
    assert _is_infant_or_child_reason("toddler without diaper")
    assert not _is_infant_or_child_reason("adult woman bare breast exposed")


def test_non_nude_description_regex_catches_zoom8b_clothed_hallucinations() -> None:
    assert _NON_NUDE_DESC_RE.search("A woman in a tank top sitting on a couch")
    assert _NON_NUDE_DESC_RE.search("A woman in a black dress with bare shoulders and upper chest visible.")
    assert _NON_NUDE_DESC_RE.search("Two women in revealing black dresses with visible bare breasts")
    assert not _NON_NUDE_DESC_RE.search("Bare uncovered female breast in dark bedroom")


def test_verify_track_emits_infant_or_child_veto() -> None:
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import LlamaServerVlmVerifier, VlmFrameVerdict

    vlm = LlamaServerVlmVerifier()
    verdicts = iter([
        VlmFrameVerdict(
            exposed_female_breast=False,
            exposed_genitalia=False,
            is_shirtless_male=True,
            is_clothed_or_non_nude=False,
            confidence=0.90,
            reason="child's bare chest visible, no shirt",
        ),
        VlmFrameVerdict(
            exposed_female_breast=False,
            exposed_genitalia=False,
            is_shirtless_male=False,
            is_clothed_or_non_nude=True,
            confidence=0.82,
            reason="blurry upper chest",
        ),
    ])
    vlm.verify_frame = lambda *a, **kw: next(verdicts)  # type: ignore[method-assign]
    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    dec = vlm.verify_track([(dummy, [0, 0, 32, 32], 0.65), (dummy, [0, 0, 32, 32], 0.60)], min_veto_confidence=0.92)
    assert dec.vetoed is True
    assert dec.reason == "VLM_INFANT_OR_CHILD_VETO"


def test_clothed_contradiction_regex_blocks_4b_pants_but_keeps_real_bare_buttocks() -> None:
    from movie_content_filter.v2.vlm_verifier import _CLOTHED_CONTRADICTION_RE

    assert _CLOTHED_CONTRADICTION_RE.search("person wearing dark pants, with the buttocks area exposed")
    assert _CLOTHED_CONTRADICTION_RE.search("covered only by a garment that is not a bikini")
    assert not _CLOTHED_CONTRADICTION_RE.search("bare, uncovered adult female buttocks with no pants or clothing covering")
    assert not _CLOTHED_CONTRADICTION_RE.search("completely bare female buttocks, no underwear")


def test_shirtless_male_veto_never_vetoes_male_genitalia() -> None:
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import LlamaServerVlmVerifier, VlmFrameVerdict

    vlm = LlamaServerVlmVerifier()
    vlm.verify_frame = lambda *a, **kw: VlmFrameVerdict(  # type: ignore[method-assign]
        exposed_female_breast=False,
        exposed_genitalia=False,
        is_shirtless_male=True,
        is_clothed_or_non_nude=False,
        confidence=0.98,
        reason="bare male torso visible in both panels",
    )
    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    dec_gen = vlm.verify_track(
        [(dummy, [0, 0, 32, 32], 0.65), (dummy, [0, 0, 32, 32], 0.60)],
        det_class="MALE_GENITALIA_EXPOSED",
    )
    assert dec_gen.vetoed is False
    dec_nip = vlm.verify_track(
        [(dummy, [0, 0, 32, 32], 0.65), (dummy, [0, 0, 32, 32], 0.60)],
        det_class="NIPPLE_EXPOSED",
    )
    assert dec_nip.vetoed is True
    assert dec_nip.reason == "VLM_SHIRTLESS_MALE_VETO"



def _make_prune_db(tmp_path, rows: list[tuple]) -> tuple:
    import sqlite3

    db_path = tmp_path / "cache.db"
    con = sqlite3.connect(str(db_path))
    con.execute(
        "CREATE TABLE nudity_detections ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, frame_index INTEGER, timestamp_sec REAL, "
        "class_name TEXT, confidence REAL, x0 REAL, y0 REAL, x1 REAL, y1 REAL, track_id INTEGER, detector TEXT)"
    )
    con.execute(
        "CREATE TABLE frame_masks (run_id TEXT, frame_index INTEGER, timestamp_sec REAL, track_ids_csv TEXT)"
    )
    for r in rows:
        con.execute(
            "INSERT INTO nudity_detections "
            "(run_id, frame_index, timestamp_sec, class_name, confidence, x0, y0, x1, y1, track_id, detector) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            r,
        )
        con.execute(
            "INSERT INTO frame_masks (run_id, frame_index, timestamp_sec, track_ids_csv) VALUES (?, ?, ?, ?)",
            (r[0], r[1], r[2], str(r[9])),
        )
    con.commit()
    con.close()
    return db_path, tmp_path / "dummy.mkv"


def test_strong_intervals_excludes_uncertain_only_stage3_track(tmp_path) -> None:
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import (
        LlamaServerVlmVerifier,
        VlmFrameVerdict,
        post_stage3_vlm_prune,
    )

    run_id = "run_uncertain_shield"
    rows = []
    # Track 1 (100.0-101.4s): strong Stage 3 track (>=0.75, 8 dets) that VLM marks uncertain-only
    for i in range(8):
        rows.append((run_id, 1000 + i, 100.0 + i * 0.2, "NIPPLE_EXPOSED", 0.82, 10, 10, 50, 50, 1, "erax"))
    # Track 2 (108.0-108.4s, within ±16s of Track 1): clothed FP (max_conf=0.62 >= 0.50 so strong_intervals WOULD shield it)
    for i in range(3):
        rows.append((run_id, 1200 + i, 108.0 + i * 0.2, "NIPPLE_EXPOSED", 0.62, 20, 20, 60, 60, 2, "erax"))

    db_path, movie_path = _make_prune_db(tmp_path, rows)

    class _FakeReader:
        def grab(self, sec: float):
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            img[0, 0, 0] = int(round(sec)) % 255
            return img

        def close(self) -> None:
            pass

    vlm = LlamaServerVlmVerifier(parallel=1)
    vlm.is_available = lambda: True  # type: ignore[method-assign]

    def _fake_verify_frame(frame_bgr, box, *, det_class="NIPPLE_EXPOSED", conf=0.5):
        sec_tag = int(frame_bgr[0, 0, 0])
        if sec_tag < 105:
            # Uncertain-only on Track 1
            return VlmFrameVerdict(
                exposed_female_breast=True,
                exposed_genitalia=False,
                is_shirtless_male=False,
                is_clothed_or_non_nude=False,
                confidence=0.60,
                reason="too blurry",
                is_uncertain=True,
            )
        # Clothed non-nude on Track 2 (conf 0.93 < 0.95 and max_conf 0.62 >= 0.50)
        return VlmFrameVerdict(
            exposed_female_breast=False,
            exposed_genitalia=False,
            is_shirtless_male=False,
            is_clothed_or_non_nude=True,
            confidence=0.93,
            reason="clothed chest",
        )

    vlm.verify_frame = _fake_verify_frame  # type: ignore[method-assign]
    res = post_stage3_vlm_prune(
        movie_path=movie_path,
        cache_db=db_path,
        run_id=run_id,
        vlm=vlm,
        reader=_FakeReader(),
    )
    # Track 1 is uncertain-only -> NOT added to strong_intervals -> Track 2 MUST be vetoed!
    assert res["checked"] == 2
    assert res["vetoed"] == 1
    assert res["tracks"][0]["start_sec"] == 108.0


def test_strong_intervals_includes_strictly_exposed_plus_uncertain_stage3_track(tmp_path) -> None:
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import (
        LlamaServerVlmVerifier,
        VlmFrameVerdict,
        post_stage3_vlm_prune,
    )

    run_id = "run_strict_anchor"
    rows = []
    # Track 1 (100.0-101.4s): strong Stage 3 track (>=0.75, 8 dets) with 1x uncertain + 1x strictly_exposed=True
    for i in range(8):
        rows.append((run_id, 1000 + i, 100.0 + i * 0.2, "NIPPLE_EXPOSED", 0.82, 10, 10, 50, 50, 1, "erax"))
    # Track 2 (108.0-108.4s, within ±16s of Track 1): adjacent close-up (max_conf=0.62 >= 0.50)
    for i in range(3):
        rows.append((run_id, 1200 + i, 108.0 + i * 0.2, "NIPPLE_EXPOSED", 0.62, 20, 20, 60, 60, 2, "erax"))

    db_path, movie_path = _make_prune_db(tmp_path, rows)

    class _FakeReader:
        def grab(self, sec: float):
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            img[0, 0, 0] = int(round(sec)) % 255
            return img

        def close(self) -> None:
            pass

    vlm = LlamaServerVlmVerifier(parallel=1)
    vlm.is_available = lambda: True  # type: ignore[method-assign]
    t1_calls = {"n": 0}

    def _fake_verify_frame(frame_bgr, box, *, det_class="NIPPLE_EXPOSED", conf=0.5):
        sec_tag = int(frame_bgr[0, 0, 0])
        if sec_tag < 105:
            t1_calls["n"] += 1
            if t1_calls["n"] == 1:
                return VlmFrameVerdict(
                    exposed_female_breast=True,
                    exposed_genitalia=False,
                    is_shirtless_male=False,
                    is_clothed_or_non_nude=False,
                    confidence=0.55,
                    reason="dark blur",
                    is_uncertain=True,
                )
            return VlmFrameVerdict(
                exposed_female_breast=True,
                exposed_genitalia=False,
                is_shirtless_male=False,
                is_clothed_or_non_nude=False,
                confidence=0.94,
                reason="bare female breast",
                is_uncertain=False,
            )
        return VlmFrameVerdict(
            exposed_female_breast=False,
            exposed_genitalia=False,
            is_shirtless_male=False,
            is_clothed_or_non_nude=True,
            confidence=0.93,
            reason="clothed chest",
        )

    vlm.verify_frame = _fake_verify_frame  # type: ignore[method-assign]
    res = post_stage3_vlm_prune(
        movie_path=movie_path,
        cache_db=db_path,
        run_id=run_id,
        vlm=vlm,
        reader=_FakeReader(),
    )
    # Track 1 had 1x uncertain + 1x strictly_exposed=True -> included in strong_intervals -> Track 2 is guarded!
    assert t1_calls["n"] == 2
    assert res["checked"] == 2
    assert res["vetoed"] == 0


def test_verify_track_midpoint_tiebreaker_on_clothed_plus_uncertain_split() -> None:
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import LlamaServerVlmVerifier, VlmFrameVerdict

    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    s1 = (dummy, [0, 0, 32, 32], 0.65)
    s2 = (dummy, [0, 0, 32, 32], 0.60)
    s_mid = (dummy, [0, 0, 32, 32], 0.62)

    # Case 1: 1x non-nude (>=0.92) + 1x uncertain + 3rd midpoint non-nude (>=0.92), 0/3 strictly_exposed -> VETOED
    vlm = LlamaServerVlmVerifier()
    verdicts_pass = iter([
        VlmFrameVerdict(False, False, False, True, 0.94, reason="clothed jacket"),
        VlmFrameVerdict(True, False, False, False, 0.50, reason="motion blur", is_uncertain=True),
        VlmFrameVerdict(False, False, False, True, 0.93, reason="clothed shirt"),
    ])
    vlm.verify_frame = lambda *a, **kw: next(verdicts_pass)  # type: ignore[method-assign]
    dec = vlm.verify_track([s1, s2], min_veto_confidence=0.85, tiebreaker_sample=s_mid)
    assert dec.vetoed is True
    assert dec.reason == "VLM_CLOTHED_NONNUDE_VETO"
    assert len(dec.frame_verdicts) == 3

    # Case 2: 1x non-nude (0.91, triggers tie-breaker >=0.90 but <0.92) + 1x uncertain + 3rd midpoint 0.95 -> NOT vetoed (only 1/3 >= 0.92)
    verdicts_low_first = iter([
        VlmFrameVerdict(False, False, False, True, 0.91, reason="clothed"),
        VlmFrameVerdict(True, False, False, False, 0.50, reason="blur", is_uncertain=True),
        VlmFrameVerdict(False, False, False, True, 0.95, reason="clothed"),
    ])
    vlm.verify_frame = lambda *a, **kw: next(verdicts_low_first)  # type: ignore[method-assign]
    dec2 = vlm.verify_track([s1, s2], min_veto_confidence=0.85, tiebreaker_sample=s_mid)
    assert dec2.vetoed is False
    assert len(dec2.frame_verdicts) == 3

    # Case 3: 1x non-nude (0.95) + 1x uncertain + 3rd midpoint strictly_exposed=True -> NOT vetoed
    verdicts_exposed_mid = iter([
        VlmFrameVerdict(False, False, False, True, 0.95, reason="clothed"),
        VlmFrameVerdict(True, False, False, False, 0.50, reason="blur", is_uncertain=True),
        VlmFrameVerdict(True, False, False, False, 0.92, reason="bare female breast", is_uncertain=False),
    ])
    vlm.verify_frame = lambda *a, **kw: next(verdicts_exposed_mid)  # type: ignore[method-assign]
    dec3 = vlm.verify_track([s1, s2], min_veto_confidence=0.85, tiebreaker_sample=s_mid)
    assert dec3.vetoed is False
    assert dec3.reason == "VLM_CONFIRMED_OR_FAILOPEN"
    assert any(v.strictly_exposed for v in dec3.frame_verdicts)

    # Case 4: 1x non-nude (0.95) + 1x uncertain + 3rd midpoint uncertain -> NOT vetoed
    verdicts_uncertain_mid = iter([
        VlmFrameVerdict(False, False, False, True, 0.95, reason="clothed"),
        VlmFrameVerdict(True, False, False, False, 0.50, reason="blur", is_uncertain=True),
        VlmFrameVerdict(True, False, False, False, 0.55, reason="dark blur", is_uncertain=True),
    ])
    vlm.verify_frame = lambda *a, **kw: next(verdicts_uncertain_mid)  # type: ignore[method-assign]
    dec4 = vlm.verify_track([s1, s2], min_veto_confidence=0.85, tiebreaker_sample=s_mid)
    assert dec4.vetoed is False
    assert len(dec4.frame_verdicts) == 3


def test_clip_screen_recovery_blocks_closeup_buttocks_without_exposed_breast() -> None:
    """OpenCLIP TV-screen rescue must not fire on close-up buttocks when 640m sees BUTTOCKS_EXPOSED
    without FEMALE_BREAST_EXPOSED (prevents Wolf of Wall Street 00:02:21-27 giant full-face smears)."""
    from dataclasses import dataclass, field
    import numpy as np
    from movie_content_filter.v2.fp_filter import FPFilterConfig, recover_degraded_screen_detections

    @dataclass
    class _FakeScore:
        full_pos_prob: float = 0.99
        crop_pos_prob: float = 0.99
        tv_box: list[int] = field(default_factory=lambda: [30, 20, 130, 80])

    class _FakeClip:
        def verify_degraded_screen_nudity(self, frame):
            return _FakeScore()

    # Dark frame with illuminated center
    frames = [np.zeros((100, 160, 3), dtype=np.uint8) for _ in range(10)]
    for fr in frames:
        fr[20:80, 30:130] = 180

    cfg = FPFilterConfig(
        enable_clip_screen_recovery=True,
        clip_screen_min_confirmed_frames=1,
        clip_screen_sample_stride=1,
    )
    # 640m sees BUTTOCKS_EXPOSED >= 0.35 and NO FEMALE_BREAST_EXPOSED -> must be blocked
    dets_buttocks, _, _ = recover_degraded_screen_detections(
        frames=frames,
        erax_context_frames={i: 0.5 for i in range(10)},
        existing_detections=[],
        yolo26_context_by_frame={},
        clip_verifier=_FakeClip(),
        cfg=cfg,
        verifier_640m_fn=lambda fn: [("BUTTOCKS_EXPOSED", 0.72, [20, 30, 140, 95])],
    )
    assert dets_buttocks == []

    # 640m sees BOTH BUTTOCKS_EXPOSED and FEMALE_BREAST_EXPOSED >= 0.35 -> still allowed
    dets_both, _, _ = recover_degraded_screen_detections(
        frames=frames,
        erax_context_frames={i: 0.5 for i in range(10)},
        existing_detections=[],
        yolo26_context_by_frame={},
        clip_verifier=_FakeClip(),
        cfg=cfg,
        verifier_640m_fn=lambda fn: [
            ("BUTTOCKS_EXPOSED", 0.72, [20, 30, 140, 95]),
            ("FEMALE_BREAST_EXPOSED", 0.55, [40, 20, 80, 50]),
        ],
    )
    assert len(dets_both) > 0


def test_post_stage3_verify_and_blur_buttocks_uses_sam_nvof_masks(tmp_path: Path, monkeypatch) -> None:
    """When _sam_nvof_buttocks_masks_for_event returns tight SAM+NVOF masks, post_stage3_verify_and_blur_buttocks
    writes those exact propagated masks instead of static rectangles."""
    import sqlite3
    import numpy as np
    from movie_content_filter.v2 import vlm_verifier as vv
    from movie_content_filter.v2.vlm_verifier import VlmFrameVerdict, post_stage3_verify_and_blur_buttocks

    db = tmp_path / "cache.sqlite"
    con = sqlite3.connect(str(db))
    con.executescript(
        """
        CREATE TABLE movies (source_fingerprint TEXT PRIMARY KEY, duration_seconds REAL, fps_num INT, fps_den INT, width INT, height INT);
        CREATE TABLE analysis_runs (run_id TEXT PRIMARY KEY, source_fingerprint TEXT);
        CREATE TABLE nudity_detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, frame_index INT, timestamp_sec REAL,
            detector TEXT, class_name TEXT, confidence REAL, x0 REAL, y0 REAL, x1 REAL, y1 REAL, track_id INT, is_keyframe INT
        );
        CREATE TABLE frame_masks (
            run_id TEXT, frame_index INT, pts_ms INT, timestamp_sec REAL, mask_width INT, mask_height INT,
            mask_encoding TEXT, mask_zlib_bits BLOB, union_x0 INT, union_y0 INT, union_x1 INT, union_y1 INT,
            blur_kernel INT, safety_dilation INT, feather INT, track_ids_csv TEXT, PRIMARY KEY (run_id, frame_index)
        );
        INSERT INTO movies VALUES ('fp1', 60.0, 24, 1, 1920, 800);
        INSERT INTO analysis_runs VALUES ('r1', 'fp1');
        """
    )
    con.commit()
    con.close()

    class _FakeVlm:
        parallel = 1
        def is_available(self): return True
        def verify_frame(self, *a, **kw):
            return VlmFrameVerdict(True, False, False, False, 0.95, reason="bare female buttocks", exposed_female_buttocks=True)

    class _FakeReader:
        def grab(self, ts):
            return np.zeros((100, 160, 3), dtype=np.uint8)

    fake_mask = np.zeros((160, 384), dtype=np.bool_)
    fake_mask[100:155, 100:280] = True
    monkeypatch.setattr(
        vv,
        "_sam_nvof_buttocks_masks_for_event",
        lambda **kw: {fi: fake_mask for fi in range(40, 90)},
    )

    res = post_stage3_verify_and_blur_buttocks(
        movie_path=tmp_path / "dummy.mp4",
        cache_db=db,
        run_id="r1",
        buttocks_hits=[{"timestamp_sec": 2.0, "conf": 0.70, "box": [300.0, 350.0, 1500.0, 790.0]}],
        vlm=_FakeVlm(),
        reader=_FakeReader(),
        use_sam_nvof=True,
    )
    assert res["confirmed"] == 1
    assert res["frames_added"] == 50
    con = sqlite3.connect(str(db))
    f_indices = [r[0] for r in con.execute("SELECT frame_index FROM frame_masks ORDER BY frame_index").fetchall()]
    con.close()
    assert f_indices == list(range(40, 90))


def test_swimwear_contradiction_guard_rejects_bikinis_preserves_topless_and_pasties() -> None:
    """Swimwear contradiction guard rejects clothed bikinis/swimsuits while preserving
    topless-in-bikini-bottoms and bare breasts with pasties/tassels (zero TP loss)."""
    from movie_content_filter.v2.vlm_verifier import parse_vlm_json_response

    # Clothed bikini FP -> flipped to clothed_or_non_nude
    v_bikini = parse_vlm_json_response(
        '{"category": "exposed_female_breast", "confidence": 0.90, "reason": "woman wearing a teal bikini top at pool"}'
    )
    assert v_bikini.is_clothed_or_non_nude is True
    assert v_bikini.is_exposed is False

    # Swimsuit bottom FP -> flipped to clothed_or_non_nude
    v_swim = parse_vlm_json_response(
        '{"category": "exposed_genitalia", "confidence": 0.88, "reason": "woman in pink swimsuit bottom"}'
    )
    assert v_swim.is_clothed_or_non_nude is True
    assert v_swim.is_exposed is False

    # Topless woman wearing bikini bottoms -> MUST STAY EXPOSED (zero TP loss!)
    v_topless = parse_vlm_json_response(
        '{"category": "exposed_female_breast", "confidence": 0.95, "reason": "topless woman wearing bikini bottoms with bare breasts"}'
    )
    assert v_topless.exposed_female_breast is True
    assert v_topless.is_clothed_or_non_nude is False

    # Bare breasts with tassels/pasties (Wolf 00:39:00) -> MUST STAY EXPOSED!
    v_tassels = parse_vlm_json_response(
        '{"category": "exposed_female_breast", "confidence": 0.92, "reason": "bare breasts with nipple tassels and bikini bottoms"}'
    )
    assert v_tassels.exposed_female_breast is True
    assert v_tassels.is_clothed_or_non_nude is False

    # Close-up ear / fingers lookalikes (Dolores Claiborne 01:12:08, 01:24:48) -> clothed_or_non_nude
    v_ear = parse_vlm_json_response(
        '{"category": "exposed_female_breast", "confidence": 0.85, "reason": "blurry close-up of a person ear and hair"}'
    )
    assert v_ear.is_clothed_or_non_nude is True
    assert v_ear.is_exposed is False

    v_fingers = parse_vlm_json_response(
        '{"category": "exposed_genitalia", "confidence": 0.85, "reason": "close-up fingers and thumb holding a locket"}'
    )
    assert v_fingers.is_clothed_or_non_nude is True
    assert v_fingers.is_exposed is False


def test_v29_worker_run_phase2_smoke_catches_name_errors(tmp_path: Path, monkeypatch) -> None:
    """Smoke-test _run_phase2 end-to-end with mocked VLM/reader so undefined variables
    (like the bscan NameError in 0c0e21f) fail pytest immediately before production."""
    import argparse
    import json
    from movie_content_filter.v2 import v29_post_stage3_worker as wkr
    from movie_content_filter.v2 import vlm_verifier as vv

    qual_dir = tmp_path / "qual"
    qual_dir.mkdir()
    db = tmp_path / "cache.sqlite"
    db.write_bytes(b"")
    movie = tmp_path / "movie.mp4"
    movie.write_bytes(b"")
    (qual_dir / "v29_phase1_state.json").write_text(
        json.dumps(
            {
                "skipped": False,
                "sqlite_cache_path": str(db),
                "sqlite_cache_run_id": "r1",
                "cand_windows": [[0.0, 10.0]],
                "bscan": {"buttocks_hits": [], "buttocks_ts": [], "macro_breast_ts": [4966.0]},
                "rcb": {"candidates": []},
                "stage1_3_sec": 1.0,
                "phase1_total_sec": 1.5,
            }
        ),
        encoding="utf-8",
    )

    class _DummyCtx:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    captured: dict = {}
    monkeypatch.setattr(vv, "_ReusedAvFrameReader", _DummyCtx)
    monkeypatch.setattr(vv, "LlamaServerVlmVerifier", _DummyCtx)
    monkeypatch.setattr(vv, "_resolve_post_stage3_vlm_paths", lambda prefer_8b=True: (tmp_path / ("8b.gguf" if prefer_8b else "4b.gguf"), tmp_path / ("8b.mmproj" if prefer_8b else "4b.mmproj")))
    for fn in ("8b.gguf", "8b.mmproj", "4b.gguf", "4b.mmproj"):
        (tmp_path / fn).write_bytes(b"x")
    monkeypatch.setattr(vv, "post_stage3_verify_and_blur_buttocks", lambda **kw: {"confirmed": 0, "events_checked": 0, "confirmed_ts": [], "frames_added": 0})
    monkeypatch.setattr(vv, "post_stage3_buttocks_triggered_vlm_ground", lambda **kw: {"vlm_hits": 0, "frames_added": 0})
    monkeypatch.setattr(vv, "post_stage3_verify_genitalia_candidates", lambda **kw: {"confirmed": 0, "checked": 0, "frames_added": 0})
    monkeypatch.setattr(vv, "post_stage3_vlm_prune", lambda **kw: {"vetoed": 0, "checked": 0, "tracks": []})
    def _fake_trec(**kw):
        captured["extra_seed_timestamps"] = list(kw.get("extra_seed_timestamps") or [])
        return {"hits": 0, "frames_added": 0}
    monkeypatch.setattr(vv, "post_stage3_targeted_vlm_recovery", _fake_trec)

    rc = wkr._run_phase2(argparse.Namespace(movie=str(movie), qual_dir=str(qual_dir)))
    assert rc == 0
    assert captured["extra_seed_timestamps"] == [4966.0]


def test_vlm_prune_deletes_overlapping_vetoed_tails_and_weak_singleton_uncertain(tmp_path: Path) -> None:
    """Verify (1) overlapping NVOF tails across two VLM-vetoed tracks (e.g. Dying Young T55+T56)
    are removed using union of all_vetoed_tids while un-vetoed tracks survive, and (2) isolated
    weak singletons (det_count==1, max_conf<0.35) with uncertain VLM verdict are vetoed while
    stronger singletons (>=0.35) or exposed frames are preserved."""
    import sqlite3
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import (
        VlmFrameVerdict,
        VlmTrackDecision,
        post_stage3_vlm_prune,
    )

    db = tmp_path / "cache.sqlite"
    con = sqlite3.connect(str(db))
    con.execute(
        "CREATE TABLE nudity_detections (id INTEGER PRIMARY KEY, run_id TEXT, frame_index INTEGER, "
        "timestamp_sec REAL, class_name TEXT, confidence REAL, x0 REAL, y0 REAL, x1 REAL, y1 REAL, "
        "track_id INTEGER, detector TEXT)"
    )
    con.execute(
        "CREATE TABLE frame_masks (run_id TEXT, frame_index INTEGER, timestamp_sec REAL, track_ids_csv TEXT)"
    )
    # Two adjacent FP tracks (T55 @ 100s, T56 @ 104s) whose tails overlap at 102s ('55,56')
    # Plus an un-vetoed TP track (T99 @ 105s) overlapping T56 at 104.5s ('56,99')
    # Plus an isolated weak singleton FP (T95 @ 200s, conf=0.266) -> uncertain VLM -> MUST BE VETOED
    # Plus an isolated stronger singleton TP (T96 @ 300s, conf=0.401) -> uncertain VLM -> MUST SURVIVE
    dets = [
        (1, "r1", 2400, 100.0, "NIPPLE_EXPOSED", 0.49, 10, 10, 50, 50, 55, "c4_fp_filtered"),
        (2, "r1", 2496, 104.0, "NIPPLE_EXPOSED", 0.55, 10, 10, 50, 50, 56, "c4_fp_filtered"),
        (3, "r1", 2640, 110.0, "NIPPLE_EXPOSED", 0.85, 10, 10, 50, 50, 99, "c4_fp_filtered"),
        (4, "r1", 4800, 200.0, "NIPPLE_EXPOSED", 0.266, 10, 10, 50, 50, 95, "c4_fp_filtered"),
        (5, "r1", 7200, 300.0, "NIPPLE_EXPOSED", 0.401, 10, 10, 50, 50, 96, "c4_fp_filtered"),
    ]
    con.executemany("INSERT INTO nudity_detections VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", dets)
    masks = [
        ("r1", 2400, 100.0, "55"),
        ("r1", 2448, 102.0, "55,56"),   # Overlap of two vetoed tracks -> MUST BE DELETED
        ("r1", 2496, 104.0, "56"),
        ("r1", 2568, 107.0, "56,99"),   # Shares with un-vetoed T99 -> MUST SURVIVE
        ("r1", 2640, 110.0, "99"),
        ("r1", 4800, 200.0, "95"),      # Weak singleton uncertain -> MUST BE DELETED
        ("r1", 7200, 300.0, "96"),      # Stronger singleton uncertain -> MUST SURVIVE
    ]
    con.executemany("INSERT INTO frame_masks VALUES (?,?,?,?)", masks)
    con.commit()
    con.close()

    class _FakeVlm:
        parallel = 1
        def is_available(self): return True
        def verify_track(self, samples, *, det_class="NIPPLE_EXPOSED", min_veto_confidence=0.85, tiebreaker_sample=None):
            conf = float(samples[0][2])
            if conf in (0.49, 0.55):
                return VlmTrackDecision(
                    True, "VLM_CLOTHED_NONNUDE_VETO",
                    (VlmFrameVerdict(False, True, False, False, 0.98, reason="clothed fabric"),),
                )
            if conf == 0.85:
                return VlmTrackDecision(
                    False, "VLM_CONFIRMED_OR_FAILOPEN",
                    (VlmFrameVerdict(True, False, False, False, 0.95, reason="exposed bare breast"),),
                )
            # Singletons (0.266 and 0.401): VLM returns uncertain
            return VlmTrackDecision(
                False, "VLM_UNCERTAIN_FAILOPEN",
                (VlmFrameVerdict(False, False, False, True, 0.60, reason="blurry unclear"),),
            )

    class _FakeReader:
        def grab(self, ts):
            return np.full((64, 64, 3), 120, dtype=np.uint8)

    res = post_stage3_vlm_prune(
        movie_path=tmp_path / "dummy.mp4",
        cache_db=db,
        run_id="r1",
        vlm=_FakeVlm(),
        reader=_FakeReader(),
    )
    assert res["vetoed"] == 3  # T55, T56, and weak singleton T95
    con = sqlite3.connect(str(db))
    remaining_frames = [r[0] for r in con.execute("SELECT frame_index FROM frame_masks ORDER BY frame_index").fetchall()]
    con.close()
    assert remaining_frames == [2568, 2640, 7200]


def test_group_rcb_hits_spatial_splits_distant_window_fp_from_genitalia_tp() -> None:
    """Spatially distant R_CB8x hits within <=2.0s (e.g. left shower window FP at x=231, conf=0.919
    vs right male genitalia TP at x=1093, conf=0.917) must stay separate candidates so 4B/8B VLM
    cannot reject the TP by sampling only the higher-conf window FP."""
    from movie_content_filter.v2.vlm_verifier import _group_rcb_hits_spatial

    raw_hits = [
        {"timestamp_sec": 1362.36, "conf": 0.919, "box": [231.8, 388.3, 404.9, 662.5]},
        {"timestamp_sec": 1362.86, "conf": 0.917, "box": [1092.9, 416.4, 1260.6, 737.9]},
        {"timestamp_sec": 1363.36, "conf": 0.773, "box": [124.2, 545.8, 271.8, 884.1]},
        {"timestamp_sec": 1363.86, "conf": 0.890, "box": [1100.0, 420.0, 1255.0, 730.0]},
    ]
    cands = _group_rcb_hits_spatial(raw_hits, vid_w=1920, vid_h=1080, max_gap_sec=2.0)
    assert len(cands) == 2
    left_cand = [c for c in cands if c["hits"][0]["box"][0] < 500.0][0]
    right_cand = [c for c in cands if c["hits"][0]["box"][0] > 900.0][0]
    assert len(left_cand["hits"]) == 2
    assert len(right_cand["hits"]) == 2
    assert right_cand["start_sec"] == 1362.86
    assert right_cand["end_sec"] == 1363.86


def test_verify_track_nipple_exposed_crop_recheck_blocks_male_chest_keeps_female_breast() -> None:
    """When verifying a NIPPLE_EXPOSED box and full-frame VLM returns exposed_genitalia (without
    exposed_female_breast), verify_track must re-check a tight crop around the box:
      - Shirtless male chest in a shower -> VLM_SHIRTLESS_MALE_VETO (vetoed=True)
      - Full-frontal naked woman -> VLM_CONFIRMED_OR_FAILOPEN (vetoed=False, 0 TP loss)"""
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import LlamaServerVlmVerifier, VlmFrameVerdict

    full_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    chest_box = [1108.0, 114.0, 1336.0, 364.0]

    # Case 1: Bearded naked man in shower -> full frame sees penis below, tight crop sees shirtless male chest
    vlm_male = LlamaServerVlmVerifier()
    seen_shapes_male: list[tuple[int, int]] = []

    def _fake_male(frame_bgr, box, *, det_class="NIPPLE_EXPOSED", conf=0.5):
        seen_shapes_male.append(frame_bgr.shape[:2])
        if frame_bgr.shape[:2] == (1080, 1920):
            return VlmFrameVerdict(False, True, False, False, 0.96, reason="exposed male genitalia")
        return VlmFrameVerdict(False, False, True, False, 0.97, reason="shirtless bearded male chest")

    vlm_male.verify_frame = _fake_male  # type: ignore[method-assign]
    dec_male = vlm_male.verify_track([(full_frame, chest_box, 0.89)], det_class="NIPPLE_EXPOSED", min_veto_confidence=0.92)
    assert dec_male.vetoed is True
    assert dec_male.reason == "VLM_SHIRTLESS_MALE_VETO"
    assert len(seen_shapes_male) == 2
    assert seen_shapes_male[1][0] < 1080 and seen_shapes_male[1][1] < 1920

    # Case 2: Fully naked woman -> full frame returns exposed_genitalia, tight crop confirms exposed_female_breast
    vlm_female = LlamaServerVlmVerifier()

    def _fake_female(frame_bgr, box, *, det_class="NIPPLE_EXPOSED", conf=0.5):
        if frame_bgr.shape[:2] == (1080, 1920):
            return VlmFrameVerdict(False, True, False, False, 0.96, reason="exposed genitalia")
        return VlmFrameVerdict(True, False, False, False, 0.95, reason="bare female breast")

    vlm_female.verify_frame = _fake_female  # type: ignore[method-assign]
    dec_female = vlm_female.verify_track([(full_frame, chest_box, 0.89)], det_class="NIPPLE_EXPOSED", min_veto_confidence=0.92)
    assert dec_female.vetoed is False
    assert dec_female.reason == "VLM_CONFIRMED_OR_FAILOPEN"


def test_parse_vlm_json_response_blocks_loincloth_and_waistband_buttocks_fps() -> None:
    from movie_content_filter.v2.vlm_verifier import parse_vlm_json_response

    v1 = parse_vlm_json_response(
        '{"category": "exposed_female_buttocks", "confidence": 0.98, '
        '"reason": "bare adult female buttocks with minimal clothed waistband"}'
    )
    assert v1.exposed_female_buttocks is False
    assert v1.is_clothed_or_non_nude is True

    v2 = parse_vlm_json_response(
        '{"category": "exposed_female_buttocks", "confidence": 0.98, '
        '"reason": "bare adult female buttocks with minimal cloth tied around waist"}'
    )
    assert v2.exposed_female_buttocks is False
    assert v2.is_clothed_or_non_nude is True

    # Real fully bare buttocks (no loincloth/waistband) remains strictly_exposed
    v3 = parse_vlm_json_response(
        '{"category": "exposed_female_buttocks", "confidence": 0.98, '
        '"reason": "completely bare adult female buttocks with no clothing"}'
    )
    assert v3.exposed_female_buttocks is True
    assert v3.strictly_exposed is True


def test_verify_track_full_person_gender_check_vetoes_long_haired_male_keeps_female() -> None:
    """When 336px verify_frame misreads a shirtless male pectoral as exposed_female_breast,
    the 768px full-person gender check (>=0.94 male) overrides it to VLM_SHIRTLESS_MALE_VETO,
    while female or uncertain gender responses keep the female breast TP (0 TP loss)."""
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import LlamaServerVlmVerifier, VlmFrameVerdict

    fr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    box = [800.0, 350.0, 960.0, 500.0]

    # Case 1: Long-haired shirtless Mayan warrior -> 336px says female breast, 768px full-person says male 0.97 -> VETOED
    vlm_m = LlamaServerVlmVerifier(base_url="http://127.0.0.1:1")
    vlm_m.verify_frame = lambda *a, **kw: VlmFrameVerdict(True, False, False, False, 0.98, reason="bare female breast")  # type: ignore[method-assign]
    vlm_m.verify_person_sex_for_chest = lambda *a, **kw: {"person_sex": "male", "confidence": 0.97, "reason": "muscular male warrior with long hair", "elapsed_ms": 10.0}  # type: ignore[method-assign]
    dec_m = vlm_m.verify_track([(fr, box, 0.85), (fr, box, 0.80)], det_class="NIPPLE_EXPOSED", min_veto_confidence=0.92)
    assert dec_m.vetoed is True
    assert dec_m.reason == "VLM_SHIRTLESS_MALE_VETO"

    # Case 2: Real bare-breasted woman -> 768px full-person says female -> KEPT
    vlm_f = LlamaServerVlmVerifier(base_url="http://127.0.0.1:1")
    vlm_f.verify_frame = lambda *a, **kw: VlmFrameVerdict(True, False, False, False, 0.98, reason="bare female breast")  # type: ignore[method-assign]
    vlm_f.verify_person_sex_for_chest = lambda *a, **kw: {"person_sex": "female", "confidence": 0.96, "reason": "adult woman", "elapsed_ms": 10.0}  # type: ignore[method-assign]
    dec_f = vlm_f.verify_track([(fr, box, 0.85), (fr, box, 0.80)], det_class="NIPPLE_EXPOSED", min_veto_confidence=0.92)
    assert dec_f.vetoed is False
    assert dec_f.reason == "VLM_CONFIRMED_OR_FAILOPEN"

    # Case 3: Ambiguous/headless close-up -> 768px returns uncertain -> KEPT (fail-open, 0 TP loss)
    vlm_u = LlamaServerVlmVerifier(base_url="http://127.0.0.1:1")
    vlm_u.verify_frame = lambda *a, **kw: VlmFrameVerdict(True, False, False, False, 0.95, reason="bare female breast")  # type: ignore[method-assign]
    vlm_u.verify_person_sex_for_chest = lambda *a, **kw: {"person_sex": "uncertain", "confidence": 0.60, "reason": "face not visible", "elapsed_ms": 10.0}  # type: ignore[method-assign]
    dec_u = vlm_u.verify_track([(fr, box, 0.85)], det_class="NIPPLE_EXPOSED", min_veto_confidence=0.92)
    assert dec_u.vetoed is False
    assert dec_u.reason == "VLM_CONFIRMED_OR_FAILOPEN"

    # Case 4: 336px tight-crop returns is_uncertain=True on a shirtless man, 768px full-person confirms male 0.92 -> VETOED
    vlm_um = LlamaServerVlmVerifier(base_url="http://127.0.0.1:1")
    vlm_um.verify_frame = lambda *a, **kw: VlmFrameVerdict(False, False, False, False, 0.55, reason="unclear chest crop", is_uncertain=True)  # type: ignore[method-assign]
    vlm_um.verify_person_sex_for_chest = lambda *a, **kw: {"person_sex": "male", "confidence": 0.92, "reason": "adult male with short hair", "elapsed_ms": 10.0}  # type: ignore[method-assign]
    dec_um = vlm_um.verify_track([(fr, box, 0.70)], det_class="NIPPLE_EXPOSED", min_veto_confidence=0.92)
    assert dec_um.vetoed is True
    assert dec_um.reason == "VLM_SHIRTLESS_MALE_VETO"


def test_rcb8x_verify_local_crop_fallback_and_same_room_shot_cut(tmp_path: Path) -> None:
    """Verify two Baywatch morgue fixes in post_stage3_verify_genitalia_candidates:
    1. When full-frame ground_genitalia_frame misses a small bottom-edge R_CB8x hit,
       the padded local zoomed crop fallback confirms it and maps coordinates back.
    2. Same-room camera cuts (identical HSV color histogram, different spatial layout)
       stop forward/backward extension cleanly without bleeding across the cut."""
    import sqlite3
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import post_stage3_verify_genitalia_candidates

    db = tmp_path / "cache.sqlite"
    con = sqlite3.connect(str(db))
    con.executescript(
        """
        CREATE TABLE movies (source_fingerprint TEXT PRIMARY KEY, duration_seconds REAL, fps_num INT, fps_den INT, width INT, height INT);
        CREATE TABLE analysis_runs (run_id TEXT PRIMARY KEY, source_fingerprint TEXT);
        CREATE TABLE nudity_detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, frame_index INT, timestamp_sec REAL,
            detector TEXT, class_name TEXT, confidence REAL, x0 REAL, y0 REAL, x1 REAL, y1 REAL, track_id INT, is_keyframe INT
        );
        CREATE TABLE frame_masks (
            run_id TEXT, frame_index INT, pts_ms INT, timestamp_sec REAL, mask_width INT, mask_height INT,
            mask_encoding TEXT, mask_zlib_bits BLOB, union_x0 INT, union_y0 INT, union_x1 INT, union_y1 INT,
            blur_kernel INT, safety_dilation INT, feather INT, track_ids_csv TEXT, PRIMARY KEY (run_id, frame_index)
        );
        INSERT INTO movies VALUES ('fp1', 30.0, 24, 1, 1920, 800);
        INSERT INTO analysis_runs VALUES ('r1', 'fp1');
        """
    )
    con.commit()
    con.close()

    # Shot A (t < 10.5s): bright left half, dark right half
    shot_a = np.zeros((800, 1920, 3), dtype=np.uint8)
    shot_a[:, :960] = 220
    shot_a[:, 960:] = 30
    # Shot B (t >= 10.5s): IDENTICAL global HSV histogram (50% 220, 50% 30), flipped layout!
    shot_b = np.zeros((800, 1920, 3), dtype=np.uint8)
    shot_b[:, :960] = 30
    shot_b[:, 960:] = 220

    class _FakeReader:
        def grab(self, ts: float):
            return shot_a if ts < 10.5 else shot_b

    seen_dims: list[tuple[int, int]] = []

    class _FakeVlm:
        parallel = 1
        def is_available(self): return True
        def ground_genitalia_frame(self, frame_bgr, *, max_dim=768):
            h, w = frame_bgr.shape[:2]
            seen_dims.append((w, h))
            # Full frame (1920x800) misses the small bottom-edge penis; zoomed crop catches it!
            if w == 1920 and h == 800:
                return {"boxes": [], "description": "no genitalia visible at full frame"}
            # Return box centered inside the crop corresponding to ~[620, 650, 740, 710]
            return {
                "boxes": [{"norm_class": "MALE_GENITALIA_EXPOSED", "box": [240.0, 180.0, 360.0, 240.0]}],
                "description": "bare male genitalia in zoomed crop",
            }

    res = post_stage3_verify_genitalia_candidates(
        movie_path=tmp_path / "dummy.mp4",
        cache_db=db,
        run_id="r1",
        candidates=[
            {
                "start_sec": 10.0,
                "end_sec": 10.0,
                "hits": [{"timestamp_sec": 10.0, "conf": 0.91, "box": [620.0, 650.0, 740.0, 710.0]}],
            }
        ],
        vlm=_FakeVlm(),
        reader=_FakeReader(),
    )
    assert res["confirmed"] == 1
    assert len(seen_dims) == 2
    assert seen_dims[0] == (1920, 800)
    assert seen_dims[1][0] < 1920 and seen_dims[1][1] < 800

    con = sqlite3.connect(str(db))
    max_ts = con.execute("SELECT MAX(timestamp_sec) FROM frame_masks").fetchone()[0]
    con.close()
    # Must stop cleanly at the 10.5s same-room camera cut (never bleed to 12.5s!)
    assert max_ts <= 10.55


def test_gore_severed_and_animal_nonhuman_regex_guards() -> None:
    from movie_content_filter.v2.vlm_verifier import (
        _ANIMAL_NONHUMAN_RE,
        _RCB_GORE_CLOTHED_FP_RE,
    )

    assert _RCB_GORE_CLOTHED_FP_RE.search("A bloody, severed male genitalia is being held and examined.")
    assert _RCB_GORE_CLOTHED_FP_RE.search("Woman holding raw liver in kitchen")
    assert _ANIMAL_NONHUMAN_RE.search("visible horse's bare back and tail, no human nudity")
    assert not _ANIMAL_NONHUMAN_RE.search("bare adult female buttocks visible, no clothing covering")


def test_weak_isolated_nipple_and_fgen_uncertain_veto_preserves_multiframe_anus(tmp_path) -> None:
    import numpy as np
    from movie_content_filter.v2.vlm_verifier import (
        LlamaServerVlmVerifier,
        VlmFrameVerdict,
        post_stage3_vlm_prune,
    )

    run_id = "run_weak_iso"
    rows = []
    # Track 1: Rush camera-style NIPPLE_EXPOSED (6 dets, max_conf=0.412) -> MUST veto when VLM is uncertain
    for i in range(6):
        rows.append((run_id, 100 + i, 100.0 + i * 0.3, "NIPPLE_EXPOSED", 0.412, 10, 10, 50, 50, 1, "c4_fp_filtered"))
    # Track 2: Pulp Fiction 01:24:05-style FEMALE_GENITALIA_EXPOSED (4 dets, max_conf=0.455) -> MUST veto
    for i in range(4):
        rows.append((run_id, 500 + i, 500.0 + i * 0.3, "FEMALE_GENITALIA_EXPOSED", 0.455, 10, 10, 50, 50, 2, "c4_fp_filtered"))
    # Track 3: Deadpool 2 01:45:19-style ANUS_EXPOSED (5 dets, max_conf=0.274) -> MUST survive!
    for i in range(5):
        rows.append((run_id, 900 + i, 900.0 + i * 0.3, "ANUS_EXPOSED", 0.274, 10, 10, 50, 50, 3, "c4_fp_filtered"))

    db_path, movie_path = _make_prune_db(tmp_path, rows)

    class _FakeReader:
        def grab(self, sec: float):
            return np.full((64, 64, 3), 100, dtype=np.uint8)

        def close(self) -> None:
            pass

    vlm = LlamaServerVlmVerifier(parallel=1)
    vlm.is_available = lambda: True  # type: ignore[method-assign]
    vlm.verify_frame = lambda *a, **kw: VlmFrameVerdict(  # type: ignore[method-assign]
        exposed_female_breast=False,
        exposed_genitalia=False,
        is_shirtless_male=False,
        is_clothed_or_non_nude=False,
        confidence=0.60,
        reason="unclear object",
        is_uncertain=True,
    )

    res = post_stage3_vlm_prune(
        movie_path=movie_path,
        cache_db=db_path,
        run_id=run_id,
        vlm=vlm,
        reader=_FakeReader(),
    )
    assert res["checked"] == 3
    assert res["vetoed"] == 2
    vetoed_starts = {t["start_sec"] for t in res["tracks"]}
    assert vetoed_starts == {100.0, 500.0}












