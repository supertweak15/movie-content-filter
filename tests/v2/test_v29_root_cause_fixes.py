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



