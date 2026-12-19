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


