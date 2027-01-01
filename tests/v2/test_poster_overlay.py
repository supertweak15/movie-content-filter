"""Unit tests for SafeVision 2.0 Plex poster badge overlay."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from movie_content_filter.v2.poster_overlay import (
    badge_kind_for_flags,
    stamp_poster_badge,
)


def _make_poster_jpeg(size: tuple[int, int] = (600, 900), color: tuple[int, int, int] = (30, 40, 55)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_badge_kind_mapping() -> None:
    assert badge_kind_for_flags(has_profanity_muting=True, has_nudity_blur=True) == "BOTH"
    assert badge_kind_for_flags(has_profanity_muting=False, has_nudity_blur=True) == "BLUR"
    assert badge_kind_for_flags(has_profanity_muting=True, has_nudity_blur=False) == "MUTE"
    assert badge_kind_for_flags(has_profanity_muting=False, has_nudity_blur=False) is None


def test_stamp_poster_badge_modifies_top_left_and_preserves_size() -> None:
    raw = _make_poster_jpeg((600, 900))
    for mut, blr, expected_dom in (
        (True, False, "blue"),
        (False, True, "amber"),
        (True, True, "green"),
    ):
        out = stamp_poster_badge(raw, has_profanity_muting=mut, has_nudity_blur=blr)
        assert out != raw
        with Image.open(io.BytesIO(out)) as im:
            assert im.size == (600, 900)
            # Sample inside the top-left pill area (margin ~19px, pill height ~50px)
            r, g, b = im.getpixel((40, 35))
            if expected_dom == "blue":
                assert b > r and b > g
            elif expected_dom == "amber":
                assert r > b
            elif expected_dom == "green":
                assert g > r and g > b
            # Top-right corner (Plex watched checkmark area) remains untouched background
            tr_r, tr_g, tr_b = im.getpixel((575, 25))
            assert abs(tr_r - 30) <= 5 and abs(tr_g - 40) <= 5 and abs(tr_b - 55) <= 5


def test_stamp_poster_badge_noop_when_no_edits() -> None:
    raw = _make_poster_jpeg((400, 600))
    assert stamp_poster_badge(raw, has_profanity_muting=False, has_nudity_blur=False) == raw


def test_clean_title_for_plex_match_strips_noise_and_collapses_initials() -> None:
    from movie_content_filter.v2.library_deployer import clean_title_for_plex_match

    c1 = clean_title_for_plex_match("Wall Street REMASTERED [muted]")
    assert "Wall Street" in c1

    c2 = clean_title_for_plex_match("10,000 B C [muted]")
    assert "10,000 BC" in c2

    c3 = clean_title_for_plex_match("U S Marshals [muted]")
    assert "U.S. Marshals" in c3

