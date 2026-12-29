"""Unit tests for audio-only re-mute & post-render profanity audit."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from movie_content_filter.v2.audio_remute import (
    audit_edited_audio_mutes,
    find_newly_discovered_mutes,
)


def test_find_newly_discovered_mutes_detects_only_uncovered() -> None:
    old = [(10.0, 10.6), (45.2, 45.8)]
    new = [(10.05, 10.58), (45.18, 45.82), (91.4, 92.0)]
    newly = find_newly_discovered_mutes(old, new)
    assert newly == [(91.4, 92.0)]


def test_find_newly_discovered_mutes_empty_when_all_covered() -> None:
    old = [(10.0, 10.6), (45.2, 45.8)]
    new = [(10.1, 10.5), (45.25, 45.75)]
    assert find_newly_discovered_mutes(old, new) == []


def test_audit_edited_audio_mutes_flags_loud_leaks() -> None:
    levels = {-120.0, -18.5}

    def _fake_rms(media_path: Path, s: float, e: float, **kwargs) -> float:
        return -18.5 if s > 50.0 else -95.0

    with patch("movie_content_filter.v2.audio_remute.measure_interval_rms_db", side_effect=_fake_rms):
        res = audit_edited_audio_mutes(
            Path("fake_edited.mkv"),
            [(10.0, 10.6, "fuck"), (60.0, 60.5, "motherfucker")],
            silence_db_threshold=-45.0,
        )
    assert res["checked_intervals"] == 2
    assert res["muted_ok"] == 1
    assert res["unmuted_leaks"] == 1
    assert res["leaks"][0]["word"] == "motherfucker"
    assert res["leaks"][0]["rms_db"] == -18.5
