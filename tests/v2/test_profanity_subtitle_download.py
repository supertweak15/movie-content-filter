"""Unit tests for automatic English subtitle download & cue extraction in profanity_analyze_worker."""

from __future__ import annotations

from pathlib import Path

from movie_content_filter.v2 import profanity_analyze_worker as paw


def test_extract_srt_fword_cues_uses_sidecar_and_strips_html(tmp_path: Path) -> None:
    movie = tmp_path / "Roofman.2025.mp4"
    movie.write_bytes(b"")
    srt = tmp_path / "Roofman.2025.en.srt"
    srt.write_text(
        "1\n00:26:20,454 --> 00:26:21,663\nHello?\n\n"
        "2\n00:26:33,926 --> 00:26:35,803\n<i>God, you sound fucking crazy.</i>\n\n",
        encoding="utf-8",
    )
    cues = paw._extract_srt_fword_cues(movie, auto_download=False)
    assert len(cues) == 1
    s, e, txt = cues[0]
    assert abs(s - 1593.926) < 0.01
    assert abs(e - 1595.803) < 0.01
    assert txt == "God, you sound fucking crazy."


def test_extract_srt_fword_cues_falls_back_to_auto_download(tmp_path: Path, monkeypatch) -> None:
    movie = tmp_path / "NoSubs.2025.mp4"
    movie.write_bytes(b"")
    cache_dir = tmp_path / "01-profanity"

    called = {"n": 0}

    def fake_dl(mp: Path, cache_dir: Path | None = None) -> str:
        called["n"] += 1
        return "1\n00:01:10,000 --> 00:01:12,000\nWhat the fuck is this?\n"

    monkeypatch.setattr(paw, "_download_english_srt_subliminal", fake_dl)
    cues = paw._extract_srt_fword_cues(movie, cache_dir=cache_dir, auto_download=True)
    assert called["n"] == 1
    assert len(cues) == 1
    assert "fuck" in cues[0][2].lower()


def test_download_english_srt_respects_disable_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SAFEVISION_AUTO_DOWNLOAD_SUBS", "0")
    movie = tmp_path / "Off.2025.mp4"
    movie.write_bytes(b"")
    assert paw._download_english_srt_subliminal(movie) == ""
