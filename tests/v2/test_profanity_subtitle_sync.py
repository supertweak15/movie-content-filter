"""Unit tests for automatic SRT-to-audio RANSAC sync and synced word-slot fallback."""

from __future__ import annotations

from dataclasses import dataclass

from movie_content_filter.v2.profanity_analyze_worker import (
    _align_fword_from_synced_cue,
    _estimate_srt_to_audio_transform,
)


@dataclass
class _FakeWord:
    word: str
    start: float
    end: float


@dataclass
class _FakeSeg:
    words: list[_FakeWord]


def test_estimate_srt_to_audio_transform_recovers_constant_offset() -> None:
    # Simulate No Way Out (-31.5s studio intro shift) + outlier noise lines
    lines = [
        (120.0, 123.0, "Admiral Brice wants to see Commander Farrell immediately"),
        (340.0, 343.0, "The Pentagon basement computer room is completely sealed"),
        (680.0, 683.0, "Susan Atwell was photographed in Georgetown last night"),
        (1050.0, 1053.0, "Secretary David Brice denied knowing the victim personally"),
        (1420.0, 1423.0, "Scott Pritchard ordered the security sweep downstairs"),
        (2100.0, 2103.0, "The Polaroid negative is still developing on the screen"),
        (3200.0, 3203.0, "Yuri is a Soviet sleeper agent inside Defense"),
    ]
    srt_cues = [(s, e, txt) for s, e, txt in lines] + [(500.0, 502.0, "completely unrelated subtitle line")]
    whisper_segs = [(s - 31.5, e - 31.5, txt) for s, e, txt in lines] + [(900.0, 902.0, "random background chatter")]

    a, b, inliers = _estimate_srt_to_audio_transform(srt_cues, whisper_segs)
    assert inliers == len(lines)
    assert abs(a - 1.0) < 0.002
    assert abs(b - (-31.5)) < 0.5


def test_estimate_srt_to_audio_transform_recovers_pal_drift_and_offset() -> None:
    # Simulate PAL 25fps -> 23.976fps (scale = 1.0427) plus +12.0s offset
    lines = [
        (100.0, 102.0, "Commander Farrell reports to Secretary Brice at dawn"),
        (600.0, 602.0, "Georgetown townhouse security cameras recorded nothing"),
        (1200.0, 1202.0, "Pentagon mainframe decryption takes several hours"),
        (1800.0, 1802.0, "Marine guards sealed every corridor exit immediately"),
        (2400.0, 2402.0, "Russian intelligence officer Yuri vanished without trace"),
        (3000.0, 3002.0, "Investigation headquarters located the missing limousine"),
    ]
    srt_cues = list(lines)
    whisper_segs = [(1.0427 * s + 12.0, 1.0427 * e + 12.0, txt) for s, e, txt in lines]

    a, b, inliers = _estimate_srt_to_audio_transform(srt_cues, whisper_segs)
    assert inliers == len(lines)
    assert abs(a - 1.0427) < 0.002
    assert abs(b - 12.0) < 0.8


def test_align_fword_from_synced_cue_homophone_and_gap() -> None:
    # 1. Homophone ("freaking") inside a confirmed sentence -> mutes exact homophone span
    seg_homo = _FakeSeg(
        words=[
            _FakeWord("You're", 1.0, 1.25),
            _FakeWord("a", 1.26, 1.35),
            _FakeWord("freaking", 1.38, 1.78),
            _FakeWord("asshole", 1.80, 2.20),
        ]
    )
    hits = _align_fword_from_synced_cue(
        [seg_homo],
        win_s=100.0,
        cue_text="You're a fucking asshole.",
        max_word_duration=1.2,
    )
    assert len(hits) == 1
    assert abs(hits[0]["start"] - 101.38) < 0.01
    assert abs(hits[0]["end"] - 101.78) < 0.01

    # 2. Dropped f-word between matched neighbors -> mutes exact inter-word gap
    seg_gap = _FakeSeg(
        words=[
            _FakeWord("foreign", 2.0, 2.40),
            _FakeWord("land", 2.90, 3.25),
        ]
    )
    hits_gap = _align_fword_from_synced_cue(
        [seg_gap],
        win_s=50.0,
        cue_text="...plants the flag in a foreign fucking land!",
        max_word_duration=1.2,
    )
    assert len(hits_gap) == 1
    assert 52.30 <= hits_gap[0]["start"] <= 52.45
    assert 52.85 <= hits_gap[0]["end"] <= 53.00

    # 3. Unrelated sentence (<2 matching words) -> zero false positives
    seg_unrelated = _FakeSeg(
        words=[
            _FakeWord("Hello", 0.5, 0.9),
            _FakeWord("world", 1.0, 1.4),
        ]
    )
    assert _align_fword_from_synced_cue(
        [seg_unrelated],
        win_s=10.0,
        cue_text="You're a fucking asshole.",
        max_word_duration=1.2,
    ) == []


def test_false_mute_veto_blocks_low_conf_sound_alike_but_keeps_high_conf_adlib() -> None:
    from movie_content_filter.v2.profanity_analyze_worker import _filter_subtitle_contradicted_false_mutes

    all_cues = [
        (100.0, 103.0, "Good luck with the big truck today."),
        (200.0, 203.0, "Good luck with the big truck today."),
        (300.0, 303.0, "What the fuck are you doing here?"),
    ]
    fword_cues = [(300.0, 303.0, "What the fuck are you doing here?")]
    whisper_segs = [
        (100.0, 103.0, "Good fuck with the big truck today."),
        (200.0, 203.0, "Good fuck with the big truck today."),
        (300.0, 303.0, "What the fuck are you doing here?"),
    ]
    hits = [
        {"start": 100.5, "end": 100.9, "word": "fuck", "probability": 0.42},  # low-conf sound-alike -> VETO
        {"start": 200.5, "end": 200.9, "word": "fuck", "probability": 0.88},  # high-conf ad-lib -> KEEP
        {"start": 300.8, "end": 301.2, "word": "fuck", "probability": 0.40},  # backed by fword cue -> KEEP
    ]
    kept, vetoed = _filter_subtitle_contradicted_false_mutes(
        hits,
        all_srt_cues=all_cues,
        srt_fword_cues=fword_cues,
        whisper_segments=whisper_segs,
        sync_a=1.0,
        sync_b=0.0,
        sync_inliers=25,
    )
    assert len(vetoed) == 1
    assert vetoed[0]["start"] == 100.5
    assert "luck" in vetoed[0]["veto_reason"]
    assert [h["start"] for h in kept] == [200.5, 300.8]


def test_is_f_word_rejects_faking_faker_but_keeps_real_variants() -> None:
    from movie_content_filter.v2.profanity_analyze_worker import is_f_word

    for innocent in ("fake", "faking", "faker", "fakers", "faked", "fokker", "fika"):
        assert not is_f_word(innocent), f"Should not match innocent word: {innocent}"
    for profane in ("fuck", "fucking", "motherfucker", "fuk", "f*ck", "fck", "fack", "phuck", "effing"):
        assert is_f_word(profane), f"Should match profane word: {profane}"


def test_collect_segment_hits_rejects_prompt_echo_and_repetition_loops() -> None:
    from types import SimpleNamespace
    from movie_content_filter.v2.profanity_analyze_worker import _collect_segment_hits

    w = lambda txt, s, e: SimpleNamespace(word=txt, start=s, end=e, probability=0.93)
    # Prompt-echo loop like Troy ('fuuuuck, fuuuuck, ...')
    seg_echo = SimpleNamespace(
        text="fuuuuck, fuuuuck, fuuuuck,",
        start=3162.0,
        end=3166.0,
        compression_ratio=1.5,
        no_speech_prob=0.1,
        words=[w("fuuuuck,", 3162.6, 3163.2), w("fuuuuck,", 3165.3, 3165.6)],
    )
    assert _collect_segment_hits(seg_echo, time_offset=0.0, max_word_duration=1.2) == []

    # High compression_ratio repetition loop
    seg_loop = SimpleNamespace(
        text="fuck fuck fuck fuck fuck fuck fuck",
        start=10.0,
        end=15.0,
        compression_ratio=3.1,
        no_speech_prob=0.1,
        words=[w("fuck", 10.0 + i * 0.5, 10.3 + i * 0.5) for i in range(7)],
    )
    assert _collect_segment_hits(seg_loop, time_offset=0.0, max_word_duration=1.2) == []

    # Normal real f-word still passes
    seg_real = SimpleNamespace(
        text="What the fuck is going on?",
        start=20.0,
        end=22.0,
        compression_ratio=1.1,
        no_speech_prob=0.05,
        words=[w("What", 20.0, 20.2), w("the", 20.2, 20.4), w("fuck", 20.4, 20.8)],
    )
    hits = _collect_segment_hits(seg_real, time_offset=0.0, max_word_duration=1.2)
    assert len(hits) == 1 and hits[0]["word"] == "fuck"
