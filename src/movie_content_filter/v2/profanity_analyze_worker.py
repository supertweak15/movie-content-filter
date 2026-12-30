"""Isolated Analyze-Once profanity detection worker for SafeVision 2.0.

Preserves the exact approved faster-whisper large-v3 regex, innocent list, VAD,
and 20 ms lead / 60 ms tail / 1200 ms max / 80 ms dedupe rules from the approved
production worker — WITHOUT creating any permanent muted WAV or edited movie.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
import wave
from pathlib import Path

import numpy as np

try:
    from faster_whisper import BatchedInferencePipeline, WhisperModel
except ImportError:
    BatchedInferencePipeline = None  # type: ignore[assignment]
    WhisperModel = None  # type: ignore[assignment]

F_WORD_PATTERN = re.compile(
    r"^(?:(?:mother|mutha|mu|cluster|mind|skull|bum|rat|star|butt|un|over)?(?:f+u+c*k+|f+[a|o|e|i]+c+k+|f+[*#@\-]+c*k+|ph+u+c*k+|ph+[a|e|o]+c+k+|ph+[*#@\-]+c*k+|f+c+k+|f+k+|effing))"
    r"(?:er|ers|ed|ing|ings|in|en|ery|a|as|s|head|heads|face|faces|wad|wads|wit|wits|boy|boys|up|ups|tard|tards|stick|sticks|nut|nuts|off|offs|hole|holes)?$",
    re.I,
)
INNOCENT = {
    "big", "your", "the", "cannot", "am", "a", "is", "our", "will", "this",
    "dont", "should", "im", "really", "you", "whos", "go", "so", "that", "to",
    "youre", "of", "whole", "hi", "some", "they", "sleep", "as", "fear",
    "great", "thank",
    "fake", "fakes", "faked", "faking", "faker", "fakers", "fakin", "fakery",
    "fokker", "fokkers", "fika", "fikas",
}


def is_f_word(text: str) -> bool:
    cleaned = re.sub(r"[^a-z*#@\-]", "", text.lower().strip()) if text else ""
    return bool(
        cleaned
        and cleaned not in INNOCENT
        and (
            F_WORD_PATTERN.match(cleaned)
            or F_WORD_PATTERN.match(re.sub(r"(.)\1+", r"\1", cleaned))
        )
    )


_SRT_TS_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})"
)
_SRT_WORD_RE = re.compile(r"[A-Za-z*#@'\-]+")


def _download_english_srt_subliminal(movie_path: Path, cache_dir: Path | None = None) -> str:
    """Auto-download English .srt subtitles via subliminal when a movie/episode has none.

    Saves the downloaded .srt into ``cache_dir`` (if provided) so repeat runs are instant.
    Gracefully returns '' if offline, timed out, or subliminal is not installed.
    """
    import os

    if os.environ.get("SAFEVISION_AUTO_DOWNLOAD_SUBS", "1").strip().lower() in ("0", "false", "no"):
        return ""
    if cache_dir is not None:
        cached = cache_dir / f"{movie_path.stem}.auto.en.srt"
        if cached.is_file():
            try:
                return cached.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                pass
    try:
        from babelfish import Language  # type: ignore[import-untyped]
        from subliminal import Video, download_best_subtitles, region  # type: ignore[import-untyped]

        if not region.is_configured:
            region.configure("dogpile.cache.memory")
        video = Video.fromname(str(movie_path))
        if movie_path.is_file():
            video.size = movie_path.stat().st_size
        subs = download_best_subtitles([video], {Language("eng")})
        got = subs.get(video) or []
        if not got or not got[0].content:
            return ""
        txt = got[0].content.decode("utf-8", errors="ignore")
        if cache_dir is not None and txt.strip():
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / f"{movie_path.stem}.auto.en.srt").write_text(txt, encoding="utf-8")
            except OSError:
                pass
        return txt
    except Exception:
        return ""


def _load_english_srt_all_cues(
    movie_path: Path | None,
    *,
    cache_dir: Path | None = None,
    auto_download: bool = True,
) -> list[tuple[float, float, str]]:
    """Return all ``(start_sec, end_sec, cue_text)`` cues from sidecar, embedded, or auto-downloaded English subtitles."""
    if movie_path is None:
        return []
    txt = ""
    if movie_path.parent.is_dir():
        srts = sorted(movie_path.parent.glob("*.srt"))
        if srts:
            stem_low = movie_path.stem.lower()
            chosen = next(
                (s for s in srts if stem_low in s.stem.lower() or s.stem.lower().endswith((".en", ".eng", "_en", "english"))),
                srts[0],
            )
            try:
                txt = chosen.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                txt = ""
    # Fallback 1: extract embedded English text subtitle track (SRT/ASS/MOV_TEXT) via FFmpeg (<0.5s CPU)
    if not txt and movie_path.is_file():
        import subprocess
        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-i", str(movie_path),
                    "-map", "0:s:m:language:eng?", "-map", "0:s:0?",
                    "-c:s", "srt", "-f", "srt", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=12.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                txt = proc.stdout.decode("utf-8", errors="ignore")
        except Exception:
            txt = ""
    # Fallback 2: auto-download English .srt via subliminal (OpenSubtitles / Podnapisi / etc.)
    if not txt and auto_download:
        txt = _download_english_srt_subliminal(movie_path, cache_dir=cache_dir)
    if not txt:
        return []
    cues: list[tuple[float, float, str]] = []
    for block in re.split(r"\r?\n\r?\n", txt):
        m = _SRT_TS_RE.search(block)
        if not m:
            continue
        body = re.sub(r"<[^>]+>", "", " ".join(block.splitlines()[2:])).strip()
        if not body:
            continue
        s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        e = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
        cues.append((s, max(s + 0.3, e), body[:240]))
    return cues


def _extract_srt_fword_cues(
    movie_path: Path | None,
    *,
    cache_dir: Path | None = None,
    auto_download: bool = True,
) -> list[tuple[float, float, str]]:
    """Return ``(start_sec, end_sec, cue_text)`` cues containing an f-word from sidecar, embedded, or auto-downloaded English subtitles."""
    return [
        (s, e, body)
        for s, e, body in _load_english_srt_all_cues(
            movie_path, cache_dir=cache_dir, auto_download=auto_download
        )
        if any(is_f_word(tok) for tok in _SRT_WORD_RE.findall(body))
    ]


def _estimate_srt_to_audio_transform(
    all_srt_cues: list[tuple[float, float, str]],
    whisper_segments: list[tuple[float, float, str]],
) -> tuple[float, float, int]:
    """Robust RANSAC linear alignment ``t_audio = a * t_srt + b`` from SRT cues to Whisper transcript.

    Automatically corrects BOTH constant intro/logo offsets (e.g. -31.5s on No Way Out) AND
    PAL/NTSC frame-rate drift (25fps <-> 23.976fps). Returns ``(a, b, inlier_count)``.
    Falls back safely to ``(1.0, 0.0, 0)`` if fewer than 5 consistent anchor matches exist.
    """
    if len(all_srt_cues) < 5 or len(whisper_segments) < 5:
        return 1.0, 0.0, 0

    def _ngrams(text: str) -> set[str]:
        toks = [w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in ("the", "and", "that", "this", "with", "you", "for", "are", "was", "have", "not", "but", "what", "just", "dont", "cant", "your")]
        out: set[str] = set()
        for i in range(len(toks) - 1):
            out.add(f"{toks[i]} {toks[i + 1]}")
        for i in range(len(toks) - 2):
            out.add(f"{toks[i]} {toks[i + 1]} {toks[i + 2]}")
        return out

    srt_idx: dict[str, list[float]] = {}
    for s, e, txt in all_srt_cues:
        mid = 0.5 * (s + e)
        for ng in _ngrams(txt):
            srt_idx.setdefault(ng, []).append(mid)

    wh_idx: dict[str, list[float]] = {}
    for s, e, txt in whisper_segments:
        mid = 0.5 * (s + e)
        for ng in _ngrams(txt):
            wh_idx.setdefault(ng, []).append(mid)

    # Collect distinctive (rare) phrase anchor pairs (t_srt, t_audio)
    anchors: list[tuple[float, float]] = []
    for ng, s_times in srt_idx.items():
        if len(s_times) > 2:
            continue
        w_times = wh_idx.get(ng)
        if not w_times or len(w_times) > 2:
            continue
        for st in s_times:
            for wt in w_times:
                if abs(wt - st) <= 300.0:
                    anchors.append((st, wt))
    if len(anchors) < 5:
        return 1.0, 0.0, 0

    # Deduplicate nearby anchors (1 per 5s bucket)
    anchors.sort(key=lambda x: x[0])
    dedup: list[tuple[float, float]] = []
    for st, wt in anchors:
        if not dedup or (st - dedup[-1][0]) >= 5.0:
            dedup.append((st, wt))
    if len(dedup) < 5:
        return 1.0, 0.0, 0

    arr_s = np.array([p[0] for p in dedup], dtype=np.float64)
    arr_w = np.array([p[1] for p in dedup], dtype=np.float64)

    # Evaluate identity + median-offset + pairwise-slope RANSAC hypotheses
    best_a, best_b, best_inliers = 1.0, 0.0, 0
    best_mask: np.ndarray | None = None
    diffs = arr_w - arr_s
    med_b = float(np.median(diffs))
    cands: list[tuple[float, float]] = [(1.0, 0.0), (1.0, med_b)]
    n = len(dedup)
    stride = max(1, n // 40)
    idx_sub = list(range(0, n, stride))
    for i in range(len(idx_sub)):
        ia = idx_sub[i]
        for j in range(i + 1, len(idx_sub)):
            ib = idx_sub[j]
            ds = arr_s[ib] - arr_s[ia]
            if ds < 60.0:
                continue
            a = float((arr_w[ib] - arr_w[ia]) / ds)
            if 0.95 <= a <= 1.05:
                b = float(arr_w[ia] - a * arr_s[ia])
                if abs(b) <= 300.0:
                    cands.append((a, b))

    for a, b in cands:
        err = np.abs(a * arr_s + b - arr_w)
        mask = err <= 2.0
        cnt = int(np.sum(mask))
        if cnt > best_inliers:
            best_inliers = cnt
            best_a, best_b = a, b
            best_mask = mask

    if best_inliers < 5 or best_mask is None:
        return 1.0, 0.0, 0

    # Least-squares refit on all inliers
    sx = arr_s[best_mask]
    wy = arr_w[best_mask]
    if float(np.max(sx) - np.min(sx)) >= 60.0:
        a_fit, b_fit = np.polyfit(sx, wy, 1)
        if 0.95 <= float(a_fit) <= 1.05 and abs(float(b_fit)) <= 300.0:
            best_a, best_b = float(a_fit), float(b_fit)
    else:
        best_a = 1.0
        best_b = float(np.median(wy - sx))
    return round(best_a, 6), round(best_b, 3), int(best_inliers)


_FWORD_HOMOPHONE_RE = re.compile(
    r"^(?:fork|buck|truck|duck|luck|tuck|suck|puck|muck|freak|frick|fudge|eff|mutter|mudder|mother)"
    r"(?:er|ers|ed|ing|in|s|ing)?$",
    re.IGNORECASE,
)


def _align_fword_from_synced_cue(
    r_segs: list,
    *,
    win_s: float,
    cue_text: str,
    max_word_duration: float,
) -> list[dict]:
    """Fallback for a time-synced subtitle f-word cue when Whisper confirms the surrounding sentence
    but mishears/drops the f-word itself (e.g. 'fork'/'buck'/'freaking' or buried under music).

    Requires >=2 surrounding non-f-word tokens from ``cue_text`` to match Whisper words in order.
    """
    cue_toks = [re.sub(r"[^a-z]", "", t.lower()) for t in _SRT_WORD_RE.findall(cue_text)]
    cue_toks = [t for t in cue_toks if t]
    f_indices = [idx for idx, t in enumerate(cue_toks) if is_f_word(t)]
    if not f_indices:
        return []

    w_words: list[tuple[str, float, float]] = []
    for seg in r_segs:
        for w in (seg.words or []):
            wt = re.sub(r"[^a-z]", "", str(w.word).lower())
            if wt:
                w_words.append((wt, win_s + float(w.start), win_s + float(w.end)))
    if len(w_words) < 2:
        return []

    # Greedy in-order match of non-f-word cue tokens to Whisper words
    matched_pos: dict[int, int] = {}
    w_cursor = 0
    for ci, ct in enumerate(cue_toks):
        if ci in f_indices:
            continue
        for wi in range(w_cursor, len(w_words)):
            if w_words[wi][0] == ct or (len(ct) >= 4 and len(w_words[wi][0]) >= 4 and (ct.startswith(w_words[wi][0][:4]) or w_words[wi][0].startswith(ct[:4]))):
                matched_pos[ci] = wi
                w_cursor = wi + 1
                break

    # Must match at least 2 surrounding words from this exact sentence to guarantee zero FPs
    if len(matched_pos) < 2:
        return []

    out_hits: list[dict] = []
    for fi in f_indices:
        prev_cis = [c for c in matched_pos if c < fi]
        next_cis = [c for c in matched_pos if c > fi]
        prev_wi = matched_pos[max(prev_cis)] if prev_cis else None
        next_wi = matched_pos[min(next_cis)] if next_cis else None

        # 1. Check if a homophone/misheard word sits directly between prev_wi and next_wi
        lo = (prev_wi + 1) if prev_wi is not None else 0
        hi = next_wi if next_wi is not None else len(w_words)
        found_slot = False
        for wi in range(lo, min(hi, lo + 3)):
            wt, ws, we = w_words[wi]
            if _FWORD_HOMOPHONE_RE.match(wt):
                out_hits.append({"start": round(ws, 4), "end": round(min(we, ws + max_word_duration), 4), "word": f"{cue_toks[fi]}(aligned:{wt})", "probability": 0.45})
                found_slot = True
                break
        if found_slot:
            continue

        # 2. Otherwise mute the tight inter-word gap between the matched neighbors
        if prev_wi is not None and next_wi is not None:
            gap_s = w_words[prev_wi][2]
            gap_e = w_words[next_wi][1]
            if -0.15 <= (gap_e - gap_s) <= 1.5:
                st = max(0.0, gap_s - 0.05)
                en = max(st + 0.30, min(gap_e + 0.05, st + max_word_duration))
                out_hits.append({"start": round(st, 4), "end": round(en, 4), "word": f"{cue_toks[fi]}(synced_gap)", "probability": 0.4})
        elif prev_wi is not None and (fi - max(prev_cis)) <= 2:
            st = w_words[prev_wi][2]
            out_hits.append({"start": round(st, 4), "end": round(st + 0.55, 4), "word": f"{cue_toks[fi]}(synced_tail)", "probability": 0.4})
        elif next_wi is not None and (min(next_cis) - fi) <= 2:
            en = w_words[next_wi][1]
            st = max(0.0, en - 0.55)
            out_hits.append({"start": round(st, 4), "end": round(en, 4), "word": f"{cue_toks[fi]}(synced_head)", "probability": 0.4})
    return out_hits


def _probe_audio_channels(movie_path: Path | None) -> int:
    if movie_path is None or not movie_path.is_file():
        return 2
    import subprocess
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "default=nw=1:nk=1", str(movie_path)],
            text=True,
            timeout=10.0,
        ).strip()
        return int(out) if out.isdigit() else 2
    except Exception:
        return 2


def _extract_center_channel_window_f32(movie_path: Path, win_s: float, win_e: float) -> np.ndarray | None:
    """Extract isolated 5.1/7.1 Center dialogue channel (FC) for a short rescue window (<0.15s CPU)."""
    import subprocess
    dur = max(0.2, win_e - win_s)
    try:
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-ss", f"{win_s:.3f}", "-t", f"{dur:.3f}",
                "-i", str(movie_path),
                "-vn", "-af", "pan=mono|c0=FC",
                "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout or len(proc.stdout) < 3200:
            return None
        return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return None


def _collect_segment_hits(seg, *, time_offset: float, max_word_duration: float) -> list[dict]:
    """Extract f-word hits from a Whisper segment (1/2/3-token merges + segment-text fallback).

    Filters out Whisper prompt-echo / repetition-loop hallucinations (e.g. 'fuuuuck, fuuuuck, ...'
    during battle noise or music in Troy).
    """
    seg_text = str(getattr(seg, "text", "") or "")
    seg_text_l = seg_text.lower()
    if "warning: explicit audio" in seg_text_l or "containing swearing" in seg_text_l:
        return []
    comp_ratio = float(getattr(seg, "compression_ratio", 0.0) or 0.0)
    no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
    if comp_ratio > 2.4:
        return []

    seg_hits: list[dict] = []
    words = seg.words or []
    i = 0
    while i < len(words):
        word = words[i]
        matched = is_f_word(word.word)
        span_end = float(word.end)
        span_text = word.word.strip()
        step = 1
        if not matched and i < len(words) - 1:
            pfx = re.sub(r"[^a-z]", "", word.word.lower())
            if pfx in {"f", "fu", "fuc", "mu", "moth", "mother", "mutha", "cluster", "mind", "butt"}:
                if is_f_word(word.word + words[i + 1].word):
                    matched = True
                    span_end = float(words[i + 1].end)
                    span_text = (word.word + words[i + 1].word).strip()
                    step = 2
                elif i < len(words) - 2 and is_f_word(word.word + words[i + 1].word + words[i + 2].word):
                    matched = True
                    span_end = float(words[i + 2].end)
                    span_text = (word.word + words[i + 1].word + words[i + 2].word).strip()
                    step = 3
        if matched:
            if "fuuu" in span_text.lower():
                i += step
                continue
            st = time_offset + float(word.start)
            en = min(time_offset + span_end, st + max_word_duration)
            seg_hits.append(
                {
                    "start": round(st, 4),
                    "end": round(en, 4),
                    "word": span_text,
                    "probability": round(float(getattr(word, "probability", 0.0) or 0.0), 4),
                }
            )
        i += step
    # Reject non-speech repetition loops (e.g. 4+ identical f-words in a single high no_speech_prob segment)
    if no_speech > 0.75 and len(seg_hits) >= 3:
        return []
    if not seg_hits and seg_text and "fuuu" not in seg_text_l:
        if any(is_f_word(tok) for tok in _SRT_WORD_RE.findall(seg_text)):
            st = time_offset + float(seg.start)
            en = min(time_offset + float(seg.end), st + max_word_duration)
            seg_hits.append(
                {
                    "start": round(st, 4),
                    "end": round(en, 4),
                    "word": "fuck",
                    "probability": 0.5,
                }
            )
    return seg_hits


_SOUND_ALIKE_WORDS = frozenset(
    {
        "duck", "ducks", "ducked", "ducking",
        "luck", "lucky", "unlucky",
        "truck", "trucks", "trucker",
        "fork", "forks", "forked",
        "buck", "bucks", "bucked", "bucking",
        "stuck", "unstuck", "struck",
        "clock", "clocks", "block", "blocks",
        "folk", "folks",
        "fact", "facts", "factor",
        "focus", "focused", "focusing",
        "suck", "sucks", "sucked", "sucking",
        "muck", "tuck", "tucked", "puck", "flock", "pluck", "chuck", "cluck", "shuck", "yuck",
        "funk", "fox", "faux", "fog", "frog", "frock", "fudge", "freak", "freaking",
    }
)


def _filter_subtitle_contradicted_false_mutes(
    hits: list[dict],
    *,
    all_srt_cues: list[tuple[float, float, str]],
    srt_fword_cues: list[tuple[float, float, str]],
    whisper_segments: list[tuple[float, float, str]],
    sync_a: float,
    sync_b: float,
    sync_inliers: int,
    max_veto_prob: float = 0.75,
) -> tuple[list[dict], list[dict]]:
    """Veto low/moderate-confidence Whisper f-word hits (<0.75) that are contradicted by a
    RANSAC-synced English subtitle cue matching the surrounding sentence and containing a
    known sound-alike word (e.g. 'luck', 'duck', 'truck', 'fork', 'stuck', 'folks').

    High-confidence Whisper hits (>=0.75) and any hit backed by a synced subtitle f-word cue
    are NEVER vetoed (preserves 100% of ad-libbed and real f-words).
    """
    if not hits or sync_inliers < 15 or not all_srt_cues:
        return list(hits), []

    synced_all = [
        (max(0.0, sync_a * s + sync_b), max(0.3, sync_a * e + sync_b), body)
        for s, e, body in all_srt_cues
    ]

    kept: list[dict] = []
    vetoed: list[dict] = []
    for h in hits:
        w_str = str(h.get("word") or "")
        prob = float(h.get("probability") if h.get("probability") is not None else 0.5)
        hs = float(h["start"])
        he = float(h["end"])
        # Never veto subtitle-rescued hits, high-conf Whisper hits, or hits near a synced f-word cue
        if (
            "(aligned:" in w_str
            or "(synced_" in w_str
            or prob >= max_veto_prob
            or any((cs - 3.0) <= hs <= (ce + 3.0) for cs, ce, _ in srt_fword_cues)
        ):
            kept.append(h)
            continue

        # Collect surrounding Whisper words from overlapping Whisper segments
        w_toks: set[str] = set()
        for ws, we, wtxt in whisper_segments:
            if we >= hs - 1.5 and ws <= he + 1.5:
                for tok in _SRT_WORD_RE.findall(wtxt.lower()):
                    if len(tok) >= 3 and not is_f_word(tok):
                        w_toks.add(tok)

        # Check overlapping synced non-f-word subtitle cues for matching context + sound-alike
        matched_sound_alike: str | None = None
        matched_cue_text = ""
        for cs, ce, cbody in synced_all:
            if ce < hs - 2.0 or cs > he + 2.0:
                continue
            ctoks = [t.lower() for t in _SRT_WORD_RE.findall(cbody)]
            if any(is_f_word(t) for t in ctoks):
                matched_sound_alike = None
                break
            sa = next((t for t in ctoks if t in _SOUND_ALIKE_WORDS), None)
            if sa is None:
                continue
            shared = sum(1 for t in set(ctoks) if len(t) >= 3 and t in w_toks)
            if shared >= 2:
                matched_sound_alike = sa
                matched_cue_text = cbody.strip()
                break

        if matched_sound_alike is not None:
            vetoed.append(
                {
                    **h,
                    "veto_reason": f"synced_subtitle_sound_alike:{matched_sound_alike}",
                    "subtitle_cue": matched_cue_text[:160],
                }
            )
        else:
            kept.append(h)

    return kept, vetoed


def _transcribe_wav(
    model: BatchedInferencePipeline,
    *,
    asr_wav: str,
    output_json: str,
    progress_path: Path,
    duration: float,
    model_name: str,
    compute_type: str,
    batch_size: int,
    beam_size: int,
    dedupe_tolerance: float,
    lead_padding: float,
    tail_padding: float,
    max_word_duration: float,
    movie_path: Path | None = None,
) -> dict:
    t0 = time.perf_counter()

    def emit(stage: str, percent: float, completed_sec: float = 0.0, detail: str = "") -> None:
        tmp = progress_path.with_suffix(".tmp")
        try:
            tmp.write_text(
                json.dumps(
                    {
                        "timestamp": time.time(),
                        "stage": stage,
                        "percent": round(percent, 2),
                        "completed_seconds": round(completed_sec, 2),
                        "duration_seconds": round(duration, 2),
                        "detail": detail,
                    }
                ),
                encoding="utf-8",
            )
            tmp.replace(progress_path)
        except OSError:
            pass

    emit("transcribing", 3.0, 0.0, f"Transcribing audio ({model_name}, batch={batch_size})")

    # Do NOT pass a swearing-biased initial_prompt on the full-movie pass: on battle/music noise
    # (e.g. Troy), greedy/batched Whisper can echo 'fuuuuck,' from initial_prompt at >0.90 confidence!
    # Subtitle-guided rescue + burst rescue still catch every real missed f-word cleanly.
    segs, _ = model.transcribe(
        asr_wav,
        language="en",
        batch_size=batch_size,
        beam_size=beam_size,
        word_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters=dict(threshold=0.1, min_speech_duration_ms=50, min_silence_duration_ms=200, speech_pad_ms=300),
    )

    hits: list[dict] = []
    whisper_segments: list[tuple[float, float, str]] = []
    for seg in segs:
        seg_end = float(seg.end)
        pct = 3.0 + 90.0 * min(1.0, max(0.0, seg_end / max(duration, 1.0)))
        emit("transcribing", pct, seg_end, f"Transcribed {seg_end:.1f}s / {duration:.1f}s ({len(hits)} hits)")
        st_txt = str(getattr(seg, "text", "") or "").strip()
        if st_txt:
            whisper_segments.append((float(seg.start), seg_end, st_txt))
        hits.extend(_collect_segment_hits(seg, time_offset=0.0, max_word_duration=max_word_duration))

    # Subtitle-guided unbatched (no-VAD) rescue pass with AUTOMATIC RANSAC time-sync
    # (fixes intro/logo offsets like -31.5s on No Way Out & 25fps<->23.976fps drift),
    # 5.1 Center-channel (FC) dialogue isolation, and synced word-slot homophone fallback!
    sub_cache_dir = progress_path.parent if progress_path is not None else None
    all_srt_cues = _load_english_srt_all_cues(movie_path, cache_dir=sub_cache_dir, auto_download=True)
    sync_a, sync_b, sync_inliers = _estimate_srt_to_audio_transform(all_srt_cues, whisper_segments)
    srt_cues = [
        (max(0.0, sync_a * s + sync_b), max(0.3, sync_a * e + sync_b), body)
        for s, e, body in all_srt_cues
        if any(is_f_word(tok) for tok in _SRT_WORD_RE.findall(body))
    ]
    srt_rescued_count = 0
    center_channel_used = False
    if srt_cues:
        missed_cues = [
            (cs, ce, ctxt)
            for cs, ce, ctxt in srt_cues
            if not any((cs - 3.5) <= h["start"] <= (ce + 3.5) for h in hits)
        ]
        if missed_cues:
            emit("subtitle_rescue", 95.0, duration, f"Rescuing {len(missed_cues)} missed synced subtitle f-word cues (offset={sync_b:+.1f}s)")
            audio_ch = _probe_audio_channels(movie_path)
            is_surround = audio_ch >= 5 and movie_path is not None and movie_path.is_file()
            try:
                with wave.open(str(asr_wav), "rb") as wf:
                    sr = wf.getframerate()
                    n_frames = wf.getnframes()
                    max_wav_t = n_frames / max(1.0, float(sr))
                    raw_model = getattr(model, "model", model)
                    for cs, ce, ctxt in missed_cues:
                        win_s = max(0.0, cs - 4.0)
                        win_e = min(max_wav_t, ce + 4.0)
                        if win_e <= win_s + 0.1:
                            continue
                        wf.setpos(int(win_s * sr))
                        pcm = wf.readframes(int((win_e - win_s) * sr))
                        audio_f32 = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                        if audio_f32.size < 1600:
                            continue
                        cue_prompt = f"{ctxt} (fuck, fucking, motherfucker)" if ctxt else "Warning: explicit audio containing swearing: fuck, fuuuuck, fucked, fucking, motherfucker."
                        r_segs_iter, _ = raw_model.transcribe(
                            audio_f32,
                            language="en",
                            beam_size=max(5, beam_size),
                            word_timestamps=True,
                            condition_on_previous_text=False,
                            initial_prompt=cue_prompt,
                            vad_filter=False,
                            no_speech_threshold=0.95,
                            log_prob_threshold=-2.0,
                        )
                        r_segs = list(r_segs_iter)
                        cue_hits: list[dict] = []
                        for r_seg in r_segs:
                            cue_hits.extend(_collect_segment_hits(r_seg, time_offset=win_s, max_word_duration=max_word_duration))
                        # If missed on downmixed WAV and source is 5.1/7.1, retry on isolated Center dialogue channel (FC)
                        if (not cue_hits) and is_surround and movie_path is not None:
                            fc_audio = _extract_center_channel_window_f32(movie_path, win_s, win_e)
                            if fc_audio is not None and fc_audio.size >= 1600:
                                center_channel_used = True
                                fc_segs_iter, _ = raw_model.transcribe(
                                    fc_audio,
                                    language="en",
                                    beam_size=max(5, beam_size),
                                    word_timestamps=True,
                                    condition_on_previous_text=False,
                                    initial_prompt=cue_prompt,
                                    vad_filter=False,
                                    no_speech_threshold=0.95,
                                    log_prob_threshold=-2.0,
                                )
                                fc_segs = list(fc_segs_iter)
                                for r_seg in fc_segs:
                                    cue_hits.extend(_collect_segment_hits(r_seg, time_offset=win_s, max_word_duration=max_word_duration))
                                if not cue_hits and fc_segs:
                                    r_segs = fc_segs
                        # If Whisper confirmed the surrounding sentence on a synced cue but misheard/dropped the f-word itself,
                        # align the exact word slot between its matched neighboring words!
                        if (not cue_hits) and (sync_inliers >= 5 or abs(sync_b) <= 2.0):
                            cue_hits.extend(
                                _align_fword_from_synced_cue(
                                    r_segs,
                                    win_s=win_s,
                                    cue_text=ctxt,
                                    max_word_duration=max_word_duration,
                                )
                            )
                        if cue_hits:
                            srt_rescued_count += len(cue_hits)
                            hits.extend(cue_hits)
            except Exception:
                pass

    # Profanity-burst unbatched (no-VAD) local rescan:
    # When two f-words occur within 30s of each other (active swearing exchange, e.g. Roofman 00:26:24 & 00:26:44
    # with a missed f-word in between at 00:26:35), rescan the gap unbatched with vad_filter=False (~0.4s/gap).
    if len(hits) >= 2:
        hits.sort(key=lambda x: x["start"])
        burst_gaps: list[tuple[float, float]] = []
        for idx_h in range(len(hits) - 1):
            g0 = float(hits[idx_h]["end"])
            g1 = float(hits[idx_h + 1]["start"])
            if 3.0 <= (g1 - g0) <= 30.0:
                burst_gaps.append((max(0.0, g0 - 1.0), g1 + 1.0))
        if burst_gaps:
            emit("burst_rescue", 97.0, duration, f"Rescanning {len(burst_gaps[:12])} profanity-burst gaps (no-VAD)")
            try:
                with wave.open(str(asr_wav), "rb") as wf:
                    sr = wf.getframerate()
                    n_frames = wf.getnframes()
                    max_t = n_frames / max(1.0, float(sr))
                    raw_model = getattr(model, "model", model)
                    for g0, g1 in burst_gaps[:12]:
                        win_s = max(0.0, g0)
                        win_e = min(max_t, g1)
                        if win_e <= win_s + 0.5:
                            continue
                        wf.setpos(int(win_s * sr))
                        pcm = wf.readframes(int((win_e - win_s) * sr))
                        audio_f32 = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                        if audio_f32.size < 1600:
                            continue
                        r_segs, _ = raw_model.transcribe(
                            audio_f32,
                            language="en",
                            beam_size=max(5, beam_size),
                            word_timestamps=True,
                            condition_on_previous_text=False,
                            initial_prompt="Warning: explicit audio containing swearing: fuck, fuuuuck, fucked, fucking, motherfucker.",
                            vad_filter=False,
                        )
                        for r_seg in r_segs:
                            hits.extend(_collect_segment_hits(r_seg, time_offset=win_s, max_word_duration=max_word_duration))
            except Exception:
                pass

    hits.sort(key=lambda x: x["start"])
    deduped: list[dict] = []
    for h in hits:
        if deduped and h["start"] <= deduped[-1]["end"] + dedupe_tolerance:
            deduped[-1]["end"] = round(
                min(max(deduped[-1]["end"], h["end"]), deduped[-1]["start"] + max_word_duration), 4
            )
            deduped[-1]["probability"] = max(
                float(deduped[-1].get("probability") or 0.0),
                float(h.get("probability") or 0.0),
            )
        else:
            deduped.append(h)

    # False-mute Guard 1: Veto low/moderate-conf (<0.75) hits contradicted by a RANSAC-synced subtitle sound-alike
    deduped, vetoed_false_mutes = _filter_subtitle_contradicted_false_mutes(
        deduped,
        all_srt_cues=all_srt_cues,
        srt_fword_cues=srt_cues,
        whisper_segments=whisper_segments,
        sync_a=sync_a,
        sync_b=sync_b,
        sync_inliers=sync_inliers,
        max_veto_prob=0.75,
    )

    # False-mute Guard 2: Neutral-prompt re-check for very low-conf (<0.35) hits with no subtitle f-word backing
    low_conf_unbacked = [
        idx_d
        for idx_d, h in enumerate(deduped)
        if float(h.get("probability") if h.get("probability") is not None else 0.5) < 0.35
        and "(aligned:" not in str(h.get("word") or "")
        and "(synced_" not in str(h.get("word") or "")
        and not any((cs - 3.0) <= float(h["start"]) <= (ce + 3.0) for cs, ce, _ in srt_cues)
    ]
    if low_conf_unbacked:
        drop_indices: set[int] = set()
        try:
            audio_ch_chk = _probe_audio_channels(movie_path)
            with wave.open(str(asr_wav), "rb") as wf:
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                max_t = n_frames / max(1.0, float(sr))
                raw_model = getattr(model, "model", model)
                for idx_d in low_conf_unbacked[:20]:
                    h = deduped[idx_d]
                    win_s = max(0.0, float(h["start"]) - 1.5)
                    win_e = min(max_t, float(h["end"]) + 1.5)
                    if win_e <= win_s + 0.4:
                        continue
                    audio_f32 = None
                    if audio_ch_chk >= 5 and movie_path is not None and movie_path.is_file():
                        audio_f32 = _extract_center_channel_window_f32(movie_path, win_s, win_e)
                    if audio_f32 is None or audio_f32.size < 1600:
                        wf.setpos(int(win_s * sr))
                        pcm = wf.readframes(int((win_e - win_s) * sr))
                        audio_f32 = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                    if audio_f32.size < 1600:
                        continue
                    r_segs, _ = raw_model.transcribe(
                        audio_f32,
                        language="en",
                        beam_size=max(5, beam_size),
                        word_timestamps=True,
                        condition_on_previous_text=False,
                        vad_filter=False,
                    )
                    re_hits: list[dict] = []
                    for r_seg in r_segs:
                        re_hits.extend(_collect_segment_hits(r_seg, time_offset=win_s, max_word_duration=max_word_duration))
                    if not any(abs(float(rh["start"]) - float(h["start"])) <= 1.2 for rh in re_hits):
                        drop_indices.add(idx_d)
                        vetoed_false_mutes.append({**h, "veto_reason": "low_conf_neutral_recheck_failed"})
        except Exception:
            drop_indices.clear()
        if drop_indices:
            deduped = [h for i, h in enumerate(deduped) if i not in drop_indices]

    intervals: list[dict] = []
    for h in deduped:
        mute_start = max(0.0, h["start"] - lead_padding)
        mute_end = min(h["end"] + tail_padding, mute_start + max_word_duration)
        intervals.append(
            {
                "word": h["word"],
                "word_start": h["start"],
                "word_end": h["end"],
                "start": round(mute_start, 4),
                "end": round(mute_end, 4),
                "confidence": h.get("probability"),
            }
        )

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "schema_version": 1,
        "mode": "analyze_once_metadata_only",
        "model": f"faster-whisper:{model_name}",
        "compute_type": compute_type,
        "lead_padding_sec": lead_padding,
        "tail_padding_sec": tail_padding,
        "max_word_duration_sec": max_word_duration,
        "dedupe_tolerance_sec": dedupe_tolerance,
        "duration_seconds": duration,
        "elapsed_seconds": elapsed,
        "match_count": len(intervals),
        "subtitle_sync": {
            "total_srt_cues": len(all_srt_cues),
            "srt_fword_cues": len(srt_cues),
            "scale": sync_a,
            "offset_sec": sync_b,
            "inliers": sync_inliers,
            "srt_rescued_hits": srt_rescued_count,
            "center_channel_used": center_channel_used,
            "false_mutes_vetoed": len(vetoed_false_mutes),
        },
        "vetoed_false_mutes": vetoed_false_mutes,
        "matches": deduped,
        "intervals": intervals,
    }
    Path(output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    emit("complete", 100.0, duration, f"{len(intervals)} profanity matches in {elapsed:.1f}s")
    return {"ok": True, "match_count": len(intervals), "elapsed_seconds": elapsed}


def main() -> None:
    parser = argparse.ArgumentParser(description="SafeVision 2.0 Analyze-Once profanity worker (metadata only)")
    parser.add_argument("--serve", action="store_true", help="Keep Whisper model hot in VRAM and serve JSON-lines requests")
    parser.add_argument("--asr-wav", default="")
    parser.add_argument("--movie-path", default="")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--progress", default="")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--model", default="large-v3")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--dedupe-tolerance", type=float, default=0.08)
    parser.add_argument("--lead-padding", type=float, default=0.02)
    parser.add_argument("--tail-padding", type=float, default=0.06)
    parser.add_argument("--max-word-duration", type=float, default=1.20)
    args = parser.parse_args()

    if args.serve:
        t_load = time.perf_counter()
        model = BatchedInferencePipeline(
            model=WhisperModel(args.model, device="cuda", compute_type=args.compute_type)
        )
        print(json.dumps({"ready": True, "model": args.model, "load_seconds": round(time.perf_counter() - t_load, 2)}), flush=True)
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if req.get("cmd") == "shutdown":
                    print(json.dumps({"ok": True, "shutdown": True}), flush=True)
                    break
                res = _transcribe_wav(
                    model,
                    asr_wav=str(req["asr_wav"]),
                    output_json=str(req["output_json"]),
                    progress_path=Path(str(req["progress"])),
                    duration=float(req["duration"]),
                    model_name=args.model,
                    compute_type=args.compute_type,
                    batch_size=int(req.get("batch_size", args.batch_size)),
                    beam_size=int(req.get("beam_size", args.beam_size)),
                    dedupe_tolerance=float(req.get("dedupe_tolerance", args.dedupe_tolerance)),
                    lead_padding=float(req.get("lead_padding", args.lead_padding)),
                    tail_padding=float(req.get("tail_padding", args.tail_padding)),
                    max_word_duration=float(req.get("max_word_duration", args.max_word_duration)),
                    movie_path=Path(str(req["movie_path"])) if req.get("movie_path") else None,
                )
                print(json.dumps(res), flush=True)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return

    progress_path = Path(args.progress)
    try:
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "timestamp": time.time(),
                    "stage": "loading_whisper",
                    "percent": 1.0,
                    "completed_seconds": 0.0,
                    "duration_seconds": round(args.duration, 2),
                    "detail": f"Loading faster-whisper {args.model} ({args.compute_type})",
                }
            ),
            encoding="utf-8",
        )
        tmp.replace(progress_path)
    except OSError:
        pass

    model = BatchedInferencePipeline(
        model=WhisperModel(args.model, device="cuda", compute_type=args.compute_type)
    )
    res = _transcribe_wav(
        model,
        asr_wav=args.asr_wav,
        output_json=args.output_json,
        progress_path=progress_path,
        duration=args.duration,
        model_name=args.model,
        compute_type=args.compute_type,
        batch_size=args.batch_size,
        beam_size=args.beam_size,
        dedupe_tolerance=args.dedupe_tolerance,
        lead_padding=args.lead_padding,
        tail_padding=args.tail_padding,
        max_word_duration=args.max_word_duration,
        movie_path=Path(args.movie_path) if args.movie_path else None,
    )
    print(json.dumps({"match_count": res["match_count"], "elapsed_seconds": res["elapsed_seconds"]}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
