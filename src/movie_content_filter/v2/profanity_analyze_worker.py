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
    r"^(?:(?:mother|mutha|mu|cluster|mind|skull|bum|rat|star|butt|mind|un|over|mind)?(?:f+[u|a|o|e|i|*#@\-]*c*k+|ph+[u|a|e|o|*#@\-]*c*k+|f+c+k+|f+k+|effing))"
    r"(?:er|ers|ed|ing|ings|in|en|ery|a|as|s|head|heads|face|faces|wad|wads|wit|wits|boy|boys|up|ups|tard|tards|stick|sticks|nut|nuts|off|offs|hole|holes)?$",
    re.I,
)
INNOCENT = {
    "big", "your", "the", "cannot", "am", "a", "is", "our", "will", "this",
    "dont", "should", "im", "really", "you", "whos", "go", "so", "that", "to",
    "youre", "of", "whole", "hi", "some", "they", "sleep", "as", "fear",
    "great", "thank",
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


def _extract_srt_fword_cues(
    movie_path: Path | None,
    *,
    cache_dir: Path | None = None,
    auto_download: bool = True,
) -> list[tuple[float, float, str]]:
    """Return ``(start_sec, end_sec, cue_text)`` cues containing an f-word from sidecar, embedded, or auto-downloaded English subtitles."""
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
        if any(is_f_word(tok) for tok in _SRT_WORD_RE.findall(body)):
            s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
            e = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + int(m.group(8)) / 1000.0
            cues.append((s, max(s + 0.3, e), body[:200]))
    return cues


def _collect_segment_hits(seg, *, time_offset: float, max_word_duration: float) -> list[dict]:
    """Extract f-word hits from a Whisper segment (1/2/3-token merges + segment-text fallback)."""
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
    if not seg_hits and getattr(seg, "text", ""):
        if any(is_f_word(tok) for tok in _SRT_WORD_RE.findall(str(seg.text))):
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

    segs, _ = model.transcribe(
        asr_wav,
        language="en",
        batch_size=batch_size,
        beam_size=beam_size,
        word_timestamps=True,
        condition_on_previous_text=False,
        initial_prompt="Warning: explicit audio containing swearing: fuck, fuuuuck, fucked, fucking, motherfucker.",
        vad_filter=True,
        vad_parameters=dict(threshold=0.1, min_speech_duration_ms=50, min_silence_duration_ms=200, speech_pad_ms=300),
    )

    hits: list[dict] = []
    for seg in segs:
        seg_end = float(seg.end)
        pct = 3.0 + 90.0 * min(1.0, max(0.0, seg_end / max(duration, 1.0)))
        emit("transcribing", pct, seg_end, f"Transcribed {seg_end:.1f}s / {duration:.1f}s ({len(hits)} hits)")
        hits.extend(_collect_segment_hits(seg, time_offset=0.0, max_word_duration=max_word_duration))

    # Subtitle-guided unbatched (no-VAD) rescue pass for any English .srt f-word cue missed by batched VAD
    # (checks sidecar .srt -> embedded English subtitles -> automatic subliminal download!)
    sub_cache_dir = progress_path.parent if progress_path is not None else None
    srt_cues = _extract_srt_fword_cues(movie_path, cache_dir=sub_cache_dir, auto_download=True)
    if srt_cues:
        missed_cues = [
            (cs, ce, ctxt)
            for cs, ce, ctxt in srt_cues
            if not any((cs - 3.5) <= h["start"] <= (ce + 3.5) for h in hits)
        ]
        if missed_cues:
            emit("subtitle_rescue", 95.0, duration, f"Rescuing {len(missed_cues)} missed subtitle f-word cues (no-VAD)")
            try:
                with wave.open(str(asr_wav), "rb") as wf:
                    sr = wf.getframerate()
                    n_frames = wf.getnframes()
                    raw_model = getattr(model, "model", model)
                    for cs, ce, ctxt in missed_cues:
                        win_s = max(0.0, cs - 2.5)
                        win_e = min(n_frames / max(1.0, float(sr)), ce + 2.5)
                        if win_e <= win_s + 0.1:
                            continue
                        wf.setpos(int(win_s * sr))
                        pcm = wf.readframes(int((win_e - win_s) * sr))
                        audio_f32 = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                        if audio_f32.size < 1600:
                            continue
                        cue_prompt = f"{ctxt} (fuck, fucking, motherfucker)" if ctxt else "Warning: explicit audio containing swearing: fuck, fuuuuck, fucked, fucking, motherfucker."
                        r_segs, _ = raw_model.transcribe(
                            audio_f32,
                            language="en",
                            beam_size=beam_size,
                            word_timestamps=True,
                            condition_on_previous_text=False,
                            initial_prompt=cue_prompt,
                            vad_filter=False,
                        )
                        for r_seg in r_segs:
                            hits.extend(_collect_segment_hits(r_seg, time_offset=win_s, max_word_duration=max_word_duration))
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
                            beam_size=beam_size,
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
        else:
            deduped.append(h)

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
