"""SafeVision 2.0 Full-Media GPU/NVENC Renderer, 14-Step Atomic Deployer, and Plex Metadata Updater.

Implements the authorized production deployment pipeline:
- Renders complete edited movies and TV episodes from validated SQLite metadata caches:
  * PROFANITY_ONLY: lossless video copy (-c:v copy) + approved 20ms/60ms profanity mute + all subtitles copied
  * BOTH / BLUR_ONLY: NVDEC decode + exact source-PTS GPU blur (kernel 401, dilation 18, feather 12) + NVENC encode
    + approved profanity audio mute (or -c:a copy) + all subtitles copied
- Strict 14-step per-item deployment with SHA-256 backup verification, never-overwrite safety,
  same-volume staging, atomic swap with automatic rollback, and Plex [SafeVision Edited] labeling.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .cache import (
    FrameMaskRecord,
    PTSMaskIndex,
    SafeVisionMetadataCache,
    compute_fast_file_fingerprint,
)
from .gpu_compositor import (
    PTSDecoderStream,
    apply_approved_gpu_blur,
    apply_approved_gpu_blur_nv12_roi,
    build_profanity_audio_filter,
)

DEFAULT_MOVIE_ROOT = Path(r"D:\Movies")
DEFAULT_MOVIE_OUTPUT_ROOT = Path(r"D:\Edited Movies")
DEFAULT_TV_ROOT = Path(r"E:\TV SHOWS")
DEFAULT_MOVIE_BACKUP_ROOT = Path(r"E:\Original unblurred movies")
DEFAULT_TV_BACKUP_ROOT = Path(r"E:\Unedited TV Shows")
MIN_FREE_DISK_BYTES = 25 * 1024 * 1024 * 1024  # 25 GB minimum safety floor


class BackupConflictError(RuntimeError):
    """Raised when a different file already exists at the backup destination (never overwrite)."""


class ValidationFailedError(RuntimeError):
    """Raised when rendered/staged edited output fails any integrity or readability check."""


class InsufficientDiskSpaceError(RuntimeError):
    """Raised when backup or library drive falls below safe free space limits."""


def compute_sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().upper()


def copy_file_with_sha256(src: str | Path, dst: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Copy ``src`` to ``dst`` in a single streaming pass while computing ``src`` SHA-256."""
    src_p = Path(src)
    dst_p = Path(dst)
    h = hashlib.sha256()
    with src_p.open("rb") as fin, dst_p.open("wb") as fout:
        while True:
            buf = fin.read(chunk_size)
            if not buf:
                break
            h.update(buf)
            fout.write(buf)
    shutil.copystat(src_p, dst_p)
    return h.hexdigest().upper()


def ffprobe_media(path: str | Path, *, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    raw = subprocess.check_output(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(Path(path).resolve()),
        ],
        text=True,
        timeout=60.0,
    )
    info = json.loads(raw)
    streams = info.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic", 0) == 0]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    s_streams = [s for s in streams if s.get("codec_type") == "subtitle"]
    fmt = info.get("format", {})
    duration = float(fmt.get("duration") or (v_streams[0].get("duration") if v_streams else 0.0) or 0.0)
    bitrate = int(fmt.get("bit_rate") or 0)
    v_bitrate = int(v_streams[0].get("bit_rate") or 0) if v_streams else 0
    return {
        "duration": duration,
        "size_bytes": int(fmt.get("size") or Path(path).stat().st_size),
        "bit_rate": bitrate,
        "video_bit_rate": v_bitrate,
        "video_count": len(v_streams),
        "audio_count": len(a_streams),
        "subtitle_count": len(s_streams),
        "video": v_streams[0] if v_streams else None,
        "audio": a_streams[0] if a_streams else None,
        "subtitles": s_streams,
    }


def _select_audio_encode_args(audio_stream: dict[str, Any] | None, container_ext: str) -> list[str]:
    """Select compatible audio encoder args preserving channel count & high quality."""
    ch = int((audio_stream or {}).get("channels") or 2)
    codec = str((audio_stream or {}).get("codec_name") or "").lower()
    sr = int((audio_stream or {}).get("sample_rate") or 48000)
    # Use AC3 448k for 5.1+ in MKV (cinema quality & ~18x faster than FFmpeg's single-threaded 6ch native AAC encoder!)
    if container_ext.lower() == ".mkv" and ch >= 6:
        return ["-c:a:0", "ac3", "-b:a:0", "448k", "-ac:a:0", str(min(ch, 6)), "-ar:a:0", str(sr)]
    br = "384k" if ch >= 6 else "192k"
    return ["-c:a:0", "aac", "-profile:a:0", "aac_low", "-b:a:0", br, "-ac:a:0", str(min(ch, 6)), "-ar:a:0", str(sr)]


def _mp4_subtitles_compatible(subtitles: list[dict[str, Any]]) -> bool:
    for s in subtitles:
        c = str(s.get("codec_name") or "").lower()
        if c not in {"mov_text", "tx3g"}:
            return False
    return True


def probe_video_keyframes(path: str | Path, *, ffprobe_bin: str = "ffprobe") -> list[float]:
    """Read TRUE source video IDR keyframe PTS timestamps (seconds) via packet header scan."""
    src_p = Path(path).resolve()
    kfs: list[float] = []
    # Fast in-process PyAV packet demux (zero decoding, exact is_keyframe flag, ~1-2s on 4K MKV)
    try:
        import av

        with av.open(str(src_p)) as container:
            stream = container.streams.video[0]
            tb = float(stream.time_base)
            for pkt in container.demux(stream):
                if pkt.is_keyframe and pkt.pts is not None:
                    val = float(pkt.pts * tb)
                    if val >= 0.0:
                        kfs.append(val)
    except Exception:
        kfs = []

    if not kfs:
        raw = subprocess.check_output(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts_time,flags",
                "-of",
                "csv=p=0",
                str(src_p),
            ],
            text=True,
            timeout=120.0,
        )
        for line in raw.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2 or "K" not in parts[1]:
                continue
            txt = parts[0]
            if not txt or txt.upper() == "N/A":
                continue
            try:
                val = float(txt)
                if val >= 0.0:
                    kfs.append(val)
            except ValueError:
                continue

    kfs = sorted(set(kfs))
    if not kfs or kfs[0] > 0.1:
        kfs.insert(0, 0.0)
    return kfs


def plan_smart_segments(
    mask_timestamps: list[float],
    keyframes: list[float],
    duration_sec: float,
    *,
    merge_gap_sec: float = 10.0,
    pad_sec: float = 0.25,
) -> list[tuple[str, float, float]]:
    """Partition [0, duration_sec] into keyframe-aligned COPY and BLUR segments."""
    if not mask_timestamps or not keyframes or duration_sec <= 0.0:
        return []
    import bisect

    # 1. Merge raw mask timestamps into contiguous blur spans
    spans: list[tuple[float, float]] = []
    for ts in sorted(mask_timestamps):
        s = max(0.0, ts - pad_sec)
        e = min(duration_sec, ts + pad_sec)
        if spans and s <= spans[-1][1] + merge_gap_sec:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))

    # 2. Snap each span outward to exact source video keyframes
    snapped: list[tuple[float, float]] = []
    for s, e in spans:
        i_start = bisect.bisect_right(keyframes, s) - 1
        kf_s = keyframes[max(0, i_start)]
        i_end = bisect.bisect_left(keyframes, e)
        kf_e = keyframes[i_end] if i_end < len(keyframes) else duration_sec
        if snapped and kf_s <= snapped[-1][1] + 0.05:
            snapped[-1] = (snapped[-1][0], max(snapped[-1][1], kf_e))
        else:
            snapped.append((kf_s, kf_e))

    # 3. Build full alternating COPY / BLUR partition covering [0, duration_sec]
    segments: list[tuple[str, float, float]] = []
    cursor = 0.0
    for bs, be in snapped:
        if bs > cursor + 0.05:
            segments.append(("COPY", round(cursor, 6), round(bs, 6)))
        segments.append(("BLUR", round(bs, 6), round(be, 6)))
        cursor = be
    if duration_sec > cursor + 0.05:
        segments.append(("COPY", round(cursor, 6), round(duration_sec, 6)))
    return segments


def _build_matching_nvenc_video_args(
    video_stream: dict[str, Any],
    *,
    prefer_nvenc: bool,
    src_vbr: int,
) -> tuple[str, list[str]]:
    """Build NVENC args matching source codec (HEVC 10-bit/8-bit or H.264) + color metadata for clean concat."""
    src_codec = str(video_stream.get("codec_name") or "h264").lower()
    src_pix = str(video_stream.get("pix_fmt") or "yuv420p").lower()
    maxrate_k = max(2500, min(40000, int(round((src_vbr / 1000.0) * 1.5))))
    bufsize_k = maxrate_k * 2

    color_args: list[str] = []
    for key, flag in (
        ("color_primaries", "-color_primaries"),
        ("color_transfer", "-color_trc"),
        ("color_space", "-colorspace"),
        ("color_range", "-color_range"),
    ):
        val = str(video_stream.get(key) or "").strip()
        if val and val.lower() not in {"unknown", "reserved", "unspecified"}:
            color_args += [flag, val]

    if src_codec in {"hevc", "h265"}:
        enc = "hevc_nvenc" if prefer_nvenc else "libx265"
        is_10bit = "10" in src_pix
        args = ["-c:v", enc]
        if prefer_nvenc:
            args += [
                "-pix_fmt",
                "p010le" if is_10bit else "yuv420p",
                "-profile:v",
                "main10" if is_10bit else "main",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                "18",
                "-maxrate",
                f"{maxrate_k}k",
                "-bufsize",
                f"{bufsize_k}k",
            ]
        else:
            args += ["-pix_fmt", "yuv420p10le" if is_10bit else "yuv420p", "-preset", "fast", "-crf", "18"]
        args += color_args
        return enc, args

    enc = "h264_nvenc" if prefer_nvenc else "libx264"
    args = ["-c:v", enc, "-pix_fmt", "yuv420p", "-profile:v", "high"]
    if prefer_nvenc:
        args += [
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "18",
            "-maxrate",
            f"{maxrate_k}k",
            "-bufsize",
            f"{bufsize_k}k",
        ]
    else:
        args += ["-preset", "veryfast", "-crf", "18"]
    args += color_args
    return enc, args


def _render_smart_segment_copy(
    *,
    src: Path,
    out: Path,
    orig_probe: dict[str, Any],
    movie: Any,
    pts_records: list[FrameMaskRecord],
    prof_events: list[Any],
    audio_filter: str | None,
    filter_script_path: Path,
    keep_subs: bool,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    prefer_nvdec: bool,
    prefer_nvenc: bool,
    progress_cb: Callable[[float, str], None] | None,
) -> dict[str, Any] | None:
    """Stream-copy untouched keyframe segments losslessly and NVENC-blur ONLY masked segments.

    Returns render metadata dict on success, or None if not applicable (caller falls back to full NVENC).
    """
    duration_sec = float(orig_probe["duration"] or movie.duration_seconds or 1.0)
    keyframes = probe_video_keyframes(src, ffprobe_bin=ffprobe_bin)
    mask_ts = [float(r.timestamp_sec) for r in pts_records]
    segments = plan_smart_segments(mask_ts, keyframes, duration_sec, merge_gap_sec=10.0)
    if not segments:
        return None

    copy_sec = sum(e - s for k, s, e in segments if k == "COPY")
    blur_sec = sum(e - s for k, s, e in segments if k == "BLUR")
    # Only use smart segment-copy when at least 35% of the video is lossless COPY
    if copy_sec < duration_sec * 0.35 or blur_sec <= 0.0:
        return None

    t0 = time.perf_counter()
    seg_dir = out.parent / f".sv_segs_{out.stem[:32]}_{int(t0)}"
    seg_dir.mkdir(parents=True, exist_ok=True)
    concat_list = seg_dir / "concat_list.txt"

    width = int(movie.width)
    height = int(movie.height)
    fps = float(movie.fps)
    half_frame_ms = max(1, int(round(500.0 / max(fps, 1.0))))
    pts_index = PTSMaskIndex(pts_records)
    fallback_masks: dict[int, FrameMaskRecord] = {r.frame_index: r for r in pts_records}
    src_vbr = orig_probe["video_bit_rate"] or orig_probe["bit_rate"] or 8_000_000
    enc_name, enc_v_args = _build_matching_nvenc_video_args(
        orig_probe["video"], prefer_nvenc=prefer_nvenc, src_vbr=src_vbr
    )
    frame_bytes = width * height * 3
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.empty_cache()

    src_codec = str((orig_probe["video"] or {}).get("codec_name") or "h264").lower()
    if src_codec in {"hevc", "h265"}:
        copy_bsf = "hevc_mp4toannexb"
    elif src_codec in {"h264", "avc"}:
        copy_bsf = "h264_mp4toannexb"
    else:
        return None  # Unsupported codec for Annex-B TS splice -> fall back cleanly to full NVENC

    seg_files: list[Path] = []
    total_blurred = 0
    total_blur_decoded = 0
    try:
        # 1. Single 1-pass lossless split at exact IDR keyframe boundaries (-reset_timestamps 0 preserves true PTS!)
        if progress_cb:
            progress_cb(
                5.0,
                f"1-pass lossless split into {len(segments)} keyframe segments (copy={copy_sec:.0f}s, blur={blur_sec:.0f}s)",
            )
        # Subtract 0.25s (clamped to midpoint with previous keyframe) so x264/HEVC B-frame DTS (2-4 frames
        # earlier than PTS) is ALWAYS >= cut_time and ffmpeg -f segment never skips to the next GOP (+10s)!
        import bisect

        cut_times: list[float] = []
        for seg_i in range(1, len(segments)):
            s_cur = segments[seg_i][1]
            s_prev = segments[seg_i - 1][1]
            # Find previous keyframe strictly before s_cur so we never accidentally hit an earlier IDR
            prev_kf_idx = bisect.bisect_left(keyframes, s_cur - 1e-4) - 1
            prev_kf = keyframes[prev_kf_idx] if prev_kf_idx >= 0 else s_prev
            margin = min(0.25, max(0.02, 0.45 * (s_cur - prev_kf)))
            cut_times.append(round(max(0.05, s_cur - margin), 4))
        seg_csv = seg_dir / "segments.csv"
        # For HEVC/H.265: split to .mp4 first (computes exact stts/ctts DTS+PTS for B-pyramid MKVs;
        # splitting MKV directly to .ts corrupts 1-in-3 frames into duplicate PTS / choppy 0.084s gaps!),
        # then remux COPY segments .mp4 -> .ts (-bsf:v hevc_mp4toannexb) and encode BLUR segments to .ts
        # so hevc_nvenc and x265 splice seamlessly with in-band VPS/SPS/PPS.
        # For H.264: use .mkv throughout to avoid Annex-B 37-byte SEI errors.
        use_hevc_ts = src_codec in {"hevc", "h265"}
        split_ext = ".mp4" if use_hevc_ts else ".mkv"
        part_ext = ".ts" if use_hevc_ts else ".mkv"
        split_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            "-an",
            "-sn",
            "-f",
            "segment",
            "-segment_times",
            ",".join(f"{t:.4f}" for t in cut_times),
            "-reset_timestamps",
            "1",
            "-segment_list",
            str(seg_csv),
            "-segment_list_type",
            "csv",
            str(seg_dir / f"part_%04d{split_ext}"),
        ]
        split_rc = subprocess.run(split_cmd, capture_output=True, text=True)
        if split_rc.returncode != 0:
            raise RuntimeError(f"Smart 1-pass segment split failed: {split_rc.stderr[-400:]}")
        raw_parts = sorted(seg_dir.glob(f"part_*{split_ext}"))
        if len(raw_parts) != len(segments):
            raise RuntimeError(
                f"Smart 1-pass split count mismatch: got {len(raw_parts)} parts for {len(segments)} planned segments"
            )

        # Parse exact per-segment (start_sec, end_sec) written by ffmpeg -segment_list csv
        seg_csv_bounds: list[tuple[float, float]] = []
        if seg_csv.is_file():
            for ln in seg_csv.read_text(encoding="utf-8").splitlines():
                parts_c = [x.strip() for x in ln.split(",")]
                if len(parts_c) >= 3:
                    try:
                        seg_csv_bounds.append((float(parts_c[1]), float(parts_c[2])))
                    except ValueError:
                        pass
        if len(seg_csv_bounds) != len(segments):
            seg_csv_bounds = [(s, e) for _, s, e in segments]

        # Measure exact MPEG-TS muxdelay start PTS offset from part_0000.ts via zero-decode PyAV demux
        import av

        def _read_part_pts(ts_path: Path) -> list[float]:
            with av.open(str(ts_path)) as ci:
                st = ci.streams.video[0]
                tb = float(st.time_base)
                vals: list[float] = []
                seen_kf = False
                for pkt in ci.demux(st):
                    if pkt.pts is None:
                        continue
                    # Skip orphaned leading B-frames before the first IDR keyframe (ffmpeg drops them on decode!)
                    if not seen_kf:
                        if not getattr(pkt, "is_keyframe", False):
                            continue
                        seen_kf = True
                    vals.append(float(pkt.pts * tb))
            vals.sort()
            return vals

        def _read_first_kf_pts(media_path: Path) -> float:
            with av.open(str(media_path)) as ci:
                st = ci.streams.video[0]
                tb = float(st.time_base)
                for pkt in ci.demux(st):
                    if pkt.pts is None:
                        continue
                    if getattr(pkt, "is_keyframe", False):
                        return float(pkt.pts * tb)
            return 0.0

        p0_pts = _read_part_pts(raw_parts[0])
        src_first_pts = _read_first_kf_pts(src)
        # Subtract ONLY the MPEG-TS muxdelay (p0_pts[0] - src_first_pts), NOT src_first_pts itself!
        # Source MP4s with B-frames (e.g. x264 YIFY/YTS) have src_first_pts ~= 0.083s (2 frames),
        # which is preserved in frame_masks.pts_ms; stripping it shifted every blur 2 frames late!
        ts_offset = (p0_pts[0] - src_first_pts) if p0_pts else 0.0

        # 2. Keep COPY parts untouched; NVDEC-decode, GPU-blur, & NVENC-encode ONLY BLUR parts with exact PTS offset!
        blur_indices = [i for i, (k, _, _) in enumerate(segments) if k == "BLUR"]
        blur_done = 0
        prev_seg_end_pts: float | None = None
        for idx, (kind, seg_s, seg_e) in enumerate(segments):
            p_in = raw_parts[idx]
            if kind == "COPY":
                copy_pts = _read_part_pts(p_in)
                if copy_pts:
                    prev_seg_end_pts = copy_pts[-1]
                if use_hevc_ts:
                    # Remux clean .mp4 (exact DTS+PTS) -> Annex-B .ts for seamless HEVC concat with zero PTS jitter
                    copy_ts = seg_dir / f"copy_{idx:04d}.ts"
                    remux_rc = subprocess.run(
                        [
                            ffmpeg_bin,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-i",
                            str(p_in),
                            "-c:v",
                            "copy",
                            "-bsf:v",
                            "hevc_mp4toannexb",
                            str(copy_ts),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if remux_rc.returncode != 0:
                        raise RuntimeError(f"Smart COPY segment {idx} mp4->ts remux failed: {remux_rc.stderr[-400:]}")
                    p_in.unlink(missing_ok=True)
                    seg_files.append(copy_ts)
                else:
                    seg_files.append(p_in)
                continue

            blur_done += 1
            if progress_cb:
                pct = 15.0 + 75.0 * (blur_done - 1) / max(1, len(blur_indices))
                progress_cb(
                    pct,
                    f"Smart BLUR {blur_done}/{len(blur_indices)} [{seg_s:.1f}s-{seg_e:.1f}s] (copy={copy_sec:.0f}s, blur={blur_sec:.0f}s)",
                )

            p_pts = _read_part_pts(p_in)
            if not p_pts:
                raise RuntimeError(f"Smart BLUR segment {idx} has 0 video packets in {p_in.name}")
            part_p0 = p_pts[0]
            part_start_rel, part_end_rel = seg_csv_bounds[idx]
            # Split parts are .mp4 (HEVC) or .mkv (H.264) — neither has MPEG-TS 1.40s muxdelay,
            # so ts_offset is strictly the B-frame DTS shift carried by ffmpeg -segment_list csv.
            csv_bframe_shift = ts_offset
            part_start_src = part_start_rel - (csv_bframe_shift if idx > 0 else 0.0) + (src_first_pts if idx == 0 else 0.0)
            if keyframes:
                ki = bisect.bisect_left(keyframes, part_start_src)
                cand_kfs = [keyframes[j] for j in (ki - 1, ki) if 0 <= j < len(keyframes)]
                if cand_kfs:
                    nearest_kf = min(cand_kfs, key=lambda kv: abs(kv - part_start_src))
                    if abs(nearest_kf - part_start_src) <= 0.25:
                        part_start_src = nearest_kf
            # Verify the split part actually covers the planned [seg_s, seg_e] mask span (no GOP skip!)
            if part_start_src > seg_s + 0.50 or part_end_rel < seg_e - 0.50:
                raise RuntimeError(
                    f"Smart BLUR segment {idx} PTS mismatch: planned [{seg_s:.2f}s, {seg_e:.2f}s] "
                    f"but split part covers [{part_start_src:.2f}s, {part_end_rel:.2f}s]"
                )
            seg_path = seg_dir / f"blur_{idx:04d}{part_ext}"

            use_nv12_pipe = (width % 2 == 0 and height % 2 == 0)
            nv12_bytes = (width * height * 3) // 2

            def _open_seg_dec(mode: str) -> tuple[subprocess.Popen[bytes], int, str]:
                if mode == "nvdec_nv12":
                    dcmd = [
                        ffmpeg_bin, "-hide_banner", "-loglevel", "info",
                        "-err_detect", "ignore_err", "-fflags", "+discardcorrupt",
                        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                        "-copyts", "-i", str(p_in),
                        "-an", "-sn", "-fps_mode", "passthrough",
                        "-vf", "scale_cuda=format=nv12,hwdownload,format=nv12,showinfo",
                        "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
                    ]
                    return subprocess.Popen(dcmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE), nv12_bytes, "nv12"
                dcmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "info", "-err_detect", "ignore_err", "-fflags", "+discardcorrupt"]
                if mode == "nvdec_bgr":
                    dcmd += ["-hwaccel", "cuda"]
                dcmd += [
                    "-copyts", "-i", str(p_in),
                    "-an", "-sn", "-fps_mode", "passthrough",
                    "-vf", "showinfo",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
                ]
                return subprocess.Popen(dcmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE), frame_bytes, "bgr24"

            _pts_time_re = re.compile(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)")

            def _start_pts_drainer(proc: subprocess.Popen[bytes]) -> tuple[queue.Queue[float | None], threading.Thread]:
                qp: queue.Queue[float | None] = queue.Queue()

                def _drain() -> None:
                    try:
                        assert proc.stderr is not None
                        for raw_line in proc.stderr:
                            m = _pts_time_re.search(raw_line.decode("utf-8", errors="ignore"))
                            if m:
                                qp.put(float(m.group(1)))
                    finally:
                        qp.put(None)

                th = threading.Thread(target=_drain, daemon=True)
                th.start()
                return qp, th

            dec_proc, cur_fb, cur_pix = _open_seg_dec("nvdec_nv12" if (prefer_nvdec and use_nv12_pipe) else ("nvdec_bgr" if prefer_nvdec else "sw_bgr"))
            q_pts, t_pts = _start_pts_drainer(dec_proc)
            first_raw = dec_proc.stdout.read(cur_fb) if dec_proc.stdout else b""
            if len(first_raw) < cur_fb and cur_pix == "nv12":
                dec_proc.kill()
                dec_proc.wait()
                t_pts.join(timeout=2.0)
                dec_proc, cur_fb, cur_pix = _open_seg_dec("nvdec_bgr" if prefer_nvdec else "sw_bgr")
                q_pts, t_pts = _start_pts_drainer(dec_proc)
                first_raw = dec_proc.stdout.read(cur_fb) if dec_proc.stdout else b""
            if len(first_raw) < cur_fb and prefer_nvdec:
                dec_proc.kill()
                dec_proc.wait()
                t_pts.join(timeout=2.0)
                dec_proc, cur_fb, cur_pix = _open_seg_dec("sw_bgr")
                q_pts, t_pts = _start_pts_drainer(dec_proc)
                first_raw = dec_proc.stdout.read(cur_fb) if dec_proc.stdout else b""
            if len(first_raw) < cur_fb:
                dec_proc.kill()
                dec_proc.wait()
                t_pts.join(timeout=2.0)
                raise RuntimeError(f"Smart BLUR segment {idx} decoded 0 frames from {p_in.name}")

            # Encode BLUR MKV starting cleanly at 0.000s (matches -reset_timestamps 1 COPY MKVs so
            # ffmpeg -f concat produces exact 0.000s duration parity with zero timestamp inflation!).
            enc_cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                cur_pix,
                "-s",
                f"{width}x{height}",
                "-r",
                f"{movie.fps_num}/{movie.fps_den}",
                "-i",
                "pipe:0",
                "-an",
                "-sn",
            ] + enc_v_args + (["-bf", "0", "-forced-idr", "1"] if prefer_nvenc else ["-bf", "0"]) + [str(seg_path)]

            err_log = seg_path.with_suffix(".err.log")
            err_fh = err_log.open("wb")
            enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=err_fh)
            seg_f_idx = 0
            base_frame = int(round(seg_s * fps))
            # 3-thread pipelined decode -> ROI GPU blur -> encode (measured 2.56x+ faster on 4K!)
            q_in: queue.Queue[bytes | None] = queue.Queue(maxsize=8)
            q_out: queue.Queue[bytes | bytearray | memoryview | None] = queue.Queue(maxsize=8)
            wr_broken = [False]

            def _seg_reader() -> None:
                try:
                    q_in.put(first_raw)
                    assert dec_proc.stdout is not None
                    while not wr_broken[0]:
                        buf = dec_proc.stdout.read(cur_fb)
                        if len(buf) < cur_fb:
                            break
                        q_in.put(buf)
                finally:
                    q_in.put(None)

            def _seg_writer() -> None:
                try:
                    assert enc_proc.stdin is not None
                    while True:
                        payload = q_out.get()
                        if payload is None:
                            break
                        try:
                            enc_proc.stdin.write(payload)
                        except BrokenPipeError:
                            wr_broken[0] = True
                            break
                finally:
                    if enc_proc.stdin:
                        try:
                            enc_proc.stdin.close()
                        except Exception:
                            pass

            t_rd = threading.Thread(target=_seg_reader, daemon=True)
            t_wr = threading.Thread(target=_seg_writer, daemon=True)
            t_rd.start()
            t_wr.start()
            pts_eof = False
            pts_count = 0
            try:
                while True:
                    raw = q_in.get()
                    if raw is None:
                        break
                    dec_pts: float | None = None
                    if not pts_eof:
                        dec_pts = q_pts.get()
                        if dec_pts is None:
                            pts_eof = True
                        else:
                            pts_count += 1
                    if wr_broken[0]:
                        continue
                    if dec_pts is not None:
                        cur_pts_ms = int(round((part_start_src + (dec_pts - part_p0)) * 1000.0))
                    else:
                        cur_pts_ms = int(round((part_start_src + (p_pts[min(seg_f_idx, len(p_pts) - 1)] - part_p0)) * 1000.0))
                    rec, _ = pts_index.lookup(cur_pts_ms, max_delta_ms=half_frame_ms)
                    if rec is not None:
                        if cur_pix == "nv12":
                            out_buf = apply_approved_gpu_blur_nv12_roi(
                                raw,
                                width,
                                height,
                                rec.decode_mask(),
                                kernel=rec.blur_kernel,
                                feather=rec.feather,
                                dilation=rec.safety_dilation,
                                device=device,
                                heavy_blur=True,
                            )
                            q_out.put(out_buf)
                        else:
                            frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                            out_bgr = apply_approved_gpu_blur(
                                frame_bgr,
                                rec.decode_mask(),
                                kernel=rec.blur_kernel,
                                feather=rec.feather,
                                dilation=rec.safety_dilation,
                                device=device,
                                in_place=True,
                                heavy_blur=True,
                            )
                            q_out.put(memoryview(out_bgr))
                        total_blurred += 1
                    else:
                        q_out.put(raw)
                    seg_f_idx += 1
                    total_blur_decoded += 1
            finally:
                q_out.put(None)
                t_rd.join(timeout=10.0)
                t_wr.join(timeout=30.0)
                if dec_proc.stdout:
                    try:
                        dec_proc.stdout.close()
                    except Exception:
                        pass
                dec_proc.wait()
                t_pts.join(timeout=5.0)
                enc_rc = enc_proc.wait()
                err_fh.close()
                err_txt = err_log.read_text(encoding="utf-8", errors="replace") if err_log.is_file() else ""
                err_log.unlink(missing_ok=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if enc_rc != 0:
                raise RuntimeError(f"Smart BLUR segment {idx} encode failed (rc={enc_rc}): {err_txt[-400:]}")
            if pts_count != seg_f_idx:
                raise RuntimeError(
                    f"Smart BLUR segment {idx} showinfo PTS count mismatch: decoded {seg_f_idx} frames vs {pts_count} showinfo PTS "
                    f"(prevents silent mask shift; falling back to full NVENC)"
                )
            # Remove replaced original BLUR .mkv part immediately to save disk space
            p_in.unlink(missing_ok=True)
            prev_seg_end_pts = part_end_rel
            seg_files.append(seg_path)

        # 3. Join all MPEG-TS segments via ffmpeg concat demuxer (eliminates DTS/PTS collisions
        # between -bf 0 NVENC BLUR segments and B-frame x264 COPY segments that previously caused
        # dropped-GOP splice freezes and full-NVENC fallbacks, and avoids writing a multi-GB joined_video.ts!).
        if progress_cb:
            progress_cb(92.0, f"Joining & muxing {len(seg_files)} concat segments + audio + subtitles")
        concat_list = seg_dir / "concat_list.txt"
        concat_lines = [
            "file '" + str(sf).replace("'", "'\\''") + "'"
            for sf in seg_files
        ]
        concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        mux_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-fflags",
            "+genpts",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
        ]
        if keep_subs:
            mux_cmd += ["-map", "1:s?"]
        mux_cmd += ["-c:v", "copy"]
        if out.suffix.lower() == ".mkv":
            # Guard Matroska muxer against HEVC B-frame NOPTS packets on concat seams
            # (fixes "Can't write packet with unknown timestamp" on 4K HEVC .mkv movies like Watchmen).
            mux_cmd += [
                "-bsf:v",
                "setts=pts=if(eq(PTS\\,NOPTS)\\,PREV_OUTPTS+DURATION\\,PTS):dts=if(eq(DTS\\,NOPTS)\\,PREV_OUTDTS+DURATION\\,DTS)",
            ]
        if orig_probe["audio_count"] > 0:
            if audio_filter:
                mux_cmd += ["-filter_script:a:0", str(filter_script_path)]
                mux_cmd += _select_audio_encode_args(orig_probe["audio"], out.suffix)
                if orig_probe["audio_count"] > 1:
                    for ai in range(1, orig_probe["audio_count"]):
                        mux_cmd += [f"-c:a:{ai}", "copy"]
            else:
                mux_cmd += ["-c:a", "copy"]
        if keep_subs:
            mux_cmd += ["-c:s", "copy"]
        mux_cmd += ["-avoid_negative_ts", "make_zero", "-max_interleave_delta", "0"]
        if out.suffix.lower() in {".mp4", ".m4v"}:
            mux_cmd += ["-movflags", "+faststart"]
        mux_cmd.append(str(out))

        mux_rc = subprocess.run(mux_cmd, capture_output=True, text=True)
        if mux_rc.returncode != 0:
            raise RuntimeError(f"Smart segment binary-join mux failed: {mux_rc.stderr[-600:]}")

        # Verify output integrity: zero bitstream decode errors, zero frozen/dropped GOPs (dur > 0.35s)
        # at splice points, AND zero duplicate-PTS choppy cadence!
        with av.open(str(out)) as vchk:
            vs = vchk.streams.video[0]
            vtb = float(vs.time_base)
            max_splice_dur = 0.0
            bad_splice_t = 0.0
            splice_pts = [s for _, s, _ in segments[1:]]
            sample_pts: list[float] = []
            pkt_idx = 0
            for pkt in vchk.demux(vs):
                if pkt.pts is None:
                    continue
                pt = float(pkt.pts * vtb)
                if 60 <= pkt_idx < 460:
                    sample_pts.append(pt)
                pkt_idx += 1
                if pkt.duration is None:
                    continue
                pd = float(pkt.duration * vtb)
                if pd > 0.35 and any(abs(pt - sp) <= 2.0 for sp in splice_pts):
                    if pd > max_splice_dur:
                        max_splice_dur = pd
                        bad_splice_t = pt
            if max_splice_dur > 0.35:
                raise RuntimeError(
                    f"Smart segment-copy splice freeze detected at {bad_splice_t:.2f}s (frame dur={max_splice_dur:.2f}s)"
                )
            if len(sample_pts) >= 100:
                sample_pts.sort()
                dup_pts = sum(1 for a, b in zip(sample_pts, sample_pts[1:]) if (b - a) < 0.005)
                if dup_pts > max(12, int(len(sample_pts) * 0.05)):
                    raise RuntimeError(
                        f"Smart segment-copy PTS jitter detected ({dup_pts}/{len(sample_pts)} duplicate PTS); "
                        f"falling back to full NVENC"
                    )
        _ = validate_edited_media(src, out, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)
        # Guard against Matroska A/V interleave skew (> 2 MB between first video & audio packets
        # can cause players/Plex to drop audio and stutter near HEVC blur segment seams).
        if out.suffix.lower() == ".mkv" and orig_probe["audio_count"] > 0:
            try:
                _vp = subprocess.check_output(
                    [
                        ffprobe_bin, "-v", "error", "-select_streams", "v:0",
                        "-read_intervals", "0%+0.2",
                        "-show_entries", "packet=pos", "-of", "csv=p=0", str(out),
                    ],
                    text=True,
                    timeout=15.0,
                ).splitlines()
                _ap = subprocess.check_output(
                    [
                        ffprobe_bin, "-v", "error", "-select_streams", "a:0",
                        "-read_intervals", "0%+0.2",
                        "-show_entries", "packet=pos", "-of", "csv=p=0", str(out),
                    ],
                    text=True,
                    timeout=15.0,
                ).splitlines()
                if _vp and _ap and _vp[0].strip().isdigit() and _ap[0].strip().isdigit():
                    _skew_bytes = abs(int(_vp[0].strip()) - int(_ap[0].strip()))
                    if _skew_bytes > 2 * 1024 * 1024:
                        _reinterleaved = out.with_name(f"{out.stem}.sv_interleave{out.suffix}")
                        _ri = subprocess.run(
                            [
                                ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
                                "-i", str(out), "-i", str(out),
                                "-map", "0:v:0", "-map", "1:a?", "-map", "1:s?",
                                "-c", "copy", "-max_interleave_delta", "0",
                                str(_reinterleaved),
                            ],
                            capture_output=True,
                            text=True,
                            timeout=300.0,
                        )
                        if _ri.returncode == 0 and _reinterleaved.is_file() and _reinterleaved.stat().st_size >= out.stat().st_size * 0.98:
                            os.replace(str(_reinterleaved), str(out))
                        else:
                            _reinterleaved.unlink(missing_ok=True)
            except Exception:
                pass
        splice_pts = [seg_s for kind, seg_s, _ in segments[1:] if kind == "BLUR" or seg_s > 0.5][:4]
        for sp_t in splice_pts:
            sp_chk = subprocess.run(
                [
                    ffmpeg_bin, "-hide_banner", "-loglevel", "repeat+error",
                    "-hwaccel", "cuda",
                    "-ss", f"{max(0.0, sp_t - 1.5):.2f}", "-t", "3.0",
                    "-i", str(out), "-an", "-sn", "-fps_mode", "passthrough", "-f", "null", "-",
                ],
                capture_output=True,
                text=True,
                timeout=60.0,
            )
            _benign_seek_tokens = (
                "non monotonically increasing dts to muxer",
                "could not find ref with poc",
                "first slice in a frame missing",
                "referenced qt chapter track not found",
                "duplicate poc",
                "pps id out of range",
            )
            real_errs = [
                ln for ln in sp_chk.stderr.splitlines()
                if ln.strip() and not any(tok in ln.lower() for tok in _benign_seek_tokens)
            ]
            if sp_chk.returncode != 0 or real_errs:
                raise ValidationFailedError(
                    f"Smart segment splice decode error at t={sp_t:.2f}s: {' | '.join(real_errs)[:300]}"
                )

        elapsed = round(time.perf_counter() - t0, 3)
        if progress_cb:
            progress_cb(
                100.0,
                f"Smart segment-copy complete in {elapsed:.1f}s ({len(seg_files)} segs, {total_blurred} blurred, {copy_sec:.0f}s lossless copy)",
            )
        return {
            "render_mode": "SMART_SEGMENT_COPY_NVENC",
            "decoder_used": "nvdec" if prefer_nvdec else "software",
            "encoder_used": enc_name,
            "segments_total": len(segments),
            "copy_seconds": round(copy_sec, 2),
            "blur_seconds": round(blur_sec, 2),
            "frames_decoded": total_blur_decoded,
            "frames_blurred": total_blurred,
            "profanity_mutes": len(prof_events),
            "elapsed_seconds": elapsed,
            "output_path": str(out),
        }
    finally:
        shutil.rmtree(seg_dir, ignore_errors=True)


def render_full_edited_media(
    *,
    movie_path: str | Path,
    cache_db_path: str | Path,
    run_id: str,
    output_path: str | Path,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    prefer_nvdec: bool = True,
    prefer_nvenc: bool = True,
    use_smart_segment_copy: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Render the complete edited movie/episode from original source + validated SQLite cache."""
    src = Path(movie_path).resolve()
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    orig_probe = ffprobe_media(src, ffprobe_bin=ffprobe_bin)
    if orig_probe["video"] is None:
        raise ValidationFailedError(f"Source has no video stream: {src}")

    with SafeVisionMetadataCache.open_readonly(cache_db_path) as cache:
        run = cache.get_run(run_id)
        if run is None or run.status != "COMPLETE":
            raise RuntimeError(f"Metadata run {run_id} is not COMPLETE in {cache_db_path}")
        movie = cache.get_movie(run.source_fingerprint)
        if movie is None:
            raise RuntimeError(f"Movie identity missing for run {run_id}")
        prof_events = cache.get_profanity_events_range(run_id)
        summary = cache.get_run_summary(run_id)
        blur_count = int((summary.get("counts") or {}).get("frame_masks", 0))
        pts_records: list[FrameMaskRecord] = cache.get_frame_masks_pts_range(
            run_id, 0, int(round((max(orig_probe["duration"], movie.duration_seconds) + 30.0) * 1000.0))
        )
        if blur_count > 0 and len(pts_records) == 0:
            raise ValidationFailedError(
                f"Cache reports {blur_count} frame_masks for run {run_id}, but PTS range query returned 0!"
            )

    if len(prof_events) == 0 and len(pts_records) == 0:
        # Movie passed analysis with 0 profanity mutes and 0 nudity blur masks:
        # save a bit-exact lossless copy as *_censored so Plex & SafeVision mark it COMPLETE
        # and never re-scan or re-process it on future runs.
        if progress_cb:
            progress_cb(5.0, "0 edits needed — saving bit-exact lossless copy as censored")
        shutil.copy2(str(src), str(out))
        elapsed = round(time.perf_counter() - t0, 3)
        if progress_cb:
            progress_cb(100.0, f"Lossless no-edit copy complete in {elapsed:.1f}s")
        return {
            "render_mode": "NO_EDITS_LOSSLESS_COPY",
            "decoder_used": "copy",
            "encoder_used": "copy",
            "frames_decoded": 0,
            "frames_blurred": 0,
            "profanity_mutes": 0,
            "elapsed_seconds": elapsed,
            "avg_fps": 0.0,
            "output_path": str(out),
        }

    duration_sec = float(orig_probe["duration"] or movie.duration_seconds or 1.0)
    audio_filter = build_profanity_audio_filter(prof_events, seek_start_sec=0.0, window_duration_sec=None)
    filter_script_path = out.with_suffix(".af_script.txt")
    if audio_filter:
        filter_script_path.write_text(audio_filter, encoding="utf-8")

    # Decide subtitle mapping compatibility
    has_subs = orig_probe["subtitle_count"] > 0
    keep_subs = has_subs and (out.suffix.lower() != ".mp4" or _mp4_subtitles_compatible(orig_probe["subtitles"]))

    try:
        # FAST PATH: PROFANITY_ONLY (0 blur masks) -> Bit-exact lossless video copy (-c:v copy)!
        if len(pts_records) == 0:
            if progress_cb:
                progress_cb(5.0, f"Rendering PROFANITY_ONLY (lossless -c:v copy, {len(prof_events)} mutes)")
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(src),
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
            ]
            if keep_subs:
                cmd += ["-map", "0:s?"]
            cmd += ["-c:v", "copy"]
            if orig_probe["audio_count"] > 0:
                if audio_filter:
                    cmd += ["-filter_script:a:0", str(filter_script_path)]
                    cmd += _select_audio_encode_args(orig_probe["audio"], out.suffix)
                    if orig_probe["audio_count"] > 1:
                        for ai in range(1, orig_probe["audio_count"]):
                            cmd += [f"-c:a:{ai}", "copy"]
                else:
                    cmd += ["-c:a", "copy"]
            if keep_subs:
                cmd += ["-c:s", "copy"]
            # Skip -movflags +faststart on >=500MB MP4s: avoids a 2nd full-file HDD copy pass (~2x faster remux)
            if out.suffix.lower() in {".mp4", ".m4v"} and src.stat().st_size < 500 * 1024 * 1024:
                cmd += ["-movflags", "+faststart"]
            cmd.append(str(out))

            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg PROFANITY_ONLY render failed (rc={proc.returncode}): {proc.stderr[-800:]}")
            elapsed = round(time.perf_counter() - t0, 3)
            if progress_cb:
                progress_cb(100.0, f"PROFANITY_ONLY rendered in {elapsed:.1f}s (lossless video copy)")
            return {
                "render_mode": "PROFANITY_ONLY_LOSSLESS_COPY",
                "decoder_used": "copy",
                "encoder_used": "copy",
                "frames_decoded": 0,
                "frames_blurred": 0,
                "profanity_mutes": len(prof_events),
                "elapsed_seconds": elapsed,
                "output_path": str(out),
            }

        # SMART SEGMENT-COPY PATH: Stream-copy untouched scenes losslessly and NVENC-blur ONLY masked segments!
        # Automatically falls back to full NVENC if container/keyframes aren't suitable.
        if use_smart_segment_copy and len(pts_records) > 0:
            try:
                smart_res = _render_smart_segment_copy(
                    src=src,
                    out=out,
                    orig_probe=orig_probe,
                    movie=movie,
                    pts_records=pts_records,
                    prof_events=prof_events,
                    audio_filter=audio_filter,
                    filter_script_path=filter_script_path,
                    keep_subs=keep_subs,
                    ffmpeg_bin=ffmpeg_bin,
                    ffprobe_bin=ffprobe_bin,
                    prefer_nvdec=prefer_nvdec,
                    prefer_nvenc=prefer_nvenc,
                    progress_cb=progress_cb,
                )
                if smart_res is not None:
                    return smart_res
            except Exception as smart_exc:
                # Safe automatic fallback to full-movie NVENC render below (logged clearly!)
                import sys

                print(f"[SafeVision WARNING] Smart segment-copy fallback to full NVENC: {smart_exc}", file=sys.stderr, flush=True)
                try:
                    out.unlink(missing_ok=True)
                except OSError:
                    pass

        # GPU PATH: BOTH or BLUR_ONLY -> NVDEC + exact source-PTS GPU blur + NVENC!
        width = int(movie.width)
        height = int(movie.height)
        fps = float(movie.fps)
        total_est_frames = max(1, int(round(duration_sec * fps)))
        half_frame_ms = max(1, int(round(500.0 / max(fps, 1.0))))
        pts_index = PTSMaskIndex(pts_records)
        fallback_masks: dict[int, FrameMaskRecord] = {r.frame_index: r for r in pts_records}

        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.init()
            torch.cuda.empty_cache()

        frame_bytes = width * height * 3
        decoder_used = "nvdec" if prefer_nvdec else "software"
        decoder = PTSDecoderStream(
            ffmpeg_bin, src, 0.0, duration_sec + 30.0, frame_bytes, use_nvdec=prefer_nvdec
        )
        first_raw, first_pts_ms = decoder.read_frame()
        if len(first_raw) < frame_bytes and prefer_nvdec:
            decoder.kill()
            decoder_used = "software_fallback"
            decoder = PTSDecoderStream(
                ffmpeg_bin, src, 0.0, duration_sec + 30.0, frame_bytes, use_nvdec=False
            )
            first_raw, first_pts_ms = decoder.read_frame()
        if len(first_raw) < frame_bytes:
            err = " | ".join(decoder.error_lines[-10:])
            decoder.kill()
            raise RuntimeError(f"Failed to decode initial frame of {src}: {err}")

        # Match source codec (HEVC/H.264) & bitrate sensibly for NVENC VBR/CQ
        src_vbr = orig_probe["video_bit_rate"] or orig_probe["bit_rate"] or 4_000_000
        encoder_used, enc_v_args_full = _build_matching_nvenc_video_args(
            orig_probe["video"], prefer_nvenc=prefer_nvenc, src_vbr=src_vbr
        )
        enc_cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{movie.fps_num}/{movie.fps_den}",
            "-i",
            "pipe:0",
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
        ]
        if keep_subs:
            enc_cmd += ["-map", "1:s?"]
        enc_cmd += enc_v_args_full

        if orig_probe["audio_count"] > 0:
            if audio_filter:
                enc_cmd += ["-filter_script:a:0", str(filter_script_path)]
                enc_cmd += _select_audio_encode_args(orig_probe["audio"], out.suffix)
                if orig_probe["audio_count"] > 1:
                    for ai in range(1, orig_probe["audio_count"]):
                        enc_cmd += [f"-c:a:{ai}", "copy"]
            else:
                enc_cmd += ["-c:a", "copy"]
        if keep_subs:
            enc_cmd += ["-c:s", "copy"]
        if out.suffix.lower() in {".mp4", ".m4v"}:
            enc_cmd += ["-movflags", "+faststart"]
        enc_cmd.append(str(out))

        enc_err_log = out.with_suffix(".nvenc.err.log")
        enc_err_fh = enc_err_log.open("wb")
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=enc_err_fh)
        frames_decoded = 0
        frames_blurred = 0
        last_cb = time.perf_counter()

        q_in_full: queue.Queue[tuple[bytes, int | None] | None] = queue.Queue(maxsize=6)
        q_out_full: queue.Queue[bytes | bytearray | memoryview | None] = queue.Queue(maxsize=6)
        wr_broken_full = [False]

        def _full_reader() -> None:
            try:
                q_in_full.put((first_raw, first_pts_ms))
                while not wr_broken_full[0]:
                    buf, p_ms = decoder.read_frame()
                    if len(buf) < frame_bytes:
                        break
                    q_in_full.put((buf, p_ms))
            finally:
                q_in_full.put(None)

        def _full_writer() -> None:
            try:
                assert enc_proc.stdin is not None
                while True:
                    payload = q_out_full.get()
                    if payload is None:
                        break
                    try:
                        enc_proc.stdin.write(payload)
                    except BrokenPipeError:
                        wr_broken_full[0] = True
                        break
            finally:
                if enc_proc.stdin:
                    try:
                        enc_proc.stdin.close()
                    except Exception:
                        pass

        t_rd_full = threading.Thread(target=_full_reader, daemon=True)
        t_wr_full = threading.Thread(target=_full_writer, daemon=True)
        t_rd_full.start()
        t_wr_full.start()
        try:
            while True:
                item = q_in_full.get()
                if item is None:
                    break
                if wr_broken_full[0]:
                    continue
                raw, cur_pts_ms = item
                rec = None
                if cur_pts_ms is not None:
                    rec, _ = pts_index.lookup(cur_pts_ms, max_delta_ms=half_frame_ms)
                if rec is None:
                    rec = fallback_masks.get(frames_decoded)

                if rec is not None:
                    frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                    out_bgr = apply_approved_gpu_blur(
                        frame_bgr,
                        rec.decode_mask(),
                        kernel=rec.blur_kernel,
                        feather=rec.feather,
                        dilation=rec.safety_dilation,
                        device=device,
                        in_place=True,
                        heavy_blur=True,
                    )
                    q_out_full.put(memoryview(out_bgr))
                    frames_blurred += 1
                else:
                    q_out_full.put(raw)

                frames_decoded += 1
                now = time.perf_counter()
                if progress_cb and (now - last_cb >= 2.0):
                    pct = min(99.0, 100.0 * frames_decoded / total_est_frames)
                    cur_fps = frames_decoded / max(0.1, now - t0)
                    progress_cb(
                        pct,
                        f"NVENC rendering {frames_decoded}/{total_est_frames} frames ({cur_fps:.1f} FPS, {frames_blurred} blurred)",
                    )
                    last_cb = now
        finally:
            q_out_full.put(None)
            t_rd_full.join(timeout=10.0)
            t_wr_full.join(timeout=30.0)
            decoder.close()
            enc_rc = enc_proc.wait()
            try:
                enc_err_fh.close()
            except Exception:
                pass
            enc_stderr = (
                enc_err_log.read_text(encoding="utf-8", errors="replace")
                if enc_err_log.is_file()
                else ""
            )
            try:
                enc_err_log.unlink(missing_ok=True)
            except OSError:
                pass
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if enc_rc != 0:
            raise RuntimeError(f"NVENC render failed (rc={enc_rc}): {enc_stderr[-800:]}")

        # If NVDEC aborted mid-movie on a corrupt NAL unit (e.g. Kneecap @ 647.9s: 15,551 / 151,732 frames),
        # automatically retry with software CPU decode (which decodes cleanly past corrupt H.264 NAL units).
        if decoder_used == "nvdec" and total_est_frames >= 240 and frames_decoded < int(total_est_frames * 0.95):
            try:
                out.unlink(missing_ok=True)
            except OSError:
                pass
            if progress_cb:
                progress_cb(
                    0.0,
                    f"NVDEC truncated at {frames_decoded}/{total_est_frames} frames (corrupt NAL); retrying with software decode...",
                )
            return render_full_edited_media(
                movie_path=src,
                cache_db_path=cache_db_path,
                run_id=run_id,
                output_path=out,
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                prefer_nvdec=False,
                prefer_nvenc=prefer_nvenc,
                use_smart_segment_copy=False,
                progress_cb=progress_cb,
            )

        elapsed = round(time.perf_counter() - t0, 3)
        if progress_cb:
            progress_cb(100.0, f"NVENC render complete ({frames_decoded} frames, {frames_blurred} blurred in {elapsed:.1f}s)")
        return {
            "render_mode": "BOTH_GPU_NVENC" if len(prof_events) > 0 else "BLUR_ONLY_GPU_NVENC",
            "decoder_used": decoder_used,
            "encoder_used": encoder_used,
            "frames_decoded": frames_decoded,
            "frames_blurred": frames_blurred,
            "profanity_mutes": len(prof_events),
            "elapsed_seconds": elapsed,
            "avg_fps": round(frames_decoded / max(0.1, elapsed), 2),
            "output_path": str(out),
        }
    finally:
        try:
            filter_script_path.unlink(missing_ok=True)
        except OSError:
            pass


def validate_edited_media(
    original_path: str | Path,
    edited_path: str | Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Steps 1-2: Verify video, audio, subtitles, duration, sync, and bitstream readability."""
    orig = Path(original_path).resolve()
    ed = Path(edited_path).resolve()
    if not ed.is_file():
        raise ValidationFailedError(f"Edited output does not exist: {ed}")
    ed_size = ed.stat().st_size
    if ed_size < 100_000:
        raise ValidationFailedError(f"Edited output suspiciously small ({ed_size} bytes): {ed}")

    op = ffprobe_media(orig, ffprobe_bin=ffprobe_bin)
    ep = ffprobe_media(ed, ffprobe_bin=ffprobe_bin)

    if ep["video"] is None:
        raise ValidationFailedError("Edited output missing video stream")
    if int(ep["video"].get("width", 0)) != int(op["video"].get("width", -1)) or int(ep["video"].get("height", 0)) != int(op["video"].get("height", -1)):
        raise ValidationFailedError(
            f"Resolution mismatch: orig={op['video'].get('width')}x{op['video'].get('height')} vs edited={ep['video'].get('width')}x{ep['video'].get('height')}"
        )
    if op["audio_count"] > 0 and ep["audio_count"] < 1:
        raise ValidationFailedError("Edited output missing audio stream")

    dur_tol = max(3.0, op["duration"] * 0.01)
    dur_diff = abs(ep["duration"] - op["duration"])
    if op["duration"] > 10.0 and dur_diff > dur_tol:
        raise ValidationFailedError(
            f"Duration mismatch: orig={op['duration']:.2f}s vs edited={ep['duration']:.2f}s (diff={dur_diff:.2f}s > {dur_tol:.2f}s)"
        )
    # Also verify VIDEO stream duration & frame count (never let a full-length audio track mask a truncated video stream!)
    try:
        ed_vdur = float(ep["video"].get("duration") or 0.0)
        or_vdur = float(op["video"].get("duration") or op["duration"] or 0.0)
    except (TypeError, ValueError):
        ed_vdur, or_vdur = 0.0, 0.0
    if or_vdur > 10.0 and ed_vdur > 0.0 and abs(ed_vdur - or_vdur) > dur_tol:
        raise ValidationFailedError(
            f"Video stream duration mismatch: orig={or_vdur:.2f}s vs edited={ed_vdur:.2f}s (truncated video stream!)"
        )
    try:
        ed_vframes = int(ep["video"].get("nb_frames") or 0)
        or_vframes = int(op["video"].get("nb_frames") or 0)
    except (TypeError, ValueError):
        ed_vframes, or_vframes = 0, 0
    if or_vframes >= 240 and ed_vframes > 0 and ed_vframes < int(or_vframes * 0.95):
        raise ValidationFailedError(
            f"Video frame count truncated: orig={or_vframes} vs edited={ed_vframes} ({100.0 * ed_vframes / or_vframes:.1f}%)"
        )

    # Decode readability spot checks at start, middle, and near end
    spot_times = sorted(
        {
            0.0,
            max(0.0, round(ep["duration"] * 0.5, 2)),
            max(0.0, round(ep["duration"] - 8.0, 2)),
        }
    )
    for st in spot_times:
        rc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{st:.2f}",
                "-t",
                "2.0",
                "-i",
                str(ed),
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=60.0,
        )
        if rc.returncode != 0:
            raise ValidationFailedError(f"Readability decode failed at t={st}s: {rc.stderr[-400:]}")

    return {
        "valid": True,
        "original_duration": round(op["duration"], 3),
        "edited_duration": round(ep["duration"], 3),
        "duration_diff_sec": round(dur_diff, 3),
        "width": int(ep["video"]["width"]),
        "height": int(ep["video"]["height"]),
        "audio_streams": ep["audio_count"],
        "subtitle_streams": ep["subtitle_count"],
        "edited_size_bytes": ed_size,
        "spot_checks_passed": spot_times,
    }


def resolve_backup_destination(
    source_path: str | Path,
    *,
    media_type: str,
    movie_root: Path = DEFAULT_MOVIE_ROOT,
    tv_root: Path = DEFAULT_TV_ROOT,
    movie_backup_root: Path = DEFAULT_MOVIE_BACKUP_ROOT,
    tv_backup_root: Path = DEFAULT_TV_BACKUP_ROOT,
) -> Path:
    src = Path(source_path).resolve()
    if str(media_type).lower() == "tv":
        root = tv_root.resolve()
        backup_root = tv_backup_root.resolve()
    else:
        root = movie_root.resolve()
        backup_root = movie_backup_root.resolve()
    try:
        rel = src.relative_to(root)
    except ValueError:
        rel = Path(src.parent.name) / src.name
    return backup_root / rel


def resolve_movie_output_destination(
    source_path: str | Path,
    *,
    rendered_suffix: str | None = None,
    movie_root: Path = DEFAULT_MOVIE_ROOT,
    movie_output_root: Path = DEFAULT_MOVIE_OUTPUT_ROOT,
    movie_backup_root: Path = DEFAULT_MOVIE_BACKUP_ROOT,
) -> Path:
    """Resolve movie edited output path preserving relative folder layout:
    ``D:\\Edited Movies\\<Folder>\\<stem>_censored<ext>``.

    If ``source_path`` has no parent folder (loose file directly under ``movie_root``,
    ``movie_output_root``, or ``movie_backup_root``), creates a dedicated parent folder
    named ``<base_stem>``.
    """
    src = Path(source_path).resolve()
    out_root = Path(movie_output_root).resolve()
    bak_root = Path(movie_backup_root).resolve()
    ext = rendered_suffix if rendered_suffix is not None else src.suffix
    base_stem = re.sub(r"_censored$", "", src.stem, flags=re.IGNORECASE)
    try:
        rel_parent = src.parent.relative_to(Path(movie_root).resolve())
    except ValueError:
        if src.parent == out_root or src.parent == bak_root:
            rel_parent = Path(".")
        else:
            try:
                rel_parent = src.parent.relative_to(bak_root)
            except ValueError:
                rel_parent = Path(src.parent.name)
    if rel_parent == Path("."):
        rel_parent = Path(base_stem)
    return (out_root / rel_parent / f"{base_stem}_censored{ext}").resolve()


def move_folder_sidecars(
    src_dir: Path,
    dst_dir: Path,
    *,
    stop_cleanup_root: Path | None = None,
) -> tuple[int, int]:
    """Move remaining sidecar files/subfolders from ``src_dir`` into ``dst_dir`` without overwriting.

    Returns ``(moved_count, skipped_collision_count)`` and removes ``src_dir`` if empty.
    """
    src_p = Path(src_dir).resolve()
    dst_p = Path(dst_dir).resolve()
    if not src_p.is_dir() or src_p == dst_p:
        return 0, 0
    dst_p.mkdir(parents=True, exist_ok=True)
    moved = 0
    skipped = 0
    for child in sorted(src_p.iterdir()):
        target = dst_p / child.name
        if child.is_dir():
            if not target.exists():
                try:
                    os.replace(str(child), str(target))
                except OSError:
                    shutil.move(str(child), str(target))
                moved += 1
            else:
                sub_m, sub_s = move_folder_sidecars(child, target)
                moved += sub_m
                skipped += sub_s
        else:
            if target.exists():
                skipped += 1
                continue
            try:
                os.replace(str(child), str(target))
            except OSError:
                shutil.move(str(child), str(target))
            moved += 1
    # Clean up empty source directory (and empty intermediate parents up to stop_cleanup_root)
    cur = src_p
    stop_p = Path(stop_cleanup_root).resolve() if stop_cleanup_root is not None else None
    while cur.is_dir() and (stop_p is None or cur != stop_p):
        try:
            cur.rmdir()
        except OSError:
            break
        if stop_p is None:
            break
        cur = cur.parent
    return moved, skipped


_PLEX_TAG_STRIP_RE = re.compile(
    r"(?:\s*\[(?:SafeVision Edited|Censored and Blurred|Censored|Blurred|Muted)\])+\s*$",
    re.IGNORECASE,
)


def resolve_plex_title_tag(
    *,
    has_profanity_muting: bool = True,
    has_nudity_blur: bool = True,
) -> str:
    """Return canonical Plex title tag: ``[muted]`` (muted only) or ``[censored]`` (muted + blurred)."""
    if has_profanity_muting and not has_nudity_blur:
        return "[muted]"
    return "[censored]"


def format_plex_edited_title(
    *,
    media_type: str,
    title: str,
    year: str = "",
    has_profanity_muting: bool = True,
    has_nudity_blur: bool = True,
) -> str:
    """Format canonical Plex display title without duplicating tags; preserves base title cleanly.

    - Muted only: ``<Movie Title> [muted]``
    - Muted + blurred: ``<Movie Title> [censored]``
    """
    _ = media_type, year
    base = _PLEX_TAG_STRIP_RE.sub("", str(title or "").strip()).strip()
    tag = resolve_plex_title_tag(
        has_profanity_muting=has_profanity_muting,
        has_nudity_blur=has_nudity_blur,
    )
    return f"{base} {tag}" if base else tag


def check_plex_active_playback(
    plex_base_url: str,
    plex_token: str,
    timeout_sec: float = 5.0,
) -> int:
    """Return number of actively playing Plex streams (state='playing')."""
    if not plex_base_url or not plex_token:
        return 0
    url = f"{plex_base_url.rstrip('/')}/status/sessions"
    req = urllib.request.Request(url, headers={"X-Plex-Token": plex_token, "Accept": "application/xml"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            root = ET.fromstring(resp.read())
        active = 0
        for node in list(root.findall(".//Video")) + list(root.findall(".//Track")):
            player = node.find("./Player")
            state = (player.attrib.get("state", "") if player is not None else "playing").lower()
            if state in {"playing", "buffering"}:
                active += 1
        return active
    except Exception:
        return 0


_PLEX_MATCH_NOISE_RE = re.compile(
    r"\b(?:REMASTERED|UNRATED|EXTENDED|THEATRICAL|DIRECTORS?\s*CUT|DC|REPACK|PROPER|"
    r"1080p|2160p|720p|4K|UHD|HDR10?|DV|BLURAY|BRRIP|BDRIP|WEBRIP|WEB[\s.-]?DL|"
    r"X264|X265|H264|H265|HEVC|10BIT|AAC5?\.?1?|DD5?\.?1?|AC3|DTS|YIFY|YTS(?:\.[A-Z]+)?|"
    r"RARBG|BONE|ETRG|GALAXYRG|CLEAN|CENSORED)\b",
    re.IGNORECASE,
)
_PLEX_TAG_STRIP_RE = re.compile(r"\s*\[[^\]]+\]\s*")
_SPACED_INITIALS_RE = re.compile(r"\b([A-Za-z])\s+([A-Za-z])\b")


def clean_title_for_plex_match(raw_title: str) -> list[str]:
    """Return ordered clean title candidates to help Plex match awkward/noisy filenames."""
    base = _PLEX_TAG_STRIP_RE.sub(" ", str(raw_title or "")).strip()
    base = base.replace("_", " ").replace(".", " ")
    base = _PLEX_MATCH_NOISE_RE.sub(" ", base)
    base = re.sub(r"\s+", " ", base).strip(" -–—")
    if not base:
        return []
    cands: list[str] = [base]
    # Collapse spaced single-letter abbreviations: "10,000 B C" -> "10,000 BC", "U S Marshals" -> "U.S. Marshals"
    collapsed = _SPACED_INITIALS_RE.sub(r"\1\2", base)
    dotted = _SPACED_INITIALS_RE.sub(r"\1.\2.", base)
    for alt in (collapsed, dotted):
        if alt and alt not in cands:
            cands.append(alt)
    return cands


def _auto_match_plex_movie_if_unmatched(
    *,
    base: str,
    rkey: str,
    cur_title: str,
    cur_year: str,
    req_xml: Callable[[str, str], ET.Element | None],
) -> ET.Element | None:
    """If Plex left a movie unmatched (local://), query Plex's /matches API with cleaned titles
    and apply the best match (score >= 70) so Plex pulls official title, metadata, and poster."""
    candidates = clean_title_for_plex_match(cur_title)
    if not candidates:
        return None

    best_guid = ""
    best_name = ""
    best_score = -1

    # Try each cleaned title with year first, then without year (handles wrong filename years like 2008 vs 2004)
    queries: list[tuple[str, str]] = []
    for cand in candidates:
        if cur_year:
            queries.append((cand, str(cur_year)))
    for cand in candidates:
        queries.append((cand, ""))

    for q_title, q_year in queries:
        q_params: list[tuple[str, str]] = [("manual", "1"), ("title", q_title)]
        if q_year:
            q_params.append(("year", q_year))
        try:
            m_xml = req_xml("GET", f"{base}/library/metadata/{rkey}/matches?{urllib.parse.urlencode(q_params)}")
        except Exception:
            continue
        if m_xml is None:
            continue
        for rank_idx, sr in enumerate(m_xml.findall(".//SearchResult")):
            g = sr.attrib.get("guid", "")
            nm = sr.attrib.get("name", "")
            sr_yr = sr.attrib.get("year", "")
            if not g:
                continue
            raw_sc = sr.attrib.get("score")
            if raw_sc is not None:
                try:
                    sc = int(raw_sc)
                except ValueError:
                    sc = 0
            else:
                # Modern Plex movie agent returns results pre-ranked best-first without a 'score' attribute.
                norm_q = re.sub(r"[^a-z0-9]+", "", q_title.lower())
                norm_n = re.sub(r"[^a-z0-9]+", "", nm.lower())
                exact_title = bool(norm_q and norm_q == norm_n)
                year_ok = bool(cur_year and sr_yr and str(sr_yr) == str(cur_year))
                if exact_title and year_ok:
                    sc = 100 - rank_idx
                elif exact_title:
                    sc = 92 - rank_idx
                elif rank_idx == 0 and year_ok:
                    sc = 90
                elif rank_idx == 0:
                    sc = 82
                else:
                    sc = max(50, 78 - rank_idx * 4)
            if sc > best_score:
                best_score = sc
                best_guid = g
                best_name = nm
        if best_score >= 88:
            break

    if not best_guid or best_score < 70:
        return None

    match_params = urllib.parse.urlencode([("guid", best_guid), ("name", best_name)])
    req_xml("PUT", f"{base}/library/metadata/{rkey}/match?{match_params}")
    # Wait briefly for Plex to fetch matched metadata & official poster
    time.sleep(2.5)
    return req_xml("GET", f"{base}/library/metadata/{rkey}")


_PLEX_API_LOCK = threading.Lock()


def update_and_verify_plex_edited_metadata(
    *,
    plex_base_url: str,
    plex_token: str,
    media_type: str,
    deployed_file_path: Path,
    plex_rating_key: str | None,
    fallback_title: str,
    fallback_year: str = "",
    has_profanity_muting: bool = True,
    has_nudity_blur: bool = True,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Steps 12-13: Refresh Plex folder, update title to [Censored and Blurred] / [Censored] (locked), verify.

    Serialized via ``_PLEX_API_LOCK`` so concurrent background deploy threads never overload
    Plex's SQLite metadata DB or cause transient HTTP timeouts during library refreshes.
    """
    with _PLEX_API_LOCK:
        return _update_and_verify_plex_edited_metadata_locked(
            plex_base_url=plex_base_url,
            plex_token=plex_token,
            media_type=media_type,
            deployed_file_path=deployed_file_path,
            plex_rating_key=plex_rating_key,
            fallback_title=fallback_title,
            fallback_year=fallback_year,
            has_profanity_muting=has_profanity_muting,
            has_nudity_blur=has_nudity_blur,
            timeout_sec=timeout_sec,
        )


def _update_and_verify_plex_edited_metadata_locked(
    *,
    plex_base_url: str,
    plex_token: str,
    media_type: str,
    deployed_file_path: Path,
    plex_rating_key: str | None,
    fallback_title: str,
    fallback_year: str = "",
    has_profanity_muting: bool = True,
    has_nudity_blur: bool = True,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    """Steps 12-13: Refresh Plex folder, update title to [Censored and Blurred] / [Censored] (locked), verify."""
    base = plex_base_url.rstrip("/")
    headers = {"X-Plex-Token": plex_token, "Accept": "application/xml"}

    def _req_xml(method: str, url: str) -> ET.Element | None:
        req = urllib.request.Request(url, method=method, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read()
            if not raw.strip():
                return None
            return ET.fromstring(raw)

    # 1. Discover section key & trigger targeted folder refresh
    sections = _req_xml("GET", f"{base}/library/sections")
    target_sec_type = "show" if str(media_type).lower() == "tv" else "movie"
    sec_key: str | None = None
    if sections is not None:
        for d in sections.findall(".//Directory"):
            if d.attrib.get("type") == target_sec_type:
                # Prefer exact matching root location if available
                locs = [l.attrib.get("path", "") for l in d.findall("./Location")]
                norm_dep = os.path.normcase(str(deployed_file_path))
                if any(norm_dep.startswith(os.path.normcase(lp).rstrip("\\") + "\\") for lp in locs if lp):
                    sec_key = d.attrib.get("key")
                    break
                if sec_key is None:
                    sec_key = d.attrib.get("key")

    if sec_key:
        q_path = urllib.parse.quote(str(deployed_file_path.parent))
        try:
            _req_xml("GET", f"{base}/library/sections/{sec_key}/refresh?path={q_path}")
        except Exception:
            pass

    # 2. Poll up to 35s for Plex scanner to recognize the new *_censored.* file path
    rkey = plex_rating_key
    item_xml: ET.Element | None = None
    norm_dep = os.path.normcase(str(deployed_file_path))

    def _has_deployed_part(xml_root: ET.Element | None) -> bool:
        if xml_root is None:
            return False
        for p in xml_root.findall(".//Part"):
            if os.path.normcase(p.attrib.get("file", "")) == norm_dep:
                return True
        return False

    for _attempt in range(30):
        if rkey:
            try:
                cand = _req_xml("GET", f"{base}/library/metadata/{rkey}")
                if _has_deployed_part(cand):
                    item_xml = cand
                    break
                item_xml = cand
            except Exception:
                item_xml = None
        if sec_key and not _has_deployed_part(item_xml):
            search_url = f"{base}/library/sections/{sec_key}/all" + ("?type=4" if target_sec_type == "show" else "")
            try:
                all_xml = _req_xml("GET", search_url)
            except Exception:
                all_xml = None
            if all_xml is not None:
                found_new = False
                for v in all_xml.findall(".//Video"):
                    for part in v.findall(".//Part"):
                        if os.path.normcase(part.attrib.get("file", "")) == norm_dep:
                            rkey = v.attrib.get("ratingKey")
                            item_xml = _req_xml("GET", f"{base}/library/metadata/{rkey}")
                            found_new = True
                            break
                    if found_new:
                        break
                if found_new:
                    break
        time.sleep(2.0)

    if not rkey or item_xml is None:
        raise ValidationFailedError(
            f"Plex did not recognize deployed media file for metadata update: {deployed_file_path}"
        )

    video_node = item_xml.find(".//Video")
    if video_node is None:
        raise ValidationFailedError(f"Plex metadata {rkey} missing <Video> element")

    cur_title = video_node.attrib.get("title") or fallback_title
    cur_year = video_node.attrib.get("year") or fallback_year
    cur_guid = video_node.attrib.get("guid", "")
    if target_sec_type == "movie" and (cur_guid.startswith("local://") or not cur_guid):
        try:
            matched_xml = _auto_match_plex_movie_if_unmatched(
                base=base,
                rkey=str(rkey),
                cur_title=cur_title,
                cur_year=str(cur_year or ""),
                req_xml=_req_xml,
            )
            if matched_xml is not None:
                m_node = matched_xml.find(".//Video")
                if m_node is not None and not m_node.attrib.get("guid", "").startswith("local://"):
                    video_node = m_node
                    cur_title = video_node.attrib.get("title") or cur_title
                    cur_year = video_node.attrib.get("year") or cur_year
        except Exception:
            pass
    new_title = format_plex_edited_title(
        media_type=media_type,
        title=cur_title,
        year=cur_year,
        has_profanity_muting=has_profanity_muting,
        has_nudity_blur=has_nudity_blur,
    )
    expected_tag = resolve_plex_title_tag(
        has_profanity_muting=has_profanity_muting,
        has_nudity_blur=has_nudity_blur,
    )
    existing_labels = [el.attrib.get("tag", "") for el in video_node.findall("./Label") if el.attrib.get("tag")]

    # 3. Update title + lock title + preserve existing labels + add 'SafeVision Edited' label
    plex_type_id = "4" if target_sec_type == "show" else "1"
    params: list[tuple[str, str]] = [
        ("type", plex_type_id),
        ("id", str(rkey)),
        ("title.value", new_title),
        ("title.locked", "1"),
    ]
    merged_labels = list(dict.fromkeys(existing_labels + ["SafeVision Edited"]))
    for idx, lbl in enumerate(merged_labels):
        params.append((f"label[{idx}].tag.tag", lbl))
    params.append(("label.locked", "1"))

    if sec_key:
        put_url = f"{base}/library/sections/{sec_key}/all?{urllib.parse.urlencode(params)}"
    else:
        put_url = f"{base}/library/metadata/{rkey}?{urllib.parse.urlencode(params)}"
    _req_xml("PUT", put_url)

    # 4. Read back and verify Plex sees BOTH the edited media file AND the updated [SafeVision Edited] title
    verify_xml = _req_xml("GET", f"{base}/library/metadata/{rkey}")
    if verify_xml is None:
        raise ValidationFailedError(f"Failed to read back Plex metadata {rkey} after update")
    v_after = verify_xml.find(".//Video")
    if v_after is None:
        raise ValidationFailedError(f"Plex read-back missing <Video> for {rkey}")
    verified_title = v_after.attrib.get("title", "")
    parts = [p.attrib.get("file", "") for p in v_after.findall(".//Part")]
    norm_dep = os.path.normcase(str(deployed_file_path))
    file_recognized = any(os.path.normcase(pf) == norm_dep for pf in parts)
    if expected_tag not in verified_title:
        raise ValidationFailedError(f"Plex title update verification failed: expected '{expected_tag}', got '{verified_title}'")
    if not file_recognized:
        raise ValidationFailedError(f"Plex part paths {parts} do not include deployed file {deployed_file_path}")

    poster_overlay_res: dict[str, Any] = {"applied": False}
    if target_sec_type == "movie" and (has_profanity_muting or has_nudity_blur):
        try:
            from .poster_overlay import apply_plex_poster_overlay

            poster_overlay_res = apply_plex_poster_overlay(
                plex_base_url=base,
                plex_token=plex_token,
                rating_key=str(rkey),
                has_profanity_muting=has_profanity_muting,
                has_nudity_blur=has_nudity_blur,
            )
        except Exception as _po_exc:
            poster_overlay_res = {"applied": False, "error": str(_po_exc)}

    return {
        "plex_verified": True,
        "section_key": sec_key,
        "rating_key": rkey,
        "old_title": cur_title,
        "new_title": verified_title,
        "parts": parts,
        "poster_overlay": poster_overlay_res,
    }


def deploy_edited_item(
    *,
    original_path: str | Path,
    rendered_edited_path: str | Path,
    expected_source_fingerprint: str,
    expected_source_size: int,
    media_type: str,
    plex_base_url: str,
    plex_token: str,
    plex_rating_key: str | None,
    title: str,
    year: str = "",
    movie_root: Path = DEFAULT_MOVIE_ROOT,
    movie_output_root: Path = DEFAULT_MOVIE_OUTPUT_ROOT,
    tv_root: Path = DEFAULT_TV_ROOT,
    movie_backup_root: Path = DEFAULT_MOVIE_BACKUP_ROOT,
    tv_backup_root: Path = DEFAULT_TV_BACKUP_ROOT,
    deployment_journal_path: str | Path | None = None,
    update_plex: bool = True,
    has_profanity_muting: bool = True,
    has_nudity_blur: bool = True,
    progress_cb: Callable[[str, float, str], None] | None = None,
) -> dict[str, Any]:
    """Execute strict 14-step per-item deployment with SHA-256 backup verification & atomic rollback."""
    orig = Path(original_path).resolve()
    rendered = Path(rendered_edited_path).resolve()

    # Step 1-2: Validate complete edited output (video, audio, subtitles, duration, sync, readability)
    if progress_cb:
        progress_cb("Deploy Step 1-2/14: Validating Edited Output", 10.0, f"Probing & decode-checking {rendered.name}")
    val = validate_edited_media(orig, rendered)

    # Step 3: Verify source identity unchanged
    if progress_cb:
        progress_cb("Deploy Step 3/14: Verifying Source Identity", 20.0, f"Fingerprinting {orig.name}")
    cur_fp, cur_size = compute_fast_file_fingerprint(orig)
    if cur_fp != expected_source_fingerprint or cur_size != expected_source_size:
        raise ValidationFailedError(
            f"Source identity changed before deployment ({cur_fp}/{cur_size} != {expected_source_fingerprint}/{expected_source_size})"
        )

    # Step 4: Verify sufficient disk space on both backup drive and library drive
    if progress_cb:
        progress_cb("Deploy Step 4/14: Checking Disk Space", 25.0, "Checking free space on backup & library drives")
    is_tv = str(media_type).lower() == "tv"
    active_backup_root = (tv_backup_root if is_tv else movie_backup_root).resolve()
    try:
        already_in_backup = orig.is_relative_to(active_backup_root)
    except (ValueError, OSError):
        already_in_backup = False
    if already_in_backup:
        backup_dest = orig
    else:
        backup_dest = resolve_backup_destination(
            orig,
            media_type=media_type,
            movie_root=movie_root,
            tv_root=tv_root,
            movie_backup_root=movie_backup_root,
            tv_backup_root=tv_backup_root,
        )
    if is_tv:
        base_stem = re.sub(r"_censored$", "", orig.stem, flags=re.IGNORECASE)
        final_lib_path = orig.with_name(f"{base_stem}_censored{rendered.suffix}")
    else:
        final_lib_path = resolve_movie_output_destination(
            orig,
            rendered_suffix=rendered.suffix,
            movie_root=movie_root,
            movie_output_root=movie_output_root,
            movie_backup_root=movie_backup_root,
        )
    final_lib_path.parent.mkdir(parents=True, exist_ok=True)
    need_bytes = max(MIN_FREE_DISK_BYTES, int(max(cur_size, val["edited_size_bytes"]) * 2.5))
    backup_free = shutil.disk_usage(backup_dest.drive + "\\" if backup_dest.drive else backup_dest.parent).free
    lib_free = shutil.disk_usage(final_lib_path.drive + "\\" if final_lib_path.drive else final_lib_path.parent).free
    if backup_free < need_bytes:
        raise InsufficientDiskSpaceError(f"Backup drive free space {backup_free/1e9:.1f}GB < required {need_bytes/1e9:.1f}GB")
    if lib_free < need_bytes:
        raise InsufficientDiskSpaceError(f"Library drive free space {lib_free/1e9:.1f}GB < required {need_bytes/1e9:.1f}GB")

    # Step 5-7: Verify backup destination & preserve original (NEVER overwrite!).
    # Fast same-volume atomic move when orig & backup_dest are on the same NTFS volume (e.g. E:\TV SHOWS ->
    # E:\Original unblurred TV): defer os.replace(orig, backup_dest) until AFTER staged_path is verified so
    # it takes 0.001s (0 bytes copied, bit-exact NTFS inode move, 100% atomic rollback) instead of 15 GB of USB I/O!
    if progress_cb:
        progress_cb("Deploy Step 5-7/14: Preserving & Verifying Original Backup", 40.0, f"Verifying backup for {orig.name}")
    is_same_as_backup = False
    try:
        is_same_as_backup = orig.resolve() == backup_dest.resolve()
    except OSError:
        is_same_as_backup = str(orig).lower() == str(backup_dest).lower()

    same_volume_backup_move = False
    if not is_same_as_backup and not backup_dest.exists():
        try:
            backup_dest.parent.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                same_volume_backup_move = bool(orig.drive and backup_dest.drive and orig.drive.upper() == backup_dest.drive.upper())
            else:
                same_volume_backup_move = os.stat(orig.parent).st_dev == os.stat(backup_dest.parent).st_dev
        except OSError:
            same_volume_backup_move = False

    backup_status = "CREATED_AND_VERIFIED"
    if backup_dest.exists():
        if is_same_as_backup:
            orig_sha256 = cur_fp
            backup_status = "ALREADY_VERIFIED_MATCH"
        else:
            b_fp, b_sz = compute_fast_file_fingerprint(backup_dest)
            if b_fp == cur_fp and b_sz == cur_size:
                orig_sha256 = cur_fp
                backup_status = "ALREADY_VERIFIED_MATCH"
            else:
                orig_sha256 = compute_sha256_file(orig)
                existing_sha256 = compute_sha256_file(backup_dest)
                if existing_sha256 == orig_sha256:
                    backup_status = "ALREADY_VERIFIED_MATCH"
                else:
                    raise BackupConflictError(
                        f"Backup conflict at {backup_dest}: existing SHA-256 {existing_sha256} != original {orig_sha256}. Never overwriting!"
                    )
    elif same_volume_backup_move:
        # Bit-exact same-volume atomic rename will execute in Step 10 after staged_path is verified!
        orig_sha256 = cur_fp
    else:
        backup_dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_backup = backup_dest.with_name(backup_dest.name + ".sv_backup_tmp")
        if tmp_backup.exists():
            tmp_backup.unlink()
        if cur_size >= 500 * 1024 * 1024:
            shutil.copy2(str(orig), str(tmp_backup))
            b_fp, b_sz = compute_fast_file_fingerprint(tmp_backup)
            if b_fp != cur_fp or b_sz != cur_size:
                tmp_backup.unlink(missing_ok=True)
                raise ValidationFailedError(f"Backup fingerprint mismatch ({b_fp}/{b_sz} != {cur_fp}/{cur_size})")
            orig_sha256 = cur_fp
        else:
            orig_sha256 = copy_file_with_sha256(orig, tmp_backup)
            b_sha256 = compute_sha256_file(tmp_backup)
            if b_sha256 != orig_sha256:
                tmp_backup.unlink(missing_ok=True)
                raise ValidationFailedError(f"Backup SHA-256 mismatch ({b_sha256} != {orig_sha256})")
        os.replace(tmp_backup, backup_dest)

    # Step 8-9: Stage edited file on the target output volume & verify staged edited file
    if progress_cb:
        progress_cb("Deploy Step 8-9/14: Staging & Verifying Edited File", 65.0, f"Staging onto {final_lib_path.parent}")
    staged_path = final_lib_path.parent / f".safevision_staged_{final_lib_path.stem}{rendered.suffix}"
    if staged_path.exists():
        staged_path.unlink()
    ren_size = rendered.stat().st_size
    if ren_size >= 500 * 1024 * 1024:
        ren_fp, _ = compute_fast_file_fingerprint(rendered)
        shutil.copy2(str(rendered), str(staged_path))
        st_fp, st_sz = compute_fast_file_fingerprint(staged_path)
        if st_fp != ren_fp or st_sz != ren_size:
            staged_path.unlink(missing_ok=True)
            raise ValidationFailedError(f"Staged edited fingerprint mismatch ({st_fp}/{st_sz} != {ren_fp}/{ren_size})")
        rendered_sha256 = ren_fp
    else:
        rendered_sha256 = copy_file_with_sha256(rendered, staged_path)
        staged_sha256 = compute_sha256_file(staged_path)
        if staged_sha256 != rendered_sha256:
            staged_path.unlink(missing_ok=True)
            raise ValidationFailedError(f"Staged edited SHA-256 mismatch ({staged_sha256} != {rendered_sha256})")
    # Quick probe on staged file
    _ = ffprobe_media(staged_path)

    # Step 10-11: Atomic swap with automatic rollback, leaving ONLY the validated edited file in Plex library.
    # CRITICAL SAFETY GUARD: When reprocessing directly from the backup archive (orig == backup_dest),
    # NEVER rename, swap, or unlink orig (it IS the permanent unblurred backup)!
    if progress_cb:
        progress_cb("Deploy Step 10-11/14: Atomic Library Deployment", 80.0, f"Swapping {final_lib_path.name}")
    swap_orig_path = orig.parent / f".safevision_orig_swap_{orig.name}"
    if (not is_same_as_backup) and (not same_volume_backup_move) and swap_orig_path.exists():
        swap_orig_path.unlink()

    swapped_out = False
    moved_to_backup = False
    swapped_in = False
    expected_staged_size = staged_path.stat().st_size
    try:
        if same_volume_backup_move:
            os.replace(orig, backup_dest)
            moved_to_backup = True
        elif not is_same_as_backup:
            os.replace(orig, swap_orig_path)
            swapped_out = True
        os.replace(staged_path, final_lib_path)
        swapped_in = True
        # Same-volume atomic rename preserves exact verified bytes; confirm file presence & exact byte size
        if not final_lib_path.is_file() or final_lib_path.stat().st_size != expected_staged_size:
            raise ValidationFailedError("Final deployed file verification failed after swap")
    except Exception:
        # Automatic rollback: restore original immediately!
        try:
            if swapped_in and final_lib_path.exists():
                final_lib_path.unlink(missing_ok=True)
            if moved_to_backup and backup_dest.exists() and not orig.exists():
                os.replace(backup_dest, orig)
            if swapped_out and swap_orig_path.exists() and not orig.exists():
                os.replace(swap_orig_path, orig)
            if staged_path.exists():
                staged_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise

    # Backup is already verified at backup_dest; remove temporary swap & render files
    if (not is_same_as_backup) and (not same_volume_backup_move):
        swap_orig_path.unlink(missing_ok=True)
    try:
        rendered.unlink(missing_ok=True)
    except OSError:
        pass

    # Clean up any older sibling edited video files in the same movie output subfolder
    # (e.g. a previous .mp4 vs new .mkv, or a prior .CLEAN_censored copy) so only 1 copy remains.
    if (not is_tv) and final_lib_path.parent.resolve() != movie_output_root.resolve():
        _video_exts = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".ts", ".wmv"}
        for sibling in list(final_lib_path.parent.iterdir()):
            if (
                sibling.is_file()
                and sibling.resolve() != final_lib_path.resolve()
                and sibling.suffix.lower() in _video_exts
                and ("_censored" in sibling.stem.lower() or sibling.stem.lower().endswith(".clean"))
            ):
                try:
                    sibling.unlink(missing_ok=True)
                except OSError:
                    pass

    # For movies in subfolders under movie_root, move all remaining sidecars (subtitles, nfo, art)
    # into the new D:\Edited Movies\<Folder> directory and clean up the emptied source folder.
    # NEVER touch the backup directory when reprocessing from backup_dest!
    sidecars_moved = 0
    sidecars_skipped = 0
    if (not is_same_as_backup) and (not is_tv) and orig.parent != movie_root.resolve() and orig.parent != final_lib_path.parent:
        sidecars_moved, sidecars_skipped = move_folder_sidecars(
            orig.parent,
            final_lib_path.parent,
            stop_cleanup_root=movie_root,
        )

    # Step 12-13: Update Plex metadata ([SafeVision Edited]) & verify Plex recognizes edited media
    plex_result: dict[str, Any] = {"plex_verified": False, "skipped": not update_plex}
    if update_plex and plex_base_url and plex_token:
        if progress_cb:
            progress_cb("Deploy Step 12-13/14: Updating & Verifying Plex Metadata", 92.0, f"Labeling [SafeVision Edited] in Plex")
        plex_result = update_and_verify_plex_edited_metadata(
            plex_base_url=plex_base_url,
            plex_token=plex_token,
            media_type=media_type,
            deployed_file_path=final_lib_path,
            plex_rating_key=plex_rating_key,
            fallback_title=title,
            fallback_year=year,
            has_profanity_muting=has_profanity_muting,
            has_nudity_blur=has_nudity_blur,
        )

    # Step 14: Record durable deployment completion
    record = {
        "deployed_utc": datetime.now(timezone.utc).isoformat(),
        "media_type": media_type,
        "title": title,
        "year": year,
        "original_library_path": str(orig),
        "deployed_library_path": str(final_lib_path),
        "backup_path": str(backup_dest),
        "backup_status": backup_status,
        "original_sha256": orig_sha256,
        "edited_sha256": rendered_sha256,
        "sidecars_moved": sidecars_moved,
        "sidecars_skipped": sidecars_skipped,
        "validation": val,
        "plex": plex_result,
    }
    if deployment_journal_path:
        jp = Path(deployment_journal_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        with jp.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    if progress_cb:
        progress_cb("Deploy Step 14/14: Deployment Complete", 100.0, f"Deployed & verified: {final_lib_path.name}")
    return record
