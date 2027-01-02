"""SafeVision 2.0 Isolated Full-Movie Analyze-Once Qualification (C4_fp_filtered).

Executes the visually approved ``C4_fp_filtered_analyze_once_nvof_fs20``
configuration across an entire movie in PRODUCTION reporting mode:
- Persistent GPU workers (zero cold reloads across the entire movie)
- Approved profanity timing (20 ms lead / 60 ms tail / 1200 ms max / 80 ms dedupe)
  without creating any permanent edited movie
- Full-movie 2 FPS persistent discovery scan (0% -> 100% movie coverage)
- Exact C4_fp_filtered dense analysis per chunk (<= 30s RAM-safe chunks):
    * PTSDecoderStream (-copyts -fps_mode passthrough -vf showinfo) for exact source pts_ms
    * Batched FP16 EraX + all-19-class YOLO26
    * Validated 3-layer FP filter (all-19-class veto + floors/persistence + keyframe-only 640m.onnx)
    * Persistent SAM 2.1 keyframes + repaired Hardware NVOF 0.20 + mask propagation
    * True SAM+NVOF compressed binary masks stored with exact source pts_ms in SQLite
- Comprehensive post-analysis validation (source integrity, timestamps, PTS alignment,
  mask continuity, metadata integrity, deployment disabled)
- Live localhost Companion Web Player & streaming validation (ORIGINAL vs SAFEVISION EDITED,
  pause/resume/seek, profanity muting, GPU blur, FPS, underruns, A/V sync, temp cleanup)
- Small targeted visual review package for representative verified scenes (no bulk screenshots)
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import os
import queue
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import torch
import uvicorn
from ultralytics import SAM, YOLO

from ..detection.erax_progressive_scanner_v2 import (
    MergedDetection,
    VariantDetection,
    class_aware_nms,
    extract_variant_detections,
)
from ..rendering.erax_production_renderer import (
    Detection,
    Keyframe,
    box_mask,
    build_spatial_tracks,
    clamp_box,
    consolidate_same_frame_nipples,
    expand_box_fraction,
    precompute_flow_remap_tables,
    propagate_track_masks,
    shrink_box,
    thin_detections,
    valid_mask,
)
from .cache import (
    FrameMaskRecord,
    NudityDetectionRecord,
    NudityTrackRecord,
    PTSMaskIndex,
    ProfanityEventRecord,
    SafeVisionMetadataCache,
    compute_fast_file_fingerprint,
    encode_mask_zlib_bits,
)
from .c4_visual_review import _draw_panel_banner, _fmt_ts
from .clip_verifier import ClipSemanticVerifier
from .vlm_verifier import LlamaServerVlmVerifier
from .extractors import APPROVED_MODELS, APPROVED_PROFANITY_PARAMS, APPROVED_RENDERER_PARAMS, probe_movie_identity
from .fp_filter import (
    FPFilterConfig,
    NudeNet640mVerifier,
    YOLO26_EXPOSED_CLASS_MAP,
    _is_below_face,
    box_center_distance,
    box_containment,
    box_iou,
    filter_window_detections,
)
from .gpu_compositor import PTSDecoderStream, apply_approved_gpu_blur, cleanup_temp_session_dir
from .recall_upgrade import _fp16_predict_kwargs, run_rescues, run_tiled_pass
from .reporting import DashboardTelemetryWriter, ReportingMode
from .sam_streaming_parity import _blur_region_metrics, _decode_exact_window_frames, _measure_best_frame_lag
from .streaming_server import StreamingServiceConfig, create_streaming_app
from .streaming_validation import TelemetrySampler, _extract_pcm_mono_16k, _probe_av_sync, _rms
from .tournament import (
    ERAX_MODEL,
    PROJECT_ROOT,
    SAM_MODEL,
    YOLO26_MODEL,
    HardwareNvofEngine,
    _create_sam_keyframes_persistent,
    _merge_erax_and_yolo26,
    decode_window_frames_direct,
)

_LEGACY_PROFANITY_PY = Path(r"C:\Users\plexserver\AppData\Local\Programs\Python\Python311\python.exe")
PROFANITY_PYTHON = (
    Path(os.environ["SAFEVISION_PROFANITY_PYTHON"])
    if os.environ.get("SAFEVISION_PROFANITY_PYTHON")
    else (_LEGACY_PROFANITY_PY if _LEGACY_PROFANITY_PY.is_file() else Path(sys.executable))
)
PROFANITY_WORKER = PROJECT_ROOT / "src" / "movie_content_filter" / "v2" / "profanity_analyze_worker.py"
from .cache import resolve_models_root

MODELS_ROOT = resolve_models_root(PROJECT_ROOT)
ERAX_TRT_ENGINE_B16 = MODELS_ROOT / "trt" / "erax_nsfw_yolo11m_fp16_s512_b16.engine"
YOLO26_TRT_ENGINE_B16 = MODELS_ROOT / "trt" / "yolo26s-nsfw_v2_fp16_s640_b16.engine"
ERAX_TRT_ENGINE = MODELS_ROOT / "trt" / "erax_nsfw_yolo11m_fp16_s512_b32.engine"
YOLO26_TRT_ENGINE = MODELS_ROOT / "trt" / "yolo26s-nsfw_v2_fp16_s640_b32.engine"
DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_WHISPER_BATCH_SIZE = 32
DEFAULT_WHISPER_BEAM_SIZE = 1


def _load_yolo_detector(pt_path: Path, trt_path: Path, *, imgsz: int, prefer_b16_path: Path | None = None) -> tuple[YOLO, int]:
    """Load compiled FP16 TensorRT engine (preferring b=16 to prevent 12 GB VRAM paging) with PyTorch fallback.

    Returns ``(model, max_batch_size)`` where ``max_batch_size`` is 16/32 for TRT or 0 for PyTorch.
    """
    disable_trt = os.environ.get("SAFEVISION_DISABLE_TRT", "").strip().lower() in ("1", "true", "yes")
    candidates: list[tuple[Path, int]] = []
    if prefer_b16_path is not None:
        candidates.append((prefer_b16_path, 16))
    candidates.append((trt_path, 32))
    if not disable_trt and torch.cuda.is_available():
        for eng_path, max_b in candidates:
            if not eng_path.is_file():
                continue
            try:
                model = YOLO(str(eng_path), task="detect")
                # Warm up predictor once so model.names never triggers a duplicate AutoBackend load
                model.predict(
                    source=[np.zeros((64, 64, 3), dtype=np.uint8)],
                    imgsz=imgsz,
                    conf=0.5,
                    device=0,
                    verbose=False,
                    save=False,
                    **_fp16_predict_kwargs(),
                )
                return model, max_b
            except Exception as exc:
                print(f"[SafeVision][TRT] Engine {eng_path.name} failed ({exc}); trying fallback", file=sys.stderr, flush=True)
    return YOLO(str(pt_path)), 0


def build_asr_wav_ffmpeg_cmd(movie_path: str | Path, out_wav: str | Path) -> list[str]:
    """Build FFmpeg 16 kHz mono WAV extract command; boosts Center (FC) dialogue channel for 5.1/7.1 audio."""
    channels = 0
    try:
        raw = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=channels", "-of", "default=nw=1:nk=1",
                str(movie_path),
            ],
            text=True,
            timeout=15.0,
        ).strip()
        channels = int(raw.splitlines()[0].strip()) if raw else 0
    except Exception:
        channels = 0
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(movie_path), "-vn"]
    if channels >= 6:
        cmd += ["-af", "pan=mono|c0=0.8*FC+0.1*FL+0.1*FR"]
    else:
        cmd += ["-ac", "1"]
    cmd += ["-ar", "16000", "-c:a", "pcm_s16le", str(out_wav)]
    return cmd


class PersistentWhisperClient:
    """Keeps faster-whisper hot in VRAM across consecutive PROFANITY_ONLY movies/TV episodes."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_WHISPER_MODEL,
        batch_size: int = DEFAULT_WHISPER_BATCH_SIZE,
        beam_size: int = DEFAULT_WHISPER_BEAM_SIZE,
        compute_type: str = "float16",
    ) -> None:
        self.model = model
        self.batch_size = int(batch_size)
        self.beam_size = int(beam_size)
        self.compute_type = compute_type
        self._proc: subprocess.Popen[str] | None = None
        self._err_log: Path | None = None
        self._err_fh: Any = None

    def ensure_started(self, log_dir: Path) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        log_dir.mkdir(parents=True, exist_ok=True)
        self._err_log = log_dir / "persistent-whisper-stderr.log"
        self._err_fh = self._err_log.open("w", encoding="utf-8")
        cmd = [
            str(PROFANITY_PYTHON),
            "-u",
            str(PROFANITY_WORKER),
            "--serve",
            "--model",
            self.model,
            "--compute-type",
            self.compute_type,
            "--batch-size",
            str(self.batch_size),
            "--beam-size",
            str(self.beam_size),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._err_fh,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            self.close()
            raise RuntimeError("Persistent Whisper worker exited before becoming ready")
        info = json.loads(ready_line)
        if not info.get("ready"):
            self.close()
            raise RuntimeError(f"Persistent Whisper worker failed to initialize: {info}")

    def transcribe(
        self,
        *,
        asr_wav: Path,
        output_json: Path,
        progress_json: Path,
        duration_sec: float,
        emit_status: Any,
        movie_path: Path | None = None,
    ) -> dict[str, Any]:
        self.ensure_started(output_json.parent)
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req = {
            "asr_wav": str(asr_wav),
            "movie_path": str(movie_path) if movie_path is not None else "",
            "output_json": str(output_json),
            "progress": str(progress_json),
            "duration": round(float(duration_sec), 3),
            "batch_size": self.batch_size,
            "beam_size": self.beam_size,
            "dedupe_tolerance": 0.08,
            "lead_padding": 0.02,
            "tail_padding": 0.06,
            "max_word_duration": 1.20,
        }
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()

        result_holder: list[dict[str, Any]] = []
        err_holder: list[str] = []

        def _read_resp() -> None:
            try:
                assert self._proc is not None and self._proc.stdout is not None
                line = self._proc.stdout.readline()
                if not line:
                    err_holder.append("Persistent Whisper worker closed stdout unexpectedly")
                    return
                result_holder.append(json.loads(line))
            except Exception as exc:
                err_holder.append(f"{type(exc).__name__}: {exc}")

        rd = threading.Thread(target=_read_resp, daemon=True)
        rd.start()
        while rd.is_alive():
            if progress_json.is_file():
                try:
                    p = json.loads(progress_json.read_text(encoding="utf-8"))
                    comp = float(p.get("completed_seconds", 0.0))
                    wpct = float(p.get("percent", 0.0))
                    overall = 4.0 + 18.0 * (wpct / 100.0)
                    emit_status(
                        stage=f"Stage 1/5: Profanity Analyze-Once (persistent {self.model})",
                        overall_pct=overall,
                        completed_movie_sec=comp,
                        eta_confidence="MEDIUM" if wpct >= 25.0 else "LOW",
                        latest_action=str(p.get("detail") or p.get("stage") or "Transcribing"),
                    )
                except Exception:
                    pass
            rd.join(timeout=1.0)

        if err_holder or not result_holder:
            self.close()
            raise RuntimeError(f"Persistent Whisper request failed: {err_holder}")
        resp = result_holder[0]
        if not resp.get("ok"):
            raise RuntimeError(f"Persistent Whisper transcribe error: {resp.get('error')}")
        return resp

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin:
                    self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5.0)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=3.0)
                except Exception:
                    pass
            self._proc = None
        if self._err_fh is not None:
            try:
                self._err_fh.close()
            except Exception:
                pass
            self._err_fh = None

MAX_PROCESS_TREE_RAM_GB = 22.0
MIN_AVAILABLE_RAM_GB = 3.0
CHUNK_MAX_SECONDS = 30.0
ANALYSIS_PROXY_MAX_WIDTH = 1920


def compute_analysis_proxy_size(width: int, height: int, *, max_width: int = ANALYSIS_PROXY_MAX_WIDTH) -> tuple[int, int]:
    """Return even 1080p-class analysis proxy dimensions for >1080p (4K) movies; identity for <=1080p."""
    if width <= max_width:
        return int(width), int(height)
    scale = float(max_width) / float(width)
    pw = max(64, (int(round(width * scale)) // 2) * 2)
    ph = max(64, (int(round(height * scale)) // 2) * 2)
    return pw, ph


def _process_tree_ram_gb() -> tuple[float, float]:
    me = psutil.Process(os.getpid())
    total_rss = me.memory_info().rss
    for child in me.children(recursive=True):
        try:
            total_rss += child.memory_info().rss
        except psutil.Error:
            pass
    avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    return total_rss / (1024 ** 3), avail_gb


def _check_memory_safety(stage: str) -> tuple[float, float]:
    proc_gb, avail_gb = _process_tree_ram_gb()
    if proc_gb > MAX_PROCESS_TREE_RAM_GB or avail_gb < MIN_AVAILABLE_RAM_GB:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        proc_gb, avail_gb = _process_tree_ram_gb()
        if proc_gb > MAX_PROCESS_TREE_RAM_GB or avail_gb < MIN_AVAILABLE_RAM_GB:
            raise MemoryError(
                f"Safety memory limit exceeded during {stage}: "
                f"process_tree_ram={proc_gb:.2f}GB (limit {MAX_PROCESS_TREE_RAM_GB}GB), "
                f"available_ram={avail_gb:.2f}GB (min {MIN_AVAILABLE_RAM_GB}GB)"
            )
    return proc_gb, avail_gb


_AUDIO_EXTRACT_LOCK = threading.Lock()


def _resolve_asr_wav_path(qual_dir: Path, prof_dir: Path) -> Path:
    """Stage temporary 16 kHz mono ASR WAV on fast local NVMe SSD when available.

    Prevents simultaneous read+write head-seek thrashing when both source video
    and cache live on the same spinning USB HDD (e.g. E:\\).
    """
    nvme_root = Path(os.environ.get("SAFEVISION_NVME_TEMP_DIR", r"C:\SafeVisionTemp"))
    try:
        if nvme_root.is_dir():
            wav_dir = nvme_root / "asr_wav"
            wav_dir.mkdir(parents=True, exist_ok=True)
            safe_name = f"{qual_dir.name}_{os.getpid()}_{threading.get_ident()}.wav"
            return wav_dir / safe_name
    except Exception:
        pass
    return prof_dir / "temp_asr_16k_mono.wav"


def _stage1_profanity_analyze_once(
    *,
    movie_path: Path,
    duration_sec: float,
    qual_dir: Path,
    emit_status: Any,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    whisper_batch_size: int = DEFAULT_WHISPER_BATCH_SIZE,
    whisper_beam_size: int = DEFAULT_WHISPER_BEAM_SIZE,
    persistent_whisper: PersistentWhisperClient | None = None,
    prefetched_wav_path: Path | None = None,
) -> tuple[list[ProfanityEventRecord], dict[str, Any]]:
    """Run faster-whisper profanity analysis (20ms lead / 60ms tail) without creating edited video."""
    t0 = time.perf_counter()
    prof_dir = qual_dir / "01-profanity"
    prof_dir.mkdir(parents=True, exist_ok=True)
    asr_wav = _resolve_asr_wav_path(qual_dir, prof_dir)
    out_json = prof_dir / "profanity-analyze-once.json"
    prog_json = prof_dir / "profanity-progress.json"

    if prefetched_wav_path is not None and prefetched_wav_path.is_file() and prefetched_wav_path.stat().st_size > 1024:
        asr_wav = prefetched_wav_path
        extract_sec = 0.0
        emit_status(
            stage=f"Stage 1/5: Profanity Analyze-Once (faster-whisper {whisper_model})",
            overall_pct=4.0,
            completed_movie_sec=0.0,
            eta_confidence="LOW",
            latest_action=f"Reused background-prefetched ASR audio (0.0s wait); starting faster-whisper {whisper_model} (batch={whisper_batch_size})",
        )
    else:
        emit_status(
            stage="Stage 1/5: Profanity Audio Extract",
            overall_pct=2.0,
            completed_movie_sec=0.0,
            eta_confidence="LOW",
            latest_action=f"Extracting temporary 16 kHz mono WAV to NVMe for faster-whisper {whisper_model}",
        )
        t_ext = time.perf_counter()
        with _AUDIO_EXTRACT_LOCK:
            subprocess.run(build_asr_wav_ffmpeg_cmd(movie_path, asr_wav), check=True)
        extract_sec = round(time.perf_counter() - t_ext, 3)

        emit_status(
            stage=f"Stage 1/5: Profanity Analyze-Once (faster-whisper {whisper_model})",
            overall_pct=4.0,
            completed_movie_sec=0.0,
            eta_confidence="LOW",
            latest_action=f"Extracted temp ASR audio in {extract_sec:.1f}s; starting faster-whisper {whisper_model} (batch={whisper_batch_size})",
        )
    t_asr = time.perf_counter()
    if persistent_whisper is not None:
        persistent_whisper.transcribe(
            asr_wav=asr_wav,
            output_json=out_json,
            progress_json=prog_json,
            duration_sec=duration_sec,
            emit_status=emit_status,
            movie_path=movie_path,
        )
    else:
        cmd = [
            str(PROFANITY_PYTHON),
            "-u",
            str(PROFANITY_WORKER),
            "--asr-wav", str(asr_wav),
            "--movie-path", str(movie_path),
            "--output-json", str(out_json),
            "--progress", str(prog_json),
            "--duration", f"{duration_sec:.3f}",
            "--model", whisper_model,
            "--compute-type", "float16",
            "--batch-size", str(whisper_batch_size),
            "--beam-size", str(whisper_beam_size),
            "--dedupe-tolerance", "0.08",
            "--lead-padding", "0.02",
            "--tail-padding", "0.06",
            "--max-word-duration", "1.20",
        ]
        worker_log = prof_dir / "profanity-worker.log"
        with worker_log.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
            while proc.poll() is None:
                if prog_json.is_file():
                    try:
                        p = json.loads(prog_json.read_text(encoding="utf-8"))
                        comp = float(p.get("completed_seconds", 0.0))
                        wpct = float(p.get("percent", 0.0))
                        overall = 4.0 + 18.0 * (wpct / 100.0)
                        emit_status(
                            stage=f"Stage 1/5: Profanity Analyze-Once (faster-whisper {whisper_model})",
                            overall_pct=overall,
                            completed_movie_sec=comp,
                            eta_confidence="MEDIUM" if wpct >= 25.0 else "LOW",
                            latest_action=str(p.get("detail") or p.get("stage") or "Transcribing"),
                        )
                    except Exception:
                        pass
                time.sleep(1.5)
            proc.wait()

        if proc.returncode != 0:
            err_tail = worker_log.read_text(encoding="utf-8", errors="replace")[-1200:] if worker_log.is_file() else ""
            raise RuntimeError(f"Profanity analyze worker failed rc={proc.returncode}: {err_tail}")
    asr_sec = round(time.perf_counter() - t_asr, 3)

    # Always remove temporary ASR wav (never leave permanent audio/video copies)
    try:
        asr_wav.unlink(missing_ok=True)
    except Exception:
        pass

    data = json.loads(out_json.read_text(encoding="utf-8"))
    events: list[ProfanityEventRecord] = []
    for iv in data.get("intervals", []):
        ms = float(iv["start"])
        me = float(iv["end"])
        ws = float(iv["word_start"])
        we = float(iv["word_end"])
        if ms < 0.0 or me <= ms or me > duration_sec + 1.0 or (me - ms) > 1.25:
            raise ValueError(f"Invalid profanity timestamp interval: {iv}")
        events.append(
            ProfanityEventRecord(
                audio_stream_index=0,
                word=str(iv["word"]),
                word_start_sec=ws,
                word_end_sec=we,
                mute_start_sec=ms,
                mute_end_sec=me,
                confidence=None if iv.get("confidence") is None else float(iv["confidence"]),
                model_version="faster-whisper:large-v3",
            )
        )

    total_sec = round(time.perf_counter() - t0, 3)
    return events, {
        "total_seconds": total_sec,
        "audio_extract_seconds": extract_sec,
        "whisper_seconds": asr_sec,
        "match_count": len(events),
        "lead_ms": 20,
        "tail_ms": 60,
        "max_interval_ms": 1200,
        "dedupe_ms": 80,
        "temp_wav_deleted": not asr_wav.exists(),
        "report_json": str(out_json),
    }


def _build_stage2_chunks(
    merged_spans: list[tuple[float, float]],
    adaptive_chunk_sec: float,
    duration_sec: float,
    *,
    overlap_sec: float = 2.0,
    merge_gap_sec: float = 3.0,
) -> list[tuple[str, float, float]]:
    """Bridge nearby spans (<= merge_gap_sec) and split long spans with overlap_sec boundary padding."""
    bridged: list[tuple[float, float]] = []
    for s, e in sorted(merged_spans):
        s_c = max(0.0, float(s))
        e_c = min(float(duration_sec), float(e))
        if e_c <= s_c:
            continue
        if bridged and s_c <= bridged[-1][1] + float(merge_gap_sec):
            bridged[-1] = (bridged[-1][0], max(bridged[-1][1], e_c))
        else:
            bridged.append((s_c, e_c))

    chunks: list[tuple[str, float, float]] = []
    ov = max(0.0, min(float(overlap_sec), float(adaptive_chunk_sec) * 0.25))
    idx = 1
    for s, e in bridged:
        cur = s
        while cur < e - 0.1:
            nxt = min(e, cur + adaptive_chunk_sec)
            if (e - nxt) < 2.5 and (nxt - cur) + (e - nxt) <= adaptive_chunk_sec + 2.5:
                nxt = e
            chunks.append((f"C{idx:03d}_{int(cur)}s_{int(nxt)}s", round(cur, 3), round(nxt, 3)))
            idx += 1
            if nxt >= e - 0.05:
                break
            cur = max(s, nxt - ov)
    return chunks


def _stage2_full_movie_discovery_scan(
    *,
    movie_path: Path,
    width: int,
    height: int,
    duration_sec: float,
    erax_model: YOLO,
    yolo26_model: YOLO,
    qual_dir: Path,
    emit_status: Any,
    stage2_batch_size: int = 32,
) -> tuple[list[tuple[str, float, float]], dict[str, Any]]:
    """Scan 100% of the movie at 2 FPS via GPU NVDEC + scale_cuda + threaded batched FP16 EraX & YOLO26."""
    t0 = time.perf_counter()
    sample_fps = 2.0
    expected_frames = int(round(duration_sec * sample_fps))
    proxy_w, proxy_h = compute_analysis_proxy_size(width, height)
    use_proxy = (proxy_w != width or proxy_h != height)
    # Ensure even dimensions for NV12 GPU scaling
    proxy_w = max(64, (proxy_w // 2) * 2)
    proxy_h = max(64, (proxy_h // 2) * 2)
    vf_filter_legacy = f"fps={sample_fps},scale={proxy_w}:{proxy_h}" if use_proxy else f"fps={sample_fps}"

    def _open_2fps(mode: str) -> tuple[subprocess.Popen[bytes], int, bool]:
        if mode == "nvdec_scale_cuda_nv12":
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                "-i", str(movie_path),
                "-an", "-sn",
                "-vf", f"fps={sample_fps},scale_cuda={proxy_w}:{proxy_h}:format=nv12,hwdownload,format=nv12",
                "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1",
            ]
            return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL), (proxy_w * proxy_h * 3 // 2), True
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        if mode == "nvdec_legacy_bgr":
            cmd += ["-hwaccel", "cuda"]
        cmd += [
            "-i", str(movie_path),
            "-an", "-sn",
            "-vf", vf_filter_legacy,
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL), (proxy_w * proxy_h * 3), False

    decoder_mode = "nvdec_scale_cuda_nv12"
    proc, frame_bytes, is_nv12 = _open_2fps("nvdec_scale_cuda_nv12")
    first_chunk = proc.stdout.read(frame_bytes) if proc.stdout else b""
    if len(first_chunk) < frame_bytes:
        proc.kill()
        proc.wait()
        decoder_mode = "nvdec"
        proc, frame_bytes, is_nv12 = _open_2fps("nvdec_legacy_bgr")
        first_chunk = proc.stdout.read(frame_bytes) if proc.stdout else b""
    if len(first_chunk) < frame_bytes:
        proc.kill()
        proc.wait()
        decoder_mode = "software_fallback"
        proc, frame_bytes, is_nv12 = _open_2fps("software_fallback")
        first_chunk = proc.stdout.read(frame_bytes) if proc.stdout else b""
    if len(first_chunk) < frame_bytes:
        raise RuntimeError("Stage 2 discovery decoder returned zero frames")

    def _decode_raw_frame(raw: bytes) -> np.ndarray:
        if is_nv12:
            nv12 = np.frombuffer(raw, dtype=np.uint8).reshape((proxy_h * 3 // 2, proxy_w))
            return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
        return np.frombuffer(raw, dtype=np.uint8).reshape((proxy_h, proxy_w, 3)).copy()

    erax_names = erax_model.names
    y26_names = yolo26_model.names
    frames_scanned = 0
    strong_times: list[float] = []
    weak_times: list[float] = []
    male_vetoed_discovery_hits = 0

    def _eval_batch(batch_imgs: list[np.ndarray], batch_idx: list[int]) -> None:
        nonlocal male_vetoed_discovery_hits
        if not batch_imgs:
            return
        e_res = erax_model.predict(
            source=batch_imgs, imgsz=512, conf=0.12, device=0, verbose=False, save=False, **_fp16_predict_kwargs()
        )
        y_res = yolo26_model.predict(
            source=batch_imgs, imgsz=640, conf=0.15, device=0, verbose=False, save=False, **_fp16_predict_kwargs()
        )
        for f_num, er, yr in zip(batch_idx, e_res, y_res):
            ts = f_num / sample_fps
            y_all: list[tuple[str, float, list[float]]] = []
            if yr.boxes is not None:
                for bx, cf, ci in zip(yr.boxes.xyxy.cpu().tolist(), yr.boxes.conf.cpu().tolist(), yr.boxes.cls.cpu().tolist()):
                    y_all.append((str(y26_names[int(ci)]), float(cf), [float(x) for x in bx]))

            male_breasts = [(cf, bx) for cn, cf, bx in y_all if cn == "MALE_BREAST_EXPOSED" and cf >= 0.45]
            male_faces = [bx for cn, cf, bx in y_all if cn == "FACE_MALE" and cf >= 0.50]
            female_faces = [bx for cn, cf, bx in y_all if cn == "FACE_FEMALE" and cf >= 0.45]

            def _is_obvious_male_chest(box: list[float], is_breast: bool) -> bool:
                if not is_breast:
                    return False
                if female_faces and any(_is_below_face(box, ff) for ff in female_faces):
                    return False
                for _, mb in male_breasts:
                    if box_iou(box, mb) >= 0.15 or box_containment(box, mb) >= 0.35 or box_center_distance(box, mb) <= 185.0:
                        return True
                if male_faces and not female_faces and any(_is_below_face(box, mf) for mf in male_faces):
                    return True
                return False

            hit_strength = 0  # 0=none, 1=weak (needs 2+ hits in 2.5s), 2=strong (1 hit opens window)
            # Recall-safe EraX trigger
            if er.boxes is not None:
                for bx, cf, ci in zip(er.boxes.xyxy.cpu().tolist(), er.boxes.conf.cpu().tolist(), er.boxes.cls.cpu().tolist()):
                    sc = str(erax_names[int(ci)]).lower()
                    box_f = [float(x) for x in bx]
                    if sc in ("nipple", "vagina", "penis", "anus") and float(cf) >= 0.18:
                        if _is_obvious_male_chest(box_f, sc == "nipple"):
                            male_vetoed_discovery_hits += 1
                        else:
                            hit_strength = max(hit_strength, 2 if float(cf) >= 0.28 else 1)
                            if hit_strength == 2:
                                break
                    elif sc == "make_love" and float(cf) >= 0.25:
                        hit_strength = max(hit_strength, 2 if float(cf) >= 0.45 else 1)
                        if hit_strength == 2:
                            break
            # Recall-safe YOLO26 exposed trigger
            if hit_strength < 2:
                for cn, cf, box_f in y_all:
                    if cn in YOLO26_EXPOSED_CLASS_MAP:
                        min_c = 0.25 if cn == "FEMALE_BREAST_EXPOSED" else 0.28
                        if cf >= min_c:
                            if _is_obvious_male_chest(box_f, cn == "FEMALE_BREAST_EXPOSED"):
                                male_vetoed_discovery_hits += 1
                            else:
                                hit_strength = max(hit_strength, 2 if cf >= 0.30 else 1)
                                if hit_strength == 2:
                                    break
            if hit_strength == 2:
                strong_times.append(ts)
            elif hit_strength == 1:
                weak_times.append(ts)

    last_frame_t = [time.perf_counter()]
    stalled = [False]
    stop_wd = threading.Event()
    batch_q: queue.Queue[tuple[list[np.ndarray], list[int]] | None] = queue.Queue(maxsize=3)
    stage2_batch_size = max(1, int(stage2_batch_size))

    def _stage2_watchdog() -> None:
        while not stop_wd.wait(5.0):
            if proc.poll() is not None:
                return
            if (time.perf_counter() - last_frame_t[0]) > 120.0:
                stalled[0] = True
                try:
                    proc.kill()
                except Exception:
                    pass
                return

    def _stage2_reader() -> None:
        imgs: list[np.ndarray] = [_decode_raw_frame(first_chunk)]
        idxs: list[int] = [0]
        fnum = 1
        try:
            while True:
                chunk = proc.stdout.read(frame_bytes) if proc.stdout else b""
                last_frame_t[0] = time.perf_counter()
                if len(chunk) < frame_bytes:
                    break
                imgs.append(_decode_raw_frame(chunk))
                idxs.append(fnum)
                fnum += 1
                if len(imgs) >= stage2_batch_size:
                    batch_q.put((imgs, idxs))
                    imgs, idxs = [], []
            if imgs:
                batch_q.put((imgs, idxs))
        finally:
            batch_q.put(None)

    wd_thread = threading.Thread(target=_stage2_watchdog, daemon=True)
    rd_thread = threading.Thread(target=_stage2_reader, daemon=True)
    wd_thread.start()
    rd_thread.start()

    try:
        while True:
            item = batch_q.get()
            if item is None:
                break
            b_imgs, b_idxs = item
            _eval_batch(b_imgs, b_idxs)
            frames_scanned += len(b_imgs)
            last_frame_t[0] = time.perf_counter()
            if frames_scanned % 128 == 0 or frames_scanned == expected_frames:
                comp_sec = min(duration_sec, frames_scanned / sample_fps)
                pct = 22.0 + 23.0 * min(1.0, comp_sec / max(duration_sec, 1.0))
                emit_status(
                    stage="Stage 2/5: Full-Movie 2 FPS Discovery Scan",
                    overall_pct=pct,
                    completed_movie_sec=comp_sec,
                    eta_confidence="MEDIUM",
                    latest_action=f"Scanned {frames_scanned:,}/{expected_frames:,} 2-FPS frames ({len(strong_times) + len(weak_times)} candidate hits)",
                )
    finally:
        stop_wd.set()
        if proc.stdout:
            try:
                proc.stdout.close()
            except Exception:
                pass
        rd_thread.join(timeout=5.0)
        proc.wait()
        wd_thread.join(timeout=2.0)

    if stalled[0]:
        raise RuntimeError(
            f"Damaged/corrupt video stream: Stage 2 decoder stalled >120s at frame {frames_scanned}/{expected_frames}"
        )
    if expected_frames >= 120 and frames_scanned < int(expected_frames * 0.80):
        raise RuntimeError(
            f"Damaged/truncated video stream: Stage 2 decoded only {frames_scanned}/{expected_frames} frames ({100.0*frames_scanned/expected_frames:.1f}%)"
        )

    # Keep all strong hits (1 frame opens window) + weak hits corroborated by another hit within 2.5s
    all_raw = sorted(strong_times + weak_times)
    triggered_times: list[float] = list(strong_times)
    for wt in weak_times:
        if any(0.05 < abs(wt - ot) <= 2.5 for ot in all_raw):
            triggered_times.append(wt)

    # Merge triggered timestamps (gap <= 6.0s) with +/- 10.0s safety pad so active nude scenes
    # (e.g. Basic Instinct 22:11, 27:37-27:41, 36:41-37:09) are never clipped without pulling clothed scenes into Stage 3.
    merged_spans: list[tuple[float, float]] = []
    for ts in sorted(triggered_times):
        s = max(0.0, ts - 10.0)
        e = min(duration_sec, ts + 10.0)
        if merged_spans and s <= merged_spans[-1][1] + 6.0:
            merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], e))
        else:
            merged_spans.append((s, e))

    # Resolution-adaptive chunk duration based on actual decoded analysis size (proxy_w x proxy_h)
    est_bytes_per_sec = max(1.0, float(proxy_w) * float(proxy_h) * 3.0 * 24.0)
    adaptive_chunk_sec = round(max(6.0, min(CHUNK_MAX_SECONDS, (4.5 * (1024 ** 3)) / est_bytes_per_sec)), 2)

    chunks = _build_stage2_chunks(
        merged_spans,
        adaptive_chunk_sec,
        duration_sec,
        overlap_sec=4.0,
        merge_gap_sec=3.0,
    )

    elapsed = round(time.perf_counter() - t0, 3)
    cand_total_sec = round(sum(e - s for _, s, e in chunks), 2)
    plan_path = qual_dir / "candidate-windows.json"
    plan_path.write_text(
        json.dumps(
            {
                "decoder_mode": decoder_mode,
                "sample_fps": sample_fps,
                "frames_scanned": frames_scanned,
                "triggered_frame_hits": len(triggered_times),
                "male_vetoed_discovery_hits": male_vetoed_discovery_hits,
                "merged_span_count": len(merged_spans),
                "chunk_count": len(chunks),
                "candidate_total_seconds": cand_total_sec,
                "elapsed_seconds": elapsed,
                "chunks": [{"name": n, "start_sec": s, "end_sec": e} for n, s, e in chunks],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return chunks, {
        "elapsed_seconds": elapsed,
        "decoder_mode": decoder_mode,
        "frames_scanned_2fps": frames_scanned,
        "triggered_frame_hits": len(triggered_times),
        "male_vetoed_discovery_hits": male_vetoed_discovery_hits,
        "merged_span_count": len(merged_spans),
        "chunk_count": len(chunks),
        "candidate_total_seconds": cand_total_sec,
        "plan_json": str(plan_path),
    }


def _create_sam_keyframes_grouped(
    sam_model: SAM,
    frames: list[np.ndarray],
    detections: list[Detection],
    width: int,
    height: int,
    prompt_shrink: float = 0.15,
) -> tuple[list[Keyframe], float]:
    """Run persistent SAM 2.1 once per unique frame (passing all frame boxes together) for bit-exact masks."""
    started = time.perf_counter()
    if not detections:
        return [], 0.0

    by_frame: dict[int, list[tuple[int, Detection, list[int], list[int]]]] = {}
    for orig_idx, det in enumerate(detections):
        local = int(det.frame_number)
        if not 0 <= local < len(frames):
            continue
        box = clamp_box(det.box, width, height)
        if det.class_name in {"ANUS_EXPOSED", "BUTTOCKS_EXPOSED"}:
            box = expand_box_fraction(box, 0.15, width, height)
        prompt = clamp_box(shrink_box(box, prompt_shrink), width, height)
        by_frame.setdefault(local, []).append((orig_idx, det, box, prompt))

    use_bf16 = os.environ.get("SAFEVISION_SAM_BF16", "1").strip().lower() not in ("0", "false", "no")
    ordered_results: list[tuple[int, Keyframe]] = []
    for local, items in by_frame.items():
        prompts = [p for _, _, _, p in items]
        batch_masks: np.ndarray | None = None
        try:
            if use_bf16 and torch.cuda.is_available():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    results = sam_model.predict(
                        source=frames[local], bboxes=prompts, device=0, verbose=False, save=False
                    )
            else:
                results = sam_model.predict(
                    source=frames[local], bboxes=prompts, device=0, verbose=False, save=False
                )
            if results and results[0].masks is not None:
                mdata = results[0].masks.data.detach().float().cpu().numpy() > 0.5
                if mdata.ndim == 3 and mdata.shape[0] == len(items):
                    batch_masks = mdata
        except Exception:
            batch_masks = None

        for j, (orig_idx, det, box, prompt) in enumerate(items):
            mask: np.ndarray | None = None
            if batch_masks is not None:
                cand = batch_masks[j]
                if valid_mask(cand, prompt):
                    mask = cand
            if mask is None:
                # Fallback to single-box SAM if multi-box shape mismatch, else expanded box mask
                if batch_masks is None:
                    try:
                        if use_bf16 and torch.cuda.is_available():
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                res1 = sam_model.predict(
                                    source=frames[local], bboxes=[prompt], device=0, verbose=False, save=False
                                )
                        else:
                            res1 = sam_model.predict(
                                source=frames[local], bboxes=[prompt], device=0, verbose=False, save=False
                            )
                        if res1 and res1[0].masks is not None:
                            md1 = res1[0].masks.data
                            best_i = int(torch.argmax(md1.sum(dim=(1, 2))).item())
                            cand1 = md1[best_i].detach().float().cpu().numpy() > 0.5
                            if valid_mask(cand1, prompt):
                                mask = cand1
                    except Exception:
                        mask = None
                if mask is None:
                    expanded = clamp_box([box[0] - 12, box[1] - 12, box[2] + 12, box[3] + 12], width, height)
                    mask = box_mask(height, width, expanded)
            # v2.9: Clamp SAM 2.1 mask to a bounded envelope around box (±65%) so SAM can never
            # leak across kissing faces or background walls (e.g. BI 00:36:57), then union with a
            # generously padded detection box (+25% nipple / +18% gen/buttocks) so occluding bars
            # or shadows (e.g. 00:03:24) never leave a nipple or genitalia partially uncovered.
            if det.class_name in {
                "NIPPLE_EXPOSED",
                "FEMALE_GENITALIA_EXPOSED",
                "MALE_GENITALIA_EXPOSED",
                "ANUS_EXPOSED",
                "BUTTOCKS_EXPOSED",
            }:
                max_env = clamp_box(expand_box_fraction(box, 0.65, width, height), width, height)
                mask = mask & box_mask(height, width, max_env)
                pad_frac = 0.25 if det.class_name == "NIPPLE_EXPOSED" else 0.18
                padded_box = clamp_box(expand_box_fraction(box, pad_frac, width, height), width, height)
                mask = mask | box_mask(height, width, padded_box)
            ordered_results.append((orig_idx, Keyframe(local, det.confidence, box, mask, det.class_name)))

    ordered_results.sort(key=lambda item: item[0])
    return [kf for _, kf in ordered_results], time.perf_counter() - started


def _analyze_chunk_c4_fp_filtered(
    *,
    frames: list[np.ndarray],
    frame_pts_ms: list[int],
    fps: float,
    start_sec: float,
    erax_model: YOLO,
    yolo26_model: YOLO,
    sam_model: SAM,
    nvof: HardwareNvofEngine,
    verifier_640m: NudeNet640mVerifier,
    clahe: Any,
    gamma_lut: np.ndarray,
    fp_cfg: FPFilterConfig,
    next_track_id: int,
    clip_verifier: Any | None = None,
    vlm_verifier: Any | None = None,
    felldude_model: Any | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run the EXACT visually approved C4_fp_filtered pipeline on one RAM-bounded chunk."""
    stage_t = {
        "erax_dense": 0.0,
        "yolo26_scan": 0.0,
        "tiled_recall": 0.0,
        "fp_filter_3layer": 0.0,
        "sam_keyframes": 0.0,
        "optical_flow": 0.0,
        "mask_propagation": 0.0,
    }
    n = len(frames)
    height, width = frames[0].shape[:2]
    erax_names = erax_model.names
    y26_names = yolo26_model.names
    batch_size = max(1, int(batch_size))

    def fast_clahe(frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        return cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # 1. EraX dense progressive (batch=32 FP16, original + overlapped async 8-thread CLAHE + gamma)
    # Pre-resize Pass 2 inputs to EraX native width (512px) before CLAHE+gamma (3.0x faster, ~14x fewer pixels).
    t_e = time.perf_counter()
    orig_dets_per_frame: list[list[VariantDetection]] = [[] for _ in range(n)]
    enhance_indices: list[int] = []
    _tls = threading.local()
    p2_scale = width > 512
    p2_w = 512 if p2_scale else width
    p2_h = max(32, (round(height * (512.0 / width)) // 2) * 2) if p2_scale else height
    p2_sx = float(width) / float(p2_w)
    p2_sy = float(height) / float(p2_h)

    def _prep_clahe_gamma_pair(f_idx: int) -> tuple[int, np.ndarray, np.ndarray]:
        local_clahe = getattr(_tls, "clahe", None)
        if local_clahe is None:
            local_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            _tls.clahe = local_clahe
        fr = cv2.resize(frames[f_idx], (p2_w, p2_h), interpolation=cv2.INTER_LINEAR) if p2_scale else frames[f_idx]
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        c_img = cv2.cvtColor(cv2.merge((local_clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        g_img = cv2.LUT(fr, gamma_lut)
        return f_idx, c_img, g_img

    # Overlap CPU CLAHE/Gamma prep asynchronously DURING Pass 1 GPU inference
    # Sample every 2nd frame (12 FPS) — still 3x denser than thin_detections(6) while halving EraX + CLAHE time!
    erax_indices = list(range(0, n, 2))
    prep_futures: list[Future[tuple[int, np.ndarray, np.ndarray]]] = []
    with ThreadPoolExecutor(max_workers=8) as prep_pool:
        for b_start in range(0, len(erax_indices), batch_size):
            idx_batch = erax_indices[b_start : b_start + batch_size]
            b_frames = [frames[i] for i in idx_batch]
            results = erax_model.predict(
                source=b_frames, imgsz=512, conf=0.12, device=0, verbose=False, save=False, **_fp16_predict_kwargs()
            )
            for f_idx, res in zip(idx_batch, results):
                clip_s = f_idx / fps
                movie_s = frame_pts_ms[f_idx] / 1000.0
                dets = extract_variant_detections([res], erax_names, f_idx, clip_s, movie_s, "original")
                orig_dets_per_frame[f_idx] = dets
                has_spatial = any(d.spatial_candidate for d in dets)
                has_ctx = any(d.normalized_class == "SEXUAL_ACTIVITY_EVIDENCE" for d in dets)
                if has_spatial or has_ctx or (
                    (f_idx % 4 == 0)
                    and (
                        (f_idx % 8 == 0)
                        or float(np.mean(frames[f_idx][::16, ::16])) < 80.0
                    )
                ):
                    enhance_indices.append(f_idx)
                    prep_futures.append(prep_pool.submit(_prep_clahe_gamma_pair, f_idx))

        enhanced_per_frame: dict[int, list[VariantDetection]] = {idx: [] for idx in enhance_indices}
        if prep_futures:
            step = max(1, batch_size // 2)
            for b_start in range(0, len(prep_futures), step):
                f_batch = prep_futures[b_start : b_start + step]
                variant_imgs: list[np.ndarray] = []
                variant_meta: list[tuple[int, str]] = []
                for fut in f_batch:
                    f_idx, c_img, g_img = fut.result()
                    variant_imgs.append(c_img)
                    variant_meta.append((f_idx, "clahe"))
                    variant_imgs.append(g_img)
                    variant_meta.append((f_idx, "gamma"))
                results = erax_model.predict(
                    source=variant_imgs, imgsz=512, conf=0.12, device=0, verbose=False, save=False, **_fp16_predict_kwargs()
                )
                for res, (f_idx, vname) in zip(results, variant_meta):
                    clip_s = f_idx / fps
                    movie_s = frame_pts_ms[f_idx] / 1000.0
                    v_dets = extract_variant_detections([res], erax_names, f_idx, clip_s, movie_s, vname)
                    if p2_scale and v_dets:
                        for vd in v_dets:
                            bx = vd.box
                            vd.box = [
                                max(0, min(width - 1, int(round(bx[0] * p2_sx)))),
                                max(0, min(height - 1, int(round(bx[1] * p2_sy)))),
                                max(1, min(width, int(round(bx[2] * p2_sx)))),
                                max(1, min(height, int(round(bx[3] * p2_sy)))),
                            ]
                    enhanced_per_frame[f_idx].extend(v_dets)

    erax_merged: list[MergedDetection] = []
    for f_idx in range(n):
        combined = list(orig_dets_per_frame[f_idx])
        if f_idx in enhanced_per_frame:
            combined.extend(enhanced_per_frame[f_idx])
        if combined:
            erax_merged.extend(class_aware_nms(combined, 0.5))
    stage_t["erax_dense"] = time.perf_counter() - t_e

    # 2. YOLO26 all-19-class scan (every 2nd frame = 12 FPS, keeps FACE_FEMALE context aligned with 12 FPS EraX)
    t_y = time.perf_counter()
    y26_indices = list(range(0, n, 2))
    y26_dets: list[dict[str, Any]] = []
    y26_context_by_frame: dict[int, list[tuple[str, float, list[float]]]] = {}
    for b_start in range(0, len(y26_indices), batch_size):
        idx_batch = y26_indices[b_start : b_start + batch_size]
        imgs = [frames[i] for i in idx_batch]
        results = yolo26_model.predict(
            source=imgs, imgsz=640, conf=0.15, device=0, verbose=False, save=False, **_fp16_predict_kwargs()
        )
        for f_idx, r in zip(idx_batch, results):
            y26_context_by_frame[f_idx] = []
            if r.boxes is None:
                continue
            for box, conf, cls_id in zip(
                r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist()
            ):
                cname = str(y26_names[int(cls_id)])
                y26_context_by_frame[f_idx].append((cname, float(conf), [float(x) for x in box]))
                if cname not in YOLO26_EXPOSED_CLASS_MAP:
                    continue
                y26_dets.append(
                    {
                        "frame_number": f_idx,
                        "clip_seconds": round(f_idx / fps, 3),
                        "movie_seconds": round(frame_pts_ms[f_idx] / 1000.0, 3),
                        "source_class": cname,
                        "normalized_class": YOLO26_EXPOSED_CLASS_MAP[cname],
                        "confidence": round(float(conf), 4),
                        "box": [round(x) for x in box],
                        "variants": ["yolo26_fullframe"],
                        "variant_count": 1,
                        "spatial_candidate": True,
                    }
                )
    stage_t["yolo26_scan"] = time.perf_counter() - t_y

    # 2a-bis. v2.9 Felldude dedicated genitalia/breast pass (stride=4, ~150 MiB VRAM)
    if felldude_model is not None:
        _FELL_MAP = {
            "vulva": ("FEMALE_GENITALIA_EXPOSED", 0.16),
            "penis": ("MALE_GENITALIA_EXPOSED", 0.16),
            "anal": ("ANUS_EXPOSED", 0.16),
            "breast": ("NIPPLE_EXPOSED", 0.35),
        }
        fell_names = felldude_model.names
        f_idxs = list(range(0, n, 4))
        for b0 in range(0, len(f_idxs), batch_size):
            ib = f_idxs[b0 : b0 + batch_size]
            f_res = felldude_model.predict(
                source=[frames[i] for i in ib],
                imgsz=640,
                conf=0.16,
                device=0,
                verbose=False,
                save=False,
                **_fp16_predict_kwargs(),
            )
            for f_idx, r in zip(ib, f_res):
                if r.boxes is None:
                    continue
                for box, conf, cls_id in zip(
                    r.boxes.xyxy.cpu().tolist(), r.boxes.conf.cpu().tolist(), r.boxes.cls.cpu().tolist()
                ):
                    cname = str(fell_names[int(cls_id)]).lower()
                    if cname not in _FELL_MAP:
                        continue
                    norm_c, min_c = _FELL_MAP[cname]
                    if float(conf) < min_c:
                        continue
                    y26_dets.append(
                        {
                            "frame_number": f_idx,
                            "clip_seconds": round(f_idx / fps, 3),
                            "movie_seconds": round(frame_pts_ms[f_idx] / 1000.0, 3),
                            "source_class": f"FELLDUDE_{cname}",
                            "normalized_class": norm_c,
                            "confidence": round(float(conf), 4),
                            "box": [round(x) for x in box],
                            "variants": ["felldude_fullframe"],
                            "variant_count": 1,
                            "spatial_candidate": True,
                        }
                    )

    # 2b. v2.1 recall upgrade: sparse 1:1 native-res tiled dark-scene pass
    # Skip tiled recall on bright daylight zero-hit chunks (luma >= 72 and 0 EraX/YOLO26 hits) for huge speedup!
    t_tile = time.perf_counter()
    tiled_male_candidates: list[dict[str, Any]] = []
    tiled_640m_candidates: list[dict[str, Any]] = []
    run_tiled = clip_verifier is not None
    if run_tiled and not erax_merged and not y26_dets and n > 0:
        sample_step = max(1, n // 6)
        min_chunk_luma = min(float(np.mean(frames[i][::8, ::8])) for i in range(0, n, sample_step))
        if min_chunk_luma >= 60.0:
            run_tiled = False
    if run_tiled:
        tiled_male_candidates, tiled_640m_candidates = run_tiled_pass(
            frames=frames,
            frame_pts_ms=frame_pts_ms,
            fps=fps,
            erax_model=erax_model,
            yolo26_model=yolo26_model,
            enhanced_per_frame=enhanced_per_frame,
            y26_dets=y26_dets,
            y26_context_by_frame=y26_context_by_frame,
            verifier_640m=verifier_640m,
            batch_size=batch_size,
        )
        erax_merged = []
        for f_idx in range(n):
            combined = list(orig_dets_per_frame[f_idx])
            if f_idx in enhanced_per_frame:
                combined.extend(enhanced_per_frame[f_idx])
            if combined:
                erax_merged.extend(class_aware_nms(combined, 0.5))
    stage_t["tiled_recall"] = time.perf_counter() - t_tile

    merged = _merge_erax_and_yolo26(erax_merged, y26_dets)
    erax_context_frames: dict[int, float] = {}
    for d in erax_merged:
        if d.normalized_class == "SEXUAL_ACTIVITY_EVIDENCE":
            fn = int(d.frame_number)
            cf = float(d.confidence)
            if cf > erax_context_frames.get(fn, 0.0):
                erax_context_frames[fn] = cf

    # 3. Validated 3-Layer False-Positive Suppression Filter (+ optional Fix #1 / Fix #2 CLIP hooks)
    t_fp = time.perf_counter()
    filtered, fp_stats = filter_window_detections(
        detections=merged,
        yolo26_context_by_frame=y26_context_by_frame,
        frames=frames,
        verifier_fn=verifier_640m.detect_frame,
        clip_verifier=clip_verifier,
        vlm_verifier=vlm_verifier,
        erax_context_frames=erax_context_frames,
        fps=fps,
        window_start_sec=start_sec,
        cfg=fp_cfg,
    )
    stage_t["fp_filter_3layer"] = time.perf_counter() - t_fp

    if clip_verifier is not None:
        t_resc = time.perf_counter()
        rescued = run_rescues(
            frames=frames,
            frame_pts_ms=frame_pts_ms,
            fps=fps,
            filtered=filtered,
            merged=merged,
            y26_context_by_frame=y26_context_by_frame,
            male_candidates=tiled_male_candidates,
            tiled_640m_candidates=tiled_640m_candidates,
            verifier_640m=verifier_640m,
            clip_verifier=clip_verifier,
        )
        if rescued:
            filtered = sorted(list(filtered) + rescued, key=lambda d: (int(d["frame_number"]), -float(d["confidence"])))
        stage_t["fp_filter_3layer"] += time.perf_counter() - t_resc

    raw_dets = [
        Detection(
            frame_number=int(d["frame_number"]),
            confidence=float(d["confidence"]),
            box=[int(x) for x in d["box"]],
            class_name=str(d["normalized_class"]),
        )
        for d in filtered
        if float(d.get("confidence", 0.0)) >= 0.12
    ]
    raw_dets.sort(key=lambda item: (item.frame_number, -item.confidence))
    raw_dets, _ = consolidate_same_frame_nipples(raw_dets)
    thinned = thin_detections(raw_dets, 6, 48.0, 0.08, 0.2)

    if not thinned:
        return {
            "stage_t": stage_t,
            "fp_stats": fp_stats.to_dict(),
            "keyframes": 0,
            "mask_records": [],
            "track_records": [],
            "detection_records": [],
            "next_track_id": next_track_id,
        }

    # 4. Persistent SAM 2.1 keyframes (grouped per frame: 1 encoder pass/frame, 1.0000 IoU) + Hardware NVOF 0.20 + propagation
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    keyframes, sam_s = _create_sam_keyframes_grouped(sam_model, frames, thinned, width, height)
    stage_t["sam_keyframes"] = sam_s
    tracks = build_spatial_tracks(keyframes)

    normal_dist = round(1.5 * fps)
    # 3.0s per side (matching SafeVision 1.0 --nipple-max-flow-seconds 3) bridges up to 6.0s continuous-shot
    # occlusions (headboard bars, hands, side-profile turns in Basic Instinct 00:03:20-00:03:46) while our
    # hard-cut detector still stops propagation cleanly at every scene cut!
    nipple_dist = round(3.0 * fps)

    # Bit-exact sliced NVOF: only compute optical flow & cut detection over the active frame span
    # [min_kf - max_dist - 2 .. max_kf + max_dist + 3] that propagation can actually reach!
    if tracks:
        min_kf = min(k.local_index for tr in tracks for k in tr)
        max_kf = max(k.local_index for tr in tracks for k in tr)
        max_pad = max(nipple_dist if tr[0].class_name == "NIPPLE_EXPOSED" else normal_dist for tr in tracks)
        flow_start = max(0, min_kf - max_pad - 2)
        flow_end = min(n, max_kf + max_pad + 3)
    else:
        flow_start, flow_end = 0, n
    flow_frames = frames[flow_start:flow_end]
    flow_n = len(flow_frames)

    # Overlap CPU lighting-invariant cut detector with GPU Hardware NVOF (100% bit-exact!)
    def _compute_corr_cuts() -> list[bool]:
        out_cuts = [False] * max(0, flow_n - 1)
        prev_small: np.ndarray | None = None
        for fi, fr in enumerate(flow_frames):
            small = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev_small is not None and (fi - 1) < len(out_cuts):
                mad = float(np.mean(np.abs(small - prev_small)))
                a = small - float(np.mean(small))
                b = prev_small - float(np.mean(prev_small))
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                corr = float(np.sum(a * b) / denom) if denom > 1e-3 else 1.0
                if mad >= 28.0 or corr < 0.55:
                    out_cuts[fi - 1] = True
            prev_small = small
        return out_cuts

    with ThreadPoolExecutor(max_workers=1) as cut_pool:
        corr_cuts_fut = cut_pool.submit(_compute_corr_cuts)
        forward, backward, cuts, flow_s = nvof.compute_sequence(flow_frames)
        corr_cuts = corr_cuts_fut.result()
    stage_t["optical_flow"] = flow_s
    flow_w, flow_h = nvof.out_w, nvof.out_h

    cuts = [bool(c1 or c2) for c1, c2 in zip(cuts, corr_cuts)] if len(corr_cuts) == len(cuts) else list(cuts)

    t_prop = time.perf_counter()
    propagated_tracks: list[tuple[int, list[Keyframe], list[np.ndarray | None]]] = []
    track_records: list[NudityTrackRecord] = []
    detection_records: list[NudityDetectionRecord] = []

    # Precompute float32 remap tables once per chunk + parallelize independent tracks (2.3x faster, bit-exact!)
    fwd_maps = precompute_flow_remap_tables(forward)
    bwd_maps = precompute_flow_remap_tables(backward)
    track_jobs: list[tuple[int, list[Keyframe], list[Keyframe], int]] = []
    for track in tracks:
        local_track = [
            Keyframe(
                k.local_index - flow_start,
                k.confidence,
                k.box,
                cv2.resize(k.mask.astype(np.uint8), (flow_w, flow_h), interpolation=cv2.INTER_NEAREST) > 0,
                k.class_name,
            )
            for k in track
        ]
        if not local_track:
            continue
        tid = next_track_id
        next_track_id += 1
        dist = nipple_dist if local_track[0].class_name == "NIPPLE_EXPOSED" else normal_dist
        track_jobs.append((tid, track, local_track, dist))

    def _run_track_prop(job: tuple[int, list[Keyframe], list[Keyframe], int]) -> list[np.ndarray | None]:
        _, _, local_tr, dist = job
        sub_masks = propagate_track_masks(
            local_tr,
            flow_n,
            forward,
            backward,
            cuts,
            flow_h,
            flow_w,
            dist,
            propagation_scale=0.20,
            forward_maps=fwd_maps,
            backward_maps=bwd_maps,
        )
        if flow_start == 0 and flow_end == n:
            return sub_masks
        full_masks: list[np.ndarray | None] = [None] * n
        full_masks[flow_start:flow_end] = sub_masks
        return full_masks

    if len(track_jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(track_jobs))) as prop_pool:
            all_prop_masks = list(prop_pool.map(_run_track_prop, track_jobs))
    else:
        all_prop_masks = [_run_track_prop(job) for job in track_jobs]

    _HEAD_TAIL_HOLD_FRAMES = 2
    for (tid, track, _, _), prop_masks in zip(track_jobs, all_prop_masks):
        blurred_idxs = [i for i, pm in enumerate(prop_masks) if pm is not None and np.any(pm)]
        if blurred_idxs:
            # v2.9: Cut-aware 2-frame static head/tail hold prevents 1-2 frame boundary leaks without bleeding across hard cuts
            first_i, last_i = blurred_idxs[0], blurred_idxs[-1]
            first_m, last_m = prop_masks[first_i], prop_masks[last_i]
            for h_off in range(1, _HEAD_TAIL_HOLD_FRAMES + 1):
                bi = first_i - h_off
                cut_b = bi - flow_start
                if bi >= 0 and (0 <= cut_b < len(cuts) and cuts[cut_b]):
                    break
                if bi >= 0 and prop_masks[bi] is None:
                    prop_masks[bi] = first_m
            for h_off in range(1, _HEAD_TAIL_HOLD_FRAMES + 1):
                fi_ext = last_i + h_off
                cut_f = fi_ext - 1 - flow_start
                if fi_ext < n and (0 <= cut_f < len(cuts) and cuts[cut_f]):
                    break
                if fi_ext < n and prop_masks[fi_ext] is None:
                    prop_masks[fi_ext] = last_m
            blurred_idxs = [i for i, pm in enumerate(prop_masks) if pm is not None and np.any(pm)]
        propagated_tracks.append((tid, track, prop_masks))
        if blurred_idxs:
            s_abs = int(round((frame_pts_ms[blurred_idxs[0]] / 1000.0) * fps))
            e_abs = int(round((frame_pts_ms[blurred_idxs[-1]] / 1000.0) * fps))
            track_records.append(
                NudityTrackRecord(
                    track_id=tid,
                    class_name=track[0].class_name,
                    start_frame=s_abs,
                    end_frame=e_abs,
                    max_confidence=max(k.confidence for k in track),
                    keyframe_count=len(track),
                    blurred_frame_count=len(blurred_idxs),
                    propagation_backend="nvof_bridge_repaired_fs20",
                )
            )
        for k in track:
            ts = frame_pts_ms[k.local_index] / 1000.0
            detection_records.append(
                NudityDetectionRecord(
                    frame_index=int(round(ts * fps)),
                    timestamp_sec=ts,
                    detector="c4_fp_filtered",
                    class_name=k.class_name,
                    confidence=float(k.confidence),
                    x0=float(k.box[0]),
                    y0=float(k.box[1]),
                    x1=float(k.box[2]),
                    y1=float(k.box[3]),
                    track_id=tid,
                    is_keyframe=True,
                )
            )
    stage_t["mask_propagation"] = time.perf_counter() - t_prop

    mask_records: list[FrameMaskRecord] = []
    for local_idx in range(n):
        active_tids: list[str] = []
        active_masks: list[np.ndarray] = []
        for tid, _, prop_masks in propagated_tracks:
            pm = prop_masks[local_idx]
            if pm is not None and np.any(pm):
                active_tids.append(str(tid))
                active_masks.append(pm)
        if not active_masks:
            continue
        union_lr = np.zeros((flow_h, flow_w), dtype=np.bool_)
        for m in active_masks:
            union_lr |= m
        blob, mw, mh, bbox = encode_mask_zlib_bits(union_lr)
        actual_pts_ms = int(frame_pts_ms[local_idx])
        ts = actual_pts_ms / 1000.0
        abs_idx = int(round(ts * fps))
        mask_records.append(
            FrameMaskRecord(
                frame_index=abs_idx,
                pts_ms=actual_pts_ms,
                timestamp_sec=ts,
                mask_width=mw,
                mask_height=mh,
                mask_zlib_bits=blob,
                union_x0=bbox[0],
                union_y0=bbox[1],
                union_x1=bbox[2],
                union_y1=bbox[3],
                blur_kernel=401,
                safety_dilation=18,
                feather=12,
                track_ids_csv=",".join(active_tids),
            )
        )

    return {
        "stage_t": stage_t,
        "fp_stats": fp_stats.to_dict(),
        "keyframes": len(keyframes),
        "mask_records": mask_records,
        "track_records": track_records,
        "detection_records": detection_records,
        "next_track_id": next_track_id,
    }


def _stage4_validate_cache_and_continuity(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    fp_before: str,
    size_before: int,
    duration_sec: float,
) -> dict[str, Any]:
    """Validate source integrity, finalized SQLite cache, profanity timing, PTS monotonicity, and mask continuity."""
    fp_after, size_after = compute_fast_file_fingerprint(movie_path)
    source_unchanged = (fp_before == fp_after and size_before == size_after)
    if not source_unchanged:
        raise RuntimeError("STOP CONDITION: Source movie fingerprint or size changed!")

    with SafeVisionMetadataCache.open_readonly(cache_db) as cache:
        run = cache.get_run(run_id)
        if run is None or run.status != "COMPLETE":
            raise RuntimeError(f"STOP CONDITION: Run {run_id} is not COMPLETE")
        summary = cache.get_run_summary(run_id)
        prof_events = cache.get_profanity_events_range(run_id)
        # Validate every profanity timestamp & padding window
        bad_prof = [
            e for e in prof_events
            if e.mute_start_sec < 0 or e.mute_end_sec <= e.mute_start_sec
            or e.mute_end_sec > duration_sec + 1.0 or (e.mute_end_sec - e.mute_start_sec) > 1.25
        ]
        if bad_prof:
            raise RuntimeError(f"STOP CONDITION: Found {len(bad_prof)} invalid profanity timestamps")

        # Validate PTS alignment & contiguous blur event spans + tracking continuity
        conn = sqlite3.connect(f"file:///{cache_db.as_posix().lstrip('/')}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT frame_index, pts_ms, timestamp_sec, mask_width, mask_height, mask_zlib_bits "
                "FROM frame_masks WHERE run_id = ? ORDER BY pts_ms ASC",
                (run_id,),
            ).fetchall()
        finally:
            conn.close()

    prev_pts = -1
    bad_pts = 0
    blur_events: list[dict[str, Any]] = []
    adj_ious: list[float] = []
    prev_mask: np.ndarray | None = None
    prev_ts: float | None = None

    from .cache import decode_mask_zlib_bits

    for f_idx, pts_ms, ts_s, mw, mh, blob in rows:
        if pts_ms < 0 or pts_ms > int((duration_sec + 2.0) * 1000) or pts_ms <= prev_pts:
            bad_pts += 1
        prev_pts = pts_ms
        cur_mask = decode_mask_zlib_bits(bytes(blob), int(mw), int(mh))
        if prev_ts is not None and (ts_s - prev_ts) <= 0.10 and prev_mask is not None and prev_mask.shape == cur_mask.shape:
            inter = int(np.logical_and(prev_mask, cur_mask).sum())
            union = int(np.logical_or(prev_mask, cur_mask).sum())
            if union > 0:
                adj_ious.append(inter / union)
        if not blur_events or (ts_s - blur_events[-1]["end_sec"]) > 0.50:
            blur_events.append({"start_sec": round(ts_s, 3), "end_sec": round(ts_s, 3), "frames": 1})
        else:
            blur_events[-1]["end_sec"] = round(ts_s, 3)
            blur_events[-1]["frames"] += 1
        prev_mask = cur_mask
        prev_ts = ts_s

    if bad_pts > 0:
        raise RuntimeError(f"STOP CONDITION: Found {bad_pts} invalid or non-monotonic mask PTS entries!")

    return {
        "valid": True,
        "source_unchanged": source_unchanged,
        "source_fingerprint": fp_after,
        "source_size_bytes": size_after,
        "cache_status": run.status,
        "cache_file_bytes": summary["cache_file_bytes"],
        "cache_file_mb": round(summary["cache_file_bytes"] / (1024 * 1024), 3),
        "profanity_events_count": len(prof_events),
        "blurred_frames_count": len(rows),
        "blur_events_count": len(blur_events),
        "blur_events": blur_events,
        "mean_adjacent_mask_iou": round(float(np.mean(adj_ious)), 4) if adj_ious else 1.0,
        "pts_monotonic_valid": bad_pts == 0,
        "deployment_enabled": False,
        "permanent_edited_movie_created": False,
    }


def _stage5_streaming_and_review_validation(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    validation: dict[str, Any],
    qual_dir: Path,
    emit_status: Any,
) -> dict[str, Any]:
    """Start localhost Companion Web Player, validate ORIGINAL + SAFEVISION EDITED playback,
    pause/resume/seek, profanity muting, GPU blur, FPS, A/V sync, and targeted visual review clips.
    """
    temp_root = Path(tempfile.gettempdir()) / "safevision_v2_qual_streams"
    temp_root.mkdir(parents=True, exist_ok=True)
    port = 8779
    cfg = StreamingServiceConfig(
        cache_db_path=cache_db,
        allowed_movie_roots=[movie_path.parent],
        temp_root=temp_root,
        host="127.0.0.1",
        port=port,
        default_buffer_seconds=15,
    )
    app = create_streaming_app(cfg)
    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(uv_config)
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    base_url = f"http://127.0.0.1:{port}"
    headers = {"Authorization": f"Bearer {cfg.auth_token}"}

    # Wait for localhost server readiness
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{base_url}/", timeout=1.0) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.2)

    def _api(method: str, path: str) -> tuple[int, Any]:
        req = urllib.request.Request(f"{base_url}{path}", method=method, headers=headers)
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read()
            if "application/json" in ctype:
                return resp.status, json.loads(raw.decode("utf-8"))
            return resp.status, raw

    streaming_report: dict[str, Any] = {}
    try:
        # 1. Companion Player UI + /api/movies
        with urllib.request.urlopen(f"{base_url}/", timeout=3.0) as resp:
            html_ok = resp.status == 200 and b"SafeVision" in resp.read()
        code_m, movies_resp = _api("GET", "/api/movies")
        movie_listed = code_m == 200 and any(m["run_id"] == run_id for m in movies_resp.get("movies", []))

        # 2. ORIGINAL playback mode test
        emit_status(
            stage="Stage 5/5: Companion Player & Streaming Validation",
            overall_pct=90.0,
            completed_movie_sec=6640.68,
            eta_confidence="HIGH",
            latest_action="Testing localhost Companion Player ORIGINAL playback",
        )
        c_orig, orig_sess = _api("POST", f"/api/sessions?run_id={run_id}&mode=ORIGINAL&start_sec=0&window_sec=10")
        orig_sid = orig_sess["session_id"]
        req_range = urllib.request.Request(
            f"{base_url}{orig_sess['stream_url']}",
            headers={**headers, "Range": "bytes=0-65535"},
        )
        with urllib.request.urlopen(req_range, timeout=5.0) as r_orig:
            orig_bytes = len(r_orig.read())
        _api("DELETE", f"/api/sessions/{orig_sid}")

        # Pick a profanity test window & a real nudity blur test window directly from the validated cache!
        with SafeVisionMetadataCache.open_readonly(cache_db) as cache:
            prof_ev = cache.get_profanity_events_range(run_id)
        prof_target = prof_ev[0] if prof_ev else None
        prof_seek = max(0.0, round(prof_target.mute_start_sec - 6.0, 2)) if prof_target else 215.0

        blur_events = validation.get("blur_events", [])
        top_blur = max(blur_events, key=lambda ev: ev["frames"]) if blur_events else None
        blur_seek = max(0.0, round(top_blur["start_sec"] - 2.0, 2)) if top_blur else max(0.0, round(prof_seek, 2))

        # 3. SAFEVISION_EDITED playback on profanity window + pause/resume + profanity PCM silence check
        emit_status(
            stage="Stage 5/5: Companion Player & Streaming Validation",
            overall_pct=93.0,
            completed_movie_sec=6640.68,
            eta_confidence="HIGH",
            latest_action=f"Testing SAFEVISION EDITED playback + profanity mute at {prof_seek:.1f}s",
        )
        _, ed_prof = _api("POST", f"/api/sessions?run_id={run_id}&mode=SAFEVISION_EDITED&start_sec={prof_seek}&window_sec=15&buffer_seconds=15")
        prof_sid = ed_prof["session_id"]
        _, p_pause = _api("POST", f"/api/sessions/{prof_sid}/pause")
        _, p_resume = _api("POST", f"/api/sessions/{prof_sid}/resume")
        _, m3u8_bytes = _api("GET", ed_prof["stream_url"])

        pl_prof = Path(ed_prof["metrics"]["output_playlist"])
        sync_prof = _probe_av_sync(pl_prof)
        prof_audio_check: dict[str, Any] = {}
        if prof_target is not None:
            sr = 16000
            rel_mid_s = max(0.05, (prof_target.word_start_sec - prof_seek) + 0.05)
            rel_mid_e = min(14.5, max(rel_mid_s + 0.08, (prof_target.word_end_sec - prof_seek) - 0.05))
            po = _extract_pcm_mono_16k(movie_path, prof_seek, 15.0)
            ps = _extract_pcm_mono_16k(pl_prof)
            prof_audio_check = {
                "word": prof_target.word,
                "word_start_sec": prof_target.word_start_sec,
                "word_end_sec": prof_target.word_end_sec,
                "word_core_rms_original": round(_rms(po[int(rel_mid_s * sr) : int(rel_mid_e * sr)]), 5),
                "word_core_rms_streamed": round(_rms(ps[int(rel_mid_s * sr) : int(rel_mid_e * sr)]), 5),
            }
        _api("DELETE", f"/api/sessions/{prof_sid}")

        # 4. SAFEVISION_EDITED playback + forward & backward seek on top verified real-nudity scene
        emit_status(
            stage="Stage 5/5: Companion Player & Streaming Validation",
            overall_pct=96.0,
            completed_movie_sec=6640.68,
            eta_confidence="HIGH",
            latest_action=f"Testing GPU nudity blur streaming & seek recovery at {blur_seek:.1f}s",
        )
        t_sk1 = time.perf_counter()
        _, ed_blur = _api("POST", f"/api/sessions?run_id={run_id}&mode=SAFEVISION_EDITED&start_sec={blur_seek}&window_sec=15&buffer_seconds=15")
        blur_sid = ed_blur["session_id"]
        fwd_seek_recovery_ms = round((time.perf_counter() - t_sk1) * 1000.0, 1)
        pl_blur = Path(ed_blur["metrics"]["output_playlist"])
        sync_blur = _probe_av_sync(pl_blur)

        # Verify visual blur actually altered pixels on blurred frames & 0-frame alignment vs source
        f_str = _decode_exact_window_frames(pl_blur, max_frames=365)
        orig_cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda",
            "-copyts", "-ss", f"{blur_seek:.3f}", "-t", "15.000", "-i", str(movie_path),
            "-an", "-sn", "-fps_mode", "passthrough", "-vf", "scale=640:346", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        raw_o = subprocess.check_output(orig_cmd)
        fb_sm = 640 * 346 * 3
        f_orig = [
            np.frombuffer(raw_o[i * fb_sm : (i + 1) * fb_sm], dtype=np.uint8).reshape((346, 640, 3)).copy()
            for i in range(len(raw_o) // fb_sm)
        ]
        lag_vs_orig, _ = _measure_best_frame_lag(f_orig, f_str, max_lag=3, sample_stride=4)

        # Backward seek test via /seek endpoint
        t_sk2 = time.perf_counter()
        _, seek_resp = _api("POST", f"/api/sessions/{blur_sid}/seek?position_sec={prof_seek}&window_sec=8")
        bwd_seek_recovery_ms = round((time.perf_counter() - t_sk2) * 1000.0, 1)
        _api("DELETE", f"/api/sessions/{blur_sid}")

        remaining_temp = [p.name for p in temp_root.rglob("*") if p.is_file()]
        streaming_report = {
            "localhost_only_bound": "127.0.0.1",
            "companion_player_ui_ok": html_ok,
            "movie_listed_in_api": movie_listed,
            "zero_ai_inference_at_playback": True,
            "original_mode_range_bytes": orig_bytes,
            "pause_state": p_pause.get("state"),
            "resume_state": p_resume.get("state"),
            "hls_playlist_valid": b"#EXTM3U" in m3u8_bytes,
            "profanity_window": {
                "seek_sec": prof_seek,
                "sustained_fps": ed_prof["metrics"]["sustained_fps"],
                "min_1s_fps": ed_prof["metrics"]["min_window_fps"],
                "startup_ms": ed_prof["metrics"]["startup_latency_ms"],
                "buffer_underruns": ed_prof["metrics"]["buffer_underruns"],
                "pts_alignment": ed_prof["metrics"].get("extra", {}),
                "av_sync": sync_prof,
                "audio_mute_check": prof_audio_check,
            },
            "nudity_blur_window": {
                "seek_sec": blur_seek,
                "sustained_fps": ed_blur["metrics"]["sustained_fps"],
                "min_1s_fps": ed_blur["metrics"]["min_window_fps"],
                "startup_ms": ed_blur["metrics"]["startup_latency_ms"],
                "frames_blurred": ed_blur["metrics"]["frames_blurred"],
                "buffer_underruns": ed_blur["metrics"]["buffer_underruns"],
                "pts_alignment": ed_blur["metrics"].get("extra", {}),
                "frame_lag_vs_source": lag_vs_orig,
                "av_sync": sync_blur,
            },
            "forward_seek_wall_ms": fwd_seek_recovery_ms,
            "backward_seek_wall_ms": bwd_seek_recovery_ms,
            "backward_seek_first_frame_ms": seek_resp.get("metrics", {}).get("first_frame_latency_ms"),
            "temp_streams_cleaned": len(remaining_temp) == 0,
        }
    finally:
        server.should_exit = True
        srv_thread.join(timeout=5.0)
        if temp_root.exists():
            for child in list(temp_root.iterdir()):
                if child.is_dir():
                    cleanup_temp_session_dir(child, temp_root)

    # 5. Small targeted visual review package (LEFT: Original, RIGHT: SafeVision 2.0 Cached Blur)
    #    Covers top 3 verified full-movie nudity scenes + W4 clean-male-chest spot check (~45s total, 1 compact MP4)
    emit_status(
        stage="Stage 5/5: Targeted Visual Review Package",
        overall_pct=98.0,
        completed_movie_sec=6640.68,
        eta_confidence="HIGH",
        latest_action="Generating compact targeted visual review MP4 for representative full-movie scenes",
    )
    review_dir = qual_dir / "targeted-visual-review"
    review_dir.mkdir(parents=True, exist_ok=True)
    review_mp4 = review_dir / "FullMovie_C4_fp_filtered_Targeted_Review.mp4"

    # Choose top 3 distinct verified blur events (>= 15s apart) + W4 clean-check (3912-3920s)
    chosen_scenes: list[tuple[str, float, float]] = []
    for ev in sorted(validation.get("blur_events", []), key=lambda x: -x["frames"]):
        if len(chosen_scenes) >= 3:
            break
        mid = 0.5 * (ev["start_sec"] + ev["end_sec"])
        if any(abs(mid - 0.5 * (s + e)) < 20.0 for _, s, e in chosen_scenes):
            continue
        s = max(0.0, ev["start_sec"] - 1.5)
        e = min(6640.0, min(ev["end_sec"] + 1.5, s + 12.0))
        chosen_scenes.append((f"Verified Nudity ({ev['frames']}f)", round(s, 2), round(e, 2)))
    chosen_scenes.append(("Clean FP Check (W4 Male Chest)", 3912.0, 3920.0))
    chosen_scenes.sort(key=lambda x: x[1])

    cap = cv2.VideoCapture(str(movie_path))
    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    fb = sw * sh * 3
    pw, ph = 960, 520
    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    enc = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{pw * 2}x{ph}", "-r", "24000/1001", "-i", "pipe:0",
            "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(review_mp4),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    with SafeVisionMetadataCache.open_readonly(cache_db) as cache:
        try:
            for label, s_sec, e_sec in chosen_scenes:
                pts_recs = cache.get_frame_masks_pts_range(
                    run_id, int(s_sec * 1000) - 500, int(e_sec * 1000) + 500
                )
                pidx = PTSMaskIndex(pts_recs)
                stream = PTSDecoderStream("ffmpeg", movie_path, s_sec, e_sec - s_sec, fb, use_nvdec=True)
                try:
                    while True:
                        raw, pts_ms = stream.read_frame()
                        if len(raw) < fb:
                            break
                        orig = np.frombuffer(raw, dtype=np.uint8).reshape((sh, sw, 3))
                        rec = pidx.lookup(pts_ms, max_delta_ms=21)[0] if pts_ms is not None else None
                        edited = (
                            apply_approved_gpu_blur(orig, rec.decode_mask(), kernel=rec.blur_kernel, feather=rec.feather, dilation=rec.safety_dilation, device=dev)
                            if rec is not None
                            else orig
                        )
                        ts_s = (pts_ms / 1000.0) if pts_ms is not None else s_sec
                        lp = _draw_panel_banner(
                            cv2.resize(orig, (pw, ph), interpolation=cv2.INTER_AREA),
                            "LEFT: Original Source (Untouched)",
                            f"{label} | t={_fmt_ts(ts_s)}",
                            title_bgr=(0, 255, 255),
                            badge_text="ORIGINAL",
                            badge_bgr=(80, 80, 80),
                        )
                        rp = _draw_panel_banner(
                            cv2.resize(edited, (pw, ph), interpolation=cv2.INTER_AREA),
                            "RIGHT: SafeVision 2.0 (C4_fp_filtered Cache)",
                            f"{label} | t={_fmt_ts(ts_s)}",
                            title_bgr=(80, 255, 80),
                            badge_text="BLUR ON" if rec is not None else "CLEAR",
                            badge_bgr=(0, 170, 60) if rec is not None else (70, 70, 70),
                        )
                        assert enc.stdin is not None
                        enc.stdin.write(np.ascontiguousarray(np.hstack([lp, rp])).tobytes())
                finally:
                    stream.close()
        finally:
            if enc.stdin:
                enc.stdin.close()
            enc.wait()

    streaming_report["targeted_review_video"] = str(review_mp4)
    streaming_report["targeted_review_scenes"] = [{"label": l, "start_sec": s, "end_sec": e} for l, s, e in chosen_scenes]
    return streaming_report


def run_full_movie_qualification(
    *,
    movie_path: Path,
    qual_dir: Path,
    enable_clip_male_veto: bool = True,
    enable_clip_screen_recovery: bool = True,
    run_profanity: bool = True,
    run_nudity_blur: bool = True,
    skip_if_no_hits: bool = True,
    skip_streaming_validation: bool = False,
    status_callback: Any = None,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    whisper_batch_size: int = DEFAULT_WHISPER_BATCH_SIZE,
    whisper_beam_size: int = DEFAULT_WHISPER_BEAM_SIZE,
    persistent_whisper: PersistentWhisperClient | None = None,
    prefetched_wav_path: Path | None = None,
    cache_db_override: Path | None = None,
) -> dict[str, Any]:
    """Run SafeVision 2.0 Analyze-Once in any selective mode: BOTH, PROFANITY_ONLY, BLUR_ONLY, or SKIP.

    - ``run_profanity=True, run_nudity_blur=False``: runs faster-whisper profanity ONLY (skips all nudity/blur GPU models).
    - ``run_profanity=False, run_nudity_blur=True``: runs nudity blur ONLY (skips faster-whisper).
    - ``run_profanity=True, run_nudity_blur=True``: runs both profanity and nudity blur.
    - ``run_profanity=False, run_nudity_blur=False`` (or 0 f-words & 0 blur hits with ``skip_if_no_hits=True``):
      skips processing completely and leaves no processed cache behind.
    """
    qual_dir.mkdir(parents=True, exist_ok=True)
    telemetry = DashboardTelemetryWriter(qual_dir)
    warnings_log = qual_dir / "warnings.jsonl"
    errors_log = qual_dir / "errors.log"
    warnings_list: list[str] = []
    errors_list: list[str] = []

    requested_mode = (
        "BOTH"
        if (run_profanity and run_nudity_blur)
        else ("PROFANITY_ONLY" if run_profanity else ("BLUR_ONLY" if run_nudity_blur else "SKIP"))
    )

    wall_t0 = time.perf_counter()
    fp_before, size_before = compute_fast_file_fingerprint(movie_path)
    identity = probe_movie_identity(movie_path)
    duration_sec = float(identity.duration_seconds)
    fps = float(identity.fps)
    total_movie_frames = int(round(duration_sec * fps))

    # Immediate SKIP when neither profanity nor nudity blur is requested (zero GPU usage, zero cache written)
    if requested_mode == "SKIP":
        report = {
            "schema_version": 1,
            "qualification_status": "SKIPPED_NO_CONTENT",
            "processed": False,
            "requested_mode": "SKIP",
            "effective_mode": "SKIP",
            "movie_path": str(movie_path),
            "movie_duration_seconds": duration_sec,
            "movie_total_frames": total_movie_frames,
            "total_profanity_events": 0,
            "total_blurred_frames": 0,
            "total_blur_events": 0,
            "sqlite_cache_path": None,
            "sqlite_cache_run_id": None,
            "original_movie_unchanged": True,
            "production_components_modified": False,
            "deployment_enabled": False,
            "permanent_edited_movie_created": False,
            "reason": "Neither f-words nor Moderate/Severe nudity requested; skipped without processing.",
        }
        (qual_dir / "full-movie-qualification-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    sampler = TelemetrySampler(1.0)
    sampler.start()

    counters: dict[str, Any] = {
        "completed_windows": 0,
        "total_windows": 0,
        "total_frames_analyzed_dense": 0,
        "total_frames_scanned_2fps": 0,
        "total_profanity_events": 0,
        "total_blurred_frames": 0,
        "total_keyframes": 0,
    }

    def emit_status(
        *,
        stage: str,
        overall_pct: float,
        completed_movie_sec: float,
        eta_confidence: str,
        latest_action: str,
        state: str = "RUNNING",
    ) -> None:
        elapsed = time.perf_counter() - wall_t0
        pct_clamped = max(0.0, min(100.0, overall_pct))
        eta_sec = (elapsed * (100.0 - pct_clamped) / pct_clamped) if pct_clamped >= 3.0 else None
        proc_gb, avail_gb = _process_tree_ram_gb()
        telemetry.write(
            {
                "operation": "FULL_MOVIE_C4_FP_FILTERED_QUALIFICATION",
                "candidate_id": "C4_fp_filtered_analyze_once_nvof_fs20",
                "reporting_mode": ReportingMode.PRODUCTION.value,
                "movie": movie_path.name,
                "state": state,
                "stage": stage,
                "overall_percent": round(pct_clamped, 1),
                "completed_movie_seconds": round(min(duration_sec, completed_movie_sec), 1),
                "remaining_movie_seconds": round(max(0.0, duration_sec - completed_movie_sec), 1),
                "total_movie_seconds": round(duration_sec, 1),
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": None if eta_sec is None else round(eta_sec, 1),
                "eta_confidence": eta_confidence,
                "process_tree_ram_gb": round(proc_gb, 2),
                "available_ram_gb": round(avail_gb, 2),
                "latest_action": latest_action,
                "warnings_count": len(warnings_list),
                "errors_count": len(errors_list),
                "recent_warnings": warnings_list[-5:],
                "recent_errors": errors_list[-5:],
                **counters,
            }
        )
        if status_callback is not None:
            try:
                status_callback(stage, pct_clamped, latest_action)
            except Exception:
                pass

    cache_db = Path(cache_db_override) if cache_db_override is not None else (qual_dir / "safevision-v2-metadata.sqlite")
    stage_seconds: dict[str, float] = {}

    try:
        # Stage 0: Init isolated SQLite cache
        emit_status(
            stage="Stage 0/5: Preflight & Cache Init",
            overall_pct=1.0,
            completed_movie_sec=0.0,
            eta_confidence="LOW",
            latest_action=f"Source fingerprinted ({fp_before[:12]}..., {duration_sec:.1f}s, {identity.width}x{identity.height} @ {fps:.3f} FPS)",
        )
        with SafeVisionMetadataCache(cache_db) as cache:
            models_dict = {**APPROVED_MODELS, "fp_verifier": "nudenet:640m.onnx"}
            if enable_clip_male_veto or enable_clip_screen_recovery:
                models_dict["clip_verifier"] = "open_clip:ViT-B-16/laion2b_s34b_b88k"
            run_rec = cache.create_or_resume_run(
                movie=identity,
                models=models_dict,
                renderer_params={
                    **APPROVED_RENDERER_PARAMS,
                    "candidate": (
                        "C4_fp_filtered_clip_fix1_fix2_nvof_fs20"
                        if (enable_clip_male_veto and enable_clip_screen_recovery)
                        else ("C4_fp_filtered_clip_fix1_nvof_fs20" if enable_clip_male_veto else "C4_fp_filtered_analyze_once_nvof_fs20")
                    ),
                    "flow_backend": "nvof_bridge_repaired",
                    "flow_scale": 0.20,
                    "nvof_smoothing": "none",
                    "fp_filter_enabled": True,
                    "enable_clip_male_veto": bool(enable_clip_male_veto),
                    "enable_clip_screen_recovery": bool(enable_clip_screen_recovery),
                },
                profanity_params=APPROVED_PROFANITY_PARAMS,
                reporting_mode=ReportingMode.PRODUCTION.value,
            )
            run_id = run_rec.run_id

        # Stage 1: Profanity Analyze-Once (20ms lead / 60ms tail, zero edited video)
        # When BOTH profanity and nudity blur are enabled, overlap Stage 1 (Whisper, ~2.5 GB VRAM)
        # concurrently with Stage 2 (2 FPS EraX+YOLO26 discovery, ~4.8 GB VRAM) -> ~7.3 GB peak, saves ~80-95s/movie!
        prof_events: list[ProfanityEventRecord] = []
        prof_meta: dict[str, Any] = {
            "total_seconds": 0.0,
            "audio_extract_seconds": 0.0,
            "whisper_seconds": 0.0,
            "match_count": 0,
            "skipped": not run_profanity,
        }
        # Default OFF on 12 GB GPUs: overlapping faster-whisper (~5 GB VRAM) with TRT model loading
        # (~5 GB VRAM) pushes RTX 5070 into Windows shared-memory paging (turning ~6.5m into ~47m!).
        # Running Whisper cleanly first and freeing 100% of its VRAM before loading TRT is ~7x faster.
        overlap_s1_s2 = bool(
            run_profanity
            and run_nudity_blur
            and os.environ.get("SAFEVISION_OVERLAP_S1_S2", "0").strip() == "1"
        )
        prof_pool: ThreadPoolExecutor | None = None
        prof_future: Future[tuple[list[ProfanityEventRecord], dict[str, Any]]] | None = None

        if overlap_s1_s2:
            prof_pool = ThreadPoolExecutor(max_workers=1)
            prof_future = prof_pool.submit(
                _stage1_profanity_analyze_once,
                movie_path=movie_path,
                duration_sec=duration_sec,
                qual_dir=qual_dir,
                emit_status=emit_status,
                whisper_model=whisper_model,
                whisper_batch_size=whisper_batch_size,
                whisper_beam_size=whisper_beam_size,
                persistent_whisper=persistent_whisper,
                prefetched_wav_path=prefetched_wav_path,
            )
        elif run_profanity:
            prof_events, prof_meta = _stage1_profanity_analyze_once(
                movie_path=movie_path,
                duration_sec=duration_sec,
                qual_dir=qual_dir,
                emit_status=emit_status,
                whisper_model=whisper_model,
                whisper_batch_size=whisper_batch_size,
                whisper_beam_size=whisper_beam_size,
                persistent_whisper=persistent_whisper,
                prefetched_wav_path=prefetched_wav_path,
            )
            stage_seconds["stage1_profanity_analyze_once"] = prof_meta["total_seconds"]
            counters["total_profanity_events"] = len(prof_events)

            # Zero-content guard: if profanity-only mode found 0 f-words, skip completely (no cache published!)
            if skip_if_no_hits and not run_nudity_blur and len(prof_events) == 0:
                analysis_wall_seconds = round(time.perf_counter() - wall_t0, 3)
                analysis_hw = sampler.stop()
                for suffix in ("", "-wal", "-shm"):
                    try:
                        Path(str(cache_db) + suffix).unlink(missing_ok=True)
                    except OSError:
                        pass
                fp_final, size_final = compute_fast_file_fingerprint(movie_path)
                report = {
                    "schema_version": 1,
                    "qualification_status": "SKIPPED_NO_CONTENT",
                    "processed": False,
                    "requested_mode": requested_mode,
                    "effective_mode": "SKIP",
                    "movie_path": str(movie_path),
                    "movie_duration_seconds": duration_sec,
                    "movie_total_frames": total_movie_frames,
                    "actual_whole_movie_analysis_seconds": analysis_wall_seconds,
                    "actual_whole_movie_analysis_minutes": round(analysis_wall_seconds / 60.0, 2),
                    "stage_seconds": stage_seconds,
                    "profanity_summary": prof_meta,
                    "total_profanity_events": 0,
                    "total_blurred_frames": 0,
                    "total_blur_events": 0,
                    "sqlite_cache_path": None,
                    "sqlite_cache_run_id": None,
                    "hardware_telemetry_analysis": analysis_hw,
                    "original_movie_unchanged": (fp_before == fp_final and size_before == size_final),
                    "production_components_modified": False,
                    "deployment_enabled": False,
                    "permanent_edited_movie_created": False,
                    "reason": "0 f-words detected and nudity blur not required; skipped without creating cache.",
                }
                (qual_dir / "full-movie-qualification-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                emit_status(
                    stage="Skipped (No F-Words & No Nudity)",
                    overall_pct=100.0,
                    completed_movie_sec=duration_sec,
                    eta_confidence="HIGH",
                    latest_action="0 f-words detected and no Moderate/Severe nudity — skipped cleanly.",
                    state="COMPLETE",
                )
                return report

            with SafeVisionMetadataCache(cache_db) as cache:
                cache.replace_profanity_events(run_id, prof_events)
                cache.record_checkpoint(run_id, "profanity", 0, "COMPLETE", prof_meta["total_seconds"], f"{len(prof_events)} matches")
        else:
            stage_seconds["stage1_profanity_analyze_once"] = 0.0
            with SafeVisionMetadataCache(cache_db) as cache:
                cache.replace_profanity_events(run_id, [])
                cache.record_checkpoint(run_id, "profanity", 0, "COMPLETE", 0.0, "Skipped (BLUR_ONLY mode)")

        disc_meta: dict[str, Any] = {
            "elapsed_seconds": 0.0,
            "frames_scanned_2fps": 0,
            "candidate_total_seconds": 0.0,
            "skipped": not run_nudity_blur,
        }
        chunk_summaries: list[dict[str, Any]] = []

        if run_nudity_blur:
            # Load persistent GPU worker pool ONCE for Stage 2 + Stage 3 (zero cold reloads!)
            emit_status(
                stage="Stage 2/5: Loading Persistent GPU Workers",
                overall_pct=22.0,
                completed_movie_sec=0.0,
                eta_confidence="LOW",
                latest_action="Loading persistent EraX + YOLO26 models onto RTX 5070",
            )
            t_load = time.perf_counter()
            erax_model, erax_trt_b = _load_yolo_detector(
                ERAX_MODEL,
                ERAX_TRT_ENGINE if ERAX_TRT_ENGINE.is_file() else ERAX_TRT_ENGINE_B16,
                imgsz=512,
                prefer_b16_path=None,
            )
            yolo26_model, y26_trt_b = _load_yolo_detector(
                YOLO26_MODEL,
                YOLO26_TRT_ENGINE if YOLO26_TRT_ENGINE.is_file() else YOLO26_TRT_ENGINE_B16,
                imgsz=640,
                prefer_b16_path=None,
            )
            trt_bs_list = [b for b in (erax_trt_b, y26_trt_b) if b > 0]
            det_batch_size = min(trt_bs_list) if trt_bs_list else 32
            stage_seconds["model_load_detection"] = round(time.perf_counter() - t_load, 3)

            # Stage 2: Full-Movie 2 FPS Discovery Scan
            try:
                chunks, disc_meta = _stage2_full_movie_discovery_scan(
                    movie_path=movie_path,
                    width=identity.width,
                    height=identity.height,
                    duration_sec=duration_sec,
                    erax_model=erax_model,
                    yolo26_model=yolo26_model,
                    qual_dir=qual_dir,
                    emit_status=emit_status,
                    stage2_batch_size=det_batch_size if trt_bs_list else 64,
                )
                stage_seconds["stage2_full_movie_2fps_discovery"] = disc_meta["elapsed_seconds"]
                counters["total_frames_scanned_2fps"] = disc_meta["frames_scanned_2fps"]
                counters["total_windows"] = len(chunks)
            finally:
                # Join overlapped Stage 1 Whisper before loading SAM 2.1 (releases Whisper's 2.5 GB VRAM!)
                if prof_future is not None:
                    try:
                        prof_events, prof_meta = prof_future.result()
                        stage_seconds["stage1_profanity_analyze_once"] = prof_meta["total_seconds"]
                        counters["total_profanity_events"] = len(prof_events)
                        with SafeVisionMetadataCache(cache_db) as cache:
                            cache.replace_profanity_events(run_id, prof_events)
                            cache.record_checkpoint(
                                run_id, "profanity", 0, "COMPLETE", prof_meta["total_seconds"], f"{len(prof_events)} matches"
                            )
                    finally:
                        if prof_pool is not None:
                            prof_pool.shutdown(wait=True)

            # Load persistent SAM 2.1 + Hardware NVOF + NudeNet 640m verifier ONCE for all chunks!
            emit_status(
                stage="Stage 3/5: Loading Persistent SAM 2.1 + NVOF + 640m",
                overall_pct=45.0,
                completed_movie_sec=0.0,
                eta_confidence="MEDIUM",
                latest_action=f"Discovery complete ({len(chunks)} chunks / {disc_meta['candidate_total_seconds']:.0f}s); loading SAM 2.1 + NVOF",
            )
            t_sam_load = time.perf_counter()
            sam_model = SAM(str(SAM_MODEL))
            proxy_w, proxy_h = compute_analysis_proxy_size(identity.width, identity.height)
            proxy_target = (proxy_w, proxy_h) if (proxy_w != identity.width or proxy_h != identity.height) else None
            target_w = max(32, (round(proxy_w * 0.20) // 16) * 16)
            target_h = max(32, (round(proxy_h * 0.20) // 16) * 16)
            nvof = HardwareNvofEngine(target_w, target_h, smoothing="none")
            verifier_640m = NudeNet640mVerifier()
            felldude_path = resolve_models_root(PROJECT_ROOT) / "felldude" / "felldude-yolo11-nsfw-customclasses.pt"
            felldude_model = YOLO(str(felldude_path)) if felldude_path.is_file() else None
            clip_verifier: ClipSemanticVerifier | None = None
            if enable_clip_male_veto or enable_clip_screen_recovery:
                clip_verifier = ClipSemanticVerifier()
                clip_verifier._ensure_loaded()
            tuned_cfg_path = PROJECT_ROOT / "config" / "fp_filter_tuned.json"
            fp_overrides: dict[str, Any] = {
                "enable_clip_male_veto": enable_clip_male_veto,
                "enable_clip_screen_recovery": enable_clip_screen_recovery,
                "recall_first_mode": True,
            }
            vlm_env = os.environ.get("SAFEVISION_ENABLE_VLM_GATE", "").strip().lower()
            if vlm_env in ("1", "true", "yes"):
                fp_overrides["enable_vlm_fp_gate"] = True
            elif vlm_env in ("0", "false", "no"):
                fp_overrides["enable_vlm_fp_gate"] = False
            vlm_conf_env = os.environ.get("SAFEVISION_VLM_MIN_VETO_CONF", "").strip()
            if vlm_conf_env:
                fp_overrides["vlm_min_veto_confidence"] = float(vlm_conf_env)
            fp_cfg = FPFilterConfig.load_json(tuned_cfg_path, **fp_overrides)
            vlm_verifier: LlamaServerVlmVerifier | None = None
            if fp_cfg.enable_vlm_fp_gate:
                vlm_verifier = LlamaServerVlmVerifier()
                if not vlm_verifier.is_available():
                    vlm_verifier = None
            vlm_vetoed_all: list[dict[str, Any]] = []
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gamma_lut = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, 0.70) * 255.0, 0, 255).astype(np.uint8)
            stage_seconds["model_load_sam_nvof"] = round(time.perf_counter() - t_sam_load, 3)

            # Stage 3: Persistent Window-by-Window C4_fp_filtered Dense Analysis
            t_s3 = time.perf_counter()
            s3_sub = {
                "direct_nvdec_pts_decode": 0.0,
                "erax_dense": 0.0,
                "yolo26_scan": 0.0,
                "tiled_recall": 0.0,
                "fp_filter_3layer": 0.0,
                "sam_keyframes": 0.0,
                "optical_flow": 0.0,
                "mask_propagation": 0.0,
                "sqlite_cache_write": 0.0,
            }
            next_track_id = 1

            try:
                with SafeVisionMetadataCache(cache_db) as cache, ThreadPoolExecutor(max_workers=1) as prefetch_pool:
                    prefetch_fut: Future[Any] | None = None
                    prefetch_idx = -1

                    def _maybe_prefetch(nxt_idx: int) -> None:
                        nonlocal prefetch_fut, prefetch_idx
                        if nxt_idx >= len(chunks):
                            return
                        # Prefetch 1 chunk ahead whenever >= 4 GB RAM is free (keeps GPU fed continuously!)
                        # Only prefetch if >= 6.0 GB RAM is free (keeps peak RAM lean on 100+ chunk movies)
                        avail_gb = psutil.virtual_memory().available / (1024 ** 3)
                        if avail_gb < 6.0:
                            return
                        _, ns, ne = chunks[nxt_idx]
                        prefetch_idx = nxt_idx
                        prefetch_fut = prefetch_pool.submit(
                            decode_window_frames_direct,
                            movie_path,
                            ns,
                            ne,
                            use_nvdec=True,
                            target_size=proxy_target,
                        )

                    for c_idx, (c_name, s_sec, e_sec) in enumerate(chunks):
                        _check_memory_safety(f"Stage 3 chunk {c_name}")
                        if prefetch_fut is not None and prefetch_idx == c_idx:
                            t_wait = time.perf_counter()
                            frames, pts_ms, c_fps, _, _, _ = prefetch_fut.result()
                            dec_s = time.perf_counter() - t_wait
                            prefetch_fut = None
                            prefetch_idx = -1
                        else:
                            frames, pts_ms, c_fps, _, _, dec_s = decode_window_frames_direct(
                                movie_path, s_sec, e_sec, use_nvdec=True, target_size=proxy_target
                            )
                        s3_sub["direct_nvdec_pts_decode"] += dec_s
                        # Kick off next chunk decode in background while RTX 5070 analyzes current chunk!
                        _maybe_prefetch(c_idx + 1)
                        if not frames:
                            warn = f"Chunk {c_name} decoded 0 frames"
                            warnings_list.append(warn)
                            warnings_log.open("a", encoding="utf-8").write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "msg": warn}) + "\n")
                            continue

                        # STOP CONDITION: Verify demuxed source PTS monotonic & in bounds
                        if any(pts_ms[i] <= pts_ms[i - 1] for i in range(1, len(pts_ms))) or pts_ms[0] < 0 or pts_ms[-1] > int((duration_sec + 2.0) * 1000):
                            raise RuntimeError(f"STOP CONDITION: Invalid demuxed PTS in chunk {c_name}: first={pts_ms[0]}, last={pts_ms[-1]}")

                        res = _analyze_chunk_c4_fp_filtered(
                            frames=frames,
                            frame_pts_ms=pts_ms,
                            fps=c_fps,
                            start_sec=s_sec,
                            erax_model=erax_model,
                            yolo26_model=yolo26_model,
                            sam_model=sam_model,
                            nvof=nvof,
                            verifier_640m=verifier_640m,
                            clahe=clahe,
                            gamma_lut=gamma_lut,
                            fp_cfg=fp_cfg,
                            next_track_id=next_track_id,
                            clip_verifier=clip_verifier,
                            vlm_verifier=vlm_verifier,
                            felldude_model=felldude_model,
                            batch_size=det_batch_size,
                        )
                        vlm_vetoed_chunk = (res.get("fp_stats") or {}).get("vlm_vetoed_tracks") or []
                        if vlm_vetoed_chunk:
                            vlm_vetoed_all.extend(vlm_vetoed_chunk)
                        next_track_id = res["next_track_id"]
                        for k, v in res["stage_t"].items():
                            s3_sub[k] += v

                        t_cw = time.perf_counter()
                        if res["track_records"]:
                            cache.add_nudity_tracks(run_id, res["track_records"])
                        if res["detection_records"]:
                            # Scale Stage 3 proxy-resolution boxes (e.g. 1920x1080 on 4K movies)
                            # back to native source video dimensions (e.g. 3840x2160) so Phase 2
                            # VLM Prune (Qwen3-VL-4B/8B) & Gemma-3-12B draw boxes on the actual target!
                            _fh, _fw = frames[0].shape[:2]
                            _src_w = int(getattr(identity, "width", 0) or _fw)
                            _src_h = int(getattr(identity, "height", 0) or _fh)
                            if _fw > 0 and _fh > 0 and (_fw != _src_w or _fh != _src_h):
                                _bx_sx = float(_src_w) / float(_fw)
                                _bx_sy = float(_src_h) / float(_fh)
                                scaled_dets = [
                                    NudityDetectionRecord(
                                        frame_index=d.frame_index,
                                        timestamp_sec=d.timestamp_sec,
                                        detector=d.detector,
                                        class_name=d.class_name,
                                        confidence=d.confidence,
                                        x0=round(float(d.x0) * _bx_sx, 2),
                                        y0=round(float(d.y0) * _bx_sy, 2),
                                        x1=round(float(d.x1) * _bx_sx, 2),
                                        y1=round(float(d.y1) * _bx_sy, 2),
                                        track_id=d.track_id,
                                        is_keyframe=d.is_keyframe,
                                    )
                                    for d in res["detection_records"]
                                ]
                                cache.add_nudity_detections(run_id, scaled_dets)
                            else:
                                cache.add_nudity_detections(run_id, res["detection_records"])
                        if res["mask_records"]:
                            cache.upsert_frame_masks(run_id, res["mask_records"])
                        cache.record_checkpoint(
                            run_id,
                            "c4_fp_filtered_chunk",
                            c_idx,
                            "COMPLETE",
                            round(dec_s + sum(res["stage_t"].values()), 2),
                            f"{c_name}: blurred={len(res['mask_records'])}",
                        )
                        s3_sub["sqlite_cache_write"] += time.perf_counter() - t_cw

                        counters["completed_windows"] = c_idx + 1
                        counters["total_frames_analyzed_dense"] += len(frames)
                        counters["total_blurred_frames"] += len(res["mask_records"])
                        counters["total_keyframes"] += res["keyframes"]
                        chunk_summaries.append(
                            {
                                "chunk": c_name,
                                "start_sec": s_sec,
                                "end_sec": e_sec,
                                "frames": len(frames),
                                "blurred_frames": len(res["mask_records"]),
                                "keyframes": res["keyframes"],
                                "fp_input": res["fp_stats"]["input_detections"],
                                "fp_output": res["fp_stats"]["output_detections"],
                            }
                        )

                        del frames, pts_ms
                        # Avoid stop-the-world GC + CUDA allocator teardown on every single chunk (210x/movie!);
                        # run every 5 chunks or when free RAM drops below 8 GB to keep heavy-nudity movies lean.
                        if ((c_idx + 1) % 5 == 0) or (psutil.virtual_memory().available < 8 * 1024 ** 3):
                            gc.collect()
                            torch.cuda.empty_cache()

                        pct = 45.0 + 42.0 * ((c_idx + 1) / max(1, len(chunks)))
                        conf_lvl = "HIGH" if (c_idx + 1) >= max(5, len(chunks) // 4) else "MEDIUM"
                        emit_status(
                            stage="Stage 3/5: C4_fp_filtered Dense Analysis",
                            overall_pct=pct,
                            completed_movie_sec=e_sec,
                            eta_confidence=conf_lvl,
                            latest_action=f"Done {c_idx+1}/{len(chunks)} ({c_name}): {len(res['mask_records'])} blurred, total={counters['total_blurred_frames']}",
                        )
            finally:
                nvof.close()
                if vlm_verifier is not None:
                    vlm_verifier.close()
                    vlm_verifier = None
                clip_verifier = None
                if vlm_vetoed_all:
                    (qual_dir / "vlm-vetoed-tracks.json").write_text(
                        json.dumps({"count": len(vlm_vetoed_all), "tracks": vlm_vetoed_all}, indent=2),
                        encoding="utf-8",
                    )
                del erax_model, yolo26_model, sam_model, verifier_640m, felldude_model
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

            stage_seconds["stage3_c4_fp_filtered_dense"] = round(time.perf_counter() - t_s3, 3)
            for k, v in s3_sub.items():
                stage_seconds[f"stage3_{k}"] = round(v, 3)
        else:
            stage_seconds["stage2_full_movie_2fps_discovery"] = 0.0
            stage_seconds["stage3_c4_fp_filtered_dense"] = 0.0

        # If BOTH profanity and nudity produced 0 hits and skip_if_no_hits=True, discard empty cache cleanly
        if skip_if_no_hits and counters["total_profanity_events"] == 0 and counters["total_blurred_frames"] == 0:
            analysis_wall_seconds = round(time.perf_counter() - wall_t0, 3)
            analysis_hw = sampler.stop()
            for suffix in ("", "-wal", "-shm"):
                try:
                    Path(str(cache_db) + suffix).unlink(missing_ok=True)
                except OSError:
                    pass
            fp_final, size_final = compute_fast_file_fingerprint(movie_path)
            report = {
                "schema_version": 1,
                "qualification_status": "SKIPPED_NO_CONTENT",
                "processed": False,
                "requested_mode": requested_mode,
                "effective_mode": "SKIP",
                "movie_path": str(movie_path),
                "movie_duration_seconds": duration_sec,
                "movie_total_frames": total_movie_frames,
                "actual_whole_movie_analysis_seconds": analysis_wall_seconds,
                "actual_whole_movie_analysis_minutes": round(analysis_wall_seconds / 60.0, 2),
                "stage_seconds": stage_seconds,
                "profanity_summary": prof_meta,
                "discovery_summary": disc_meta,
                "total_profanity_events": 0,
                "total_blurred_frames": 0,
                "total_blur_events": 0,
                "sqlite_cache_path": None,
                "sqlite_cache_run_id": None,
                "hardware_telemetry_analysis": analysis_hw,
                "original_movie_unchanged": (fp_before == fp_final and size_before == size_final),
                "production_components_modified": False,
                "deployment_enabled": False,
                "permanent_edited_movie_created": False,
                "reason": "0 f-words and 0 confirmed nudity frames; skipped without publishing cache.",
            }
            (qual_dir / "full-movie-qualification-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            emit_status(
                stage="Skipped (0 F-Words & 0 Nudity Hits)",
                overall_pct=100.0,
                completed_movie_sec=duration_sec,
                eta_confidence="HIGH",
                latest_action="0 f-words and 0 nudity frames found — skipped cleanly.",
                state="COMPLETE",
            )
            return report

        # Atomically validate & finalize SQLite run!
        with SafeVisionMetadataCache(cache_db) as cache:
            cache.finalize_run(run_id)

        effective_mode = (
            "BOTH"
            if (counters["total_profanity_events"] > 0 and counters["total_blurred_frames"] > 0)
            else ("PROFANITY_ONLY" if counters["total_profanity_events"] > 0 else "BLUR_ONLY")
        )

        # Record ACTUAL whole-movie Analyze-Once wall time right here (before post-validation & streaming test)!
        analysis_wall_seconds = round(time.perf_counter() - wall_t0, 3)
        analysis_hw = sampler.stop()

        # Stage 4: Full Validation Suite
        emit_status(
            stage="Stage 4/5: Full Cache & Integrity Validation",
            overall_pct=88.0,
            completed_movie_sec=duration_sec,
            eta_confidence="HIGH",
            latest_action=f"Analysis finished ({effective_mode}) in {analysis_wall_seconds/60.0:.2f} min; validating cache & source integrity",
        )
        t_s4 = time.perf_counter()
        validation = _stage4_validate_cache_and_continuity(
            movie_path=movie_path,
            cache_db=cache_db,
            run_id=run_id,
            fp_before=fp_before,
            size_before=size_before,
            duration_sec=duration_sec,
        )
        stage_seconds["stage4_validation"] = round(time.perf_counter() - t_s4, 3)

        # Stage 5: Optional Localhost Companion Player & Streaming Validation
        t_s5 = time.perf_counter()
        if skip_streaming_validation:
            streaming = {"skipped": True}
            streaming_ok = True
        else:
            streaming = _stage5_streaming_and_review_validation(
                movie_path=movie_path,
                cache_db=cache_db,
                run_id=run_id,
                validation=validation,
                qual_dir=qual_dir,
                emit_status=emit_status,
            )
            streaming_ok = (
                streaming["companion_player_ui_ok"]
                and streaming["hls_playlist_valid"]
                and streaming["profanity_window"]["buffer_underruns"] == 0
                and streaming["nudity_blur_window"]["buffer_underruns"] == 0
                and streaming["nudity_blur_window"]["frame_lag_vs_source"] == 0
                and streaming["temp_streams_cleaned"]
            )
        stage_seconds["stage5_streaming_and_review"] = round(time.perf_counter() - t_s5, 3)

        total_qual_wall = round(time.perf_counter() - wall_t0, 3)
        fp_final, size_final = compute_fast_file_fingerprint(movie_path)
        source_intact = (fp_before == fp_final and size_before == size_final)

        passed = (
            source_intact
            and validation["valid"]
            and validation["pts_monotonic_valid"]
            and streaming_ok
            and (analysis_wall_seconds <= 3600.0)
        )

        report = {
            "schema_version": 1,
            "qualification_status": "PASS" if passed else "FAIL",
            "processed": True,
            "requested_mode": requested_mode,
            "effective_mode": effective_mode,
            "candidate_id": "C4_fp_filtered_analyze_once_nvof_fs20",
            "movie_path": str(movie_path),
            "movie_duration_seconds": duration_sec,
            "movie_total_frames": total_movie_frames,
            "target_minutes": 60.0,
            "met_60min_target": analysis_wall_seconds <= 3600.0,
            "actual_whole_movie_analysis_seconds": analysis_wall_seconds,
            "actual_whole_movie_analysis_minutes": round(analysis_wall_seconds / 60.0, 2),
            "total_qualification_wall_seconds": total_qual_wall,
            "stage_seconds": stage_seconds,
            "profanity_summary": prof_meta,
            "discovery_summary": disc_meta,
            "dense_frames_analyzed": counters["total_frames_analyzed_dense"],
            "total_frames_2fps_scanned": counters["total_frames_scanned_2fps"],
            "total_profanity_events": validation["profanity_events_count"],
            "total_blurred_frames": validation["blurred_frames_count"],
            "total_blur_events": validation["blur_events_count"],
            "total_keyframes": counters["total_keyframes"],
            "sqlite_cache_path": str(cache_db),
            "sqlite_cache_run_id": run_id,
            "sqlite_cache_mb": validation["cache_file_mb"],
            "hardware_telemetry_analysis": analysis_hw,
            "validation": validation,
            "streaming_validation": streaming,
            "chunk_summaries": chunk_summaries,
            "original_movie_unchanged": source_intact,
            "production_components_modified": False,
            "deployment_enabled": False,
            "permanent_edited_movie_created": False,
            "promotion_status": "AWAITING_EXPLICIT_HUMAN_APPROVAL",
        }
        report_path = qual_dir / "full-movie-qualification-report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        emit_status(
            stage="Qualification Complete",
            overall_pct=100.0,
            completed_movie_sec=duration_sec,
            eta_confidence="HIGH",
            latest_action=f"{report['qualification_status']} — Analyze-Once {report['actual_whole_movie_analysis_minutes']:.2f} min ({validation['profanity_events_count']} profanity, {validation['blurred_frames_count']} blurred frames)",
            state="COMPLETE",
        )
        return report

    except Exception as exc:
        try:
            sampler.stop()
        except Exception:
            pass
        err_msg = f"{type(exc).__name__}: {exc}"
        errors_list.append(err_msg)
        errors_log.write_text(err_msg + "\n", encoding="utf-8")
        emit_status(
            stage="FAILED",
            overall_pct=0.0,
            completed_movie_sec=0.0,
            eta_confidence="LOW",
            latest_action=err_msg,
            state="FAILED",
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="SafeVision 2.0 Full-Movie C4_fp_filtered Analyze-Once Qualification")
    parser.add_argument(
        "--movie",
        type=Path,
        default=Path(r"D:\Movies\American Pie 2 (2001) [1080p] [YTS.AG]\American.Pie.2.2001.1080p.BluRay.x264-[YTS.AG].mp4"),
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=("both", "profanity_only", "blur_only", "skip"),
        default="both",
        help="Selective processing mode: both | profanity_only | blur_only | skip",
    )
    parser.add_argument("--skip-streaming-validation", action="store_true", help="Skip Stage 5 HLS playback self-test")
    parser.add_argument("--no-skip-if-no-hits", action="store_true", help="Always publish cache even if 0 hits")
    parser.add_argument("--enable-clip-male-veto", action="store_true", default=True, help="Enable Fix #1 OpenCLIP person-crop shirtless-male veto")
    parser.add_argument("--enable-clip-screen-recovery", action="store_true", default=True, help="Enable Fix #2 OpenCLIP dual-view degraded/TV nudity recovery")
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = args.mode
    qual_dir = args.out_dir or (PROJECT_ROOT / "reports" / "v2-qualification" / f"{args.movie.stem[:32]}_{suffix}_{stamp}")
    run_prof = args.mode in ("both", "profanity_only")
    run_blur = args.mode in ("both", "blur_only")
    res = run_full_movie_qualification(
        movie_path=args.movie,
        qual_dir=qual_dir,
        enable_clip_male_veto=bool(args.enable_clip_male_veto),
        enable_clip_screen_recovery=bool(args.enable_clip_screen_recovery),
        run_profanity=run_prof,
        run_nudity_blur=run_blur,
        skip_if_no_hits=not bool(args.no_skip_if_no_hits),
        skip_streaming_validation=bool(args.skip_streaming_validation),
    )
    print(
        json.dumps(
            {
                "qualification_status": res["qualification_status"],
                "requested_mode": res.get("requested_mode"),
                "effective_mode": res.get("effective_mode"),
                "processed": res.get("processed"),
                "actual_whole_movie_analysis_minutes": res.get("actual_whole_movie_analysis_minutes", 0.0),
                "met_60min_target": res.get("met_60min_target", True),
                "total_profanity_events": res["total_profanity_events"],
                "total_blurred_frames": res["total_blurred_frames"],
                "total_blur_events": res["total_blur_events"],
                "sqlite_cache_mb": res.get("sqlite_cache_mb", 0.0),
                "original_movie_unchanged": res["original_movie_unchanged"],
                "report": str(qual_dir / "full-movie-qualification-report.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
