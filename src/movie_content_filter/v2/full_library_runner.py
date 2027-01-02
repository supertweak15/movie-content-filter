"""SafeVision 2.0 Full-Library Unattended Processing & Deployment Runner.

Authorized production orchestrator for Movies (D:\\Movies) and TV Shows (E:\\TV SHOWS):
- Builds or resumes a durable SQLite processing queue across all eligible Movies and TV Episodes
- Uses approved C4_fp_filtered_analyze_once_nvof_fs20 configuration (Fix #1/#2/#3)
- Enforces strict Moderate/Severe nudity blur + any-f-word profanity rules
- Reuses existing valid SQLite analysis caches (zero redundant analysis)
- Renders complete edited outputs (lossless -c:v copy for PROFANITY_ONLY, GPU NVDEC+NVENC for blur)
- Executes strict 14-step per-item deployment with SHA-256 backup preservation & Plex [SafeVision Edited] labeling
- Monitors active Plex playback and pauses/defers background GPU processing when users are watching
- Emits live structured telemetry for the PowerShell 7 dashboard
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .auto_analyzer import (
    EligibilityPolicy,
    MovieClassification,
    PROCESSING_MODE_SKIP,
    evaluate_eligibility,
    resolve_processing_mode,
    scan_subtitles_for_f_words,
)
from .cache import SafeVisionMetadataCache, compute_fast_file_fingerprint, utc_now_iso
from .full_movie_qualifier import (
    DEFAULT_WHISPER_BATCH_SIZE,
    DEFAULT_WHISPER_BEAM_SIZE,
    DEFAULT_WHISPER_MODEL,
    PersistentWhisperClient,
    build_asr_wav_ffmpeg_cmd,
    run_full_movie_qualification,
)
from .library_deployer import (
    BackupConflictError,
    DEFAULT_MOVIE_BACKUP_ROOT,
    DEFAULT_MOVIE_OUTPUT_ROOT,
    DEFAULT_MOVIE_ROOT,
    DEFAULT_TV_BACKUP_ROOT,
    DEFAULT_TV_ROOT,
    InsufficientDiskSpaceError,
    check_plex_active_playback,
    deploy_edited_item,
    render_full_edited_media,
    resolve_movie_output_destination,
    update_and_verify_plex_edited_metadata,
)
from .media_library import LibraryConfig, MediaCatalog, MovieItem, TVEpisodeItem

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_QUEUE_DB = PROJECT_ROOT / "cache" / "v2-metadata" / "safevision-v2-full-library-queue.sqlite"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "v2-full-library"
DEFAULT_NVME_RENDER_TMP_DIR = Path(r"C:\SafeVisionTemp")
DEFAULT_FALLBACK_RENDER_TMP_DIR = PROJECT_ROOT / "cache" / "v2-render-tmp"
NVME_TMP_MIN_FREE_BYTES = 40 * 1024 * 1024 * 1024  # Only use C: NVMe scratch when >= 40 GB free


def resolve_default_render_tmp_dir() -> Path:
    """Prefer C: NVMe SSD scratch (12.6x faster than USB E:) when >= 40 GB free; else fallback to E:."""
    try:
        if shutil.disk_usage("C:\\").free >= NVME_TMP_MIN_FREE_BYTES:
            return DEFAULT_NVME_RENDER_TMP_DIR
    except OSError:
        pass
    return DEFAULT_FALLBACK_RENDER_TMP_DIR


DEFAULT_RENDER_TMP_DIR = resolve_default_render_tmp_dir()
DEFAULT_LIBRARY_CONFIG = PROJECT_ROOT / "config" / "safevision-v2-libraries.json"
DEFAULT_KOMETA_DIR = Path(os.environ.get("SAFEVISION_KOMETA_DIR", r"C:\SafeVision\Kometa"))
DEFAULT_KOMETA_TIMEOUT_SEC = int(os.environ.get("SAFEVISION_KOMETA_TIMEOUT_SEC", "1800"))
EXISTING_QUAL_CACHES = [
    PROJECT_ROOT / "reports" / "v2-qualification" / "american-pie-2_C4_clip_fix1_fix2_2026-12-02_22-21" / "safevision-v2-metadata.sqlite",
]


def _find_kometa_python(kometa_dir: Path) -> str | None:
    """Find a Python interpreter capable of running Kometa (has plexapi + ruamel.yaml + tmdbapis)."""
    candidates: list[str] = []
    env_py = os.environ.get("SAFEVISION_KOMETA_PYTHON", "").strip()
    if env_py:
        candidates.append(env_py)
    for rel in (
        Path(".venv") / "Scripts" / "python.exe",
        Path("venv") / "Scripts" / "python.exe",
        Path(".venv") / "bin" / "python",
        Path("venv") / "bin" / "python",
    ):
        p = kometa_dir / rel
        if p.is_file():
            candidates.append(str(p))

    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            for ver in ("Python311", "Python310", "Python312", "Python313"):
                p = Path(local_app) / "Programs" / "Python" / ver / "python.exe"
                if p.is_file():
                    candidates.append(str(p))

    which_py = shutil.which("python")
    if which_py:
        candidates.append(which_py)
    candidates.append(sys.executable)

    seen: set[str] = set()
    for py_exe in candidates:
        norm = os.path.normcase(os.path.abspath(py_exe))
        if norm in seen or not Path(py_exe).is_file():
            continue
        seen.add(norm)
        try:
            chk = subprocess.run(
                [py_exe, "-c", "import plexapi, ruamel.yaml, tmdbapis"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            if chk.returncode == 0:
                return py_exe
        except Exception:
            continue
    return None


def run_kometa_pre_scan(
    *,
    kometa_dir: Path = DEFAULT_KOMETA_DIR,
    log_path: Path | None = None,
    timeout_sec: int = DEFAULT_KOMETA_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run Kometa (`kometa.py --run --config config/config.yml`) before library discovery.

    Gracefully no-ops if Kometa is not installed on this machine (keeps SafeVision portable).
    """
    kdir = Path(kometa_dir)
    script_path = kdir / "kometa.py"
    config_path = kdir / "config" / "config.yml"
    if not script_path.is_file() or not config_path.is_file():
        return {
            "status": "NOT_INSTALLED",
            "reason": f"Kometa not found at {script_path}",
        }

    py_exe = _find_kometa_python(kdir)
    if not py_exe:
        return {
            "status": "NO_PYTHON",
            "reason": "No Python interpreter with Kometa dependencies (plexapi, ruamel.yaml, tmdbapis) found",
        }

    cmd = [py_exe, str(script_path), "--run", "--config", "config/config.yml"]
    t0 = time.perf_counter()
    try:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8", errors="replace") as lf:
                proc = subprocess.run(
                    cmd,
                    cwd=str(kdir),
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_sec,
                    check=False,
                )
        else:
            proc = subprocess.run(
                cmd,
                cwd=str(kdir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        elapsed = round(time.perf_counter() - t0, 2)
        if proc.returncode == 0:
            return {
                "status": "OK",
                "returncode": 0,
                "python": py_exe,
                "elapsed_seconds": elapsed,
                "log_path": str(log_path) if log_path else None,
            }
        return {
            "status": "FAILED",
            "returncode": int(proc.returncode),
            "python": py_exe,
            "elapsed_seconds": elapsed,
            "reason": f"Kometa exited with code {proc.returncode}",
            "log_path": str(log_path) if log_path else None,
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "TIMEOUT",
            "python": py_exe,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "reason": f"Kometa timed out after {timeout_sec}s",
            "log_path": str(log_path) if log_path else None,
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "python": py_exe,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "reason": f"{type(exc).__name__}: {exc}",
            "log_path": str(log_path) if log_path else None,
        }

_QUEUE_SQL = """
CREATE TABLE IF NOT EXISTS full_library_jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    media_id TEXT NOT NULL UNIQUE,
    media_type TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 50,
    title TEXT NOT NULL,
    year TEXT NOT NULL DEFAULT '',
    series_title TEXT NOT NULL DEFAULT '',
    season_number INTEGER,
    episode_number INTEGER,
    file_path TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    source_fingerprint TEXT NOT NULL,
    cache_db_path TEXT NOT NULL,
    existing_run_id TEXT,
    plex_rating_key TEXT,
    content_rating TEXT NOT NULL DEFAULT 'Unknown',
    nudity_level TEXT NOT NULL DEFAULT 'Unknown',
    kometa_labels_json TEXT NOT NULL DEFAULT '[]',
    run_profanity INTEGER NOT NULL DEFAULT 0,
    run_nudity_blur INTEGER NOT NULL DEFAULT 0,
    processing_mode TEXT NOT NULL DEFAULT 'SKIP',
    status TEXT NOT NULL CHECK (status IN (
        'QUEUED', 'RUNNING', 'COMPLETE', 'ALREADY_DEPLOYED', 'SKIPPED', 'FAILED', 'BLOCKED'
    )),
    reason TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    deployed_path TEXT,
    backup_path TEXT,
    plex_new_title TEXT,
    elapsed_seconds REAL,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fl_jobs_status_prio
    ON full_library_jobs (status, priority, job_id);
"""


def _write_telemetry(path: Path, payload: dict[str, Any]) -> None:
    """Write dashboard telemetry atomically with Windows reader-lock retry; never crash a media job."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    data = json.dumps(payload, indent=2)
    for attempt in range(8):
        try:
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, path)
            return
        except (PermissionError, OSError):
            if attempt < 7:
                time.sleep(0.03 * (attempt + 1))
    # Final fallback: write directly in-place if atomic rename stayed locked by dashboard reader
    try:
        path.write_text(data, encoding="utf-8")
    except OSError:
        pass


def _append_jsonl(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def _find_duplicate_video_folders(movies: list[MovieItem]) -> set[str]:
    """Identify movie folders containing multiple distinct video files (ambiguous source identity)."""
    by_parent: dict[str, list[str]] = {}
    for m in movies:
        p = Path(m.file_path)
        # Only flag multi-video subfolders (not loose files directly in D:\Movies root)
        if os.path.normcase(str(p.parent)) == os.path.normcase(str(DEFAULT_MOVIE_ROOT)):
            continue
        by_parent.setdefault(os.path.normcase(str(p.parent)), []).append(m.file_path)
    ambiguous_paths: set[str] = set()
    for folder_key, paths in by_parent.items():
        if len(paths) > 1:
            for fp in paths:
                ambiguous_paths.add(os.path.normcase(fp))
    return ambiguous_paths


_CENSORED_STEM_RE = re.compile(
    r"(?:[\s._\-]+censored\b|_censored\b|_v\d+(?:_\d+)*_blurred\b|[\s._\-]+blurred\b)",
    re.IGNORECASE,
)
_CLEAN_ONLY_STEM_RE = re.compile(r"(?:[\s._\-]+clean\b|_clean\b)", re.IGNORECASE)


def _is_already_censored_filename(path_str: str) -> bool:
    stem = Path(path_str).stem
    return bool(_CENSORED_STEM_RE.search(stem)) or stem.upper().endswith("_CLEAN")


def _is_clean_only_filename(path_str: str) -> bool:
    stem = Path(path_str).stem
    return bool(_CLEAN_ONLY_STEM_RE.search(stem)) and not bool(_CENSORED_STEM_RE.search(stem))


def _has_existing_clean_tag(path_str: str) -> bool:
    name = Path(path_str).name.lower()
    return any(tok in name for tok in (".profanity-muted", ".partial"))


class FullLibraryOrchestrator:
    def __init__(
        self,
        *,
        queue_db_path: Path = DEFAULT_QUEUE_DB,
        reports_dir: Path = DEFAULT_REPORTS_DIR,
        render_tmp_dir: Path = DEFAULT_RENDER_TMP_DIR,
        library_config_path: Path = DEFAULT_LIBRARY_CONFIG,
        plex_token: str | None = None,
        movie_root: Path = DEFAULT_MOVIE_ROOT,
        movie_output_root: Path = DEFAULT_MOVIE_OUTPUT_ROOT,
        tv_root: Path = DEFAULT_TV_ROOT,
        movie_backup_root: Path = DEFAULT_MOVIE_BACKUP_ROOT,
        tv_backup_root: Path = DEFAULT_TV_BACKUP_ROOT,
        update_plex: bool = True,
        pause_for_plex_playback: bool = False,
        skip_kometa: bool = False,
        kometa_dir: Path = DEFAULT_KOMETA_DIR,
        skip_model_update: bool = False,
    ) -> None:
        self.queue_db_path = Path(queue_db_path).resolve()
        self.reports_dir = Path(reports_dir).resolve()
        self.render_tmp_dir = Path(render_tmp_dir).resolve()
        self.library_config_path = Path(library_config_path).resolve()
        tok = plex_token or os.environ.get("SAFEVISION_PLEX_TOKEN") or ""
        if not tok:
            env_file = PROJECT_ROOT / ".env"
            if env_file.is_file():
                for ln in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.strip().startswith("SAFEVISION_PLEX_TOKEN="):
                        tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                        break
        self.plex_token = tok
        self.movie_root = Path(movie_root).resolve()
        self.movie_output_root = Path(movie_output_root).resolve()
        self.tv_root = Path(tv_root).resolve()
        self.movie_backup_root = Path(movie_backup_root).resolve()
        self.tv_backup_root = Path(tv_backup_root).resolve()
        self.update_plex = update_plex
        env_pause = os.environ.get("SAFEVISION_PAUSE_FOR_PLEX", "").strip().lower() in ("1", "true", "yes")
        self.pause_for_plex_playback = bool(pause_for_plex_playback or env_pause)
        env_skip_kometa = os.environ.get("SAFEVISION_SKIP_KOMETA", "").strip().lower() in ("1", "true", "yes")
        self.skip_kometa = bool(skip_kometa or env_skip_kometa)
        env_skip_model_upd = os.environ.get("SAFEVISION_SKIP_MODEL_UPDATE", "").strip().lower() in ("1", "true", "yes")
        self.skip_model_update = bool(skip_model_update or env_skip_model_upd)
        self.kometa_dir = Path(kometa_dir)
        self.kometa_log_path = self.reports_dir / "kometa-last-run.log"

        self.telemetry_path = self.reports_dir / "dashboard-telemetry.json"
        self.deploy_journal_path = self.reports_dir / "deployment-journal.jsonl"
        self.failed_log_path = self.reports_dir / "failed-items.jsonl"
        self.blocked_log_path = self.reports_dir / "blocked-items.jsonl"
        self.summary_path = self.reports_dir / "final-summary.json"

        self.queue_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.render_tmp_dir.mkdir(parents=True, exist_ok=True)

        self.lib_cfg = LibraryConfig.load(self.library_config_path)
        self.policy = EligibilityPolicy(
            include_unrated_for_blur=False,
            tv_include_unrated_for_blur=False,
            unattended_processing_enabled=True,
        )
        self._conn = sqlite3.connect(str(self.queue_db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL;")
        with self._conn:
            self._conn.executescript(_QUEUE_SQL)
            # Recover any job left in RUNNING from a prior interrupted process
            self._conn.execute(
                "UPDATE full_library_jobs SET status = 'QUEUED', updated_utc = ? WHERE status = 'RUNNING'",
                (utc_now_iso(),),
            )

        self.wall_t0 = time.perf_counter()
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.completed_durations: list[float] = []
        self._persistent_whisper: PersistentWhisperClient | None = None
        self._lock = threading.RLock()
        self._usb_stage_lock = threading.Lock()
        self._staged_src_dir = self.render_tmp_dir / "staged_src"
        self._staged_src_dir.mkdir(parents=True, exist_ok=True)
        # Clean up any leftover NVMe-staged sources from an interrupted prior run
        for _stale in self._staged_src_dir.glob("*"):
            try:
                if _stale.is_file():
                    _stale.unlink(missing_ok=True)
            except OSError:
                pass
        self._deploy_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="sv2-deploy")
        self._audio_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sv2-wav-prefetch")
        self._prestage_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sv2-nvme-prestage")
        self._prestage_futs: dict[int, Future[Path | None]] = {}
        self._pending_deploy_futs: list[Future[None]] = []
        self._bg_deploy_title: str = ""
        self._fatal_disk_error: InsufficientDiskSpaceError | None = None
        self._prefetched_wav_job_id: int | None = None
        self._prefetched_wav_path: Path | None = None
        self._prefetched_wav_fut: Future[Path | None] | None = None

    def _shutdown_persistent_whisper(self) -> None:
        if self._persistent_whisper is not None:
            try:
                self._persistent_whisper.close()
            except Exception:
                pass
            self._persistent_whisper = None

    def _await_deploy_slot(self, max_inflight: int = 6) -> None:
        """Keep at most ``max_inflight`` background renders/deploys queued so GPU never stalls."""
        while True:
            oldest: Future[None] | None = None
            with self._lock:
                self._pending_deploy_futs = [f for f in self._pending_deploy_futs if not f.done()]
                if len(self._pending_deploy_futs) >= max_inflight:
                    oldest = self._pending_deploy_futs.pop(0)
            if oldest is None:
                break
            oldest.result()
        if self._fatal_disk_error is not None:
            err = self._fatal_disk_error
            self._fatal_disk_error = None
            raise err

    def _await_pending_deploy(self) -> None:
        with self._lock:
            futs = list(self._pending_deploy_futs)
            self._pending_deploy_futs.clear()
        try:
            for fut in futs:
                fut.result()
        finally:
            self._bg_deploy_title = ""
        if self._fatal_disk_error is not None:
            err = self._fatal_disk_error
            self._fatal_disk_error = None
            raise err

    def _cancel_or_cleanup_prefetched_wav(self) -> None:
        if self._prefetched_wav_fut is not None:
            try:
                p = self._prefetched_wav_fut.result(timeout=5.0)
                if p is not None:
                    p.unlink(missing_ok=True)
            except Exception:
                pass
            self._prefetched_wav_fut = None
        if self._prefetched_wav_path is not None:
            try:
                self._prefetched_wav_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._prefetched_wav_path = None
        self._prefetched_wav_job_id = None

    def _maybe_prefetch_next_wav(self, current_job_id: int) -> None:
        """Extract tiny 16 kHz mono WAV for the next queued Whisper job on CPU while GPU is busy."""
        with self._lock:
            nxt = self._conn.execute(
                "SELECT job_id, file_path, run_profanity FROM full_library_jobs "
                "WHERE status = 'QUEUED' AND job_id != ? ORDER BY priority ASC, job_id ASC LIMIT 1",
                (current_job_id,),
            ).fetchone()
        if nxt is None or not bool(nxt["run_profanity"]):
            return
        nxt_id = int(nxt["job_id"])
        if self._prefetched_wav_job_id == nxt_id:
            return
        self._cancel_or_cleanup_prefetched_wav()
        nxt_path = Path(str(nxt["file_path"]))
        if not nxt_path.is_file():
            return
        wav_out = self.render_tmp_dir / f"prefetch_wav_{nxt_id}.wav"

        def _extract() -> Path | None:
            try:
                wav_out.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    build_asr_wav_ffmpeg_cmd(nxt_path, wav_out),
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return wav_out if wav_out.is_file() and wav_out.stat().st_size > 1024 else None
            except Exception:
                wav_out.unlink(missing_ok=True)
                return None

        self._prefetched_wav_job_id = nxt_id
        self._prefetched_wav_path = wav_out
        self._prefetched_wav_fut = self._audio_pool.submit(_extract)

    def _consume_prefetched_wav(self, job_id: int) -> Path | None:
        if self._prefetched_wav_job_id != job_id or self._prefetched_wav_fut is None:
            return None
        try:
            res = self._prefetched_wav_fut.result()
        except Exception:
            res = None
        finally:
            self._prefetched_wav_fut = None
            self._prefetched_wav_job_id = None
            self._prefetched_wav_path = None
        return res

    def close(self) -> None:
        try:
            self._await_pending_deploy()
        except Exception:
            pass
        self._cancel_or_cleanup_prefetched_wav()
        self._deploy_pool.shutdown(wait=True)
        self._audio_pool.shutdown(wait=False)
        self._prestage_pool.shutdown(wait=False)
        self._shutdown_persistent_whisper()
        with self._lock:
            self._conn.close()

    def _counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS cnt FROM full_library_jobs GROUP BY status").fetchall()
        c = {str(r["status"]): int(r["cnt"]) for r in rows}
        return {
            "QUEUED": c.get("QUEUED", 0),
            "RUNNING": c.get("RUNNING", 0),
            "COMPLETE": c.get("COMPLETE", 0),
            "ALREADY_DEPLOYED": c.get("ALREADY_DEPLOYED", 0),
            "SKIPPED": c.get("SKIPPED", 0),
            "FAILED": c.get("FAILED", 0),
            "BLOCKED": c.get("BLOCKED", 0),
        }

    def emit_dashboard(
        self,
        *,
        state: str,
        stage: str,
        current_item: str,
        current_item_pct: float,
        latest_action: str,
        plex_active: int = 0,
    ) -> None:
        with self._lock:
            cnt = self._counts()
            done_elig = cnt["COMPLETE"] + cnt["FAILED"]
            rem_elig = cnt["QUEUED"] + cnt["RUNNING"]
            tot_elig = max(1, done_elig + rem_elig)
            overall_pct = round(100.0 * (done_elig + (current_item_pct / 100.0 if cnt["RUNNING"] else 0.0)) / tot_elig, 2)
            elapsed = round(time.perf_counter() - self.wall_t0, 1)

            # Mode-aware ETA (separates blur movies from fast profanity-only movies/TV so ETA is accurate from second 1!)
            eta_sec: float | None = None
            eta_conf = "LOW"
            if rem_elig == 0:
                eta_sec = 0.0
                eta_conf = "HIGH"
            else:
                mode_rows = self._conn.execute(
                    "SELECT processing_mode, COUNT(*) AS cnt FROM full_library_jobs "
                    "WHERE status IN ('QUEUED', 'RUNNING') GROUP BY processing_mode"
                ).fetchall()
                rem_blur = sum(int(r["cnt"]) for r in mode_rows if str(r["processing_mode"]) in ("BOTH", "BLUR_ONLY"))
                rem_prof = sum(int(r["cnt"]) for r in mode_rows if str(r["processing_mode"]) == "PROFANITY_ONLY")

                comp_blur = [
                    float(r[0]) for r in self._conn.execute(
                        "SELECT elapsed_seconds FROM full_library_jobs "
                        "WHERE status='COMPLETE' AND processing_mode IN ('BOTH','BLUR_ONLY') AND elapsed_seconds > 30 "
                        "ORDER BY updated_utc DESC LIMIT 15"
                    ).fetchall()
                ]
                comp_prof = [
                    float(r[0]) for r in self._conn.execute(
                        "SELECT elapsed_seconds FROM full_library_jobs "
                        "WHERE status='COMPLETE' AND processing_mode='PROFANITY_ONLY' AND elapsed_seconds > 5 "
                        "ORDER BY updated_utc DESC LIMIT 20"
                    ).fetchall()
                ]
                # Measured Turbo baselines as priors when sample count is small (10m avg blur, 65s avg profanity-only)
                avg_blur_s = (sum(comp_blur) / len(comp_blur)) if comp_blur else 600.0
                avg_prof_s = (sum(comp_prof) / len(comp_prof)) if comp_prof else 65.0
                eta_sec = round(rem_blur * avg_blur_s + rem_prof * avg_prof_s, 1)
                n_samples = len(comp_blur) + len(comp_prof)
                eta_conf = "HIGH" if n_samples >= 12 else ("MEDIUM" if n_samples >= 4 else "LOW")

            bg_note = f" | [BG deploy: {self._bg_deploy_title}]" if self._bg_deploy_title else ""
            _write_telemetry(
                self.telemetry_path,
                {
                    "timestamp_utc": utc_now_iso(),
                    "operation": "SAFEVISION_2_0_FULL_LIBRARY",
                    "configuration": "C4_fp_filtered_analyze_once_nvof_fs20",
                    "state": state,
                    "stage": stage,
                    "current_item": current_item,
                    "current_item_percent": round(current_item_pct, 1),
                    "overall_percent": min(100.0, overall_pct),
                    "completed_items": cnt["COMPLETE"] + cnt["ALREADY_DEPLOYED"],
                    "newly_completed_items": cnt["COMPLETE"],
                    "already_deployed_items": cnt["ALREADY_DEPLOYED"],
                    "remaining_items": rem_elig,
                    "skipped_items": cnt["SKIPPED"],
                    "failed_items": cnt["FAILED"],
                    "blocked_items": cnt["BLOCKED"],
                    "elapsed_seconds": elapsed,
                    "eta_seconds": eta_sec,
                    "eta_confidence": eta_conf,
                    "plex_active_sessions": plex_active,
                    "latest_action": f"{latest_action}{bg_note}",
                    "warnings_count": len(self.warnings),
                    "errors_count": len(self.errors),
                    "recent_warnings": self.warnings[-5:],
                    "recent_errors": self.errors[-5:],
                },
            )

    def wait_for_plex_idle(self, current_item: str, stage: str) -> None:
        """Pause/defer background GPU processing whenever Plex has active playback (only if enabled)."""
        if not self.pause_for_plex_playback:
            return
        while True:
            active = check_plex_active_playback(self.lib_cfg.plex_base_url, self.plex_token)
            if active <= 0:
                return
            self._shutdown_persistent_whisper()
            self.emit_dashboard(
                state="PAUSED_FOR_PLEX_PLAYBACK",
                stage=f"Paused before {stage}",
                current_item=current_item,
                current_item_pct=0.0,
                latest_action=f"Deferring GPU work: {active} active Plex playback session(s) detected",
                plex_active=active,
            )
            time.sleep(10.0)

    def build_or_resume_queue(self) -> dict[str, int]:
        """Check for model updates, run Kometa (if installed), then discover all Movies and TV Episodes."""
        if not self.skip_model_update:
            self.emit_dashboard(
                state="RUNNING",
                stage="Checking Model Updates",
                current_item="SafeVision Model Registry",
                current_item_pct=1.0,
                latest_action="Checking HuggingFace/GitHub ETags for latest detection & VLM weights",
            )
            try:
                from .model_updater import check_and_update_models, default_model_specs

                m_rep = check_and_update_models(
                    specs=default_model_specs(PROJECT_ROOT / "models"),
                    state_path=PROJECT_ROOT / "models" / "model_versions.json",
                    baseline_path=self.reports_dir / "tp-fp-baseline.json",
                    min_interval_hours=0.0,
                    force=False,
                    download=True,
                    auto_adapt=True,
                )
                upd_names = [m.name for m in m_rep.models if m.status == "updated"]
                if upd_names:
                    self.emit_dashboard(
                        state="RUNNING",
                        stage="Model Updates Installed",
                        current_item=", ".join(upd_names),
                        current_item_pct=2.0,
                        latest_action=f"Updated {len(upd_names)} model(s): {', '.join(upd_names)}",
                    )
            except Exception as exc:
                self.warnings.append(f"Model update pre-check skipped: {exc}")

        if not self.skip_kometa:
            self.emit_dashboard(
                state="RUNNING",
                stage="Running Kometa Parental Label Sync",
                current_item="Kometa (IMDb parental labels & collections)",
                current_item_pct=2.0,
                latest_action=f"Launching Kometa from {self.kometa_dir}",
            )
            kometa_res = run_kometa_pre_scan(
                kometa_dir=self.kometa_dir,
                log_path=self.kometa_log_path,
            )
            k_status = kometa_res.get("status")
            if k_status == "OK":
                self.emit_dashboard(
                    state="RUNNING",
                    stage="Kometa Parental Label Sync Complete",
                    current_item="Kometa finished",
                    current_item_pct=4.0,
                    latest_action=f"Kometa completed in {kometa_res.get('elapsed_seconds', 0):.1f}s",
                )
            elif k_status != "NOT_INSTALLED":
                self.warnings.append(f"Kometa pre-scan {k_status}: {kometa_res.get('reason', '')}")

        self.emit_dashboard(
            state="RUNNING",
            stage="Building Durable Full-Library Queue (Movies + TV Shows)",
            current_item="Querying Plex & scanning D:\\Movies + E:\\TV SHOWS",
            current_item_pct=5.0,
            latest_action="Refreshing catalog with live Plex Kometa labels",
        )
        catalog = MediaCatalog(
            self.lib_cfg,
            extra_cache_dbs=[p for p in EXISTING_QUAL_CACHES if p.is_file()],
            plex_token=self.plex_token,
        )
        summary = catalog.refresh(query_plex=bool(self.plex_token))
        if not catalog.plex_connected:
            self.warnings.append(f"Plex connection warning during queue build: {catalog.plex_error}")

        ambiguous_movie_paths = _find_duplicate_video_folders(catalog.movies)

        all_items: list[MovieItem | TVEpisodeItem] = list(catalog.movies)
        for ser in catalog.series:
            for season in ser.seasons:
                all_items.extend(season.episodes)

        total = len(all_items)
        now = utc_now_iso()

        existing_rows = {
            str(r["media_id"]): dict(r)
            for r in self._conn.execute(
                "SELECT job_id, media_id, status, run_profanity, run_nudity_blur, processing_mode FROM full_library_jobs"
            ).fetchall()
        }

        inserted = 0
        upgraded = 0
        for idx, item in enumerate(all_items, start=1):
            if idx % 200 == 0 or idx == total:
                self.emit_dashboard(
                    state="RUNNING",
                    stage="Building Durable Full-Library Queue",
                    current_item=f"Evaluating {idx}/{total}: {item.title}",
                    current_item_pct=round(100.0 * idx / max(1, total), 1),
                    latest_action=f"Indexed {idx}/{total} library items (movies={summary['movies_count']}, tv_eps={summary['tv_episodes_count']})",
                )
            if item.media_id in existing_rows:
                ex = existing_rows[item.media_id]
                # If an existing QUEUED item did not have nudity blur enabled yet, check if fresh
                # Kometa labels (movie or series-level for TV) now require nudity blurring.
                if ex["status"] == "QUEUED" and not int(ex["run_nudity_blur"] or 0):
                    is_tv_ex = item.media_type == "tv"
                    cls_ex = MovieClassification(
                        movie_path=str(item.file_path),
                        content_rating=item.content_rating,
                        nudity_level=item.nudity_level,
                        kometa_labels=tuple(item.kometa_labels),
                        media_type=item.media_type,
                        series_content_rating=getattr(item, "series_content_rating", "") if is_tv_ex else "",
                        series_kometa_labels=tuple(getattr(item, "series_kometa_labels", ())) if is_tv_ex else (),
                    )
                    dec_ex = evaluate_eligibility(cls_ex, self.policy)
                    if dec_ex.run_nudity_blur:
                        new_run_prof = bool(ex["run_profanity"]) or dec_ex.run_profanity
                        new_mode = "BOTH" if new_run_prof else "BLUR_ONLY"
                        if not is_tv_ex:
                            new_prio = 20 if dec_ex.normalized_nudity in {"SEVERE", "STRONG"} else 25
                        else:
                            new_prio = 40
                        merged_labels = list(dict.fromkeys(
                            list(item.kometa_labels) + (list(getattr(item, "series_kometa_labels", ())) if is_tv_ex else [])
                        ))
                        resolved_nud_label = dec_ex.normalized_nudity.title() if dec_ex.normalized_nudity else item.nudity_level
                        with self._lock, self._conn:
                            self._conn.execute(
                                """
                                UPDATE full_library_jobs
                                SET nudity_level = ?,
                                    kometa_labels_json = ?,
                                    run_profanity = ?,
                                    run_nudity_blur = 1,
                                    processing_mode = ?,
                                    priority = ?,
                                    reason = ?,
                                    updated_utc = ?
                                WHERE job_id = ? AND status = 'QUEUED'
                                """,
                                (
                                    resolved_nud_label,
                                    json.dumps(merged_labels),
                                    int(new_run_prof),
                                    new_mode,
                                    new_prio,
                                    f"Upgraded via Kometa sync ({resolved_nud_label}): {'; '.join(dec_ex.reasons)}",
                                    now,
                                    int(ex["job_id"]),
                                ),
                            )
                        upgraded += 1
                continue

            fpath = Path(item.file_path)
            if not fpath.is_file():
                continue

            is_tv = item.media_type == "tv"
            display_title = (
                f"{item.series_title} {item.episode_code} - {item.title}" if is_tv else item.title
            )
            year = "" if is_tv else item.year
            series_title = item.series_title if is_tv else ""
            season_num = item.season_number if is_tv else None
            episode_num = item.episode_number if is_tv else None

            # 1. Already blurred (censored / _censored) or already labeled [SafeVision Edited] in Plex? Never reprocess!
            if _is_already_censored_filename(item.file_path) or "[safevision edited]" in item.title.lower() or any(
                lbl.strip().lower() == "safevision edited" for lbl in item.kometa_labels
            ):
                self._insert_job(
                    item=item,
                    display_title=display_title,
                    year=year,
                    series_title=series_title,
                    season_num=season_num,
                    episode_num=episode_num,
                    source_fp=f"pending:{item.media_id}:{item.file_size_bytes}",
                    file_size=item.file_size_bytes,
                    priority=99,
                    run_prof=False,
                    run_blur=False,
                    mode=PROCESSING_MODE_SKIP,
                    status="ALREADY_DEPLOYED",
                    reason="Already processed (censored filename or Plex [SafeVision Edited])",
                    now=now,
                )
                inserted += 1
                continue

            # 2. Already profanity-cleaned (.CLEAN) with NO censored tag:
            #    - If Kometa says Moderate/Severe nudity -> queue BLUR_ONLY (skip profanity!)
            #    - Otherwise -> ALREADY_DEPLOYED (do not reprocess!)
            if _is_clean_only_filename(item.file_path):
                from .auto_analyzer import extract_nudity_from_kometa_labels, normalize_token
                nud = extract_nudity_from_kometa_labels(item.kometa_labels, item.nudity_level)
                nn = normalize_token(nud)
                if nn in {"MODERATE", "SEVERE", "MEDIUM", "STRONG"}:
                    self._insert_job(
                        item=item,
                        display_title=display_title,
                        year=year,
                        series_title=series_title,
                        season_num=season_num,
                        episode_num=episode_num,
                        source_fp=f"pending:{item.media_id}:{item.file_size_bytes}",
                        file_size=item.file_size_bytes,
                        priority=22 if nn in {"SEVERE", "STRONG"} else 27,
                        run_prof=False,
                        run_blur=True,
                        mode="BLUR_ONLY",
                        status="QUEUED",
                        reason=f"Already profanity-cleaned (.CLEAN) but Kometa nudity={nud} -> BLUR_ONLY",
                        now=now,
                    )
                else:
                    self._insert_job(
                        item=item,
                        display_title=display_title,
                        year=year,
                        series_title=series_title,
                        season_num=season_num,
                        episode_num=episode_num,
                        source_fp=f"pending:{item.media_id}:{item.file_size_bytes}",
                        file_size=item.file_size_bytes,
                        priority=99,
                        run_prof=False,
                        run_blur=False,
                        mode=PROCESSING_MODE_SKIP,
                        status="ALREADY_DEPLOYED",
                        reason="Already profanity-cleaned (.CLEAN) and no Moderate/Severe Kometa nudity",
                        now=now,
                    )
                inserted += 1
                continue

            # Ambiguous file checks (existing .CLEAN/censored OR multi-video movie folder)
            if _has_existing_clean_tag(item.file_path) or os.path.normcase(item.file_path) in ambiguous_movie_paths:
                reason = (
                    "Ambiguous source: filename contains .CLEAN/censored/partial tag"
                    if _has_existing_clean_tag(item.file_path)
                    else "Ambiguous source: multiple video files in same movie folder"
                )
                self._insert_job(
                    item=item,
                    display_title=display_title,
                    year=year,
                    series_title=series_title,
                    season_num=season_num,
                    episode_num=episode_num,
                    source_fp=f"pending:{item.media_id}:{item.file_size_bytes}",
                    file_size=item.file_size_bytes,
                    priority=99,
                    run_prof=False,
                    run_blur=False,
                    mode=PROCESSING_MODE_SKIP,
                    status="BLOCKED",
                    reason=reason,
                    now=now,
                )
                _append_jsonl(
                    self.blocked_log_path,
                    {"ts": now, "title": display_title, "file_path": item.file_path, "reason": reason},
                )
                inserted += 1
                continue

            # Fast sidecar subtitle f-word check (< 5 ms CPU, never invokes ffmpeg during queue scan)
            sub_res = scan_subtitles_for_f_words(fpath, check_embedded=False)
            cls = MovieClassification(
                movie_path=str(fpath),
                content_rating=item.content_rating,
                nudity_level=item.nudity_level,
                kometa_labels=tuple(item.kometa_labels),
                title=display_title,
                year=year,
                plex_rating_key=item.plex_rating_key,
                media_type=item.media_type,
                series_title=series_title,
                series_content_rating=getattr(item, "series_content_rating", "") if is_tv else "",
                series_kometa_labels=tuple(getattr(item, "series_kometa_labels", ())) if is_tv else (),
                season_number=season_num,
                episode_number=episode_num,
                cache_db_path=item.cache_db_path,
                has_f_word=sub_res.has_f_word if sub_res.scanned else None,
                f_word_count=sub_res.f_word_count if sub_res.scanned else None,
            )
            dec = evaluate_eligibility(cls, self.policy)
            # Defer 2 MB file fingerprinting to processing time (except already-cached items) to keep queue build < 15s
            if item.analyzed and item.run_id:
                fp, fsz = compute_fast_file_fingerprint(fpath)
            else:
                fp, fsz = f"pending:{item.media_id}:{item.file_size_bytes}", item.file_size_bytes

            # Determine priority:
            # 10 = already has valid SQLite cache (instant render & deploy!)
            # 20 = Kometa Nudity:Severe movies
            # 25 = Kometa Nudity:Moderate movies
            # 30 = PROFANITY_ONLY movies (fast lossless copy)
            # 35 = PROFANITY_ONLY TV episodes (fast lossless copy)
            # 40 = Remaining eligible items
            if not dec.eligible:
                status = "SKIPPED"
                prio = 99
            else:
                status = "QUEUED"
                if item.analyzed and item.run_id:
                    prio = 10
                elif not is_tv and dec.run_nudity_blur and dec.normalized_nudity in {"SEVERE", "STRONG"}:
                    prio = 20
                elif not is_tv and dec.run_nudity_blur:
                    prio = 25
                elif not is_tv:
                    prio = 30
                elif not dec.run_nudity_blur:
                    prio = 35
                else:
                    prio = 40

            self._insert_job(
                item=item,
                display_title=display_title,
                year=year,
                series_title=series_title,
                season_num=season_num,
                episode_num=episode_num,
                source_fp=fp,
                file_size=fsz,
                priority=prio,
                run_prof=dec.run_profanity,
                run_blur=dec.run_nudity_blur,
                mode=dec.processing_mode,
                status=status,
                reason="; ".join(dec.reasons),
                now=now,
            )
            inserted += 1

        counts = self._counts()
        self.emit_dashboard(
            state="RUNNING",
            stage="Queue Built — Ready for Execution",
            current_item="Starting priority processing queue",
            current_item_pct=100.0,
            latest_action=f"Queue ready: {counts['QUEUED']} queued, {counts['SKIPPED']} skipped, {counts['BLOCKED']} blocked, {counts['ALREADY_DEPLOYED']} already deployed",
        )
        return counts

    def _insert_job(
        self,
        *,
        item: MovieItem | TVEpisodeItem,
        display_title: str,
        year: str,
        series_title: str,
        season_num: int | None,
        episode_num: int | None,
        source_fp: str,
        file_size: int,
        priority: int,
        run_prof: bool,
        run_blur: bool,
        mode: str,
        status: str,
        reason: str,
        now: str,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO full_library_jobs (
                    media_id, media_type, priority, title, year, series_title,
                    season_number, episode_number, file_path, file_size_bytes,
                    source_fingerprint, cache_db_path, existing_run_id, plex_rating_key,
                    content_rating, nudity_level, kometa_labels_json,
                    run_profanity, run_nudity_blur, processing_mode,
                    status, reason, created_utc, updated_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.media_id,
                    item.media_type,
                    priority,
                    display_title,
                    year,
                    series_title,
                    season_num,
                    episode_num,
                    item.file_path,
                    file_size,
                    source_fp,
                    item.cache_db_path,
                    item.run_id if item.analyzed else None,
                    item.plex_rating_key,
                    item.content_rating,
                    item.nudity_level,
                    json.dumps(item.kometa_labels),
                    1 if run_prof else 0,
                    1 if run_blur else 0,
                    mode,
                    status,
                    reason,
                    now,
                    now,
                ),
            )

    def _find_reusable_cache(self, cache_db_path: Path, source_fp: str, file_size: int) -> tuple[Path, str] | None:
        """Check if a valid COMPLETE SQLite cache already exists for this exact source file."""
        candidates = [cache_db_path] + [p for p in EXISTING_QUAL_CACHES if p.is_file()]
        for db in candidates:
            if not db.is_file():
                continue
            # Never reuse an incomplete v2.9 cache where Phase 1 finished but Phase 2 (VLM Prune/Zoom8B) did not!
            if (db.parent / "v29_phase1_state.json").is_file() and not (db.parent / "v29_phase2_state.json").is_file():
                continue
            try:
                with SafeVisionMetadataCache.open_readonly(db) as c:
                    conn = sqlite3.connect(f"file:///{db.as_posix().lstrip('/')}?mode=ro", uri=True)
                    conn.row_factory = sqlite3.Row
                    try:
                        row = conn.execute(
                            """
                            SELECT r.run_id FROM analysis_runs r
                            JOIN movies m ON m.source_fingerprint = r.source_fingerprint
                            WHERE r.source_fingerprint = ? AND m.file_size_bytes = ? AND r.status = 'COMPLETE'
                            ORDER BY r.completed_utc DESC LIMIT 1
                            """,
                            (source_fp, file_size),
                        ).fetchone()
                        if row is not None:
                            return db, str(row["run_id"])
                    finally:
                        conn.close()
            except Exception:
                continue
        return None

    @staticmethod
    def _fast_copy_16m(src: Path, dst: Path) -> None:
        """Sequential 16 MB-buffered file copy (faster and far less chatty on USB HDDs than default shutil.copy2)."""
        buf_size = 16 * 1024 * 1024
        with src.open("rb") as fin, dst.open("wb") as fout:
            shutil.copyfileobj(fin, fout, length=buf_size)

    def _stage_usb_source_to_nvme(self, src: Path, job_id: int, title: str, *, silent: bool = False) -> Path | None:
        """Stage a source movie ONCE sequentially from USB HDD (e.g. E:\\) onto fast local NVMe SSD.

        Reuses a background pre-staged file if already queued/completed by ``_maybe_prestage_next_usb_sources``.
        Returns the NVMe-staged Path on success, or None to read directly from ``src``.
        """
        # 1. Reuse already-submitted background pre-stage future for this job if present
        if not silent:
            with self._lock:
                pfut = self._prestage_futs.pop(job_id, None)
            if pfut is not None:
                try:
                    staged = pfut.result()
                    if staged is not None and staged.is_file():
                        return staged
                except Exception:
                    pass

        try:
            src_drive = src.drive.upper()
            tmp_drive = self._staged_src_dir.drive.upper()
            if not src_drive or not tmp_drive or src_drive == tmp_drive:
                return None
            if src_drive != "E:":
                return None
            fsize = src.stat().st_size
            # Skip staging very large 4K remuxes (>25 GB) or when NVMe has <40 GB free
            if fsize <= 0 or fsize > 25 * (1024**3):
                return None
            free_bytes = shutil.disk_usage(str(self._staged_src_dir)).free
            if free_bytes < max(40 * (1024**3), fsize * 3):
                return None
            dst = self._staged_src_dir / f"job_{job_id}_{src.name}"
            if dst.is_file() and dst.stat().st_size == fsize:
                return dst
            tmp = dst.with_name(dst.name + ".sv_stage_tmp")
            if not silent:
                self.emit_dashboard(
                    state="RUNNING",
                    stage="Staging Source to NVMe (1-Pass USB Read)",
                    current_item=title,
                    current_item_pct=3.0,
                    latest_action=f"Copying {fsize / (1024**3):.2f} GB sequentially from {src_drive} to NVMe SSD",
                )
            with self._usb_stage_lock:
                if dst.is_file() and dst.stat().st_size == fsize:
                    return dst
                # Re-check free space under lock before copying
                if shutil.disk_usage(str(self._staged_src_dir)).free < max(35 * (1024**3), fsize * 2):
                    return None
                self._fast_copy_16m(src, tmp)
                os.replace(str(tmp), str(dst))
            return dst
        except Exception as exc:
            try:
                tmp_cand = self._staged_src_dir / f"job_{job_id}_{src.name}.sv_stage_tmp"
                tmp_cand.unlink(missing_ok=True)
            except OSError:
                pass
            if not silent:
                with self._lock:
                    self.warnings.append(f"NVMe source staging skipped for {title}: {exc}")
            return None

    def _maybe_prestage_next_usb_sources(self, lookahead: int = 2) -> None:
        """Keep up to ``lookahead`` upcoming PROFANITY_ONLY movies from E:\\ pre-staged on NVMe SSD
        so GPU Whisper workers transition with 0.0s USB wait time."""
        try:
            with self._lock:
                # Prune completed futures whose job_id is no longer QUEUED
                cands = self._conn.execute(
                    """
                    SELECT job_id, title, file_path, media_type, run_profanity, run_nudity_blur
                    FROM full_library_jobs
                    WHERE status = 'QUEUED'
                    ORDER BY priority ASC, job_id ASC
                    LIMIT ?
                    """,
                    (lookahead,),
                ).fetchall()
                to_submit: list[tuple[int, str, Path]] = []
                for c in cands:
                    if (
                        str(c["media_type"]) == "movie"
                        and bool(c["run_profanity"])
                        and not bool(c["run_nudity_blur"])
                    ):
                        jid = int(c["job_id"])
                        fp = Path(str(c["file_path"]))
                        if fp.drive.upper() == "E:" and fp.is_file() and jid not in self._prestage_futs:
                            to_submit.append((jid, str(c["title"]), fp))
                for jid, ttl, fp in to_submit:
                    self._prestage_futs[jid] = self._prestage_pool.submit(
                        self._stage_usb_source_to_nvme, fp, jid, ttl, silent=True
                    )
        except Exception:
            pass

    def _copy_clean_movie_from_backup_to_movies_root(
        self,
        src: Path,
        title: str,
        *,
        staged_src: Path | None = None,
    ) -> bool:
        """When a replacement original in E:\\Original unblurred movies verifies 0 f-words & 0 nudity,
        copy it asynchronously to D:\\Movies\\<Folder>\\<stem>_CLEAN<ext> so Plex sees it and SafeVision
        never re-scans or reprocesses it.

        Returns True if ownership of ``staged_src`` was handed off to the background copy task.
        """
        try:
            in_backup = src.resolve().is_relative_to(self.movie_backup_root.resolve())
        except (ValueError, OSError):
            in_backup = False
        if not in_backup:
            return False
        try:
            rel_parent = src.resolve().parent.relative_to(self.movie_backup_root.resolve())
        except ValueError:
            rel_parent = Path(src.parent.name)
        dst_dir = self.movie_root / (rel_parent if rel_parent != Path(".") else Path(src.stem))
        dst = dst_dir / f"{src.stem}_CLEAN{src.suffix}"
        if dst.is_file():
            return False

        def _do_copy() -> None:
            try:
                dst_dir.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".sv_clean_tmp")
                if staged_src is not None and staged_src.is_file():
                    shutil.copy2(str(staged_src), str(tmp))
                else:
                    with self._usb_stage_lock:
                        shutil.copy2(str(src), str(tmp))
                os.replace(tmp, dst)
                # Also copy sidecar subtitles if present
                for sub_ext in (".srt", ".vtt", ".ass", ".ssa", ".sub", ".idx"):
                    for sc in src.parent.glob(f"*{sub_ext}"):
                        sc_dst = dst_dir / sc.name
                        if sc.is_file() and not sc_dst.exists():
                            shutil.copy2(str(sc), str(sc_dst))
            except Exception as exc:
                with self._lock:
                    self.warnings.append(f"Clean-copy failed for {title}: {exc}")
            finally:
                if staged_src is not None:
                    try:
                        staged_src.unlink(missing_ok=True)
                    except OSError:
                        pass

        with self._lock:
            self._pending_deploy_futs.append(self._deploy_pool.submit(_do_copy))
        return staged_src is not None

    def process_one_job(
        self,
        row: sqlite3.Row,
        *,
        whisper_client: PersistentWhisperClient | None = None,
    ) -> None:
        job_id = int(row["job_id"])
        title = str(row["title"])
        media_type = str(row["media_type"])
        file_path = Path(str(row["file_path"]))
        backup_path_str = str(row["backup_path"] or "").strip()
        deployed_path_str = str(row["deployed_path"] or "").strip()
        is_backup_reprocess = False
        if (not file_path.is_file()) and backup_path_str and Path(backup_path_str).is_file():
            file_path = Path(backup_path_str)
            is_backup_reprocess = True
        _reason_l = str(row["reason"] or "").lower()
        force_fresh = (
            ("reprocess" in _reason_l)
            or ("re-queue" in _reason_l)
            or ("requeue" in _reason_l)
            or (is_backup_reprocess and not row["existing_run_id"])
        )
        cache_db_path = Path(str(row["cache_db_path"]))
        run_prof = bool(row["run_profanity"])
        run_blur = bool(row["run_nudity_blur"])
        source_fp = str(row["source_fingerprint"])
        file_size = int(row["file_size_bytes"])
        plex_rkey = row["plex_rating_key"]
        year = str(row["year"] or "")
        mode = str(row["processing_mode"])

        t_job = time.perf_counter()
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE full_library_jobs SET status = 'RUNNING', updated_utc = ? WHERE job_id = ?",
                (utc_now_iso(), job_id),
            )

        render_out = self.render_tmp_dir / f"job_{job_id}_{file_path.stem[:48]}{file_path.suffix}"
        handed_off_to_bg = False
        staged_src: Path | None = None
        staged_handed_off = False
        work_file_path: Path = file_path
        prefetched_wav: Path | None = None
        try:
            if not file_path.is_file():
                raise FileNotFoundError(f"Source file no longer exists: {file_path}")
            if _is_already_censored_filename(str(file_path)):
                with self._lock, self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET status='ALREADY_DEPLOYED', reason='Already processed (censored filename)', updated_utc=? WHERE job_id=?",
                        (utc_now_iso(), job_id),
                    )
                return

            # Resolve real fast file fingerprint right before processing if deferred or reprocessing from backup
            if source_fp.startswith("pending:") or is_backup_reprocess:
                source_fp, file_size = compute_fast_file_fingerprint(file_path)
                with self._lock, self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET source_fingerprint=?, file_size_bytes=?, updated_utc=? WHERE job_id=?",
                        (source_fp, file_size, utc_now_iso(), job_id),
                    )

            # 0. Respect active Plex playback BEFORE starting GPU work
            self.wait_for_plex_idle(title, "Analysis")
            prefetched_wav = self._consume_prefetched_wav(job_id) if (run_prof and whisper_client is None) else None
            # Start extracting WAV for the NEXT queued Whisper item on CPU while GPU runs this item!
            if whisper_client is None:
                self._maybe_prefetch_next_wav(job_id)

            # 1. Reuse existing valid SQLite analysis cache if present (skip when explicitly flagged for reprocess!)
            reused = None if force_fresh else self._find_reusable_cache(cache_db_path, source_fp, file_size)
            if reused is not None:
                active_cache_db, run_id = reused
                self.emit_dashboard(
                    state="RUNNING",
                    stage=f"Reusing Validated SQLite Cache ({mode})",
                    current_item=title,
                    current_item_pct=35.0,
                    latest_action=f"Reused existing cache run {run_id[:10]} for {title}",
                )
            else:
                # 2. Check sidecar subtitles first (instant, zero USB read!) for non-R / non-TV-MA PROFANITY_ONLY
                norm_r = str(row["content_rating"]).upper().replace("-", "").strip()
                if run_prof and not run_blur and norm_r not in {"R", "NC17", "TVMA"}:
                    sidecar_sub = scan_subtitles_for_f_words(file_path, check_embedded=False)
                    if sidecar_sub.scanned and sidecar_sub.f_word_count == 0:
                        with self._lock, self._conn:
                            self._conn.execute(
                                "UPDATE full_library_jobs SET status='SKIPPED', reason=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                                (
                                    f"Sidecar subtitle verified 0 f-words ({sidecar_sub.source}) and no Moderate/Severe nudity",
                                    round(time.perf_counter() - t_job, 2),
                                    utc_now_iso(),
                                    job_id,
                                ),
                            )
                        if media_type == "movie":
                            self._copy_clean_movie_from_backup_to_movies_root(file_path, title)
                        self.emit_dashboard(
                            state="RUNNING",
                            stage="Skipped (0 F-Words)",
                            current_item=title,
                            current_item_pct=100.0,
                            latest_action=f"Skipped {title}: 0 f-words in {sidecar_sub.source}",
                        )
                        return

                # 2b. For ALL movies on USB HDD (E:) — PROFANITY_ONLY, BOTH, and BLUR_ONLY — stage ONCE
                #     sequentially to NVMe SSD so Stage 1 WAV extract, Stage 2 2-FPS scan, Stage 3 dense
                #     decode, Phase 2 VLM frame grabs, and NVENC/remux render ALL run at NVMe speed!
                if media_type == "movie":
                    staged_src = self._stage_usb_source_to_nvme(file_path, job_id, title)
                    if staged_src is not None:
                        work_file_path = staged_src
                    if run_prof and not run_blur:
                        # Immediately start pre-staging the next 2 queued E: movies while GPU Whisper runs!
                        self._maybe_prestage_next_usb_sources(lookahead=2)

                # 2c. Check embedded subtitles for non-R / non-TV-MA PROFANITY_ONLY candidates before spinning up Whisper
                # (for R / NC-17 / TV-MA we always run faster-whisper directly, so skip the wasted full-file ffmpeg sub scan!)
                if run_prof and not run_blur and norm_r not in {"R", "NC17", "TVMA"}:
                    self.emit_dashboard(
                        state="RUNNING",
                        stage="Pre-Checking Embedded Subtitles for F-Words",
                        current_item=title,
                        current_item_pct=5.0,
                        latest_action=f"Scanning embedded subtitles on {title}",
                    )
                    emb_sub = scan_subtitles_for_f_words(work_file_path, check_embedded=True)
                    if emb_sub.scanned and emb_sub.f_word_count == 0:
                        with self._lock, self._conn:
                            self._conn.execute(
                                "UPDATE full_library_jobs SET status='SKIPPED', reason=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                                (
                                    f"Embedded subtitle verified 0 f-words ({emb_sub.source}) and no Moderate/Severe nudity",
                                    round(time.perf_counter() - t_job, 2),
                                    utc_now_iso(),
                                    job_id,
                                ),
                            )
                        if media_type == "movie":
                            staged_handed_off = self._copy_clean_movie_from_backup_to_movies_root(
                                file_path, title, staged_src=staged_src
                            )
                        self.emit_dashboard(
                            state="RUNNING",
                            stage="Skipped (0 F-Words)",
                            current_item=title,
                            current_item_pct=100.0,
                            latest_action=f"Skipped {title}: 0 f-words in {emb_sub.source}",
                        )
                        return

                # 3. Run C4_fp_filtered Analyze-Once in PRODUCTION mode!
                qual_dir = cache_db_path.parent
                self.emit_dashboard(
                    state="RUNNING",
                    stage=f"Analyzing ({mode} · C4_fp_filtered)",
                    current_item=title,
                    current_item_pct=10.0,
                    latest_action=f"Starting {mode} analysis for {title}",
                )
                def _on_analysis_status(stg: str, pct: float, detail: str) -> None:
                    self.emit_dashboard(
                        state="RUNNING",
                        stage=f"Analyzing ({mode}): {stg}",
                        current_item=title,
                        current_item_pct=5.0 + 0.35 * pct,
                        latest_action=detail,
                    )

                # Manage persistent Whisper VRAM safely: keep hot across consecutive PROFANITY_ONLY items,
                # release 100% of VRAM before any nudity-blur job!
                active_whisper: PersistentWhisperClient | None = None
                if run_prof and not run_blur:
                    if whisper_client is not None:
                        active_whisper = whisper_client
                    else:
                        if self._persistent_whisper is None:
                            self._persistent_whisper = PersistentWhisperClient(
                                model=DEFAULT_WHISPER_MODEL,
                                batch_size=DEFAULT_WHISPER_BATCH_SIZE,
                                beam_size=DEFAULT_WHISPER_BEAM_SIZE,
                            )
                        active_whisper = self._persistent_whisper
                else:
                    self._shutdown_persistent_whisper()

                if run_blur:
                    # SafeVision v2.9: 2-process VRAM-isolated analysis so TRT/SAM and Qwen3-VL-8B
                    # (--parallel 4) NEVER share a CUDA context on 12 GB GPUs (zero VRAM spill).
                    worker_env = os.environ.copy()
                    worker_env["SAFEVISION_SAM_BF16"] = "1"
                    worker_env["SAFEVISION_AUTO_UPDATE_MODELS"] = "0"
                    worker_env["SAFEVISION_ENABLE_VLM_GATE"] = "0"

                    def _run_v29_worker_with_relay(
                        cmd: list[str],
                        *,
                        phase: int,
                        base_stage: str,
                        pct_start: float,
                        pct_end: float,
                        default_action: str,
                    ) -> int:
                        t_launch = time.time()
                        w_prog = qual_dir / "v29_worker_progress.json"
                        c_status = qual_dir / "status.json"
                        proc = subprocess.Popen(cmd, env=worker_env)
                        while proc.poll() is None:
                            stg = base_stage
                            act = default_action
                            pct = pct_start
                            try:
                                used_wp = False
                                if w_prog.is_file() and w_prog.stat().st_mtime >= (t_launch - 0.5):
                                    wp = json.loads(w_prog.read_text(encoding="utf-8"))
                                    if int(wp.get("phase", 0)) == phase:
                                        w_pct = max(0.0, min(100.0, float(wp.get("percent", 0.0))))
                                        pct = pct_start + (pct_end - pct_start) * (w_pct / 100.0)
                                        stg = f"v2.9 P{phase} · {wp.get('stage') or base_stage}"
                                        act = str(wp.get("latest_action") or default_action)
                                        used_wp = True
                                if not used_wp and phase == 1 and c_status.is_file() and c_status.stat().st_mtime >= (t_launch - 0.5):
                                    cs = json.loads(c_status.read_text(encoding="utf-8"))
                                    c_pct = max(0.0, min(100.0, float(cs.get("overall_percent", 0.0))))
                                    pct = pct_start + (pct_end - pct_start) * (c_pct / 100.0) * 0.90
                                    stg = f"v2.9 P1 · {cs.get('stage') or base_stage}"
                                    act = str(cs.get("latest_action") or default_action)
                            except Exception:
                                pass
                            self.emit_dashboard(
                                state="RUNNING",
                                stage=stg,
                                current_item=title,
                                current_item_pct=round(pct, 1),
                                latest_action=act,
                            )
                            time.sleep(2.5)
                        return int(proc.wait())

                    p1_cmd = [
                        sys.executable,
                        "-u",
                        "-m",
                        "movie_content_filter.v2.v29_post_stage3_worker",
                        "--phase",
                        "1",
                        "--movie",
                        str(work_file_path),
                        "--qual-dir",
                        str(qual_dir),
                    ]
                    if run_prof:
                        p1_cmd.append("--run-profanity")
                    if prefetched_wav is not None:
                        p1_cmd.extend(["--prefetched-wav", str(prefetched_wav)])
                    self.emit_dashboard(
                        state="RUNNING",
                        stage=f"v2.9 Phase 1 ({mode} · Stage 1-3 + Tiled Buttocks + R_CB8x)",
                        current_item=title,
                        current_item_pct=12.0,
                        latest_action=f"Running v2.9 Phase 1 subprocess for {title}",
                    )
                    p1_rc = _run_v29_worker_with_relay(
                        p1_cmd,
                        phase=1,
                        base_stage=f"v2.9 Phase 1 ({mode})",
                        pct_start=12.0,
                        pct_end=50.0,
                        default_action=f"Running v2.9 Phase 1 subprocess for {title}",
                    )
                    if p1_rc != 0:
                        raise RuntimeError(f"v2.9 Phase 1 worker exited with code {p1_rc}")
                    p1_state = json.loads((qual_dir / "v29_phase1_state.json").read_text(encoding="utf-8"))
                    if p1_state.get("skipped"):
                        analysis_res = {
                            "qualification_status": "SKIPPED_NO_CONTENT",
                            "processed": False,
                            "reason": p1_state.get("reason", "0 f-words and 0 nudity hits"),
                        }
                    else:
                        self.wait_for_plex_idle(title, "v2.9 Phase 2 Qwen3-VL-8B")
                        self.emit_dashboard(
                            state="RUNNING",
                            stage="v2.9 Phase 2 (Qwen3-VL-8B --parallel 4)",
                            current_item=title,
                            current_item_pct=50.0,
                            latest_action=f"Running v2.9 Phase 2 Qwen3-VL-8B verification for {title}",
                        )
                        p2_cmd = [
                            sys.executable,
                            "-u",
                            "-m",
                            "movie_content_filter.v2.v29_post_stage3_worker",
                            "--phase",
                            "2",
                            "--movie",
                            str(work_file_path),
                            "--qual-dir",
                            str(qual_dir),
                        ]
                        p2_rc = _run_v29_worker_with_relay(
                            p2_cmd,
                            phase=2,
                            base_stage="v2.9 Phase 2 (Qwen3-VL-8B --parallel 4)",
                            pct_start=50.0,
                            pct_end=72.0,
                            default_action=f"Running v2.9 Phase 2 Qwen3-VL-8B verification for {title}",
                        )
                        if p2_rc != 0:
                            raise RuntimeError(f"v2.9 Phase 2 worker exited with code {p2_rc}")
                        analysis_res = {
                            "qualification_status": "PASS",
                            "processed": True,
                            "sqlite_cache_path": p1_state["sqlite_cache_path"],
                            "sqlite_cache_run_id": p1_state["sqlite_cache_run_id"],
                        }
                else:
                    analysis_res = run_full_movie_qualification(
                        movie_path=work_file_path,
                        qual_dir=qual_dir,
                        enable_clip_male_veto=True,
                        enable_clip_screen_recovery=True,
                        run_profanity=run_prof,
                        run_nudity_blur=run_blur,
                        skip_if_no_hits=True,
                        skip_streaming_validation=True,
                        status_callback=_on_analysis_status,
                        whisper_model=DEFAULT_WHISPER_MODEL,
                        whisper_batch_size=DEFAULT_WHISPER_BATCH_SIZE,
                        whisper_beam_size=DEFAULT_WHISPER_BEAM_SIZE,
                        persistent_whisper=active_whisper,
                        prefetched_wav_path=prefetched_wav,
                    )
                if analysis_res.get("qualification_status") == "SKIPPED_NO_CONTENT" or not analysis_res.get("processed", True):
                    elapsed = round(time.perf_counter() - t_job, 2)
                    with self._lock, self._conn:
                        self._conn.execute(
                            "UPDATE full_library_jobs SET status='SKIPPED', reason=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                            (
                                str(analysis_res.get("reason") or "0 f-words and 0 nudity hits"),
                                elapsed,
                                utc_now_iso(),
                                job_id,
                            ),
                        )
                    if media_type == "movie":
                        staged_handed_off = self._copy_clean_movie_from_backup_to_movies_root(
                            file_path, title, staged_src=staged_src
                        )
                    self.emit_dashboard(
                        state="RUNNING",
                        stage="Skipped (No Content to Filter)",
                        current_item=title,
                        current_item_pct=100.0,
                        latest_action=f"Skipped {title}: 0 f-words & 0 nudity hits ({elapsed:.1f}s)",
                    )
                    return

                active_cache_db = Path(str(analysis_res["sqlite_cache_path"]))
                run_id = str(analysis_res["sqlite_cache_run_id"])

            # 4-5. GPU render for blur items on main lane; pure-CPU PROFANITY_ONLY lossless mux + 14-step deploy
            #      runs asynchronously on the serialized background CPU/Disk lane so RTX 5070 NEVER sits idle!
            pre_rendered_res: dict[str, Any] | None = None
            if run_blur:
                self.wait_for_plex_idle(title, "NVENC Render")

                def _on_render_progress(pct: float, detail: str) -> None:
                    self.emit_dashboard(
                        state="RUNNING",
                        stage="Rendering Complete Edited Output (GPU/NVENC)",
                        current_item=title,
                        current_item_pct=40.0 + 0.40 * pct,
                        latest_action=detail,
                    )

                pre_rendered_res = render_full_edited_media(
                    movie_path=work_file_path,
                    cache_db_path=active_cache_db,
                    run_id=run_id,
                    output_path=render_out,
                    prefer_nvdec=True,
                    prefer_nvenc=True,
                    progress_cb=_on_render_progress,
                )

            # Allow up to 6 in-flight background CPU/NVMe deploys (3 worker threads) so RTX 5070 never stalls!
            self._await_deploy_slot(max_inflight=6)
            self._bg_deploy_title = title

            def _bg_finish_and_deploy() -> None:
                try:
                    render_res = pre_rendered_res
                    if render_res is None:
                        render_res = render_full_edited_media(
                            movie_path=work_file_path,
                            cache_db_path=active_cache_db,
                            run_id=run_id,
                            output_path=render_out,
                            prefer_nvdec=False,
                            prefer_nvenc=False,
                            progress_cb=None,
                        )
                    # Determine exact Plex title tag: [Censored and Blurred] if both, [Censored] if only muted
                    has_prof_muting = int(render_res.get("profanity_events", 0) or 0) > 0
                    has_nud_blur = int(render_res.get("blurred_frames", 0) or 0) > 0
                    if not (has_prof_muting and has_nud_blur):
                        try:
                            _c_chk = sqlite3.connect(str(active_cache_db), timeout=10)
                            if not has_prof_muting:
                                has_prof_muting = int(_c_chk.execute("SELECT COUNT(*) FROM profanity_events WHERE run_id=?", (run_id,)).fetchone()[0]) > 0
                            if not has_nud_blur:
                                has_nud_blur = int(_c_chk.execute("SELECT COUNT(*) FROM frame_masks WHERE run_id=?", (run_id,)).fetchone()[0]) > 0
                            _c_chk.close()
                        except Exception:
                            pass
                    if is_backup_reprocess and (str(media_type).lower() != "tv" or deployed_path_str):
                        import shutil
                        if str(media_type).lower() != "tv":
                            dep_target = resolve_movie_output_destination(
                                file_path,
                                rendered_suffix=render_out.suffix,
                                movie_root=self.movie_backup_root,
                                movie_output_root=self.movie_output_root,
                            )
                        else:
                            dep_target = Path(deployed_path_str)
                        dep_target.parent.mkdir(parents=True, exist_ok=True)
                        tmp_dep = dep_target.with_name(f".{dep_target.stem}.sv_reproc{dep_target.suffix}")
                        shutil.copy2(str(render_out), str(tmp_dep))
                        os.replace(str(tmp_dep), str(dep_target))
                        try:
                            render_out.unlink(missing_ok=True)
                        except Exception:
                            pass
                        plex_reproc: dict[str, Any] = {"new_title": str(row["plex_new_title"] or "")}
                        if self.update_plex and self.lib_cfg.plex_base_url and self.plex_token:
                            try:
                                plex_reproc = update_and_verify_plex_edited_metadata(
                                    plex_base_url=self.lib_cfg.plex_base_url,
                                    plex_token=self.plex_token,
                                    media_type=media_type,
                                    deployed_file_path=dep_target,
                                    plex_rating_key=plex_rkey,
                                    fallback_title=title.split(" - ", 1)[-1] if media_type == "tv" and " - " in title else title,
                                    fallback_year=year,
                                    has_profanity_muting=has_prof_muting,
                                    has_nudity_blur=has_nud_blur,
                                )
                            except Exception as _plex_exc:
                                self._log(f"WARN Plex title update on reprocess failed for {title}: {_plex_exc}")
                        deploy_res = {
                            "deployed_library_path": str(dep_target),
                            "backup_path": str(file_path),
                            "plex": plex_reproc,
                        }
                    else:
                        deploy_res = deploy_edited_item(
                            original_path=file_path,
                            rendered_edited_path=render_out,
                            expected_source_fingerprint=source_fp,
                            expected_source_size=file_size,
                            media_type=media_type,
                            plex_base_url=self.lib_cfg.plex_base_url,
                            plex_token=self.plex_token,
                            plex_rating_key=plex_rkey,
                            title=title.split(" - ", 1)[-1] if media_type == "tv" and " - " in title else title,
                            year=year,
                            movie_root=self.movie_root,
                            movie_output_root=self.movie_output_root,
                            tv_root=self.tv_root,
                            movie_backup_root=self.movie_backup_root,
                            tv_backup_root=self.tv_backup_root,
                            deployment_journal_path=self.deploy_journal_path,
                            update_plex=self.update_plex,
                            has_profanity_muting=has_prof_muting,
                            has_nudity_blur=has_nud_blur,
                            progress_cb=None,
                        )
                    elapsed = round(time.perf_counter() - t_job, 2)
                    plex_new_title = str((deploy_res.get("plex") or {}).get("new_title") or "")
                    with self._lock:
                        self.completed_durations.append(elapsed)
                        with self._conn:
                            self._conn.execute(
                                """
                                UPDATE full_library_jobs
                                SET status='COMPLETE', existing_run_id=?, deployed_path=?, backup_path=?,
                                    plex_new_title=?, elapsed_seconds=?, error_message=NULL, updated_utc=?
                                WHERE job_id=?
                                """,
                                (
                                    run_id,
                                    deploy_res["deployed_library_path"],
                                    deploy_res["backup_path"],
                                    plex_new_title,
                                    elapsed,
                                    utc_now_iso(),
                                    job_id,
                                ),
                            )
                    # Write human-readable blur timestamps report for quick spot-checking
                    try:
                        ts_dir = self.reports_dir / "blur-timestamps"
                        ts_dir.mkdir(parents=True, exist_ok=True)
                        safe_title = re.sub(r'[<>:"/\\|?*]+', "_", f"{title} ({year})" if year else title).strip()
                        rep_json = active_cache_db.parent / "full-movie-qualification-report.json"
                        evs: list[dict[str, Any]] = []
                        tot_blur_f = 0
                        tot_prof = 0
                        if active_cache_db.is_file():
                            with sqlite3.connect(str(active_cache_db), timeout=30) as c_ts:
                                ts_rows = [
                                    float(r[0])
                                    for r in c_ts.execute(
                                        "SELECT timestamp_sec FROM frame_masks WHERE run_id=? ORDER BY timestamp_sec ASC",
                                        (run_id,),
                                    ).fetchall()
                                ]
                                tot_prof = int(
                                    c_ts.execute(
                                        "SELECT COUNT(*) FROM profanity_events WHERE run_id=?", (run_id,)
                                    ).fetchone()[0]
                                )
                            tot_blur_f = len(ts_rows)
                            for t_val in ts_rows:
                                if not evs or (t_val - evs[-1]["end_sec"]) > 2.0:
                                    evs.append({"start_sec": round(t_val, 3), "end_sec": round(t_val, 3), "frames": 1})
                                else:
                                    evs[-1]["end_sec"] = round(t_val, 3)
                                    evs[-1]["frames"] += 1
                        elif rep_json.is_file():
                            rj = json.loads(rep_json.read_text(encoding="utf-8"))
                            evs = list((rj.get("validation") or {}).get("blur_events") or [])
                            tot_blur_f = int(rj.get("total_blurred_frames") or 0)
                            tot_prof = int(rj.get("total_profanity_events") or 0)
                        lines = [
                            f"Movie: {title} ({year})",
                            f"Mode: {mode} | Total time: {elapsed / 60.0:.2f} min ({elapsed:.0f}s)",
                            f"Deployed: {deploy_res['deployed_library_path']}",
                            f"Backup: {deploy_res['backup_path']}",
                            f"Profanity mutes: {tot_prof} | Blur events: {len(evs)} ({tot_blur_f} frames)",
                            "",
                        ]
                        for idx_e, ev in enumerate(evs, 1):
                            s_i, e_i = int(round(float(ev["start_sec"]))), int(round(float(ev["end_sec"])))
                            lines.append(
                                f"  {idx_e:2d}. {s_i // 3600:02d}:{(s_i % 3600) // 60:02d}:{s_i % 60:02d} - "
                                f"{e_i // 3600:02d}:{(e_i % 3600) // 60:02d}:{e_i % 60:02d} ({ev['frames']} frames)"
                            )
                        report_text = "\n".join(lines) + "\n"
                        (ts_dir / f"{safe_title}.txt").write_text(report_text, encoding="utf-8")
                        deployed_p = Path(str(deploy_res["deployed_library_path"]))
                        if deployed_p.parent.is_dir():
                            (deployed_p.parent / f"{safe_title} - Blur Timestamps.txt").write_text(
                                report_text, encoding="utf-8"
                            )
                    except Exception:
                        pass
                except BackupConflictError as exc:
                    msg = str(exc)
                    with self._lock:
                        self.warnings.append(f"BLOCKED {title}: {msg}")
                        with self._conn:
                            self._conn.execute(
                                "UPDATE full_library_jobs SET status='BLOCKED', error_message=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                                (msg, round(time.perf_counter() - t_job, 2), utc_now_iso(), job_id),
                            )
                        _append_jsonl(self.blocked_log_path, {"ts": utc_now_iso(), "title": title, "file_path": str(file_path), "error": msg})
                except InsufficientDiskSpaceError as exc:
                    msg = str(exc)
                    with self._lock:
                        self.errors.append(f"DISK SPACE SAFETY STOP: {msg}")
                        with self._conn:
                            self._conn.execute(
                                "UPDATE full_library_jobs SET status='QUEUED', error_message=?, updated_utc=? WHERE job_id=?",
                                (msg, utc_now_iso(), job_id),
                            )
                    self._fatal_disk_error = exc
                except Exception as exc:
                    msg = f"{type(exc).__name__}: {exc}"
                    with self._lock:
                        self.errors.append(f"FAILED {title}: {msg}")
                        with self._conn:
                            self._conn.execute(
                                "UPDATE full_library_jobs SET status='FAILED', error_message=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                                (msg, round(time.perf_counter() - t_job, 2), utc_now_iso(), job_id),
                            )
                        _append_jsonl(
                            self.failed_log_path,
                            {
                                "ts": utc_now_iso(),
                                "title": title,
                                "file_path": str(file_path),
                                "error": msg,
                                "traceback": traceback.format_exc()[-1500:],
                            },
                        )
                finally:
                    try:
                        render_out.unlink(missing_ok=True)
                    except OSError:
                        pass
                    if staged_src is not None:
                        try:
                            staged_src.unlink(missing_ok=True)
                        except OSError:
                            pass
                    self._bg_deploy_title = ""

            with self._lock:
                self._pending_deploy_futs.append(self._deploy_pool.submit(_bg_finish_and_deploy))
            handed_off_to_bg = True
            staged_handed_off = staged_src is not None
            self.emit_dashboard(
                state="RUNNING",
                stage="Handed Off to Background CPU/Disk Deployer",
                current_item=title,
                current_item_pct=90.0,
                latest_action=f"GPU done for {title} -> deploying in background while GPU starts next item",
            )

        except BackupConflictError as exc:
            msg = str(exc)
            with self._lock:
                self.warnings.append(f"BLOCKED {title}: {msg}")
                with self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET status='BLOCKED', error_message=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                        (msg, round(time.perf_counter() - t_job, 2), utc_now_iso(), job_id),
                    )
                _append_jsonl(self.blocked_log_path, {"ts": utc_now_iso(), "title": title, "file_path": str(file_path), "error": msg})
        except InsufficientDiskSpaceError as exc:
            msg = str(exc)
            with self._lock:
                self.errors.append(f"DISK SPACE SAFETY STOP: {msg}")
                with self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET status='QUEUED', error_message=?, updated_utc=? WHERE job_id=?",
                        (msg, utc_now_iso(), job_id),
                    )
            raise
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self.errors.append(f"FAILED {title}: {msg}")
                with self._conn:
                    self._conn.execute(
                        "UPDATE full_library_jobs SET status='FAILED', error_message=?, elapsed_seconds=?, updated_utc=? WHERE job_id=?",
                        (msg, round(time.perf_counter() - t_job, 2), utc_now_iso(), job_id),
                    )
                _append_jsonl(
                    self.failed_log_path,
                    {
                        "ts": utc_now_iso(),
                        "title": title,
                        "file_path": str(file_path),
                        "error": msg,
                        "traceback": traceback.format_exc()[-1500:],
                    },
                )
        finally:
            if prefetched_wav is not None:
                try:
                    prefetched_wav.unlink(missing_ok=True)
                except OSError:
                    pass
            if staged_src is not None and not staged_handed_off:
                try:
                    staged_src.unlink(missing_ok=True)
                except OSError:
                    pass
            if not handed_off_to_bg:
                try:
                    render_out.unlink(missing_ok=True)
                except OSError:
                    pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def run_all(self, *, max_items: int | None = None) -> dict[str, Any]:
        self.build_or_resume_queue()
        processed_count = 0
        while True:
            if max_items is not None and processed_count >= max_items:
                break
            with self._lock:
                next_rows = self._conn.execute(
                    "SELECT * FROM full_library_jobs WHERE status = 'QUEUED' ORDER BY priority ASC, job_id ASC LIMIT 2"
                ).fetchall()
            if not next_rows:
                break

            # 2-Worker GPU Whisper Turbo Mode: when >=2 consecutive PROFANITY_ONLY jobs are queued,
            # run 2 persistent faster-whisper workers concurrently (~9.6 GB / 12.2 GB active VRAM,
            # 0 RAM spill, ~95-100% RTX 5070 GPU) in a continuous sliding window with 1-pass NVMe staging,
            # and drain/unload cleanly before any BOTH/BLUR_ONLY nudity job starts.
            # (3 active batch=32 workers spike to ~14.4 GB VRAM and spill into system RAM on 12 GB GPUs.)
            consec_prof = 0
            for _nr in next_rows:
                if bool(_nr["run_profanity"]) and not bool(_nr["run_nudity_blur"]):
                    consec_prof += 1
                else:
                    break
            req_workers = int(os.environ.get("SAFEVISION_PROFANITY_TURBO_WORKERS", "2"))
            turbo_workers = min(max(2, req_workers), consec_prof)
            if max_items is not None:
                turbo_workers = min(turbo_workers, max(0, max_items - processed_count))

            if turbo_workers >= 2:
                self._cancel_or_cleanup_prefetched_wav()
                # Use batch_size=16 per worker in 2-worker Turbo Mode (~7.5-8.5 GB / 12.2 GB VRAM,
                # 0 shared-memory RAM spill, higher GPU power/throughput than 2x batch=32 which hits 11.8 GB VRAM).
                turbo_batch = min(DEFAULT_WHISPER_BATCH_SIZE, int(os.environ.get("SAFEVISION_TURBO_WHISPER_BATCH", "16")))
                if self._persistent_whisper is not None and getattr(self._persistent_whisper, "batch_size", None) != turbo_batch:
                    self._shutdown_persistent_whisper()
                if self._persistent_whisper is None:
                    self._persistent_whisper = PersistentWhisperClient(
                        model=DEFAULT_WHISPER_MODEL,
                        batch_size=turbo_batch,
                        beam_size=DEFAULT_WHISPER_BEAM_SIZE,
                    )
                extra_clients: list[PersistentWhisperClient] = []
                for _ in range(turbo_workers - 1):
                    extra_clients.append(
                        PersistentWhisperClient(
                            model=DEFAULT_WHISPER_MODEL,
                            batch_size=turbo_batch,
                            beam_size=DEFAULT_WHISPER_BEAM_SIZE,
                        )
                    )
                all_clients = [self._persistent_whisper, *extra_clients]
                count_lock = threading.Lock()

                def _prof_worker_loop(wc: PersistentWhisperClient) -> None:
                    nonlocal processed_count
                    while True:
                        with self._lock:
                            if max_items is not None and processed_count >= max_items:
                                return
                            cand = self._conn.execute(
                                "SELECT * FROM full_library_jobs WHERE status = 'QUEUED' ORDER BY priority ASC, job_id ASC LIMIT 1"
                            ).fetchone()
                            if cand is None or not bool(cand["run_profanity"]) or bool(cand["run_nudity_blur"]):
                                return
                            self._conn.execute(
                                "UPDATE full_library_jobs SET status = 'RUNNING', updated_utc = ? WHERE job_id = ?",
                                (utc_now_iso(), int(cand["job_id"])),
                            )
                            self._conn.commit()
                        self.process_one_job(cand, whisper_client=wc)
                        with count_lock:
                            processed_count += 1

                try:
                    with ThreadPoolExecutor(max_workers=len(all_clients), thread_name_prefix="sv2-prof-gpu") as prof_pool:
                        futs = [prof_pool.submit(_prof_worker_loop, wc) for wc in all_clients]
                        for fut in futs:
                            fut.result()
                finally:
                    for ec in extra_clients:
                        try:
                            ec.close()
                        except Exception:
                            pass
                continue

            self.process_one_job(next_rows[0])
            processed_count += 1

        # Wait for the final background CPU/Disk deploy to finish cleanly before writing final summary!
        self._await_pending_deploy()
        self._cancel_or_cleanup_prefetched_wav()

        counts = self._counts()
        summary = {
            "completed_utc": utc_now_iso(),
            "configuration": "C4_fp_filtered_analyze_once_nvof_fs20",
            "elapsed_seconds": round(time.perf_counter() - self.wall_t0, 2),
            "counts": counts,
            "warnings_count": len(self.warnings),
            "errors_count": len(self.errors),
            "queue_db": str(self.queue_db_path),
            "deployment_journal": str(self.deploy_journal_path),
            "failed_log": str(self.failed_log_path),
            "blocked_log": str(self.blocked_log_path),
        }
        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.emit_dashboard(
            state="COMPLETE",
            stage="Full Library Processing Complete",
            current_item="All eligible items processed",
            current_item_pct=100.0,
            latest_action=f"DONE: {counts['COMPLETE']} completed, {counts['ALREADY_DEPLOYED']} already deployed, {counts['SKIPPED']} skipped, {counts['FAILED']} failed, {counts['BLOCKED']} blocked",
        )
        return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SafeVision 2.0 Full-Library Unattended Processor & Deployer")
    parser.add_argument("--queue-db", type=Path, default=DEFAULT_QUEUE_DB)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--movie-output-root", type=Path, default=DEFAULT_MOVIE_OUTPUT_ROOT)
    parser.add_argument("--movie-backup-root", type=Path, default=DEFAULT_MOVIE_BACKUP_ROOT)
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap for staged verification")
    parser.add_argument("--build-queue-only", action="store_true", help="Build/refresh queue without executing jobs")
    parser.add_argument("--pause-for-plex", action="store_true", help="Pause GPU processing during active Plex playback")
    parser.add_argument("--skip-kometa", action="store_true", help="Skip running Kometa before building the library queue")
    parser.add_argument("--skip-model-update", action="store_true", help="Skip checking for model weight updates on startup")
    parser.add_argument("--kometa-dir", type=Path, default=DEFAULT_KOMETA_DIR, help="Path to Kometa installation directory")
    args = parser.parse_args(argv)

    orch = FullLibraryOrchestrator(
        queue_db_path=args.queue_db,
        reports_dir=args.reports_dir,
        movie_output_root=args.movie_output_root,
        movie_backup_root=args.movie_backup_root,
        pause_for_plex_playback=bool(args.pause_for_plex),
        skip_kometa=bool(args.skip_kometa),
        kometa_dir=args.kometa_dir,
        skip_model_update=bool(args.skip_model_update),
    )
    try:
        if args.build_queue_only:
            counts = orch.build_or_resume_queue()
            print(json.dumps({"status": "QUEUE_BUILT", "counts": counts}, indent=2))
        else:
            summary = orch.run_all(max_items=args.max_items)
            print(json.dumps(summary, indent=2))
    finally:
        orch.close()


if __name__ == "__main__":
    main()
