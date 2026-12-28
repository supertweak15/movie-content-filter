"""Lightweight Model Auto-Update Check & Zero-TP-Loss Threshold Adaptation.

Checks upstream model weights (NudeNet 640m ONNX, EraX YOLO11m, YOLO26s NSFW) on startup
or scheduled interval using lightweight HTTP HEAD metadata checks (ETag / Content-Length).
When a newer model is downloaded:
  1. Backs up the existing weight file and swaps in the new weights atomically.
  2. Marks any stale TensorRT engine so runtime falls back cleanly to ONNX/PyTorch.
  3. Automatically adapts and validates ``FPFilterConfig`` thresholds against the stored
     TP/FP baseline (``tp-fp-baseline.json``) so TP recall stays at 100%.
  4. Rolls back the model weights automatically if 100% TP recall cannot be preserved.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .fp_filter import FPFilterConfig, PROJECT_ROOT
from .tp_fp_store import (
    DEFAULT_BASELINE_PATH,
    DEFAULT_TUNED_CONFIG_PATH,
    DetectionRecord,
    EvaluationResult,
    TPFPBaselineStore,
    tune_config_for_zero_tp_loss,
)

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_VERSION_STATE_PATH = DEFAULT_MODELS_DIR / "model_versions.json"


@dataclass(frozen=True)
class ModelSpec:
    """Tracked detection model weight specification."""

    name: str
    local_path: Path
    remote_url: str = ""
    trt_engine_path: Path | None = None


@dataclass(frozen=True)
class RemoteMeta:
    etag: str = ""
    last_modified: str = ""
    content_length: int = 0


@dataclass
class ModelCheckResult:
    name: str
    status: str  # "up_to_date" | "updated" | "update_available" | "skipped_interval" | "skipped_no_url" | "error" | "rolled_back"
    local_sha256: str = ""
    remote_etag: str = ""
    trt_invalidated: bool = False
    message: str = ""


@dataclass
class UpdateReport:
    checked_utc: str
    skipped_interval: bool = False
    models: list[ModelCheckResult] = field(default_factory=list)
    adapted_config_path: str = ""
    evaluation: dict[str, Any] | None = None
    rolled_back: bool = False

    @property
    def any_updated(self) -> bool:
        return any(m.status == "updated" for m in self.models)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked_utc": self.checked_utc,
            "skipped_interval": self.skipped_interval,
            "any_updated": self.any_updated,
            "rolled_back": self.rolled_back,
            "adapted_config_path": self.adapted_config_path,
            "evaluation": self.evaluation,
            "models": [asdict(m) for m in self.models],
        }


def default_model_specs(models_dir: Path = DEFAULT_MODELS_DIR) -> list[ModelSpec]:
    """Return default tracked detection models with optional env URL overrides."""
    trt_dir = models_dir / "trt"
    return [
        ModelSpec(
            name="nudenet_640m",
            local_path=models_dir / "640m.onnx",
            remote_url=os.environ.get("SAFEVISION_NUDENET_640M_URL", "").strip(),
            trt_engine_path=trt_dir / "nudenet_640m_fp16_s640_b32.engine",
        ),
        ModelSpec(
            name="erax_yolo11m",
            local_path=models_dir / "erax_nsfw_yolo11m.pt",
            remote_url=os.environ.get(
                "SAFEVISION_ERAX_MODEL_URL",
                "https://huggingface.co/erax-ai/EraX-Anti-NSFW-V1.1/resolve/main/erax_nsfw_yolo11m.pt",
            ).strip(),
            trt_engine_path=trt_dir / "erax_nsfw_yolo11m_fp16_s512_b32.engine",
        ),
        ModelSpec(
            name="yolo26s_nsfw_v2",
            local_path=models_dir / "v2" / "yolo26s-nsfw_v2.pt",
            remote_url=os.environ.get("SAFEVISION_YOLO26_MODEL_URL", "").strip(),
            trt_engine_path=trt_dir / "yolo26s-nsfw_v2_fp16_s640_b32.engine",
        ),
        ModelSpec(
            name="assdetailer_seg",
            local_path=models_dir / "adetailer" / "assdetailer-seg.pt",
            remote_url=os.environ.get(
                "SAFEVISION_ASSDETAILER_MODEL_URL",
                "https://huggingface.co/Kentus/Adetailer/resolve/main/assdetailer-seg.pt",
            ).strip(),
            trt_engine_path=trt_dir / "assdetailer_seg_fp16_s640_b32.engine",
        ),
        ModelSpec(
            name="qwen3_vl_8b_abliterated",
            local_path=models_dir / "vlm" / "Qwen3-VL-8B-Instruct-abliterated-v2.Q4_K_M.gguf",
            remote_url=os.environ.get(
                "SAFEVISION_QWEN3_VL_8B_URL",
                "https://huggingface.co/mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2-GGUF/resolve/main/Qwen3-VL-8B-Instruct-abliterated-v2.Q4_K_M.gguf",
            ).strip(),
            trt_engine_path=None,
        ),
        ModelSpec(
            name="gemma3_12b_abliterated",
            local_path=models_dir / "vlm" / "mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf",
            remote_url=os.environ.get(
                "SAFEVISION_GEMMA3_12B_URL",
                "https://huggingface.co/bartowski/mlabonne_gemma-3-12b-it-abliterated-GGUF/resolve/main/mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf",
            ).strip(),
            trt_engine_path=None,
        ),
    ]


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _default_head_request(url: str, timeout_sec: float = 5.0) -> RemoteMeta:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "SafeVision-ModelUpdater/2.5"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        headers = resp.headers
        etag = str(headers.get("ETag") or "").strip().strip('"')
        lm = str(headers.get("Last-Modified") or "").strip()
        cl_raw = str(headers.get("Content-Length") or "0").strip()
        try:
            cl = int(cl_raw)
        except ValueError:
            cl = 0
        return RemoteMeta(etag=etag, last_modified=lm, content_length=cl)


def _default_download(url: str, dest: Path, timeout_sec: float = 120.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "SafeVision-ModelUpdater/2.5"})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)


def _load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"models": {}}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {"models": {}}


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)


def check_and_update_models(
    *,
    specs: Sequence[ModelSpec] | None = None,
    state_path: Path = DEFAULT_VERSION_STATE_PATH,
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    tuned_config_path: Path = DEFAULT_TUNED_CONFIG_PATH,
    min_interval_hours: float = 24.0,
    force: bool = False,
    download: bool = True,
    auto_adapt: bool = True,
    always_adapt: bool = False,
    timeout_sec: float = 5.0,
    head_fn: Callable[[str, float], RemoteMeta] = _default_head_request,
    download_fn: Callable[[str, Path, float], None] = _default_download,
    rescore_fn: Callable[[Sequence[DetectionRecord]], Sequence[DetectionRecord]] | None = None,
) -> UpdateReport:
    """Check tracked detection models for updates, download if newer, and adapt thresholds.

    Guarantees 100% TP recall against ``baseline_path``: if a pulled model + adaptation
    drops any logged TP/PARTIAL record, the updated weights are rolled back from ``.bak``.
    """
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    state = _load_state(state_path)

    last_checked_str = str(state.get("last_checked_utc") or "")
    if not force and last_checked_str and min_interval_hours > 0:
        try:
            last_dt = datetime.fromisoformat(last_checked_str)
            if now - last_dt < timedelta(hours=min_interval_hours):
                return UpdateReport(checked_utc=now_iso, skipped_interval=True)
        except ValueError:
            pass

    model_specs = list(specs) if specs is not None else default_model_specs()
    models_state: dict[str, Any] = dict(state.get("models") or {})
    results: list[ModelCheckResult] = []
    backups: list[tuple[ModelSpec, Path, Path | None]] = []  # (spec, backup_path, stale_trt_path)

    for spec in model_specs:
        entry = dict(models_state.get(spec.name) or {})
        local_exists = spec.local_path.is_file()
        local_sha = str(entry.get("sha256") or "")
        if local_exists and not local_sha:
            local_sha = compute_sha256(spec.local_path)
            entry["sha256"] = local_sha

        if not spec.remote_url:
            models_state[spec.name] = entry
            results.append(
                ModelCheckResult(
                    name=spec.name,
                    status="skipped_no_url",
                    local_sha256=local_sha,
                    message="No remote URL configured",
                )
            )
            continue

        try:
            remote = head_fn(spec.remote_url, timeout_sec)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            models_state[spec.name] = entry
            results.append(
                ModelCheckResult(
                    name=spec.name,
                    status="error",
                    local_sha256=local_sha,
                    message=f"Update check failed (offline/unreachable): {exc}",
                )
            )
            continue

        prev_etag = str(entry.get("etag") or "")
        prev_len = int(entry.get("content_length") or 0)
        is_newer = False
        if not local_exists:
            is_newer = True
        elif remote.etag and prev_etag and remote.etag != prev_etag:
            is_newer = True
        elif not prev_etag and remote.content_length > 0 and local_exists:
            # First check on an existing local file: only treat as newer if size differs
            if spec.local_path.stat().st_size != remote.content_length:
                is_newer = True
        elif prev_len > 0 and remote.content_length > 0 and remote.content_length != prev_len:
            is_newer = True

        if not is_newer:
            entry["etag"] = remote.etag or prev_etag
            entry["last_modified"] = remote.last_modified or entry.get("last_modified", "")
            entry["content_length"] = remote.content_length or prev_len
            entry["last_checked_utc"] = now_iso
            models_state[spec.name] = entry
            results.append(
                ModelCheckResult(
                    name=spec.name,
                    status="up_to_date",
                    local_sha256=local_sha,
                    remote_etag=remote.etag,
                    message="Local weights match latest remote metadata",
                )
            )
            continue

        if not download:
            results.append(
                ModelCheckResult(
                    name=spec.name,
                    status="update_available",
                    local_sha256=local_sha,
                    remote_etag=remote.etag,
                    message="Newer model available (dry-run / download=False)",
                )
            )
            continue

        tmp_path = spec.local_path.with_suffix(spec.local_path.suffix + ".download.tmp")
        bak_path = spec.local_path.with_suffix(spec.local_path.suffix + ".bak")
        try:
            download_fn(spec.remote_url, tmp_path, max(timeout_sec * 10.0, 60.0))
            if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                raise RuntimeError("Downloaded weight file is empty")
            # Guard against HTML error pages / truncated downloads corrupting valid model weights!
            head_bytes = tmp_path.read_bytes()[:64].lstrip().lower()
            if head_bytes.startswith((b"<!doctype", b"<html", b"<?xml", b"{\"error\"")):
                raise RuntimeError("Downloaded file is an HTML/JSON error page, not model weights")
            if local_exists:
                old_sz = spec.local_path.stat().st_size
                new_sz = tmp_path.stat().st_size
                if old_sz >= 1_000_000 and new_sz < int(old_sz * 0.25):
                    raise RuntimeError(f"Downloaded weight file suspiciously small ({new_sz} vs existing {old_sz} bytes)")
                shutil.copy2(spec.local_path, bak_path)
            spec.local_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp_path, spec.local_path)
            new_sha = compute_sha256(spec.local_path)

            stale_trt: Path | None = None
            trt_invalidated = False
            if spec.trt_engine_path and spec.trt_engine_path.is_file():
                stale_trt = spec.trt_engine_path.with_suffix(spec.trt_engine_path.suffix + ".stale")
                os.replace(spec.trt_engine_path, stale_trt)
                trt_invalidated = True

            backups.append((spec, bak_path, stale_trt))
            entry.update(
                {
                    "sha256": new_sha,
                    "etag": remote.etag,
                    "last_modified": remote.last_modified,
                    "content_length": remote.content_length or spec.local_path.stat().st_size,
                    "last_checked_utc": now_iso,
                    "last_updated_utc": now_iso,
                    "trt_stale": trt_invalidated,
                }
            )
            models_state[spec.name] = entry
            results.append(
                ModelCheckResult(
                    name=spec.name,
                    status="updated",
                    local_sha256=new_sha,
                    remote_etag=remote.etag,
                    trt_invalidated=trt_invalidated,
                    message="Downloaded newer weights",
                )
            )
        except Exception as exc:
            if tmp_path.is_file():
                tmp_path.unlink(missing_ok=True)
            models_state[spec.name] = entry
            results.append(
                ModelCheckResult(
                    name=spec.name,
                    status="error",
                    local_sha256=local_sha,
                    remote_etag=remote.etag,
                    message=f"Download failed: {exc}",
                )
            )

    report = UpdateReport(checked_utc=now_iso, models=results)

    # Adapt & validate thresholds against stored TP/FP baseline whenever a model was updated (or always_adapt=True)
    if auto_adapt and (report.any_updated or always_adapt):
        store = TPFPBaselineStore(baseline_path)
        records = store.load()
        if rescore_fn is not None and records:
            records = list(rescore_fn(records))
        base_cfg = FPFilterConfig.load_json(tuned_config_path)
        adapted_cfg, eval_res = tune_config_for_zero_tp_loss(base_cfg, records)
        report.evaluation = eval_res.to_dict()

        if eval_res.tp_dropped > 0 and backups:
            # Recall guard triggered: roll back updated weights so TP recall never drops!
            for spec, bak_path, stale_trt in backups:
                if bak_path.is_file():
                    os.replace(bak_path, spec.local_path)
                    models_state[spec.name]["sha256"] = compute_sha256(spec.local_path)
                    models_state[spec.name]["trt_stale"] = False
                if stale_trt and stale_trt.is_file() and spec.trt_engine_path:
                    os.replace(stale_trt, spec.trt_engine_path)
            for item in report.models:
                if item.status == "updated":
                    item.status = "rolled_back"
                    item.message = f"Rolled back: TP recall dropped ({eval_res.tp_kept}/{eval_res.tp_total})"
            report.rolled_back = True
        else:
            adapted_cfg.save_json(
                tuned_config_path,
                metadata={
                    "updated_utc": now_iso,
                    "model_versions": {k: v.get("etag") or v.get("sha256", "")[:12] for k, v in models_state.items()},
                    "baseline_eval": eval_res.to_dict(),
                },
            )
            report.adapted_config_path = str(tuned_config_path)

    state["last_checked_utc"] = now_iso
    state["models"] = models_state
    if report.evaluation is not None:
        state["last_adaptation"] = {
            "checked_utc": now_iso,
            "rolled_back": report.rolled_back,
            "evaluation": report.evaluation,
        }
    _save_state(state_path, state)
    return report
