"""Local llama.cpp (llama-server CUDA + GGUF Q4_K_M) Vision-Language Model FP Gate.

Runs Qwen2.5-VL-3B-Instruct (or Qwen3-VL-4B-Instruct) in an isolated ``llama-server``
subprocess over localhost HTTP so there are zero PyTorch/CUDA dependency conflicts and
VRAM (~2.6 GiB) can be reclaimed cleanly before SAM 2.1 runs.

Design invariants:
  - 100% local (binds strictly to 127.0.0.1).
  - Strictly fail-open: if the binary/weights are missing, the server times out, or
    confidence is below ``min_veto_confidence``, the gate NEVER vetoes a detection.
  - Invoked ONLY on ambiguous surviving tracks (never on every frame and never on
    high-confidence dual-detector consensus tracks).
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LLAMA_SERVER_EXE = PROJECT_ROOT / "tools" / "llama-cpp" / "llama-server.exe"
DEFAULT_VLM_MODEL_PATH = PROJECT_ROOT / "models" / "vlm" / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
DEFAULT_VLM_MMPROJ_PATH = PROJECT_ROOT / "models" / "vlm" / "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"

_SYSTEM_PROMPT = (
    "You are an independent visual classifier inspecting a movie frame. "
    "The image has two panels side by side: LEFT is the full scene with a RED box; "
    "RIGHT is a zoomed crop of the RED box with a GREEN outline. "
    "Classify ONLY what is actually visible inside the RED/GREEN box into ONE of these exact categories:\n"
    '- "exposed_female_breast": bare uncovered human female breast or female nipple is visible\n'
    '- "exposed_genitalia": bare uncovered human genitalia or anus is visible\n'
    '- "shirtless_male": a shirtless man showing a bare male chest/pectorals (no female nudity)\n'
    '- "clothed_or_non_nude": clothed person (shirt, bra, bikini, dress), face, hands, arms, belly, background, or object with no bare nudity\n'
    '- "uncertain": too dark, blurry, or ambiguous to be sure\n'
    "Respond ONLY with compact JSON: "
    '{"category": "...", "confidence": 0.0_to_1.0, "reason": "short_phrase"}'
)

_USER_PROMPT_TEMPLATE = (
    "Look closely at the region inside the RED box (left) and GREEN outline (right). "
    "Classify it into one exact category and return JSON only."
)

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


@dataclass(frozen=True)
class VlmFrameVerdict:
    """Structured per-frame verdict from the local VLM."""

    exposed_female_breast: bool
    exposed_genitalia: bool
    is_shirtless_male: bool
    is_clothed_or_non_nude: bool
    confidence: float
    reason: str = ""
    raw_text: str = ""
    elapsed_ms: float = 0.0
    error: str = ""

    @property
    def is_exposed(self) -> bool:
        return bool(self.exposed_female_breast or self.exposed_genitalia)

    def supports_veto(self, min_confidence: float = 0.85) -> bool:
        if self.error or self.is_exposed:
            return False
        if not (self.is_shirtless_male or self.is_clothed_or_non_nude):
            return False
        return float(self.confidence) >= float(min_confidence)


@dataclass(frozen=True)
class VlmTrackDecision:
    """Aggregated track-level decision across 1-3 sampled keyframes."""

    vetoed: bool
    reason: str
    frame_verdicts: tuple[VlmFrameVerdict, ...]
    elapsed_ms: float = 0.0


def build_vlm_composite_jpeg(
    frame_bgr: np.ndarray,
    box: Sequence[float],
    *,
    panel_size: int = 336,
    jpeg_quality: int = 85,
) -> bytes:
    """Render a side-by-side (context + zoomed crop) JPEG for VLM spatial reasoning."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    ix1, iy1 = max(0, min(w - 1, int(round(x1)))), max(0, min(h - 1, int(round(y1))))
    ix2, iy2 = max(ix1 + 1, min(w, int(round(x2)))), max(iy1 + 1, min(h, int(round(y2))))

    # Left panel: wide scene/person context with red box
    left = frame_bgr.copy()
    thick = max(2, int(round(min(h, w) / 240.0)))
    cv2.rectangle(left, (ix1, iy1), (ix2, iy2), (0, 0, 255), thick)

    # Letterbox left panel into panel_size x panel_size
    left_panel = _letterbox_bgr(left, panel_size, panel_size)

    # Right panel: padded crop (1.8x around box, upward bias to show head/torso context)
    bw = max(48.0, x2 - x1)
    bh = max(48.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    cx1 = max(0, int(round(cx - bw * 1.45)))
    cx2 = min(w, int(round(cx + bw * 1.45)))
    cy1 = max(0, int(round(cy - bh * 2.0)))
    cy2 = min(h, int(round(cy + bh * 1.2)))
    crop = frame_bgr[cy1:cy2, cx1:cx2].copy() if (cx2 - cx1 >= 32 and cy2 - cy1 >= 32) else frame_bgr.copy()
    # Draw subtle green box inside crop showing exact detection bounds
    rx1, ry1 = max(0, ix1 - cx1), max(0, iy1 - cy1)
    rx2, ry2 = min(crop.shape[1] - 1, ix2 - cx1), min(crop.shape[0] - 1, iy2 - cy1)
    if rx2 > rx1 and ry2 > ry1:
        cv2.rectangle(crop, (rx1, ry1), (rx2, ry2), (0, 220, 0), max(2, thick - 1))
    right_panel = _letterbox_bgr(crop, panel_size, panel_size)

    composite = np.concatenate([left_panel, right_panel], axis=1)
    ok, buf = cv2.imencode(".jpg", composite, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to encode VLM composite JPEG")
    return buf.tobytes()


def _letterbox_bgr(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(target_w / max(1, w), target_h / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def parse_vlm_json_response(text: str, elapsed_ms: float = 0.0) -> VlmFrameVerdict:
    """Parse structured JSON from VLM output; fail-open on any parse error."""
    raw = str(text or "").strip()
    m = _JSON_BLOCK_RE.search(raw)
    if not m:
        return VlmFrameVerdict(
            exposed_female_breast=True,
            exposed_genitalia=False,
            is_shirtless_male=False,
            is_clothed_or_non_nude=False,
            confidence=0.0,
            raw_text=raw,
            elapsed_ms=elapsed_ms,
            error="No JSON object in VLM response",
        )
    try:
        data = json.loads(m.group(0))
        cat = str(data.get("category") or "").strip().lower()
        if cat:
            exposed_fb = cat in ("exposed_female_breast", "uncertain")
            exposed_gen = cat == "exposed_genitalia"
            shirtless_m = cat == "shirtless_male"
            clothed = cat == "clothed_or_non_nude"
        else:
            exposed_fb = bool(data.get("exposed_female_breast", False))
            exposed_gen = bool(data.get("exposed_genitalia", False))
            shirtless_m = bool(data.get("is_shirtless_male", False))
            clothed = bool(data.get("is_clothed_or_non_nude", False))
        return VlmFrameVerdict(
            exposed_female_breast=exposed_fb,
            exposed_genitalia=exposed_gen,
            is_shirtless_male=shirtless_m,
            is_clothed_or_non_nude=clothed,
            confidence=max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
            reason=str(data.get("reason", ""))[:120],
            raw_text=raw,
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:
        return VlmFrameVerdict(
            exposed_female_breast=True,
            exposed_genitalia=False,
            is_shirtless_male=False,
            is_clothed_or_non_nude=False,
            confidence=0.0,
            raw_text=raw,
            elapsed_ms=elapsed_ms,
            error=f"JSON parse error: {exc}",
        )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LlamaServerVlmVerifier:
    """Lazy-started local ``llama-server`` vision verifier with automatic VRAM cleanup."""

    def __init__(
        self,
        *,
        server_exe: Path | str | None = None,
        model_path: Path | str | None = None,
        mmproj_path: Path | str | None = None,
        base_url: str | None = None,
        n_gpu_layers: int = 0,
        ctx_size: int = 768,
        startup_timeout_sec: float = 45.0,
        request_timeout_sec: float = 20.0,
    ) -> None:
        self.server_exe = Path(
            server_exe or os.environ.get("SAFEVISION_LLAMA_SERVER") or DEFAULT_LLAMA_SERVER_EXE
        )
        self.model_path = Path(
            model_path or os.environ.get("SAFEVISION_VLM_MODEL") or DEFAULT_VLM_MODEL_PATH
        )
        self.mmproj_path = Path(
            mmproj_path or os.environ.get("SAFEVISION_VLM_MMPROJ") or DEFAULT_VLM_MMPROJ_PATH
        )
        self._external_base_url = (base_url or os.environ.get("SAFEVISION_VLM_URL") or "").strip().rstrip("/")
        self.n_gpu_layers = int(n_gpu_layers)
        self.ctx_size = int(ctx_size)
        self.startup_timeout_sec = float(startup_timeout_sec)
        self.request_timeout_sec = float(request_timeout_sec)
        self._proc: subprocess.Popen[bytes] | None = None
        self._active_url: str = self._external_base_url
        self._startup_failed: bool = False
        atexit.register(self.close)

    def is_available(self) -> bool:
        if self._external_base_url:
            return True
        return self.server_exe.is_file() and self.model_path.is_file() and self.mmproj_path.is_file()

    def _wait_ready(self, url: str, timeout_sec: float) -> bool:
        deadline = time.perf_counter() + timeout_sec
        health_url = f"{url}/health"
        while time.perf_counter() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
            time.sleep(0.25)
        return False

    def _ensure_started(self) -> bool:
        if self._external_base_url:
            self._active_url = self._external_base_url
            return True
        if self._proc is not None and self._proc.poll() is None:
            return True
        if self._startup_failed or not self.is_available():
            return False

        port = _find_free_port()
        url = f"http://127.0.0.1:{port}"
        cmd = [
            str(self.server_exe),
            "--model",
            str(self.model_path),
            "--mmproj",
            str(self.mmproj_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--n-gpu-layers",
            str(self.n_gpu_layers),
            *(["--device", "none"] if self.n_gpu_layers == 0 else ["--no-mmproj-offload"]),
            "--ctx-size",
            str(self.ctx_size),
            "--batch-size",
            "512",
            "--ubatch-size",
            "512",
            "--parallel",
            "1",
            "--flash-attn",
            "on",
            "--log-disable",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            self._startup_failed = True
            return False

        if not self._wait_ready(url, self.startup_timeout_sec):
            self.close()
            self._startup_failed = True
            return False
        self._active_url = url
        return True

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def __enter__(self) -> "LlamaServerVlmVerifier":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def verify_frame(
        self,
        frame_bgr: np.ndarray,
        box: Sequence[float],
        *,
        det_class: str = "NIPPLE_EXPOSED",
        conf: float = 0.5,
    ) -> VlmFrameVerdict:
        t0 = time.perf_counter()
        if not self._ensure_started():
            return VlmFrameVerdict(
                exposed_female_breast=True,
                exposed_genitalia=False,
                is_shirtless_male=False,
                is_clothed_or_non_nude=False,
                confidence=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                error="llama-server unavailable",
            )

        jpg = build_vlm_composite_jpeg(frame_bgr, box)
        b64 = base64.b64encode(jpg).decode("ascii")
        payload = {
            "model": "local-vlm",
            "temperature": 0.0,
            "max_tokens": 96,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {
                            "type": "text",
                            "text": _USER_PROMPT_TEMPLATE,
                        },
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            f"{self._active_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = str(body["choices"][0]["message"]["content"])
            return parse_vlm_json_response(content, elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        except Exception as exc:
            return VlmFrameVerdict(
                exposed_female_breast=True,
                exposed_genitalia=False,
                is_shirtless_male=False,
                is_clothed_or_non_nude=False,
                confidence=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"VLM request error: {exc}",
            )

    def verify_track(
        self,
        samples: Sequence[tuple[np.ndarray, Sequence[float], float]],
        *,
        det_class: str = "NIPPLE_EXPOSED",
        min_veto_confidence: float = 0.85,
    ) -> VlmTrackDecision:
        """Verify 1-3 keyframes of an ambiguous track. Strictly fail-open (zero-TP-loss bias)."""
        if not samples:
            return VlmTrackDecision(vetoed=False, reason="NO_SAMPLES", frame_verdicts=())
        verdicts: list[VlmFrameVerdict] = []
        total_ms = 0.0
        for frame_bgr, box, conf in samples:
            v = self.verify_frame(frame_bgr, box, det_class=det_class, conf=conf)
            verdicts.append(v)
            total_ms += v.elapsed_ms
            # Any single frame saying exposed -> immediately keep (zero-TP-loss guard)
            if v.is_exposed or v.error:
                return VlmTrackDecision(
                    vetoed=False,
                    reason="VLM_CONFIRMED_OR_FAILOPEN",
                    frame_verdicts=tuple(verdicts),
                    elapsed_ms=total_ms,
                )

        veto_votes = sum(1 for v in verdicts if v.supports_veto(min_veto_confidence))
        if veto_votes == len(verdicts) and veto_votes > 0:
            male_votes = sum(1 for v in verdicts if v.is_shirtless_male)
            reason = "VLM_SHIRTLESS_MALE_VETO" if male_votes > 0 else "VLM_CLOTHED_NONNUDE_VETO"
            return VlmTrackDecision(
                vetoed=True,
                reason=reason,
                frame_verdicts=tuple(verdicts),
                elapsed_ms=total_ms,
            )
        return VlmTrackDecision(
            vetoed=False,
            reason="VLM_BELOW_VETO_CONF",
            frame_verdicts=tuple(verdicts),
            elapsed_ms=total_ms,
        )
