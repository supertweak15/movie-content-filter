"""Automated GPU Inference, Rendering & Zero-TP-Loss Smoke Test for SafeVision Auto-Updater.

Verifies on a short synthetic 1080p clip (or user-provided sample clip):
  1. CUDA GPU, PyTorch, TensorRT, ONNX Runtime GPU, and PyAV are healthy.
  2. EraX YOLO11m & YOLO26s-NSFW v2 load and run batched GPU inference cleanly.
  3. GPU NV12/CUDA ROI Gaussian blur (apply_approved_gpu_blur) renders a non-trivial mask.
  4. FFmpeg NVENC (h264_nvenc) encodes a valid MP4 verified by PyAV decode.
  5. tp-fp-baseline.json (if present) maintains 100% TP recall (0 TPs dropped).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import torch


def _generate_sample_clip(dest: Path, *, width: int = 1280, height: int = 720, fps: int = 24, seconds: int = 2) -> None:
    n_frames = fps * seconds
    container = av.open(str(dest), mode="w")
    stream = container.add_stream("h264", rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    for i in range(n_frames):
        frame_bgr = np.full((height, width, 3), 24, dtype=np.uint8)
        cx = int(width * 0.35 + i * 6)
        cv2.circle(frame_bgr, (cx % (width - 100) + 50, height // 2), 90, (160, 180, 215), -1)
        cv2.putText(frame_bgr, f"SafeVision Smoke {i:03d}", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (230, 230, 230), 2)
        vf = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def run_smoke_test(
    *,
    models_root: Path,
    config_path: Path,
    baseline_path: Path | None = None,
    sample_clip: Path | None = None,
    min_free_vram_mb: float = 1500.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "ok": False,
        "checks": {},
        "errors": [],
        "elapsed_sec": 0.0,
    }

    try:
        # 1. Runtime & GPU check
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in PyTorch")
        free_b, total_b = torch.cuda.mem_get_info()
        free_mb = free_b / (1024 * 1024)
        report["checks"]["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "free_vram_mb": round(free_mb, 1),
            "total_vram_mb": round(total_b / (1024 * 1024), 1),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
        if free_mb < min_free_vram_mb:
            raise RuntimeError(f"Insufficient free VRAM ({free_mb:.0f} MiB < {min_free_vram_mb:.0f} MiB)")

        import onnxruntime as ort
        import tensorrt as trt

        providers = ort.get_available_providers()
        report["checks"]["runtimes"] = {
            "tensorrt": trt.__version__,
            "onnxruntime": ort.__version__,
            "ort_providers": providers,
            "av": av.__version__,
        }
        if "CUDAExecutionProvider" not in providers and "TensorrtExecutionProvider" not in providers:
            raise RuntimeError(f"ONNX Runtime GPU provider missing: {providers}")

        # 2. Sample clip decode + GPU blur + NVENC render
        from movie_content_filter.v2.gpu_compositor import apply_approved_gpu_blur
        from movie_content_filter.v2.recall_upgrade import _fp16_predict_kwargs

        with tempfile.TemporaryDirectory(prefix="sv_smoke_") as tmpdir:
            tmp_p = Path(tmpdir)
            clip_p = sample_clip if (sample_clip and sample_clip.is_file()) else (tmp_p / "smoke_in.mp4")
            if not clip_p.is_file():
                _generate_sample_clip(clip_p)

            frames: list[np.ndarray] = []
            with av.open(str(clip_p)) as container:
                for vf in container.decode(video=0):
                    frames.append(vf.to_ndarray(format="bgr24"))
                    if len(frames) >= 16:
                        break
            if len(frames) < 4:
                raise RuntimeError(f"Sample clip decoded too few frames: {len(frames)}")

            # 3. Detector GPU inference (prefer TRT engines if present, else .pt)
            from ultralytics import YOLO

            erax_trt = models_root / "trt" / "erax_nsfw_yolo11m_fp16_s512_b32.engine"
            erax_pt = models_root / "erax_nsfw_yolo11m.pt"
            y26_trt = models_root / "trt" / "yolo26s-nsfw_v2_fp16_s640_b32.engine"
            y26_pt = models_root / "v2" / "yolo26s-nsfw_v2.pt"

            det_summary: dict[str, Any] = {}
            fp16_kw = _fp16_predict_kwargs()
            for label, trt_p, pt_p, imgsz in (
                ("erax", erax_trt, erax_pt, 512),
                ("yolo26", y26_trt, y26_pt, 640),
            ):
                use_p = trt_p if trt_p.is_file() else pt_p
                if not use_p.is_file():
                    raise FileNotFoundError(f"Missing {label} weights: {use_p}")
                t_inf = time.perf_counter()
                model = YOLO(str(use_p), task="detect")
                res = model.predict(source=frames[:4], imgsz=imgsz, conf=0.25, device=0, verbose=False, save=False, **fp16_kw)
                det_summary[label] = {
                    "weight": use_p.name,
                    "is_trt": use_p.suffix == ".engine",
                    "frames": len(res),
                    "elapsed_sec": round(time.perf_counter() - t_inf, 3),
                }
                del model
            torch.cuda.empty_cache()
            report["checks"]["detectors"] = det_summary

            # 4. GPU blur compositor + FFmpeg NVENC encode + PyAV verify
            h, w = frames[0].shape[:2]
            mask = np.zeros((h // 4, w // 4), dtype=np.uint8)
            cv2.circle(mask, (w // 8, h // 8), max(8, min(h, w) // 24), 255, -1)
            blurred = [apply_approved_gpu_blur(f, mask, kernel=101, feather=8, dilation=10) for f in frames[:8]]
            if float(np.mean(np.abs(blurred[0].astype(np.float32) - frames[0].astype(np.float32)))) < 0.05:
                raise RuntimeError("GPU blur produced no visible pixel change on masked region")

            out_mp4 = tmp_p / "smoke_out_nvenc.mp4"
            ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"
            cmd = [
                ffmpeg_exe,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                "24",
                "-i",
                "pipe:0",
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
                str(out_mp4),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            for bf in blurred:
                proc.stdin.write(bf.tobytes())
            proc.stdin.close()
            _, stderr_b = proc.communicate(timeout=30)
            if proc.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size == 0:
                raise RuntimeError(f"FFmpeg NVENC smoke render failed (rc={proc.returncode}): {stderr_b.decode('utf-8', 'ignore')}")

            out_frames = 0
            with av.open(str(out_mp4)) as out_c:
                for _ in out_c.decode(video=0):
                    out_frames += 1
            if out_frames != len(blurred):
                raise RuntimeError(f"NVENC output frame count mismatch: got {out_frames}, expected {len(blurred)}")
            report["checks"]["render_nvenc"] = {
                "encoder": "h264_nvenc",
                "frames_verified": out_frames,
                "output_bytes": out_mp4.stat().st_size,
            }

        # 5. Zero-TP-Loss baseline recall gate
        if baseline_path is not None and baseline_path.is_file():
            from movie_content_filter.v2.fp_filter import FPFilterConfig
            from movie_content_filter.v2.tp_fp_store import TPFPBaselineStore, evaluate_config

            cfg = FPFilterConfig.load_json(config_path)
            recs = TPFPBaselineStore(baseline_path).load()
            ev = evaluate_config(cfg, recs)
            report["checks"]["baseline_recall"] = ev.to_dict()
            if ev.tp_dropped > 0:
                raise RuntimeError(f"Zero-TP-loss gate FAILED: dropped {ev.tp_dropped}/{ev.tp_total} TPs ({ev.dropped_tp_ids})")

        report["ok"] = True
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)

    return report


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="SafeVision GPU & Zero-TP-Loss Smoke Test")
    parser.add_argument("--models-root", type=Path, default=repo_root / "models")
    parser.add_argument("--config", type=Path, default=repo_root / "config" / "fp_filter_tuned.json")
    parser.add_argument("--baseline", type=Path, default=repo_root / "reports" / "v2-full-library" / "tp-fp-baseline.json")
    parser.add_argument("--sample-clip", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    res = run_smoke_test(
        models_root=args.models_root,
        config_path=args.config,
        baseline_path=args.baseline,
        sample_clip=args.sample_clip,
    )
    text = json.dumps(res, indent=2)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
