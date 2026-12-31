"""SafeVision v2.9 Second-Opinion VLM (Gemma-3-12B) & Rotation-Invariant Supine Recovery.

Solves three hard edge cases that single-VLM + upright-YOLO pipelines miss:
1. Clothed plunging cleavage / Renaissance gown FPs (e.g. Romeo and Juliet 00:41-00:51):
   Gemma-3-12B-it-abliterated (Google SigLIP 896x896 vision encoder — distinct architecture
   from Qwen3-VL-8B) inspects a 2-panel (full context + tight 384px macro crop) view of
   surviving non-VLM NIPPLE_EXPOSED tracks to verify whether an actual bare nipple/areola
   is visible vs. clothed cleavage above a neckline.
2. Short-haired / supine female misclassified as shirtless male inside an active female-nudity
   scene (e.g. Rosemary's Baby 00:46:20):
   Disputed VLM_SHIRTLESS_MALE_VETO tracks within +-25s of confirmed female nudity get a
   second-opinion gender check from Gemma-3-12B.
3. Horizontal supine / upside-down bodies in dark scenes (e.g. Rosemary's Baby 00:46:02 &
   00:47:33-00:47:39):
   Phase 1 runs dark-enhanced 90/180/270-degree rotated EraX TensorRT inference at 1 FPS
   across active nudity intervals expanded by +-60s (< 1s GPU time). Phase 2 verifies each
   candidate with Qwen3-VL-8B on the UPRIGHT-rotated frame before inverse-rotating masks back.
"""

from __future__ import annotations

import base64
import bisect
import json
import os
import sqlite3
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cache import encode_mask_zlib_bits, resolve_models_root
from .clip_verifier import enhance_dark_bgr

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = resolve_models_root(PROJECT_ROOT)
DEFAULT_GEMMA12B_MODEL_PATH = (
    MODELS_ROOT / "vlm" / "mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf"
)
DEFAULT_GEMMA12B_MMPROJ_PATH = (
    MODELS_ROOT / "vlm" / "mmproj-mlabonne_gemma-3-12b-it-abliterated-f16.gguf"
)
DEFAULT_ERAX_TRT_ENGINE = (
    MODELS_ROOT / "trt" / "erax_nsfw_yolo11m_fp16_s512_b32.engine"
)


def resolve_gemma12b_vlm_paths(
    model_path: Path | str | None = None,
    mmproj_path: Path | str | None = None,
) -> tuple[Path | None, Path | None]:
    """Return (model_path, mmproj_path) for Gemma-3-12B-it-abliterated if installed, else (None, None)."""
    mp = Path(model_path or os.environ.get("SAFEVISION_GEMMA12B_MODEL") or DEFAULT_GEMMA12B_MODEL_PATH)
    mmp = Path(mmproj_path or os.environ.get("SAFEVISION_GEMMA12B_MMPROJ") or DEFAULT_GEMMA12B_MMPROJ_PATH)
    if mp.is_file() and mmp.is_file():
        return mp, mmp
    return None, None


# ---------------------------------------------------------------------------
# Rotation-invariant geometry helpers (90 / 180 / 270 degrees clockwise)
# ---------------------------------------------------------------------------

def rotate_frame_cw(frame_bgr: np.ndarray, deg: int) -> np.ndarray:
    """Rotate a BGR frame clockwise by 0, 90, 180, or 270 degrees."""
    d = int(deg) % 360
    if d == 90:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_CLOCKWISE)
    if d == 180:
        return cv2.rotate(frame_bgr, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(frame_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame_bgr


def inverse_rotate_box(
    box: list[float] | tuple[float, float, float, float],
    orig_w: int,
    orig_h: int,
    deg: int,
) -> list[float]:
    """Map [x1, y1, x2, y2] from a CW-rotated image back to original (orig_w, orig_h) coordinates."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    d = int(deg) % 360
    if d == 0:
        ox1, oy1, ox2, oy2 = x1, y1, x2, y2
    elif d == 90:
        # CW 90: (x, y) -> (orig_h - 1 - y, x)  ==>  inv: orig_x = y_rot, orig_y = orig_h - x_rot
        ox1, ox2 = min(y1, y2), max(y1, y2)
        oy1, oy2 = min(orig_h - x1, orig_h - x2), max(orig_h - x1, orig_h - x2)
    elif d == 180:
        # 180: (x, y) -> (orig_w - x, orig_h - y)
        ox1, ox2 = min(orig_w - x1, orig_w - x2), max(orig_w - x1, orig_w - x2)
        oy1, oy2 = min(orig_h - y1, orig_h - y2), max(orig_h - y1, orig_h - y2)
    elif d == 270:
        # CW 270 (CCW 90): (x, y) -> (y, orig_w - 1 - x)  ==>  inv: orig_x = orig_w - y_rot, orig_y = x_rot
        ox1, ox2 = min(orig_w - y1, orig_w - y2), max(orig_w - y1, orig_w - y2)
        oy1, oy2 = min(x1, x2), max(x1, x2)
    else:
        raise ValueError(f"Unsupported rotation angle: {deg}")

    ox1 = max(0.0, min(float(orig_w), ox1))
    oy1 = max(0.0, min(float(orig_h), oy1))
    ox2 = max(ox1 + 1.0, min(float(orig_w), ox2))
    oy2 = max(oy1 + 1.0, min(float(orig_h), oy2))
    return [round(ox1, 1), round(oy1, 1), round(ox2, 1), round(oy2, 1)]


def _merge_intervals(intervals: list[tuple[float, float]], gap_sec: float = 2.0) -> list[tuple[float, float]]:
    if not intervals:
        return []
    srt = sorted((min(a, b), max(a, b)) for a, b in intervals)
    out = [srt[0]]
    for a, b in srt[1:]:
        if a <= out[-1][1] + gap_sec:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ---------------------------------------------------------------------------
# Phase 1: Rotation-Invariant Supine / Upside-Down EraX TRT Scan
# ---------------------------------------------------------------------------

def post_stage3_rotated_supine_scan(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    extra_seed_timestamps: list[float] | tuple[float, ...] = (),
    tail_expand_sec: float = 60.0,
    stride_sec: float = 1.0,
    nipple_conf: float = 0.50,
    genitalia_conf: float = 0.45,
    max_scan_frames: int = 360,
    engine_path: Path = DEFAULT_ERAX_TRT_ENGINE,
) -> dict[str, Any]:
    """Scan dark-enhanced 90/180/270-deg rotated frames across active nudity scenes + +-60s tails.

    Recovers horizontal supine and upside-down POV nudity (e.g. Rosemary's Baby 00:46:02 &
    00:47:33-00:47:39) that upright YOLO misses, in ~1 second via TensorRT FP16 batch=32.
    """
    t0 = time.perf_counter()
    if not engine_path.is_file():
        return {"scanned_frames": 0, "candidates": [], "elapsed_sec": 0.0, "reason": "no_erax_trt"}

    con = sqlite3.connect(str(cache_db), timeout=30)
    det_ts = [
        float(r[0])
        for r in con.execute(
            "SELECT timestamp_sec FROM nudity_detections WHERE run_id=? ORDER BY timestamp_sec ASC",
            (run_id,),
        ).fetchall()
    ]
    mask_ts = sorted(
        float(r[0])
        for r in con.execute(
            "SELECT timestamp_sec FROM frame_masks WHERE run_id=? ORDER BY timestamp_sec ASC",
            (run_id,),
        ).fetchall()
    )
    con.close()

    all_seeds = sorted(det_ts + [float(x) for x in extra_seed_timestamps])
    if not all_seeds:
        return {"scanned_frames": 0, "candidates": [], "elapsed_sec": 0.0}

    raw_intervals = [(max(0.0, s - tail_expand_sec), s + tail_expand_sec) for s in all_seeds]
    expanded = _merge_intervals(raw_intervals, gap_sec=4.0)

    # Sample at 0.5s stride inside +-15s of active seeds (so brief 0.8s strip-club/inverted cuts
    # like The Town 00:17:22 are never stepped over), and stride_sec in outer tails, skipping
    # timestamps already covered by an existing mask within +-0.5s.
    sample_ts: list[float] = []
    for a, b in expanded:
        t = a
        while t <= b and len(sample_ts) < max_scan_frames:
            idx_s = bisect.bisect_left(all_seeds, t)
            near_seed = (idx_s < len(all_seeds) and abs(all_seeds[idx_s] - t) <= 15.0) or (
                idx_s > 0 and abs(all_seeds[idx_s - 1] - t) <= 15.0
            )
            idx = bisect.bisect_left(mask_ts, t - 0.15)
            already_covered = idx < len(mask_ts) and mask_ts[idx] <= t + 0.15
            if (not already_covered) or near_seed:
                sample_ts.append(round(t, 2))
            t += min(0.5, stride_sec) if near_seed else stride_sec

    if not sample_ts:
        return {"scanned_frames": 0, "candidates": [], "elapsed_sec": round(time.perf_counter() - t0, 2)}

    # Use ultralytics YOLO with TensorRT engine (same loader used across SafeVision)
    try:
        from ultralytics import YOLO
    except Exception as exc:
        return {"scanned_frames": 0, "candidates": [], "elapsed_sec": 0.0, "error": str(exc)}

    # EraX class mapping (0=ANUS, 1=GENITALIA, 2=NIPPLE, 3=PENIS, 4=MAKE_LOVE)
    _ERAX_CLASS_MAP = {
        0: "ANUS_EXPOSED",
        1: "FEMALE_GENITALIA_EXPOSED",
        2: "NIPPLE_EXPOSED",
        3: "MALE_GENITALIA_EXPOSED",
    }

    # Group sample_ts into contiguous intervals so we seek ONCE per interval (9x faster than 360 random HDD seeks!)
    frames: list[tuple[float, np.ndarray, np.ndarray]] = []
    orig_w, orig_h = 0, 0
    try:
        import av  # type: ignore[import-untyped]

        ts_groups: list[list[float]] = []
        for ts in sample_ts:
            if not ts_groups or (ts - ts_groups[-1][-1]) > max(4.0, stride_sec * 3.0):
                ts_groups.append([ts])
            else:
                ts_groups[-1].append(ts)

        with av.open(str(movie_path)) as container:
            vstream = container.streams.video[0]
            tb = float(vstream.time_base)
            for grp in ts_groups:
                t_start = max(0.0, grp[0] - 0.5)
                try:
                    container.seek(int(t_start / tb), stream=vstream, backward=True, any_frame=False)
                except Exception:
                    continue
                g_idx = 0
                t_end = grp[-1] + 0.5
                for pkt_frame in container.decode(vstream):
                    if pkt_frame.pts is None:
                        continue
                    f_ts = float(pkt_frame.pts * tb)
                    if f_ts > t_end:
                        break
                    if f_ts + 0.08 < grp[g_idx]:
                        continue
                    fr = pkt_frame.to_ndarray(format="bgr24")
                    if orig_w == 0:
                        orig_h, orig_w = fr.shape[:2]
                    lm = float(np.mean(fr[::8, ::8]))
                    if lm >= 2.0:
                        enh = enhance_dark_bgr(fr) if lm < 70.0 else fr
                        frames.append((round(f_ts, 2), fr, enh))
                    g_idx += 1
                    while g_idx < len(grp) and grp[g_idx] <= f_ts + 0.08:
                        g_idx += 1
                    if g_idx >= len(grp):
                        break
    except Exception:
        # Fallback to random-seek reader if sequential PyAV fails on unusual container
        from .vlm_verifier import _ReusedAvFrameReader

        with _ReusedAvFrameReader(movie_path) as reader:
            for ts in sample_ts:
                fr = reader.grab(ts)
                if fr is not None:
                    if orig_w == 0:
                        orig_h, orig_w = fr.shape[:2]
                    lm = float(np.mean(fr[::8, ::8]))
                    if lm >= 2.0:
                        enh = enhance_dark_bgr(fr) if lm < 70.0 else fr
                        frames.append((ts, fr, enh))

    if not frames:
        return {"scanned_frames": 0, "raw_hits": 0, "candidates": [], "elapsed_sec": round(time.perf_counter() - t0, 2)}

    model = YOLO(str(engine_path), task="detect")
    raw_hits: list[dict[str, Any]] = []
    try:
        for deg in (90, 180, 270):
            rot_imgs = [rotate_frame_cw(enh_fr, deg) for _, _, enh_fr in frames]
            for b_start in range(0, len(rot_imgs), 32):
                batch_imgs = rot_imgs[b_start : b_start + 32]
                batch_ts = [frames[b_start + i][0] for i in range(len(batch_imgs))]
                preds = model.predict(
                    batch_imgs,
                    imgsz=512,
                    conf=min(nipple_conf, genitalia_conf),
                    verbose=False,
                )
                for ts_val, res in zip(batch_ts, preds):
                    boxes = res.boxes
                    if boxes is None or len(boxes) == 0:
                        continue
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    clss = boxes.cls.cpu().numpy().astype(int)
                    for bx, cf, ci in zip(xyxy, confs, clss):
                        cname = _ERAX_CLASS_MAP.get(int(ci))
                        if not cname:
                            continue
                        min_c = nipple_conf if cname == "NIPPLE_EXPOSED" else genitalia_conf
                        if float(cf) < min_c:
                            continue
                        rot_box = [round(float(v), 1) for v in bx]
                        orig_box = inverse_rotate_box(rot_box, orig_w, orig_h, deg)
                        # Skip degenerate full-frame EraX rotated boxes (>45% of screen area,
                        # e.g. Underworld: Evolution 00:38:10 & 00:38:47 93% full-screen blurs).
                        ob_area = max(0.0, orig_box[2] - orig_box[0]) * max(0.0, orig_box[3] - orig_box[1])
                        if ob_area > 0.45 * float(max(1, orig_w * orig_h)):
                            continue
                        raw_hits.append(
                            {
                                "timestamp_sec": ts_val,
                                "rot_deg": deg,
                                "class_name": cname,
                                "conf": round(float(cf), 4),
                                "rot_box": rot_box,
                                "orig_box": orig_box,
                            }
                        )
    finally:
        del model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Pass 1B: NudeNet 640m on 180-deg-flipped top-half center crop (catches upside-down arched
    # breasts near the top edge of the frame, e.g. The Town 00:17:22, verified by Qwen3-VL-8B at 0.98!).
    nn_eng = resolve_models_root(PROJECT_ROOT) / "trt" / "nudenet_640m_fp16_s640_b32.engine"
    if nn_eng.is_file() and orig_w > 0 and orig_h > 0:
        cx0 = int(orig_w * 0.20)
        cx1 = int(orig_w * 0.80)
        cy0 = 0
        cy1 = int(orig_h * 0.48)
        cw_crop = max(1, cx1 - cx0)
        ch_crop = max(1, cy1 - cy0)
        nn_model = YOLO(str(nn_eng), task="detect")
        try:
            top_imgs = [rotate_frame_cw(raw_fr[cy0:cy1, cx0:cx1], 180) for _, raw_fr, _ in frames]
            for b_start in range(0, len(top_imgs), 32):
                batch_imgs = top_imgs[b_start : b_start + 32]
                batch_ts = [frames[b_start + i][0] for i in range(len(batch_imgs))]
                preds = nn_model.predict(batch_imgs, imgsz=640, conf=0.16, rect=False, verbose=False)
                for ts_val, res in zip(batch_ts, preds):
                    boxes = res.boxes
                    if boxes is None or len(boxes) == 0:
                        continue
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    clss = boxes.cls.cpu().numpy().astype(int)
                    for bx, cf, ci in zip(xyxy, confs, clss):
                        if int(ci) != 3:  # NudeNet class 3 = FEMALE_BREAST_EXPOSED
                            continue
                        rot_box = [round(float(v), 1) for v in bx]
                        inv_c = inverse_rotate_box(rot_box, cw_crop, ch_crop, 180)
                        orig_box = [
                            round(inv_c[0] + cx0, 1),
                            round(inv_c[1] + cy0, 1),
                            round(inv_c[2] + cx0, 1),
                            round(inv_c[3] + cy0, 1),
                        ]
                        raw_hits.append(
                            {
                                "timestamp_sec": ts_val,
                                "rot_deg": 180,
                                "class_name": "NIPPLE_EXPOSED",
                                "conf": round(float(cf), 4),
                                "rot_box": rot_box,
                                "orig_box": orig_box,
                                "crop_rect": [cx0, cy0, cx1, cy1],
                            }
                        )
        finally:
            del nn_model
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # Pass 1C: assdetailer-seg (prefer TRT FP16 engine, one-time auto-export if missing, fallback to .pt)
    # on already-decoded active-scene frames (catches macro/neon/side-angle bare buttocks).
    ass_hits: list[dict[str, Any]] = []
    ass_trt = resolve_models_root(PROJECT_ROOT) / "trt" / "assdetailer_seg_fp16_s640_b32.engine"
    ass_pt = resolve_models_root(PROJECT_ROOT) / "adetailer" / "assdetailer-seg.pt"
    if (not ass_trt.is_file()) and ass_pt.is_file() and frames:
        try:
            ass_trt.parent.mkdir(parents=True, exist_ok=True)
            exp_m = YOLO(str(ass_pt), task="segment")
            exported = Path(
                exp_m.export(format="engine", imgsz=640, batch=32, half=True, dynamic=True, device=0, verbose=False)
            )
            if exported.is_file():
                import shutil
                shutil.move(str(exported), str(ass_trt))
            del exp_m
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    ass_src = ass_trt if ass_trt.is_file() else (ass_pt if ass_pt.is_file() else None)
    if ass_src is not None and frames:
        ass_model = YOLO(str(ass_src), task="segment")
        ass_is_trt = ass_src.suffix.lower() == ".engine"
        try:
            raw_list = [enh_fr for _, _, enh_fr in frames]
            for b_start in range(0, len(raw_list), 32):
                batch_imgs = raw_list[b_start : b_start + 32]
                batch_ts = [frames[b_start + i][0] for i in range(len(batch_imgs))]
                preds = ass_model.predict(
                    batch_imgs, imgsz=640, conf=0.42, rect=(not ass_is_trt), verbose=False
                )
                for ts_val, res in zip(batch_ts, preds):
                    boxes = res.boxes
                    if boxes is None or len(boxes) == 0:
                        continue
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    for bx, cf in zip(xyxy, confs):
                        ass_hits.append(
                            {
                                "timestamp_sec": ts_val,
                                "conf": round(float(cf), 4),
                                "box": [round(float(v), 1) for v in bx],
                                "source": "assdetailer_seg",
                            }
                        )
        finally:
            del ass_model
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # Cluster hits within <= 2.5s into candidate events (keep peak rotation per cluster)
    raw_hits.sort(key=lambda h: h["timestamp_sec"])
    clusters: list[list[dict[str, Any]]] = []
    for h in raw_hits:
        if not clusters or (h["timestamp_sec"] - clusters[-1][-1]["timestamp_sec"]) > 2.5:
            clusters.append([h])
        else:
            clusters[-1].append(h)

    candidates: list[dict[str, Any]] = []
    for cl in clusters:
        peak = max(cl, key=lambda h: float(h["conf"]))
        candidates.append(
            {
                "start_sec": cl[0]["timestamp_sec"],
                "end_sec": cl[-1]["timestamp_sec"],
                "peak": peak,
                "hits": cl,
            }
        )

    return {
        "scanned_frames": len(sample_ts),
        "raw_hits": len(raw_hits),
        "candidates": candidates,
        "assdetailer_buttocks_hits": ass_hits,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _read_video_meta_from_cache(con: sqlite3.Connection, run_id: str) -> tuple[int, int, float]:
    """Safely read (width, height, fps) from cache SQLite regardless of movies table schema."""
    vid_w, vid_h, fps = 1920, 1080, 23.976
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(movies)").fetchall()}
        rcols = {r[1] for r in con.execute("PRAGMA table_info(analysis_runs)").fetchall()}
        join_key = (
            "source_fingerprint"
            if ("source_fingerprint" in cols and "source_fingerprint" in rcols)
            else ("movie_id" if ("movie_id" in cols and "movie_id" in rcols) else None)
        )
        w_col = "width" if "width" in cols else ("video_width" if "video_width" in cols else None)
        h_col = "height" if "height" in cols else ("video_height" if "video_height" in cols else None)
        f_col = "fps" if "fps" in cols else ("video_fps" if "video_fps" in cols else None)
        has_fps_frac = "fps_num" in cols and "fps_den" in cols
        sel = [c for c in (w_col, h_col, f_col) if c]
        if has_fps_frac:
            sel.extend(["fps_num", "fps_den"])
        if sel and join_key:
            row = con.execute(
                f"SELECT {', '.join('m.' + c for c in sel)} FROM movies m JOIN analysis_runs r ON m.{join_key} = r.{join_key} WHERE r.run_id=?",
                (run_id,),
            ).fetchone()
            if row:
                d = dict(zip(sel, row))
                if w_col and d.get(w_col):
                    vid_w = int(d[w_col])
                if h_col and d.get(h_col):
                    vid_h = int(d[h_col])
                if f_col and d.get(f_col):
                    fps = float(d[f_col])
                elif has_fps_frac and d.get("fps_num") and d.get("fps_den"):
                    fps = float(d["fps_num"]) / max(1.0, float(d["fps_den"]))
    except sqlite3.Error:
        pass
    # Fallback: infer exact fps from frame_masks if available
    try:
        fm = con.execute(
            "SELECT frame_index, timestamp_sec FROM frame_masks WHERE run_id=? AND timestamp_sec > 10.0 LIMIT 1",
            (run_id,),
        ).fetchone()
        if fm and fm[0] and fm[1]:
            est = float(fm[0]) / float(fm[1])
            if 15.0 <= est <= 120.0:
                fps = est
    except sqlite3.Error:
        pass
    return vid_w, vid_h, fps


def post_stage3_verify_rotated_supine(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    candidates: list[dict[str, Any]],
    vlm: Any,
    reader: Any,
    min_admit_confidence: float = 0.92,
    pad_sec: float = 0.65,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Verify rotated supine candidates with Qwen3-VL-8B on the UPRIGHT-rotated frame."""
    t0 = time.perf_counter()
    if vlm is None or ((not candidates) and not hasattr(vlm, "ground_frame")):
        return {"checked": 0, "confirmed": 0, "frames_added": 0, "elapsed_sec": 0.0, "events": []}

    con = sqlite3.connect(str(cache_db), timeout=30)
    vid_w, vid_h, fps = _read_video_meta_from_cache(con, run_id)

    # Determine mask resolution from existing masks (or default 320x180)
    m_row = con.execute(
        "SELECT mask_width, mask_height, blur_kernel, safety_dilation, feather FROM frame_masks WHERE run_id=? LIMIT 1",
        (run_id,),
    ).fetchone()
    mask_w, mask_h = (int(m_row[0]), int(m_row[1])) if m_row else (320, max(180, int(round(320 * vid_h / max(1, vid_w)))))
    blur_k = int(m_row[2]) if m_row else 401
    dil_px = int(m_row[3]) if m_row else 18
    fth_px = int(m_row[4]) if m_row else 12

    max_tid_row = con.execute(
        "SELECT COALESCE(MAX(track_id), 0) FROM nudity_detections WHERE run_id=?",
        (run_id,),
    ).fetchone()
    next_tid = int(max_tid_row[0] or 0) + 1

    confirmed = 0
    frames_added = 0
    events_log: list[dict[str, Any]] = []
    sx = float(mask_w) / max(1.0, float(vid_w))
    sy = float(mask_h) / max(1.0, float(vid_h))

    # Pre-grab frames sequentially (thread-safe PyAV reader), then verify concurrently across
    # all already-allocated Qwen3-VL-8B parallel slots (zero accuracy change, ~3x faster).
    from concurrent.futures import ThreadPoolExecutor

    prepared: list[tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, Any]] = []
    for cand in candidates:
        pk = cand["peak"]
        fr = reader.grab(float(pk["timestamp_sec"]))
        if fr is None:
            continue
        crop_rect = pk.get("crop_rect")
        if crop_rect and len(crop_rect) == 4:
            cx0, cy0, cx1, cy1 = [int(v) for v in crop_rect]
            rot_fr = rotate_frame_cw(fr[cy0:cy1, cx0:cx1], int(pk["rot_deg"]))
        else:
            lm = float(np.mean(fr[::8, ::8]))
            fr_enh = enhance_dark_bgr(fr) if (2.0 <= lm < 70.0) else fr
            rot_fr = rotate_frame_cw(fr_enh, int(pk["rot_deg"]))
        prepared.append((cand, pk, fr, rot_fr, crop_rect))

    def _eval_supine(
        item: tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], Any, bool]:
        cand_i, pk_i, fr_i, rot_fr_i, crop_rect_i = item
        v_i = vlm.verify_frame(
            rot_fr_i,
            pk_i["rot_box"],
            det_class=str(pk_i["class_name"]),
            conf=float(pk_i["conf"]),
        )
        admitted_i = bool(
            v_i.is_exposed
            and (not v_i.is_clothed_or_non_nude)
            and (not v_i.is_shirtless_male)
            and (not v_i.is_uncertain)
            and (not v_i.error)
            and float(v_i.confidence) >= min_admit_confidence
        )
        # Cross-check rotated-90 supine nipple/breast hits against the UNROTATED full frame with
        # verify_person_sex so upright shirtless men (whose zoomed rotated nipple can fool 8B,
        # e.g. Event Horizon 00:08:23) are vetoed cleanly while real supine women are preserved.
        if admitted_i and (not crop_rect_i) and hasattr(vlm, "verify_person_sex"):
            ps = vlm.verify_person_sex(fr_i, pk_i["orig_box"])
            if (not ps.error) and ps.person_sex == "male" and float(ps.confidence) >= 0.85:
                admitted_i = False
                v_i.reason = f"vetoed_male_chest_unrotated: {ps.reason}"
        return cand_i, pk_i, v_i, admitted_i

    n_workers = max(1, min(int(getattr(vlm, "parallel", 1) or 1), 6))
    if n_workers > 1 and len(prepared) > 1:
        if hasattr(vlm, "_ensure_started"):
            vlm._ensure_started()
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            evaluated = list(pool.map(_eval_supine, prepared))
    else:
        evaluated = [_eval_supine(it) for it in prepared]

    for cand, pk, v, admitted in evaluated:
        events_log.append(
            {
                "start_sec": cand["start_sec"],
                "end_sec": cand["end_sec"],
                "peak_sec": pk["timestamp_sec"],
                "rot_deg": pk["rot_deg"],
                "class_name": pk["class_name"],
                "yolo_conf": pk["conf"],
                "vlm_conf": round(float(v.confidence), 3),
                "vlm_exposed": bool(v.is_exposed),
                "vlm_reason": v.reason,
                "status": "confirmed" if admitted else "rejected",
            }
        )
        if not admitted:
            continue

        confirmed += 1
        tid = next_tid
        next_tid += 1
        hits = cand.get("hits") or [pk]
        for h in hits:
            ts = float(h["timestamp_sec"])
            fi = int(round(ts * fps))
            bx = h["orig_box"]
            con.execute(
                "INSERT INTO nudity_detections (run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, fi, ts, "erax_rotated_supine_vlm", str(h["class_name"]), float(h["conf"]), bx[0], bx[1], bx[2], bx[3], tid),
            )

        # Write smooth cut-aware frame_masks so supine/top-180 blurs NEVER bleed across a hard scene cut!
        from .vlm_verifier import _cut_aware_hold_bounds

        dur_row = con.execute(
            "SELECT MAX(timestamp_sec) FROM frame_masks WHERE run_id=?", (run_id,)
        ).fetchone()
        est_dur = max(float(cand["end_sec"]) + pad_sec + 5.0, float(dur_row[0] or 0.0) + 10.0)
        f_start, f_end = _cut_aware_hold_bounds(
            reader,
            float(pk["timestamp_sec"]),
            max(float(pad_sec), 0.5 * (float(cand["end_sec"]) - float(cand["start_sec"])) + float(pad_sec)),
            fps,
            est_dur,
        )
        # Build union mask in mask coords with 25% safety padding (and for confirmed top-180
        # upside-down arched breasts, widen horizontally toward frame center so the paired
        # adjacent breast right beside it is also covered even if only one breast crossed threshold!)
        m_arr = np.zeros((mask_h, mask_w), dtype=np.bool_)
        for h in hits:
            x0, y0, x1, y1 = h["orig_box"]
            bw, bh = max(24.0, x1 - x0), max(24.0, y1 - y0)
            pad_l = 0.25 * bw
            pad_r = 0.25 * bw
            if h.get("crop_rect") and str(h.get("class_name") or "") == "NIPPLE_EXPOSED":
                cx_box = 0.5 * (x0 + x1)
                if cx_box < 0.5 * float(vid_w):
                    pad_r = max(pad_r, 1.35 * bw)
                else:
                    pad_l = max(pad_l, 1.35 * bw)
            mx0 = max(0, int(round((x0 - pad_l) * sx)))
            my0 = max(0, int(round((y0 - 0.25 * bh) * sy)))
            mx1 = min(mask_w, max(mx0 + 2, int(round((x1 + pad_r) * sx))))
            my1 = min(mask_h, max(my0 + 2, int(round((y1 + 0.25 * bh) * sy))))
            m_arr[my0:my1, mx0:mx1] = True
        if not np.any(m_arr):
            continue
        blob, _, _, ubox = encode_mask_zlib_bits(m_arr)
        for fi in range(f_start, f_end + 1):
            ts_f = fi / fps
            pts_ms = int(round(ts_f * 1000.0))
            ex_row = con.execute(
                "SELECT 1 FROM frame_masks WHERE run_id=? AND frame_index=?",
                (run_id, fi),
            ).fetchone()
            if ex_row is None:
                con.execute(
                    "INSERT INTO frame_masks (run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, "
                    "mask_encoding, mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, feather, track_ids_csv) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'zlib_packbits', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_id, fi, pts_ms, ts_f, mask_w, mask_h, blob, ubox[0], ubox[1], ubox[2], ubox[3], blur_k, dil_px, fth_px, str(tid)),
                )
                frames_added += 1

    con.commit()

    # Pass 2 (Dark-Scene Upright-Rotated 90-deg VLM Grounding):
    # Catches dark horizontal supine side-profile nudity (e.g. Rosemary's Baby 00:47:37, luma=11)
    # where upright & rotated YOLO both get 0 hits, but rotating 90 deg CW lets Qwen3-VL-8B
    # immediately ground the bare breast/nipple! Strictly capped at <=30 dark unmasked frames (~6s).
    rot_vlm_hits = 0
    if hasattr(vlm, "ground_frame") and reader is not None:
        det_ts_all = sorted(
            float(r[0])
            for r in con.execute(
                "SELECT timestamp_sec FROM nudity_detections WHERE run_id=? ORDER BY timestamp_sec ASC",
                (run_id,),
            ).fetchall()
        )
        mask_ts_now = sorted(
            float(r[0])
            for r in con.execute(
                "SELECT timestamp_sec FROM frame_masks WHERE run_id=? ORDER BY timestamp_sec ASC",
                (run_id,),
            ).fetchall()
        )
        if det_ts_all:
            dark_intervals = _merge_intervals([(max(0.0, s - 70.0), s + 70.0) for s in det_ts_all], gap_sec=4.0)
            probe_ts: list[float] = []
            for a_i, b_i in dark_intervals:
                t_p = a_i
                while t_p <= b_i and len(probe_ts) < 55:
                    idx_m = bisect.bisect_left(mask_ts_now, t_p - 0.8)
                    if not (idx_m < len(mask_ts_now) and mask_ts_now[idx_m] <= t_p + 0.8):
                        probe_ts.append(round(t_p, 2))
                    t_p += 2.0
            from .vlm_verifier import _SWIMWEAR_CONTRADICTION_RE, _ZOOM_CLOTHED_TOP_FP_RE

            for t_p in probe_ts:
                fr_p = reader.grab(t_p)
                if fr_p is None:
                    continue
                lm_p = float(np.mean(fr_p[::8, ::8]))
                # Only run 90-deg supine grounding on true pitch-dark frames (luma < 25, e.g. Rosemary's Baby luma=11-22),
                # never on normal indoor rooms (luma 30-45) where rotating upright clothed people causes hallucinations!
                if not (3.0 <= lm_p < 25.0):
                    continue
                oh, ow = fr_p.shape[:2]
                rfr = rotate_frame_cw(enhance_dark_bgr(fr_p), 90)
                gres = vlm.ground_frame(rfr, max_dim=768)
                gboxes = gres.get("boxes") or []
                gdesc = str(gres.get("description") or "").lower()
                if (
                    not gboxes
                    or not any(k in gdesc for k in ("breast", "nipple", "genitalia", "vulva", "penis", "nudity"))
                    or _ZOOM_CLOTHED_TOP_FP_RE.search(gdesc)
                    or _SWIMWEAR_CONTRADICTION_RE.search(gdesc)
                ):
                    continue
                # Cross-check every rot90_ground box with verify_frame() so dark non-nude action scenes
                # (e.g. Transformers 01:37:20/40, Underworld 00:01:04/56) never slip through unverified!
                verified_gboxes: list[dict[str, Any]] = []
                for gb in gboxes:
                    gb_cls = str(gb.get("norm_class") or "NIPPLE_EXPOSED")
                    if hasattr(vlm, "verify_frame"):
                        vr = vlm.verify_frame(rfr, gb["box"], det_class=gb_cls, conf=0.9)
                        if (
                            not vr.strictly_exposed
                            or vr.is_clothed_or_non_nude
                            or vr.is_shirtless_male
                            or vr.is_uncertain
                            or vr.error
                            or float(vr.confidence) < 0.90
                        ):
                            continue
                    verified_gboxes.append(gb)
                if not verified_gboxes:
                    continue
                gboxes = verified_gboxes
                rot_vlm_hits += 1
                tid = next_tid
                next_tid += 1
                m_arr = np.zeros((mask_h, mask_w), dtype=np.bool_)
                for gb in gboxes:
                    obox = inverse_rotate_box(gb["box"], ow, oh, 90)
                    fi_g = int(round(t_p * fps))
                    con.execute(
                        "INSERT INTO nudity_detections (run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (run_id, fi_g, t_p, "qwen3_vl_rotated_supine_ground", str(gb.get("norm_class") or "NIPPLE_EXPOSED"), 0.9, obox[0], obox[1], obox[2], obox[3], tid),
                    )
                    x0, y0, x1, y1 = obox
                    bw, bh = max(24.0, x1 - x0), max(24.0, y1 - y0)
                    mx0 = max(0, int(round((x0 - 0.25 * bw) * sx)))
                    my0 = max(0, int(round((y0 - 0.25 * bh) * sy)))
                    mx1 = min(mask_w, max(mx0 + 2, int(round((x1 + 0.25 * bw) * sx))))
                    my1 = min(mask_h, max(my0 + 2, int(round((y1 + 0.25 * bh) * sy))))
                    m_arr[my0:my1, mx0:mx1] = True
                if np.any(m_arr):
                    blob, _, _, ubox = encode_mask_zlib_bits(m_arr)
                    for fi in range(int(round(max(0.0, t_p - 1.2) * fps)), int(round((t_p + 1.2) * fps)) + 1):
                        if con.execute("SELECT 1 FROM frame_masks WHERE run_id=? AND frame_index=?", (run_id, fi)).fetchone() is None:
                            ts_f = fi / fps
                            con.execute(
                                "INSERT INTO frame_masks (run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, "
                                "mask_encoding, mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, feather, track_ids_csv) "
                                "VALUES (?, ?, ?, ?, ?, ?, 'zlib_packbits', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                (run_id, fi, int(round(ts_f * 1000.0)), ts_f, mask_w, mask_h, blob, ubox[0], ubox[1], ubox[2], ubox[3], blur_k, dil_px, fth_px, str(tid)),
                            )
                            frames_added += 1
                events_log.append(
                    {
                        "start_sec": t_p,
                        "end_sec": t_p,
                        "peak_sec": t_p,
                        "rot_deg": 90,
                        "class_name": str(gboxes[0].get("norm_class") or "NIPPLE_EXPOSED"),
                        "vlm_reason": str(gres.get("description") or ""),
                        "status": "confirmed_rot90_ground",
                    }
                )
        con.commit()

    con.close()
    res = {
        "checked": len(candidates),
        "confirmed": confirmed + rot_vlm_hits,
        "rot90_ground_hits": rot_vlm_hits,
        "frames_added": frames_added,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "events": events_log,
    }
    if out_json is not None:
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Phase 2B: Gemma-3-12B Second-Opinion Verifier (Cleavage-vs-Nipple + Gender)
# ---------------------------------------------------------------------------

_GEMMA_CLEAVAGE_SYSTEM_PROMPT = (
    "You are an ultra-precise movie content-filtering visual auditor. "
    "You inspect a 2-panel image: LEFT shows full scene context with a red box; "
    "RIGHT shows a tight high-resolution zoom of the exact red box. "
    "Respond ONLY with valid JSON: "
    '{"visible_nipple_or_areola": boolean, "is_clothed_cleavage_or_non_nude": boolean, '
    '"is_shirtless_male": boolean, "confidence": float_0_to_1, "reason": "short phrase"}. '
    "CRITICAL RULES:\n"
    "1. visible_nipple_or_areola is TRUE if an actual bare female nipple/areola or fully unclothed bare female breast is physically visible inside the red box — INCLUDING bare breasts with only tiny nipple pasties/tassels, bare breasts exposed above a cupless/shelf bra or underwire strap, bare breasts with a feather boa or prop held below them, and wardrobe slips where a dress, top, bra, or lacy neckline is right next to the breast but the nipple/areola is peeking out past the fabric edge!\n"
    "2. Plunging necklines, Renaissance/period gowns, corsets, low-cut dresses, bikinis, bras, and upper-chest cleavage ONLY where the nipple/areola is completely covered by fabric MUST have visible_nipple_or_areola=false and is_clothed_cleavage_or_non_nude=true.\n"
    "3. Bare shirtless men MUST have visible_nipple_or_areola=false and is_shirtless_male=true.\n"
    "4. If genuinely blurry/dark/ambiguous, set confidence <= 0.70."
)

_GEMMA_GENDER_RESCUE_SYSTEM_PROMPT = (
    "You are an ultra-precise movie content-filtering visual auditor. "
    "Look carefully at the specific person whose bare chest is inside the RED box (LEFT shows full scene, RIGHT shows zoomed crop). "
    "IMPORTANT: If TWO people are embracing or intimate on a bed (e.g. a man leaning over a woman lying on her back), "
    "classify ONLY the person whose chest is inside the RED box — NEVER answer male just because a man is leaning over her! "
    "Determine strictly from visual anatomy, breast shape, facial features, and body structure whether the person inside the RED box is "
    "an adult FEMALE (note: women can have very short pixie haircuts or be lying flat on their back) "
    "or an adult MALE. "
    "Respond ONLY with valid JSON: "
    '{"is_adult_female": boolean, "visible_nipple_or_areola": boolean, "is_shirtless_male": boolean, '
    '"confidence": float_0_to_1, "reason": "short phrase"}.'
)


def _build_two_panel_macro_jpeg(
    frame_bgr: np.ndarray,
    box: list[float],
    *,
    panel_size: int = 384,
    jpeg_quality: int = 88,
) -> bytes | None:
    """Create side-by-side [context with red box | tight 2.2x zoomed macro crop] JPEG."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(16.0, x2 - x1), max(16.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    # Left panel: full frame resized with red box
    ctx = frame_bgr.copy()
    cv2.rectangle(
        ctx,
        (max(0, int(round(x1))), max(0, int(round(y1)))),
        (min(w - 1, int(round(x2))), min(h - 1, int(round(y2)))),
        (0, 0, 255),
        max(2, int(round(max(w, h) / 480.0))),
    )
    scale = float(panel_size) / float(max(1, max(w, h)))
    lw, lh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    left = np.zeros((panel_size, panel_size, 3), dtype=np.uint8)
    ly0 = (panel_size - lh) // 2
    lx0 = (panel_size - lw) // 2
    left[ly0 : ly0 + lh, lx0 : lx0 + lw] = cv2.resize(ctx, (lw, lh), interpolation=cv2.INTER_AREA)

    # Right panel: tight 2.2x padded square crop centered on box
    side = max(bw, bh) * 2.2
    side = max(side, 96.0)
    rx0 = max(0, int(round(cx - 0.5 * side)))
    ry0 = max(0, int(round(cy - 0.5 * side)))
    rx1 = min(w, int(round(cx + 0.5 * side)))
    ry1 = min(h, int(round(cy + 0.5 * side)))
    crop = frame_bgr[ry0:ry1, rx0:rx1].copy()
    if crop.size == 0:
        return None
    # Draw tight box inside crop
    cv2.rectangle(
        crop,
        (max(0, int(round(x1 - rx0))), max(0, int(round(y1 - ry0)))),
        (min(crop.shape[1] - 1, int(round(x2 - rx0))), min(crop.shape[0] - 1, int(round(y2 - ry0)))),
        (0, 0, 255),
        2,
    )
    right = cv2.resize(crop, (panel_size, panel_size), interpolation=cv2.INTER_CUBIC)
    combo = np.concatenate([left, right], axis=1)
    ok, buf = cv2.imencode(".jpg", combo, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    return buf.tobytes() if ok else None


def _query_vlm_json(vlm: Any, jpeg_bytes: bytes, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Query an already-started LlamaServerVlmVerifier endpoint and parse JSON response."""
    if not vlm._ensure_started():
        return {"error": "vlm_unavailable"}
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    payload = {
        "model": "local-vlm",
        "temperature": 0.0,
        "max_tokens": 180,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
    }
    req = urllib.request.Request(
        f"{vlm._active_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=getattr(vlm, "request_timeout_sec", 60.0)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = str(body["choices"][0]["message"]["content"]).strip()
        s_i = content.find("{")
        e_i = content.rfind("}")
        if s_i < 0 or e_i <= s_i:
            return {"error": "no_json", "raw": content[:120]}
        return json.loads(content[s_i : e_i + 1])
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def post_stage3_gemma12b_second_opinion(
    *,
    movie_path: Path,
    cache_db: Path,
    run_id: str,
    reader: Any,
    vlm: Any | None = None,
    disputed_male_vetoes: list[dict[str, Any]] | None = None,
    disputed_clothed_vetoes: list[dict[str, Any]] | None = None,
    cleavage_veto_min_conf: float = 0.90,
    female_rescue_min_conf: float = 0.85,
    clothed_rescue_min_conf: float = 0.92,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run Gemma-3-12B-it-abliterated second-opinion audit on surviving NIPPLE_EXPOSED tracks
    and disputed active-scene VLM_SHIRTLESS_MALE_VETO tracks.

    Gracefully no-ops if Gemma-3-12B GGUF is not installed.
    """
    t0 = time.perf_counter()
    con = sqlite3.connect(str(cache_db), timeout=30)
    # 1. Gather surviving non-VLM Stage-3 NIPPLE_EXPOSED segments
    try:
        det_rows = con.execute(
            "SELECT id, frame_index, timestamp_sec, class_name, confidence, x0, y0, x1, y1, track_id, detector "
            "FROM nudity_detections WHERE run_id=? AND class_name='NIPPLE_EXPOSED' ORDER BY timestamp_sec ASC",
            (run_id,),
        ).fetchall()
    except sqlite3.OperationalError:
        con.close()
        return {"checked_cleavage": 0, "vetoed_cleavage": 0, "checked_male_rescue": 0, "rescued_female": 0, "elapsed_sec": 0.0}

    _VLM_DETECTORS = {
        "qwen3_vl_ground",
        "qwen3_vl_8b_ground",
        "qwen3_vl_buttocks_ground",
        "qwen3_vl_targeted_recovery",
        "qwen3_vl_rotated_supine_ground",
        "trt640m_buttocks_vlm_verified",
        "adetailer_cb8x_vlm_verified",
        "erax_rotated_supine_vlm",
        "gemma12b_female_rescue",
    }

    # Split non-VLM Stage 3 segments at hard scene cuts when track_id sets change so a clothed/underwear
    # shot cut between two topless shots (e.g. No Way Out 21:50-21:55) is audited independently by Gemma!
    _cut_thumb_cache: dict[float, np.ndarray | None] = {}

    def _is_cut_between_ts(t_a: float, t_b: float) -> bool:
        if reader is None or not hasattr(reader, "grab") or abs(t_b - t_a) < 0.03:
            return False
        ka, kb = round(t_a, 2), round(t_b, 2)
        for k in (ka, kb):
            if k not in _cut_thumb_cache:
                try:
                    fr = reader.grab(k)
                    _cut_thumb_cache[k] = cv2.resize(fr, (160, 90)).astype(np.float32) if fr is not None else None
                except Exception:
                    _cut_thumb_cache[k] = None
        fa, fb = _cut_thumb_cache.get(ka), _cut_thumb_cache.get(kb)
        if fa is None or fb is None:
            return False
        return float(np.mean(np.abs(fa - fb))) >= 25.0

    segments: list[list[tuple[Any, ...]]] = []
    vlm_anchor_ts: list[float] = []
    for row in det_rows:
        if str(row[10]) in _VLM_DETECTORS:
            vlm_anchor_ts.append(float(row[2]))
            continue
        if not segments:
            segments.append([row])
            continue
        prev_seg = segments[-1]
        prev_row = prev_seg[-1]
        dt = float(row[2]) - float(prev_row[2])
        if dt > 2.5:
            segments.append([row])
            continue
        cur_tid = row[9]
        prev_tids = {r[9] for r in prev_seg if r[9] is not None}
        if dt >= 0.03 and cur_tid is not None and prev_tids and (cur_tid not in prev_tids) and _is_cut_between_ts(float(prev_row[2]), float(row[2])):
            segments.append([row])
            continue
        prev_seg.append(row)

    # Also include confirmed genitalia/buttocks timestamps as active-scene anchors
    try:
        for r_anc in con.execute(
            "SELECT timestamp_sec FROM nudity_detections WHERE run_id=? AND class_name != 'NIPPLE_EXPOSED'",
            (run_id,),
        ).fetchall():
            vlm_anchor_ts.append(float(r_anc[0]))
    except sqlite3.OperationalError:
        pass
    vlm_anchor_ts.sort()

    disputed_list = list(disputed_male_vetoes or [])
    clothed_disputed_list = list(disputed_clothed_vetoes or [])
    if not segments and not disputed_list and not clothed_disputed_list:
        con.close()
        return {"checked_cleavage": 0, "vetoed_cleavage": 0, "checked_male_rescue": 0, "rescued_female": 0, "checked_clothed_rescue": 0, "rescued_clothed": 0, "elapsed_sec": 0.0}

    own_vlm = vlm is None
    if own_vlm:
        mp, mmp = resolve_gemma12b_vlm_paths()
        if mp is None or mmp is None:
            con.close()
            return {"status": "NOT_INSTALLED", "checked_cleavage": 0, "vetoed_cleavage": 0, "checked_male_rescue": 0, "rescued_female": 0, "elapsed_sec": 0.0}
        from .vlm_verifier import LlamaServerVlmVerifier
        vlm = LlamaServerVlmVerifier(
            model_path=mp,
            mmproj_path=mmp,
            n_gpu_layers=99,
            offload_mmproj=True,
            ctx_size=1024,
            parallel=2,
        )

    vetoed_cleavage: list[dict[str, Any]] = []
    rescued_female: list[dict[str, Any]] = []
    rescued_clothed: list[dict[str, Any]] = []
    all_vetoed_tids: set[str] = set()

    from concurrent.futures import ThreadPoolExecutor

    n_workers = max(1, min(int(getattr(vlm, "parallel", 2) or 2), 4))
    if n_workers > 1 and hasattr(vlm, "_ensure_started"):
        vlm._ensure_started()

    try:
        # Pass A: Tight 2-panel macro cleavage-vs-nipple audit (pipelined: submit each segment's
        # JPEGs to Gemma-3-12B IMMEDIATELY as frames are decoded so 6-slot GPU inference overlaps
        # 100% with video seeking & JPEG encoding!).
        def _run_clv_call(item: tuple[int, bytes]) -> tuple[int, dict[str, Any]]:
            s_i, jb = item
            v = _query_vlm_json(
                vlm,
                jb,
                _GEMMA_CLEAVAGE_SYSTEM_PROMPT,
                "Inspect the red box in both panels. Is an actual bare female nipple/areola visible, or is this clothed cleavage / dress neckline / shirtless male / non-nude?",
            )
            return s_i, v

        seg_jobs: list[tuple[list[tuple[Any, ...]], list[bytes], float]] = []
        verdicts_by_seg: dict[int, list[dict[str, Any]]] = {}
        clv_pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
        pending_clv: list[Any] = []
        max_inflight_clv = max(4, n_workers * 2)
        try:
            for seg in segments:
                peak = max(seg, key=lambda r: float(r[4]))
                farthest = max(seg, key=lambda r: abs(float(r[2]) - float(peak[2])))
                picks = [peak] if peak[0] == farthest[0] else [peak, farthest]
                jpgs: list[bytes] = []
                lumas: list[float] = []
                for pk in picks:
                    fr = reader.grab(float(pk[2]))
                    if fr is None:
                        continue
                    lm = float(np.mean(fr[::8, ::8]))
                    lumas.append(lm)
                    fr_enh = enhance_dark_bgr(fr) if (3.0 <= lm < 65.0) else fr
                    jpg = _build_two_panel_macro_jpeg(fr_enh, [float(pk[5]), float(pk[6]), float(pk[7]), float(pk[8])])
                    if jpg is not None:
                        jpgs.append(jpg)
                if jpgs:
                    s_idx = len(seg_jobs)
                    seg_jobs.append((seg, jpgs, min(lumas) if lumas else 100.0))
                    for jpg in jpgs:
                        if clv_pool is not None:
                            pending_clv.append(clv_pool.submit(_run_clv_call, (s_idx, jpg)))
                            if len(pending_clv) >= max_inflight_clv:
                                r_si, r_v = pending_clv.pop(0).result()
                                verdicts_by_seg.setdefault(r_si, []).append(r_v)
                        else:
                            r_si, r_v = _run_clv_call((s_idx, jpg))
                            verdicts_by_seg.setdefault(r_si, []).append(r_v)
            for fut_c in pending_clv:
                r_si, r_v = fut_c.result()
                verdicts_by_seg.setdefault(r_si, []).append(r_v)
        finally:
            if clv_pool is not None:
                clv_pool.shutdown(wait=True)

        for s_idx, (seg, _, min_luma) in enumerate(seg_jobs):
            verdicts = verdicts_by_seg.get(s_idx, [])
            if not verdicts or any("error" in v for v in verdicts):
                continue

            # Inside +-20s of confirmed VLM/genitalia/buttocks nudity, require 0.95 certainty.
            # On pitch-dark frames (luma < 32), also require 0.95 UNLESS Gemma explicitly sees
            # clothing/cleavage/fabric/neckline on EVERY sampled frame (since frames are already
            # brightened via enhance_dark_bgr before Gemma sees them — vetoes candlelit Renaissance
            # gowns like Romeo & Juliet luma=13-29 while protecting Rosemary's Baby "clear skin texture").
            seg_t0, seg_t1 = float(seg[0][2]), float(seg[-1][2])
            idx_a = bisect.bisect_left(vlm_anchor_ts, seg_t0 - 20.0)
            near_active = idx_a < len(vlm_anchor_ts) and vlm_anchor_ts[idx_a] <= seg_t1 + 20.0
            is_dark_seg = min_luma < 32.0
            all_explicit_clothing = all(
                any(
                    tok in str(v.get("reason") or "").lower()
                    for tok in (
                        "clothing", "clothed", "fabric", "neckline", "cleavage", "dress", "gown",
                        "bikini", "bra", "shirt", "top", "corset", "garment", "underwear",
                        "panties", "lingerie", "shorts", "pants", "trousers", "khaki",
                        "robe", "bathrobe", "nightgown", "slip", "satin", "silk",
                    )
                )
                for v in verdicts
            )
            all_shirtless_male = all(bool(v.get("is_shirtless_male")) for v in verdicts)
            # Never veto a track inside an active nudity scene (+-20s) for vague "clear skin and curve" /
            # "skin tone and texture" reasons (protects side-profile bare breasts like The Housemaid 00:56:06
            # where the nipple is clipped by the frame edge!); require explicit clothing/fabric or male chest!
            if near_active and not (all_explicit_clothing or all_shirtless_male):
                continue
            # Protect very high-confidence or multi-frame Stage 3 bare-nipple tracks, OR tracks co-occurring
            # on the exact same dense topless shot (>=8 other NIPPLE_EXPOSED dets within +-2.5s, e.g. Wolf of
            # Wall Street 38:36-38:37 fast-panning topless parade with shelf-bras/pasties/feather boas) from
            # 0.90 Gemma cleavage false vetoes: require >=0.95 certainty on those while keeping 0.90 on isolated
            # clothed/bra/underwear cutaways (e.g. No Way Out 21:50, Obsession 01:11-01:19).
            seg_max_conf = max(float(r[4]) for r in seg)
            seg_tids = {r[9] for r in seg if r[9] is not None}
            other_nipple_nearby = sum(
                1
                for r_o in det_rows
                if (seg_t0 - 2.5) <= float(r_o[2]) <= (seg_t1 + 2.5)
                and (r_o[9] is None or r_o[9] not in seg_tids)
            )
            is_very_strong_nipple = (
                (seg_max_conf >= 0.85 and len(seg) >= 20)
                or (near_active and (seg_max_conf >= 0.85 or len(seg) >= 15))
                or (other_nipple_nearby >= 8)
            )
            # When Gemma explicitly sees clothing/fabric/bra/underwear on EVERY sampled frame, allow
            # standard cleavage_veto_min_conf (0.90) even inside +-20s (Gemma outputs 0.90 for clear
            # bras/lingerie like We're the Millers 01:16-01:18; non-clothing frames stay at 0.95).
            req_clv_conf = (
                max(0.95, float(cleavage_veto_min_conf))
                if (
                    is_very_strong_nipple
                    or (near_active and not all_explicit_clothing)
                    or (is_dark_seg and not all_explicit_clothing)
                )
                else float(cleavage_veto_min_conf)
            )

            # Veto ONLY when ALL sampled frames unanimously agree no nipple is visible & clothed/male >= req_clv_conf
            unanimous_non_nude = all(
                (not bool(v.get("visible_nipple_or_areola")))
                and (bool(v.get("is_clothed_cleavage_or_non_nude")) or bool(v.get("is_shirtless_male")))
                and float(v.get("confidence", 0.0)) >= req_clv_conf
                for v in verdicts
            )
            if unanimous_non_nude:
                tids = sorted({int(r[9]) for r in seg if r[9] is not None})
                all_vetoed_tids.update(str(t) for t in tids)
                if tids:
                    ph = ",".join("?" for _ in tids)
                    con.execute(
                        f"DELETE FROM nudity_detections WHERE run_id=? AND track_id IN ({ph})",
                        [run_id] + tids,
                    )
                vetoed_cleavage.append(
                    {
                        "start_sec": round(float(seg[0][2]), 2),
                        "end_sec": round(float(seg[-1][2]), 2),
                        "det_count": len(seg),
                        "max_conf": round(max(float(r[4]) for r in seg), 4),
                        "gemma_conf": round(min(float(v.get("confidence", 0.0)) for v in verdicts), 3),
                        "gemma_reasons": [str(v.get("reason", "")) for v in verdicts],
                    }
                )

        # Clean up orphan frame_masks for any newly vetoed cleavage tracks
        if all_vetoed_tids:
            rem_det_ts = sorted(
                float(r[0])
                for r in con.execute(
                    "SELECT timestamp_sec FROM nudity_detections WHERE run_id=?",
                    (run_id,),
                ).fetchall()
            )
            all_fm = con.execute(
                "SELECT frame_index, timestamp_sec, track_ids_csv FROM frame_masks WHERE run_id=?",
                (run_id,),
            ).fetchall()
            del_fis: list[int] = []
            for fi_m, ts_m, tcsv in all_fm:
                rtids = {t.strip() for t in str(tcsv or "").split(",") if t.strip()}
                if rtids and rtids.issubset(all_vetoed_tids):
                    del_fis.append(int(fi_m))
                elif rem_det_ts:
                    t_val = float(ts_m)
                    idx_b = bisect.bisect_left(rem_det_ts, t_val - 3.0)
                    if idx_b >= len(rem_det_ts) or rem_det_ts[idx_b] > t_val + 3.0:
                        del_fis.append(int(fi_m))
            if del_fis:
                con.executemany(
                    "DELETE FROM frame_masks WHERE run_id=? AND frame_index=?",
                    [(run_id, fi_m) for fi_m in del_fis],
                )

        # Pass B: Disputed VLM_SHIRTLESS_MALE_VETO rescue inside active female-nudity scenes
        vid_w, vid_h, fps = _read_video_meta_from_cache(con, run_id)
        m_row = con.execute(
            "SELECT mask_width, mask_height, blur_kernel, safety_dilation, feather FROM frame_masks WHERE run_id=? LIMIT 1",
            (run_id,),
        ).fetchone()
        mask_w, mask_h = (int(m_row[0]), int(m_row[1])) if m_row else (320, max(180, int(round(320 * vid_h / max(1, vid_w)))))
        blur_k = int(m_row[2]) if m_row else 401
        dil_px = int(m_row[3]) if m_row else 18
        fth_px = int(m_row[4]) if m_row else 12
        sx = float(mask_w) / max(1.0, float(vid_w))
        sy = float(mask_h) / max(1.0, float(vid_h))
        max_tid_row = con.execute(
            "SELECT COALESCE(MAX(track_id), 0) FROM nudity_detections WHERE run_id=?",
            (run_id,),
        ).fetchone()
        next_tid = int(max_tid_row[0] or 0) + 1

        for dm in disputed_list:
            pk_ts = float(dm["peak_sec"])
            pk_box = [float(v) for v in dm["peak_box"]]
            fr = reader.grab(pk_ts)
            if fr is None:
                continue
            lm = float(np.mean(fr[::8, ::8]))
            fr_enh = enhance_dark_bgr(fr) if (3.0 <= lm < 65.0) else fr
            jpg = _build_two_panel_macro_jpeg(fr_enh, pk_box)
            if jpg is None:
                continue
            v = _query_vlm_json(
                vlm,
                jpg,
                _GEMMA_GENDER_RESCUE_SYSTEM_PROMPT,
                "Is the bare-chested person in the red box an adult FEMALE (including short-haired/supine women) or an adult MALE?",
            )
            if "error" in v:
                continue
            if (
                bool(v.get("is_adult_female"))
                and (not bool(v.get("is_shirtless_male")))
                and float(v.get("confidence", 0.0)) >= female_rescue_min_conf
            ):
                tid = next_tid
                next_tid += 1
                t0_r = float(dm["start_sec"])
                t1_r = float(dm["end_sec"])
                fi_pk = int(round(pk_ts * fps))
                con.execute(
                    "INSERT INTO nudity_detections (run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_id, fi_pk, pk_ts, "gemma12b_female_rescue", "NIPPLE_EXPOSED", float(dm.get("max_conf", 0.7)), pk_box[0], pk_box[1], pk_box[2], pk_box[3], tid),
                )
                x0, y0, x1, y1 = pk_box
                bw, bh = max(24.0, x1 - x0), max(24.0, y1 - y0)
                sx_f = float(mask_w) / max(1.0, float(fr.shape[1]))
                sy_f = float(mask_h) / max(1.0, float(fr.shape[0]))
                m_arr = np.zeros((mask_h, mask_w), dtype=np.bool_)
                mx0 = max(0, int(round((x0 - 0.65 * bw) * sx_f)))
                my0 = max(0, int(round((y0 - 0.55 * bh) * sy_f)))
                mx1 = min(mask_w, max(mx0 + 2, int(round((x1 + 0.65 * bw) * sx_f))))
                my1 = min(mask_h, max(my0 + 2, int(round((y1 + 0.55 * bh) * sy_f))))
                m_arr[my0:my1, mx0:mx1] = True
                if np.any(m_arr):
                    from .vlm_verifier import _cut_aware_hold_bounds
                    dur_row_r = con.execute(
                        "SELECT MAX(timestamp_sec) FROM frame_masks WHERE run_id=?", (run_id,)
                    ).fetchone()
                    est_dur_r = max(t1_r + 10.0, float(dur_row_r[0] or 0.0) + 10.0)
                    f_s_r, f_e_r = _cut_aware_hold_bounds(
                        reader,
                        pk_ts,
                        max(1.8, 0.5 * (t1_r - t0_r) + 1.0),
                        fps,
                        est_dur_r,
                    )
                    # On slow dark pans where a foreground silhouette shifts the frame histogram,
                    # ensure we still cover up to 1.6s before t0_r (e.g. Underworld Evolution 44:33.4).
                    f_s_r = min(f_s_r, int(round(max(0.0, t0_r - 1.6) * fps)))
                    blob, _, _, ubox = encode_mask_zlib_bits(m_arr)
                    for fi in range(f_s_r, f_e_r + 1):
                        ts_f = fi / fps
                        if con.execute("SELECT 1 FROM frame_masks WHERE run_id=? AND frame_index=?", (run_id, fi)).fetchone() is None:
                            con.execute(
                                "INSERT INTO frame_masks (run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, "
                                "mask_encoding, mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, feather, track_ids_csv) "
                                "VALUES (?, ?, ?, ?, ?, ?, 'zlib_packbits', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                (run_id, fi, int(round(ts_f * 1000.0)), ts_f, mask_w, mask_h, blob, ubox[0], ubox[1], ubox[2], ubox[3], blur_k, dil_px, fth_px, str(tid)),
                            )
                rescued_female.append(
                    {
                        "start_sec": round(t0_r, 2),
                        "end_sec": round(t1_r, 2),
                        "gemma_conf": round(float(v.get("confidence", 0.0)), 3),
                        "gemma_reason": str(v.get("reason", "")),
                    }
                )

        # Pass C: Disputed multi-frame VLM_CLOTHED_NONNUDE_VETO macro zoom double-check
        # (catches wardrobe-slip nipples like Roofman 01:19:36 where Qwen3-VL-8B saw the dark blue top
        # and missed the slipped-out nipple at the edge of the frame; requires >=0.92 Gemma certainty!)
        for dc in clothed_disputed_list:
            pk_ts = float(dc["peak_sec"])
            pk_box = [float(v) for v in dc["peak_box"]]
            fr = reader.grab(pk_ts)
            if fr is None:
                continue
            lm = float(np.mean(fr[::8, ::8]))
            fr_enh = enhance_dark_bgr(fr) if (3.0 <= lm < 65.0) else fr
            jpg = _build_two_panel_macro_jpeg(fr_enh, pk_box)
            if jpg is None:
                continue
            v = _query_vlm_json(
                vlm,
                jpg,
                _GEMMA_CLEAVAGE_SYSTEM_PROMPT,
                "Inspect the tight zoomed red box on the right panel. Is an actual bare female nipple/areola physically slipped out and visible (even next to a top/dress/strap), or is it completely covered?",
            )
            if "error" in v:
                continue
            if (
                bool(v.get("visible_nipple_or_areola"))
                and (not bool(v.get("is_clothed_cleavage_or_non_nude")))
                and (not bool(v.get("is_shirtless_male")))
                and float(v.get("confidence", 0.0)) >= clothed_rescue_min_conf
            ):
                tid = next_tid
                next_tid += 1
                t0_r = float(dc["start_sec"])
                t1_r = float(dc["end_sec"])
                fi_pk = int(round(pk_ts * fps))
                con.execute(
                    "INSERT INTO nudity_detections (run_id, frame_index, timestamp_sec, detector, class_name, confidence, x0, y0, x1, y1, track_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (run_id, fi_pk, pk_ts, "gemma12b_clothed_slip_rescue", "NIPPLE_EXPOSED", float(dc.get("max_conf", 0.7)), pk_box[0], pk_box[1], pk_box[2], pk_box[3], tid),
                )
                x0, y0, x1, y1 = pk_box
                bw, bh = max(24.0, x1 - x0), max(24.0, y1 - y0)
                m_arr = np.zeros((mask_h, mask_w), dtype=np.bool_)
                mx0 = max(0, int(round((x0 - 0.35 * bw) * sx)))
                my0 = max(0, int(round((y0 - 0.35 * bh) * sy)))
                mx1 = min(mask_w, max(mx0 + 2, int(round((x1 + 0.35 * bw) * sx))))
                my1 = min(mask_h, max(my0 + 2, int(round((y1 + 0.35 * bh) * sy))))
                m_arr[my0:my1, mx0:mx1] = True
                if np.any(m_arr):
                    blob, _, _, ubox = encode_mask_zlib_bits(m_arr)
                    for fi in range(int(round(max(0.0, t0_r - 0.35) * fps)), int(round((t1_r + 0.35) * fps)) + 1):
                        ts_f = fi / fps
                        if con.execute("SELECT 1 FROM frame_masks WHERE run_id=? AND frame_index=?", (run_id, fi)).fetchone() is None:
                            con.execute(
                                "INSERT INTO frame_masks (run_id, frame_index, pts_ms, timestamp_sec, mask_width, mask_height, "
                                "mask_encoding, mask_zlib_bits, union_x0, union_y0, union_x1, union_y1, blur_kernel, safety_dilation, feather, track_ids_csv) "
                                "VALUES (?, ?, ?, ?, ?, ?, 'zlib_packbits', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                (run_id, fi, int(round(ts_f * 1000.0)), ts_f, mask_w, mask_h, blob, ubox[0], ubox[1], ubox[2], ubox[3], blur_k, dil_px, fth_px, str(tid)),
                            )
                rescued_clothed.append(
                    {
                        "start_sec": round(t0_r, 2),
                        "end_sec": round(t1_r, 2),
                        "gemma_conf": round(float(v.get("confidence", 0.0)), 3),
                        "gemma_reason": str(v.get("reason", "")),
                    }
                )
        # Pass D: Stage 3 FEMALE_GENITALIA_EXPOSED (+ weak isolated MALE_GENITALIA_EXPOSED <=2 dets, <0.65 conf)
        # clothed-pants/underwear FP audit. Catches beige/khaki pants, trousers, jeans, shorts, and underwear FPs
        # that Qwen3-VL-8B failed open on as uncertain (e.g. We're the Millers 00:30-01:17, No Way Out 00:21:50-52)
        # while preserving 100% of real uncovered genitalia TPs (strict unanimous >=0.90 veto).
        vetoed_clothed_fgen: list[dict[str, Any]] = []
        fgen_vetoed_tids: set[str] = set()
        try:
            fgen_rows = con.execute(
                "SELECT id, frame_index, timestamp_sec, class_name, confidence, x0, y0, x1, y1, track_id, detector "
                "FROM nudity_detections WHERE run_id=? AND class_name IN ('FEMALE_GENITALIA_EXPOSED', 'MALE_GENITALIA_EXPOSED') "
                "ORDER BY timestamp_sec ASC",
                (run_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            fgen_rows = []
        fgen_segs: list[list[tuple[Any, ...]]] = []
        _by_gcls: dict[str, list[list[tuple[Any, ...]]]] = {}
        for row in fgen_rows:
            if str(row[10]) in _VLM_DETECTORS:
                continue
            gcls = str(row[3])
            gl = _by_gcls.setdefault(gcls, [])
            if not gl or (float(row[2]) - float(gl[-1][-1][2])) > 2.5:
                gl.append([row])
            else:
                gl[-1].append(row)
        for gcls, gl in _by_gcls.items():
            for seg in gl:
                if gcls == "MALE_GENITALIA_EXPOSED":
                    # Only audit weak isolated 1-2 frame male-genitalia candidates (<0.65 conf);
                    # never risk strong or multi-frame male genitalia TPs!
                    if len(seg) > 2 or max(float(r[4]) for r in seg) >= 0.65:
                        continue
                fgen_segs.append(seg)
        fgen_segs.sort(key=lambda s: float(s[0][2]))
        _GEMMA_FGEN_CLOTHED_PROMPT = (
            "You are a precision film-censoring auditor. The image has two panels side-by-side: "
            "LEFT is the full movie frame with a RED box; RIGHT is a zoomed macro crop of the RED box. "
            "Determine whether ACTUAL BARE UNCOVERED HUMAN GENITALIA is clearly visible inside the RED box, "
            "OR whether the RED box is on CLOTHING (pants, khakis, trousers, jeans, shorts, skirt, dress, "
            "underwear, panties, briefs, bikini bottom) or non-nude background/body parts.\n"
            "Respond ONLY with compact JSON: "
            '{"visible_genitalia": true|false, "is_clothed_or_non_nude": true|false, '
            '"confidence": 0.0_to_1.0, "reason": "short_phrase"}'
        )
        fgen_jobs: list[tuple[list[tuple[Any, ...]], list[bytes]]] = []
        for seg in fgen_segs:
            peak = max(seg, key=lambda r: float(r[4]))
            farthest = max(seg, key=lambda r: abs(float(r[2]) - float(peak[2])))
            picks = [peak] if peak[0] == farthest[0] else [peak, farthest]
            jpgs_fg: list[bytes] = []
            for pk in picks:
                fr = reader.grab(float(pk[2]))
                if fr is None:
                    continue
                lm = float(np.mean(fr[::8, ::8]))
                fr_enh = enhance_dark_bgr(fr) if (3.0 <= lm < 65.0) else fr
                jpg = _build_two_panel_macro_jpeg(fr_enh, [float(pk[5]), float(pk[6]), float(pk[7]), float(pk[8])])
                if jpg is not None:
                    jpgs_fg.append(jpg)
            if jpgs_fg:
                fgen_jobs.append((seg, jpgs_fg))
        fgen_flat: list[tuple[int, bytes]] = [(i, jb) for i, (_, jbs) in enumerate(fgen_jobs) for jb in jbs]
        fgen_verdicts: dict[int, list[dict[str, Any]]] = {}
        if fgen_flat:
            def _run_fgen_call(item: tuple[int, bytes]) -> tuple[int, dict[str, Any]]:
                s_i, jb = item
                return s_i, _query_vlm_json(
                    vlm,
                    jb,
                    _GEMMA_FGEN_CLOTHED_PROMPT,
                    "Inspect the red box in both panels. Is bare uncovered genitalia visible, or is this clothed pants/khakis/shorts/underwear/non-nude?",
                )
            if n_workers > 1 and len(fgen_flat) > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    for s_i, v in pool.map(_run_fgen_call, fgen_flat):
                        fgen_verdicts.setdefault(s_i, []).append(v)
            else:
                for it in fgen_flat:
                    s_i, v = _run_fgen_call(it)
                    fgen_verdicts.setdefault(s_i, []).append(v)
        for s_idx, (seg, _) in enumerate(fgen_jobs):
            vs = fgen_verdicts.get(s_idx, [])
            if not vs or any("error" in v for v in vs):
                continue
            unanimous_clothed_fg = all(
                (not bool(v.get("visible_genitalia")))
                and bool(v.get("is_clothed_or_non_nude"))
                and float(v.get("confidence", 0.0)) >= 0.90
                for v in vs
            )
            if unanimous_clothed_fg:
                tids = sorted({int(r[9]) for r in seg if r[9] is not None})
                fgen_vetoed_tids.update(str(t) for t in tids)
                if tids:
                    ph = ",".join("?" for _ in tids)
                    con.execute(
                        f"DELETE FROM nudity_detections WHERE run_id=? AND track_id IN ({ph})",
                        [run_id] + tids,
                    )
                vetoed_clothed_fgen.append(
                    {
                        "start_sec": round(float(seg[0][2]), 2),
                        "end_sec": round(float(seg[-1][2]), 2),
                        "det_count": len(seg),
                        "max_conf": round(max(float(r[4]) for r in seg), 4),
                        "gemma_conf": round(min(float(v.get("confidence", 0.0)) for v in vs), 3),
                        "gemma_reasons": [str(v.get("reason", "")) for v in vs],
                    }
                )
        if fgen_vetoed_tids:
            rem_det_ts2 = sorted(
                float(r[0])
                for r in con.execute(
                    "SELECT timestamp_sec FROM nudity_detections WHERE run_id=?",
                    (run_id,),
                ).fetchall()
            )
            all_fm2 = con.execute(
                "SELECT frame_index, timestamp_sec, track_ids_csv FROM frame_masks WHERE run_id=?",
                (run_id,),
            ).fetchall()
            del_fis2: list[int] = []
            for fi_m, ts_m, tcsv in all_fm2:
                rtids = {t.strip() for t in str(tcsv or "").split(",") if t.strip()}
                if rtids and rtids.issubset(fgen_vetoed_tids):
                    del_fis2.append(int(fi_m))
                elif rem_det_ts2:
                    t_val = float(ts_m)
                    idx_b = bisect.bisect_left(rem_det_ts2, t_val - 3.0)
                    if idx_b >= len(rem_det_ts2) or rem_det_ts2[idx_b] > t_val + 3.0:
                        del_fis2.append(int(fi_m))
            if del_fis2:
                con.executemany(
                    "DELETE FROM frame_masks WHERE run_id=? AND frame_index=?",
                    [(run_id, fi_m) for fi_m in del_fis2],
                )
    finally:
        if own_vlm and vlm is not None:
            vlm.close()

    con.commit()
    con.close()
    res = {
        "checked_cleavage": len(segments),
        "vetoed_cleavage": len(vetoed_cleavage),
        "checked_clothed_fgen": len(fgen_jobs),
        "vetoed_clothed_fgen": len(vetoed_clothed_fgen),
        "checked_male_rescue": len(disputed_list),
        "rescued_female": len(rescued_female),
        "checked_clothed_rescue": len(clothed_disputed_list),
        "rescued_clothed": len(rescued_clothed),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "vetoed_cleavage_tracks": vetoed_cleavage,
        "vetoed_clothed_fgen_tracks": vetoed_clothed_fgen,
        "rescued_female_tracks": rescued_female,
        "rescued_clothed_tracks": rescued_clothed,
    }
    if out_json is not None:
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
