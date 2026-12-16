# SafeVision v2.7.1 Project State

**Updated:** 2026-12-15 | **Git Status:** v2.7.1 pushed to GitHub (`release/portable-v2.3`)

## 1. Policy & Active Weights
- **Priority:** **100% coverage of every confirmed positive** — never sacrifice a confirmed positive to suppress FPs.
- **Active weights:** `models/640m.onnx` (NudeNet 640m), `models/erax_nsfw_yolo11m.pt` (EraX YOLO11m), `models/v2/yolo26s-nsfw_v2.pt` (YOLO26s NSFW v2), plus FP16 TensorRT engines in `models/trt/`.
- **Auto-update:** 24h HTTP `HEAD` check on `safevision run` (`--skip-model-update` / `SAFEVISION_AUTO_UPDATE_MODELS=0`) or `safevision check-models`; atomic backup + zero-TP-loss adaptation + rollback on TP loss.

## 2. Active v2.7.1 Pipeline (Committed & Pushed)
- **Tuned config (`config/fp_filter_tuned.json`):** `recall_first_mode=true`, `single_frame_high_conf_override=0.42`, `recall_first_erax_min_conf=0.24` (`2+` frames), `recall_first_yolo26_min_conf=0.48` (`1+` frame), `recall_first_male_veto_defer_erax_conf=0.24`, `recall_first_yolo26_genitalia_min_conf=0.40` (`1+` frame), `covered_breast_veto_erax_max=0.0`, `covered_breast_veto_640m_max=0.0`.
- **Stage 3 Dark-Scene Raw Multi-Scale EraX (`src/movie_content_filter/v2/recall_upgrade.py`):** Luma-gated (`stride=8`, `3x2` at `luma < 70.0`, `4x3` at `luma < 55.0`) raw un-CLAHE'd EraX pass + local neighbor-frame ROI refinement (`fi ± 1, fi ± 3`); RTX 5070 TRT `497.0 tiles/sec`.
- **Chunk Boundary & Layer-3 Recall-First Fixes (`full_movie_qualifier.py`, `fp_filter.py`):**
  - `_build_stage2_chunks` (`merge_gap_sec=3.0`, `overlap_sec=2.0`) carries 2s overlap across interior chunk splits (`C079`/`C080` at `4871.5s`).
  - Protected multi-frame EraX tracks (`0` or weak `<0.35` 640m male votes) from `640M_UNDER_FACE_MALE_VETO` / `640M_MALE_BREAST_VETO`, bypassed `640M_BELLY_EXPOSED_VETO` for strong EraX (`>=0.45`) / YOLO26 genitalia (`>=0.40`), and allowed strong (`>=0.48`, `>=2f`) or persistent (`>=4f`, `0` 640m male votes) EraX tracks to override noisy YOLO26+CLIP male/wide-clothed vetoes.
- **Downstream SAM/NVOF (`erax_production_renderer.py`):** Tightened zero-IoU linking (`max_center_dist=110px`) + guaranteed SAM keyframe seed rasterization.

## 3. Verification
- **Baseline (`reports/v2-full-library/tp-fp-baseline.json`):** **`51/51` protected positives (100.0%)**, **`6/33` FPs (−81.8%)**.
- **Unit tests (`tests/v2/`):** **`59/59` passing**.
- **v2.7.1 *Eyes Wide Shut* (`movie_03767b11a5c4`):** `10/10` prior `TRUE` events + `11/11` `missed_blurs` covered (`00:14:04`, `01:21:11` verified in rendered output); only `00:13:01 (B)` foreshortened groin remains a raw 0-hit model limit.

## 4. Next Step
1. Restore nudity-filtered movies in `D:\Movies` from originals/backups and run v2.7.1 batch reprocessing.
