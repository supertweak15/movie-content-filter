# SafeVision v2.7.2 Project State

**Updated:** 2026-12-15 | **Base:** v2.7.1 (`release/portable-v2.3`) + verified perf optimizations (local)

## 1. Policy & Active Weights
- **Priority:** **100% coverage of every confirmed positive** (`config/fp_filter_tuned.json`, `--skip-model-update`); never sacrifice recall for FPs or speed.
- **Weights:** `models/640m.onnx`, `models/erax_nsfw_yolo11m.pt`, `models/v2/yolo26s-nsfw_v2.pt`, FP16 TRT engines in `models/trt/`.
- **v2.7.1 Coverage Preserved:** `51/51` protected positives (`-81.8%` FPs); *Eyes Wide Shut* (`movie_03767b11a5c4`) `10/10` prior `TRUE` + `11/11` `missed_blurs` (`00:14:04`, `01:19:44/51`, `01:21:11` verified `7/7`).

## 2. v2.7.1 Bottleneck Profile (*Eyes Wide Shut*: `52.39m` qual + `43.33m` render = `95.72m`)
- **Render (`43.33m`):** Smart segment-copy completed, then threw `ValidationFailedError` at `t=212.13s` because FFmpeg collapsed a repeated benign DTS warning into `"Last message repeated 1 times"`, forcing a 228,768-frame single-threaded `bgr24` full-NVENC fallback (`87.99 fps`).
- **Stage 3 Qual (`50.51m` of `52.39m`, avg GPU `39%`):** `tiled_recall` `15.68m` (DarkRaw EraX + 640m tiles + CPU CLAHE), `sam_keyframes` `11.06m` (`14,095` boxes on `9,010` unique frames = `1.56x`), `erax_dense` `8.06m` (1080p CPU CLAHE+gamma Pass 2), `mask_propagation` `4.13m` (per-call `np.meshgrid` + structuring element), `optical_flow` `3.86m`, `fp_filter_3layer` `3.07m`, `sqlite_write` `0.05m`.

## 3. Applied Recall-Preserving Speedups
- **`library_deployer.py`:** Splice verifier uses `-loglevel repeat+error` (fixes false fallback); full-NVENC fallback upgraded to 3-thread pipelined decode/blur/encode + `memoryview`. **Measured *Eyes Wide Shut* render: `43.33m -> 11.99m` (`3.61x`, `-31.34m`, `SMART_SEGMENT_COPY_NVENC` 75.2% copy).**
- **`full_movie_qualifier.py`:**
  - EraX Pass 2 resizes to native `512px` before CLAHE+gamma (`3.04x` faster Pass 2, `~4.0m` saved).
  - Grouped-by-frame SAM 2.1 FP32 (`1` encoder pass/frame, `min_IoU=1.0000`, `1.56x`, `~4.0m` saved) + pre-SAM `torch.cuda.empty_cache()` to prevent 12 GB VRAM spillover.
  - Overlapped CPU cut detector with Hardware NVOF (`100%` bit-exact, `~0.5-1.0m` saved).
- **`erax_production_renderer.py` + `full_movie_qualifier.py`:** Precomputed float32 flow remap tables, cached `(5,5)` kernel & previous mask geometry, 4-thread track propagation (**`2.31x` faster, `bit_exact=True`**, `~2.3m` saved).
- **`recall_upgrade.py`:** Overlapped 8-thread `enhance_dark_bgr` with GPU `ff_640m` + `dark_raw_multiscale`, cached per-frame luma, skipped pitch-black (`luma < 3.0`) dark-raw frames (`~1.3m` saved).
- **Projected Total (*Eyes Wide Shut*):** `95.72m -> ~52m` (**`~44m` saved/movie**; `~14.5h` saved per 20-movie batch).

## 4. Verification & Next Step
- **Unit tests (`tests/v2/`):** `59/59` passing (`3.47s`); *Eyes Wide Shut* critical windows (`00:14:04`, `01:19:44/51`, `01:21:11`) `7/7` covered; Smart Segment-Copy render verified end-to-end (`11.99m`).
- **Next:** Commit & push v2.7.2 perf fixes, then restore nudity-filtered movies in `D:\Movies` from originals/backups and launch batch reprocessing (`--skip-model-update`).
