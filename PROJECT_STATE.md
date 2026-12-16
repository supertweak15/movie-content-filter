# SafeVision v2.7.4 Project State

**Updated:** 2026-12-16 | **Branch:** `release/portable-v2.3` (v2.7.4 locked-in FP/recall fixes + v2.7.2 perf `4fbd30f`)

## 1. Policy & Active Weights
- **Priority:** **100% coverage of every confirmed positive** (`config/fp_filter_tuned.json`, `--skip-model-update` / `SAFEVISION_AUTO_UPDATE_MODELS=0`).
- **Weights:** `models/640m.onnx`, `models/erax_nsfw_yolo11m.pt`, `models/v2/yolo26s-nsfw_v2.pt`, FP16 TRT engines in `models/trt/`.
- **Probed Baseline (`tp-fp-baseline.json`, `559` records):** `87` protected positives (`83` TP + `4` PARTIAL across 12YS, 300, AP2, BI, 21JS `#45`, Mulholland `#91–#96, #118–#120`, EWS `#11–13,16,18,54–57,59,61–62,64–73,76,85–92`), `450` FPs, `22` OPTIONAL/SHEER; `tests/v2/` **`59/59` passing**.

## 2. Locked-In v2.7.4 Pipeline (`4fbd30f` Perf + `553ee49` + v2.7.4 Fixes)
- **Performance (`4fbd30f`):** Smart-copy splice `-loglevel repeat+error` (`3.61x` render), 3-thread NVENC fallback, `512px` EraX Pass 2 (`3.04x`), grouped SAM 2.1 FP32 (`1.56x`, `min_IoU=1.0000`) + pre-SAM VRAM flush, precomputed flow remap + 4-thread propagation (`2.31x`, `bit_exact=True`), overlapped `enhance_dark_bgr` + NVOF cut-detector overlap.
- **FP & Recall fixes (`fp_filter.py`, `config/fp_filter_tuned.json`):**
  - **Morgue recall fix:** Layer-1b `ARMPITS_COVERED`/`ARMPITS_EXPOSED` no longer vetoes `NIPPLE_EXPOSED` when `IoU < 0.45` (recovers *Eyes Wide Shut* `02:08:22–28` & `02:08:35–38` where `y26=0.865, erax=0.385`).
  - **Double-extreme male veto:** Vetoes `NIPPLE_EXPOSED` whenever OpenCLIP `tight_m >= 0.995 & tight_f <= 0.005 & wide_m >= 0.995 & wide_f <= 0.005` regardless of `max_conf` (`0/87` TP impact; kills EWS `#34,35,42,52` + dozens of shirtless male FPs).
  - **YOLO26 & clothed tightening:** Fixed `yolo26_tiled` misclassification in `rf_erax_strong`/`rf_erax_dual`; required `>=2` frames for `yolo26`-only & `rf_y26_clip_fem` (unless `>=0.75`); tight-crop clothed veto (`0.75/0.15`) active on `>=4f` EraX tracks; `covered_breast_veto=0.05/0.05`; `zero_fullframe_clip_female_rescue=0.90`.

## 3. Active Full-Library Batch (`v2.7.4`, Original Kometa Routing)
- **Daemon:** Running `python -u -m movie_content_filter.v2.full_library_runner` (`SAFEVISION_AUTO_UPDATE_MODELS=0`), logging to `reports/v2-full-library/v274-full-library-batch.log` and `reports/v2-full-library/dashboard-telemetry.json`.
- **Dashboard:** Shows only post-v2.7.3+ movies (14 prior v2.7.2 movies restored to `D:\Movies` and queued at Priority 2 `BOTH`).

## 4. Next Step
- Let the v2.7.4 full-library batch run unattended and monitor via `safevision dashboard` / `dashboard-telemetry.json`.
