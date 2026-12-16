# SafeVision v2.7.2 Project State

**Updated:** 2026-12-16 | **Branch:** `release/portable-v2.3` (v2.7.2 perf `4fbd30f` intact + restored full Kometa routing)

## 1. Policy & Active Weights
- **Priority:** **100% coverage of every confirmed positive** (`config/fp_filter_tuned.json`, `--skip-model-update` / `SAFEVISION_AUTO_UPDATE_MODELS=0`).
- **Weights:** `models/640m.onnx`, `models/erax_nsfw_yolo11m.pt`, `models/v2/yolo26s-nsfw_v2.pt`, FP16 TRT engines in `models/trt/`.
- **Coverage & Tests:** `51/51` protected positives (`-81.8%` FPs); *Eyes Wide Shut* (`movie_03767b11a5c4`) deployed as `Eyes.Wide.Shut.1999.1080p.BluRay.x264.YIFY_v27_1_blurred.mp4` (`ALREADY_DEPLOYED`); `tests/v2/` **`59/59` passing**.

## 2. Active v2.7.2 Pipeline (`4fbd30f` Preserved)
- **Performance speedups (`4fbd30f`):** Smart-copy splice `-loglevel repeat+error` (`3.61x` render on *Eyes Wide Shut*), 3-thread NVENC fallback, `512px` EraX Pass 2 (`3.04x`), grouped-by-frame SAM 2.1 FP32 (`1.56x`, `min_IoU=1.0000`) + pre-SAM VRAM flush, precomputed flow remap tables + 4-thread propagation (`2.31x`, `bit_exact=True`), overlapped `enhance_dark_bgr` + NVOF cut-detector overlap.
- **Full-library runner (`full_library_runner.py`):** Restored original Kometa/library routing (`BOTH` / `BLUR_ONLY` / `PROFANITY_ONLY` / `SKIP`); kept `_v*_blurred` automatic skip in `_CENSORED_STEM_RE` and `.env` `SAFEVISION_PLEX_TOKEN` auto-load.

## 3. Restored Movies & Active Full-Library Batch
- **14 completed v2.7.2 movies:** 3 needed `0` profanity mutes (`12 Years a Slave`, `300`, `Airplane!`); all 11 with profanity (`1883: The Road West`, `21 Jump Street`, `8 Mile`, `A Clockwork Orange`, `A History of Violence`, `Adaptation.`, `Ali G Indahouse`, `Ali G: Who Iz I?`, `Allied`, `American Pie 2`, `Mulholland Drive`) received validated lossless `-c:v copy` profanity audio muting using their cached `profanity_events` (zero blur work lost, SQLite caches updated).
- **Remaining 8 restored movies (`priority=1`, `BOTH`):** Stale v2.2 caches archived (`.v22.bak.sqlite`); queued for fresh v2.7.2 `BOTH` (*American Gangster*, *American History X*, *Basic Instinct*, *Bronson*, *Dallas Buyers Club*, *Ex Machina*, *Flight*, *Gone Girl*).
- **Active daemon:** PID `20112` running `python -u -m movie_content_filter.v2.full_library_runner` (`SAFEVISION_AUTO_UPDATE_MODELS=0`), currently on *American Gangster* (`BOTH` Stage 1/5, `errs=0`).
- **Queued breakdown (`1,010` total):** `171` **`BOTH`** movies (`8` P1 restored + `163` remaining), `80` **`BLUR_ONLY`** (`.CLEAN` movies), `759` **`PROFANITY_ONLY`** (`330` movies + `429` TV episodes); `1,419` `ALREADY_DEPLOYED`, `2,021` `SKIPPED`, `16` `BLOCKED`, `1` `FAILED`.
- **Logs & telemetry:** `reports/v2-full-library/dashboard-telemetry.json`, `reports/v2-full-library/v272-full-library-batch.log`, `reports/v2-full-library/deployment-journal.jsonl`.

## 4. Next Step
- Monitor live progress via `safevision status` / `safevision dashboard` (`dashboard-telemetry.json`) as the remaining 8 P1 `BOTH` movies and full library complete.
