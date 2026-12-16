# SafeVision v2.7.2 Project State

**Updated:** 2026-12-16 | **Branch:** `release/portable-v2.3` (`dc8afc1` pushed; local zero-TP-loss FP fixes applied & verified)

## 1. Policy & Active Weights
- **Priority:** **100% coverage of every confirmed positive** (`config/fp_filter_tuned.json`, `--skip-model-update` / `SAFEVISION_AUTO_UPDATE_MODELS=0`).
- **Weights:** `models/640m.onnx`, `models/erax_nsfw_yolo11m.pt`, `models/v2/yolo26s-nsfw_v2.pt`, FP16 TRT engines in `models/trt/`.
- **Baseline (`tp-fp-baseline.json`, `470` probed records):** **`61/61` protected positives (100.0% kept)** (`57` TP + `4` PARTIAL, incl. *21JS* `#45` + *Mulholland Drive* `#91–#96, #118–#120`), **`312/405` FPs dropped (`77.0%`)** (`33` prior + `10` *1883* + `142` *21JS* + `136` *Mulholland Drive* + `84` *Allied*), `4` OPTIONAL; `tests/v2/` **`59/59` passing**.

## 2. Active v2.7.2 Pipeline (`4fbd30f` + Local Zero-TP-Loss FP Fixes)
- **Performance speedups (`4fbd30f`):** Smart-copy splice `-loglevel repeat+error` (`3.61x` render), 3-thread NVENC fallback, `512px` EraX Pass 2 (`3.04x`), grouped SAM 2.1 FP32 (`1.56x`, `min_IoU=1.0000`) + pre-SAM VRAM flush, precomputed flow remap + 4-thread propagation (`2.31x`, `bit_exact=True`), overlapped `enhance_dark_bgr` + NVOF cut-detector overlap.
- **Zero-TP-loss FP fixes (`fp_filter.py`, `config/fp_filter_tuned.json` — local, uncommitted):**
  - Fixed `yolo26_tiled` misclassification in `rf_erax_strong` / `rf_erax_dual` (`_is_y26_var` checks `startswith("yolo26")`).
  - Kept conservative tight-crop OpenCLIP clothed veto (`>=0.75`, `f<0.15`) active when `len(rf_erax_strong) >= 4` (still bypassing wide-crop for adjacent clothed partners like *Eyes Wide Shut* `00:14:04`).
  - Required `>=2` frames (or `>=0.75` or CLIP female confirm) for `yolo26`-only `NIPPLE_EXPOSED` in `5b`.
  - Tuned `zero_fullframe_clip_female_rescue=0.90` (protects *21JS* `#45` `tight_f=0.924`) and `covered_breast_veto_erax_max=0.05` / `640m_max=0.05` (`0/52` TP loss, `-7` additional FPs).

## 3. Active Full-Library Batch (Untouched)
- **Daemon:** PID `20112` running `python -u -m movie_content_filter.v2.full_library_runner` (`SAFEVISION_AUTO_UPDATE_MODELS=0`, original Kometa routing: `171` `BOTH` + `80` `BLUR_ONLY` + `759` `PROFANITY_ONLY` queued).
- **14 completed v2.7.2 movies:** All 11 needing profanity received lossless `-c:v copy` audio muting; *Eyes Wide Shut* deployed (`ALREADY_DEPLOYED`).

## 4. Next Step
- Commit & push the verified zero-TP-loss FP fixes (`fp_filter.py`, `config/fp_filter_tuned.json`, `PROJECT_STATE.md`); optionally restart the daemon at a movie boundary so subsequent movies use the tightened FP rules.
