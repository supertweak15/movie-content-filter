# SafeVision Project State (v2.9 Production)

**Updated:** 2026-12-18 | **Prod:** `release/portable-v2.3` (pushed to GitHub) | **Tests:** `tests/v2` `65/65` passing

## 1. Policy & Hardware Constraints
- **Priority:** `87/87` baseline TPs (`tp-fp-baseline.json`), `31/31` *Eyes Wide Shut* TPs, `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**. Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9 Prod):** `Whisper large-v3-turbo` (`3.8×` faster: `73s` vs `280s`), Native RTX 5070 FP16 TRT `b16` engines (`erax_nsfw_yolo11m_fp16_s512_b16.engine`, `yolo26s-nsfw_v2_fp16_s640_b16.engine` — Stage 3 peak `5.8–6.8 GiB`, zero WDDM paging), `nudenet_640m_fp16_s640_b32.engine`, `R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine`, Hybrid `Qwen3-VL-4B` (`--parallel 6` for Buttocks Verify & Prune) + `Qwen3-VL-8B` (`--parallel 4` for Grounding, `R_CB8x` & `Zoom8B`).
- **2-Process VRAM Isolation + Live Dashboard Relay:** `full_library_runner.py` launches `v29_post_stage3_worker.py` via `Popen` and relays live `status.json` + `v29_worker_progress.json` every 2.5s to `dashboard-telemetry.json`.
- **Live Batch Status:** **ACTIVE** — `Run-SafeVision2-FullLibrary.ps1 -SkipKometa` resumed cleanly from `Bronson` (`American Pie 2`, `Basic Instinct`, `Blue Valentine` deployed).

## 2. v2.9 Wave 3+4 Speed & Accuracy Verified (*Basic Instinct* 2h 08m HEVC)
- **Stage 1+2 (`1.7 min`, down from `4.7 min`):** Overlapped `Whisper large-v3-turbo` (`73.5s`) + 2 FPS Discovery (`100.4s`).
- **Stage 3 (`12.2 min`, down from `~36 min`):** `b16` TRT engines, 12 FPS EraX + 12 FPS YOLO26, `TILED_STRIDE=12` (skip already-detected `>=0.45` frames, 1 FPS bright frames, skip bright zero-hit chunks), SAM `±65%` box clamp, Layer-1 `same_torso_male_pec` guard.
- **Single-Pass NVDEC `Buttocks + R_CB8x` + Hybrid Phase 2:** NV12 pipe (`2×` less bandwidth) + GPU BT.709 NV12→BGR (`0.15ms/f`), `Qwen3-VL-4B` (`--parallel 6`) fast pre-screen on `R_CB8x` (`reject >=0.90`, escalates exposed/uncertain to `8B`) + `Buttocks Verify` + `VLM Prune`, and `8B` (`--parallel 4`) for Grounding, escalated `R_CB8x`, and `Zoom8B`.
