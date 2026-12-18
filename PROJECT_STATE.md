# SafeVision Project State (v2.9 Production)

**Updated:** 2026-12-18 | **Prod:** `release/portable-v2.3` (pushed to GitHub) | **Tests:** `tests/v2` `65/65` passing

## 1. Policy & Hardware Constraints
- **Priority:** `87/87` baseline TPs (`tp-fp-baseline.json`), `31/31` *Eyes Wide Shut* TPs, `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**. Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9 Prod):** Native RTX 5070 FP16 TRT `b16` engines (`erax_nsfw_yolo11m_fp16_s512_b16.engine`, `yolo26s-nsfw_v2_fp16_s640_b16.engine` — saves `2.35 GiB` VRAM, Stage 3 peak `5.8–6.8 GiB`, zero WDDM paging), `nudenet_640m_fp16_s640_b32.engine`, `R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine`, `Qwen3-VL-8B-Instruct-abliterated-v2.{Q4_K_M,mmproj-Q8_0}.gguf` (`--parallel 4`, `ctx=1536/slot`, `8.5 GiB`).
- **2-Process VRAM Isolation + Live Dashboard Relay:** `full_library_runner.py` launches `v29_post_stage3_worker.py` (`--phase 1` -> exit -> `--phase 2` -> exit) via `Popen` and relays live `status.json` + `v29_worker_progress.json` every 2.5s to `dashboard-telemetry.json`.
- **Live Batch Status:** **ACTIVE** — `Run-SafeVision2-FullLibrary.ps1 -SkipKometa` resumed cleanly from `Basic Instinct` (`American Pie 2` deployed).

## 2. v2.9 Speed & Accuracy Upgrades Shipped
- **Stage 1–3 (`2.5×` faster on *American Pie 2*: `71.5 → 28.4 min`; *Basic Instinct*: `20.3 min`):** Native `b16` TRT engines (eliminated WDDM paging), weak-hit corroboration (`2+` in `2.5s`) + `±10s/6s` merge in Stage 2, 12 FPS `erax_dense` + 12 FPS `yolo26_scan`, `TILED_STRIDE=12` + skip tiled recall on bright (`luma>=72`) zero-hit chunks, SAM `±65%` box clamp, Layer-1 `same_torso_male_pec` guard.
- **Post-Stage-3 & Phase 2 (`Basic Instinct` `538s` / `9.0 min`):** Threaded sequential OpenCV `Buttocks TRT` + `R_CB8x` (exact frame alignment, `06:03`, `06:04`, `01:13:06`, `01:13:11`, `03:22`, `22:11`, `22:19`, `36:58`, `0/3` FPs), `Zoom8B` reads post-prune `frame_masks` (skips already-masked frames, integer-second ticks), and post-Phase-2 `frame_masks` synced to `Blur Timestamps.txt`.
- **Hard-Cinema Dataset:** `reports/hard-cinema-dataset/basic_instinct_002737_female_gen.png` seeded for future custom fine-tuning.
