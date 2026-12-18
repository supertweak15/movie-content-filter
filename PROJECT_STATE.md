# SafeVision Project State (v2.8 Production / v2.9 Dev)

**Updated:** 2026-12-17 | **Prod:** `release/portable-v2.3` (`9118318`) | **Dev Worktree:** `.worktrees/v29-dev` (`feat/v2.9-genitalia-vlm2pass`)

## 1. Policy & Hardware Constraints
- **Priority:** `87/87` baseline TPs (`tp-fp-baseline.json`), `31/31` *Eyes Wide Shut* TPs, `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**. Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9):** `models/vlm/Qwen3-VL-8B-Instruct-abliterated-v2.{Q4_K_M,mmproj-Q8_0}.gguf` (`--parallel 2`), `models/adetailer/R_CockAndBallYolo8x_v1.pt` (PyTorch FP16 `@1280`, `batch=1`), `models/trt/nudenet_640m_fp16_s640_b32.engine` (full + left/right tiles, `<=30` batch).
- **VRAM Guard (12 GB RTX 5070):** **2-process isolation verified on full movie** — Phase 1 peaked at **`11,479 MiB`** → dropped to **`1,200 MiB`** on exit; Phase 2 (`Qwen3-VL-8B --parallel 2` + `NVENC`) peaked at **`8,257 MiB`** (**zero RAM spill**).
- **Live Batch Status:** Paused cleanly (`0` runners active; `6` v2.8 movies completed). Do not merge `v29-dev` yet; awaiting user visual inspection of updated `basic.instinct.v29_2proc.mkv`.

## 2. v2.9 Full-Movie *Basic Instinct* Re-Render (Complete — `8/8` Visual Targets Blurred)
- **Output:** `E:\movie-content-filter\reports\basic_instinct_full_v29_2proc\basic.instinct.v29_2proc.mkv` (`2.105 GB`, `2,260,407,342` bytes) | `tests/v2`: `48/48` passing.
- **Target Verification:**
  - **8/8 TPs BLURRED:** `00:03:22` (`25f`), `00:03:24` (`24f`), `00:03:47` (`16f`), `00:03:49` (`16f`), **`00:06:03` (`25f`)**, **`00:06:04` pan (`25f`)**, **`00:22:11` doorway buttocks (`25f`)**, `00:22:19` (`25f`).
  - **Post-Stage-3 VLM:** `Buttocks=12/19` (`+557f`), `ButtocksGround=21` (`+81f`), `R_CB8x=3/195` (`+295f`, `0` FPs), `Zoom8B=103` (`+1,051f`), `VLM Prune=42/67` tracks vetoed.
  - **Known FPs:** `00:19:08` blazer (`0f`), `00:22:13` suit (`0f` at `1333.0s`), `00:22:15` (`16f` remaining).
- **Blurs, Mutes & Timing (`52.20 min` total):** **`55` blur segs / `7,767` metadata blurred frames** (`9,924` rendered), **`31` Whisper profanity mutes**, `SMART_SEGMENT_COPY_NVENC` (`293.5s`). Stage 1–3 `1,511.0s`, Tiled Buttocks TRT `205.5s`, `R_CB8x b1` `492.5s`, `Qwen3-VL-8B` total `629.4s` (`Zoom8B` `329.4s`).
- **Hard-Cinema Dataset:** `reports/hard-cinema-dataset/basic_instinct_002737_female_gen.png` logged for future custom fine-tuning (`00:27:37`).
