# SafeVision Project State (v2.9 Production)

**Updated:** 2026-12-18 | **Prod:** `release/portable-v2.3` (`ffcb8a5`, pushed to GitHub) | **Dev Worktree:** `.worktrees/v29-dev` (merged)

## 1. Policy & Hardware Constraints
- **Priority:** `87/87` baseline TPs (`tp-fp-baseline.json`), `31/31` *Eyes Wide Shut* TPs, `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**. Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9 Prod):** `models/vlm/Qwen3-VL-8B-Instruct-abliterated-v2.{Q4_K_M,mmproj-Q8_0}.gguf` (`--parallel 4`, `ctx=1536/slot`, `8,537 MiB`, `319 ms/f`), `models/trt/R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine` (`2.17×` faster, `13.40 ms/f`, `100%` TP parity), `models/trt/nudenet_640m_fp16_s640_b32.engine` (full + left/right tiles, sequential OpenCV, `<=30` batch).
- **2-Process VRAM Isolation (12 GB RTX 5070):** Wired into `full_library_runner.py` via `v29_post_stage3_worker.py` (`--phase 1` -> exit -> `--phase 2` -> exit). Verified full-movie peaks: Phase 1 `11,479 MiB` → `1,200 MiB` on exit; Phase 2 `8,257 MiB` (**zero RAM spill**).
- **Live Batch Status:** **ACTIVE** — `Run-SafeVision2-FullLibrary.ps1 -SkipKometa` launched cleanly (`reports/v2-full-library/v29-batch-launch.log`). All **8 previously processed/active v2.8 movies** (`American Pie 2`, `Basic Instinct`, `Blue Valentine`, `Bronson`, `Dallas Buyers Club`, `Ex Machina`, `Flight`, `Gone Girl`) restored from untouched `E:\Original unblurred movies\` backups, stale caches cleared, and queued at **`priority=1`** ahead of the remaining `598` queued movies + `429` TV episodes.

## 2. v2.9 Production Verification (`tests/v2` `64/64` Passing on `release/portable-v2.3`)
- **Features Promoted:** Overlapped Stage 1 Whisper + Stage 2 2fps Discovery (`-80s/movie`), static-frame skip with hit carry-forward + `luma<95` CLAHE + `nudenet_stride=12` in `stage3_tiled_recall`, unioned SAM + `+25%` padded nipple masks, sequential-OpenCV tiled `BUTTOCKS` TRT + `512px` VLM bare-female-buttocks blur (confirmed-only `ButtocksGround`), `R_CockAndBallYolo8x` `b4` FP16 TRT (`2.17×`) + static skip + same-shot pan tracking, `VLM Prune` **before** `Zoom8B`, and full `--parallel 4` concurrency across all 5 VLM passes.
- **Verified *Basic Instinct* Full Movie:** `reports/basic_instinct_full_v29_2proc/basic.instinct.v29_2proc.mkv` (`2.105 GB`, `52.20 min`, `8/8` visual targets blurred, `3/195` `R_CB8x` genitalia hits with `0` FPs, `31` mutes).
- **Hard-Cinema Dataset:** `reports/hard-cinema-dataset/basic_instinct_002737_female_gen.png` seeded for future custom fine-tuning (24 off-the-shelf models tested; none cleanly separate `<60px` shadowed under-dress flashes from crossed-leg dresses).
