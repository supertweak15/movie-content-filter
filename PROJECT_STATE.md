# SafeVision Project State (v2.9 Production — Full Library RUNNING)

**Updated:** 2026-12-22 | **Prod:** `release/portable-v2.3` (pushed to `origin`) | **Tests:** `tests/v2` `78/78` passing

## 1. Mandatory Policy & Hardware Constraints
- **MANDATORY LEDGER GATE (EVERY CODE CHANGE):** After **ANY** code/config edit, **ALWAYS** verify against `E:\movie-content-filter\reports\v2-full-library\tp-fp-baseline.json` (`99 TP + 13 PARTIAL = 112` protected positives + `31/31` *Eyes Wide Shut* TPs) and confirm zero confirmed TPs are removed or vetoed.
- **Hardware & Model Rules:** `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**, 2-process VRAM isolation (`v29_post_stage3_worker.py`). Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9):** `Whisper large-v3-turbo`, RTX 5070 FP16 TRT `b16` engines (`erax_nsfw_yolo11m_fp16_s512_b16.engine`, `yolo26s-nsfw_v2_fp16_s640_b16.engine`), `nudenet_640m_fp16_s640_b32.engine`, `R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine`, Hybrid `Qwen3-VL-4B` (`R_CB8x` pre-screen) + `Qwen3-VL-8B` (Buttocks Verify, Grounding, `R_CB8x`, 2-pass VLM Prune, `Zoom8B`).
- **Live Batch Status:** **RUNNING** (`full_library_runner.py` daemon on `release/portable-v2.3`). `1,418 ALREADY_DEPLOYED` untouched. Note: 9 previously Phase-2-failed movies (`#409, #418, #435, #449, #457, #471, #484, #485, #488`) skipped `Zoom8B` due to incomplete cache reuse (fixed in `full_library_runner.py`).

## 2. Landed Fixes (`78/78` tests, `0` TP loss)
1. **Incomplete Cache Reuse Fix (`full_library_runner.py`):** `_find_reusable_cache` now rejects any cache where `v29_phase1_state.json` exists without `v29_phase2_state.json` so Phase 2 (`Zoom8B` / VLM Prune) can never be skipped.
2. **Macro Close-Up Breast Safety Net & Lookalike Guards (`0c0e21f`, `7c4e04c`, `cf5f5dc`):** 1 FPS outside-window `640m` (`classes=[3]`) seeds `Zoom8B` (`-10..+12s`); adds `low-cut/cropped/crop/halter/tube top` + `ear/earlobe/fingers/thumb/knuckles` guards; `_run_phase2` smoke test (`78/78`).
3. **Dense SAM 2.1 + NVOF Buttocks, Exact PIL OpenCLIP, Swimwear & VLM Prune (`43e8fea`, `195d361`):** Densified 3-frame `640m` SAM buttocks, exact PIL BICUBIC + 512-entry memo cache, bikini rejection, `near_strong` `max_conf<0.62` clothed bypass.
4. **Plex Auto-Title (`[Censored and Blurred]` / `[Censored]`), Scrollable Dashboard & Speedups (`cd644cb`, `567c4e7`, `cca5787`).**

## 3. Feedback Logs & Ledger (`E:\movie-content-filter\reports\`)
- `tp-fp-baseline.json` (`660` records: `112` protected positives, `526` FP, `22` optional).
- `the-devils-advocate-v29-feedback.md`, `12-years-a-slave-v29-feedback.md`, `21-jump-street-v29-feedback.md`, `wolf-of-wall-street-v29-feedback.md`, `do-the-right-thing-v29-feedback.md`, `event-horizon-v29-feedback.md`.
