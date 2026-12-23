# SafeVision Project State (v2.9 Production — Full Library RUNNING)

**Updated:** 2026-12-22 | **Prod:** `release/portable-v2.3` (pushed to `origin`) | **Tests:** `tests/v2` `77/77` passing

## 1. Mandatory Policy & Hardware Constraints
- **MANDATORY LEDGER GATE (EVERY CODE CHANGE):** After **ANY** code/config edit, **ALWAYS** verify against `E:\movie-content-filter\reports\v2-full-library\tp-fp-baseline.json` (`96 TP + 11 PARTIAL = 107` protected positives + `31/31` *Eyes Wide Shut* TPs) and confirm zero confirmed TPs are removed or vetoed.
- **Hardware & Model Rules:** `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**, 2-process VRAM isolation (`v29_post_stage3_worker.py`). Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9):** `Whisper large-v3-turbo`, RTX 5070 FP16 TRT `b16` engines (`erax_nsfw_yolo11m_fp16_s512_b16.engine`, `yolo26s-nsfw_v2_fp16_s640_b16.engine`), `nudenet_640m_fp16_s640_b32.engine`, `R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine`, Hybrid `Qwen3-VL-4B` (`R_CB8x` pre-screen) + `Qwen3-VL-8B` (Buttocks Verify, Grounding, `R_CB8x`, 2-pass VLM Prune, `Zoom8B`).
- **Live Batch Status:** **RUNNING** (`full_library_runner.py` daemon in background on `release/portable-v2.3`). `1,418 ALREADY_DEPLOYED` untouched.

## 2. Landed Fixes (`77/77` tests, `0` TP loss)
1. **Macro Close-Up Breast Safety Net & Top-Crop FP Guard (`vlm_verifier.py`, `v29_post_stage3_worker.py`):** 1 FPS outside-window `NudeNet 640m` (`classes=[3]`, `conf>=0.35`) seeds `Zoom8B` (`-10..+12s`) to catch macro full-screen breasts missed by EraX/YOLO26 (*Do the Right Thing* `01:22:38–01:23:15`); adds `low-cut/cropped/crop/halter/tube top` to `_NON_NUDE_DESC_RE` for `verify_frame` cross-check.
2. **Dense SAM 2.1 + NVOF Buttocks Contour Tracking (`a3b7f9c`, `43e8fea`):** Resizes SAM masks to `(mask_h, mask_w)`, filters tile-seam boxes, densifies sparse `0.5s` hits every 3 frames with `640m` (fixes *Wolf* `00:02:25` face drift & `00:13:34` gaps).
3. **Exact PIL OpenCLIP Preprocess + Swimwear & VLM Prune (`43e8fea`, `f46a18f`, `195d361`):** Exact PIL BICUBIC + 512-entry memo cache; bikini/swimwear rejection (preserves topless/pasties); `near_strong` `>=0.95` clothed bypass `max_conf<0.62`.
4. **Plex Auto-Title Labeling, Scrollable Dashboard & Speedups (`cd644cb`, `567c4e7`, `6e8f476`):** Auto-locks Plex title `[Censored and Blurred]` / `[Censored]`; interactive scrollable dashboard; `R_CB8x` 1/2 FPS split, VLM `--parallel 6` + `280px` panels, decoded-PTS `SMART_SEGMENT_COPY_NVENC`.

## 3. Feedback Logs & Ledger (`E:\movie-content-filter\reports\`)
- `tp-fp-baseline.json` (`647` records: `107` protected positives including *Do the Right Thing* & *Wolf of Wall Street*, `518` FP, `22` optional).
- `the-devils-advocate-v29-feedback.md`, `12-years-a-slave-v29-feedback.md`, `21-jump-street-v29-feedback.md`, `wolf-of-wall-street-v29-feedback.md`, `do-the-right-thing-v29-feedback.md`.
