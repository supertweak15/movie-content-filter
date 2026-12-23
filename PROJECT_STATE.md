# SafeVision Project State (v2.9 Production — Ready for Batch Resume)

**Updated:** 2026-12-22 | **Prod:** `release/portable-v2.3` | **Tests:** `tests/v2` `77/77` passing

## 1. Mandatory Policy & Hardware Constraints
- **MANDATORY LEDGER GATE (EVERY CODE CHANGE):** After **ANY** code/config edit, **ALWAYS** verify against `E:\movie-content-filter\reports\v2-full-library\tp-fp-baseline.json` (`95 TP + 11 PARTIAL = 106` protected positives + `31/31` *Eyes Wide Shut* TPs) and confirm zero confirmed TPs are removed or vetoed.
- **Hardware & Model Rules:** `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**, 2-process VRAM isolation (`v29_post_stage3_worker.py`). Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9):** `Whisper large-v3-turbo`, RTX 5070 FP16 TRT `b16` engines (`erax_nsfw_yolo11m_fp16_s512_b16.engine`, `yolo26s-nsfw_v2_fp16_s640_b16.engine`), `nudenet_640m_fp16_s640_b32.engine`, `R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine`, Hybrid `Qwen3-VL-4B` (`R_CB8x` pre-screen) + `Qwen3-VL-8B` (Buttocks Verify, Grounding, `R_CB8x`, 2-pass VLM Prune, `Zoom8B`).
- **Live Batch Status:** **PAUSED** (`full_library_runner.py` stopped). *Wolf of Wall Street* `#2096` deployed (`[Censored and Blurred]`, `17/17` TPs). Queue: `61 COMPLETE`, `973 QUEUED` (*A Clockwork Orange* `#35` & *12 Years a Slave* `#5` at `priority=1`), `1,418 ALREADY_DEPLOYED` (untouched), `2 FAILED`, `20 BLOCKED`, `2,033 SKIPPED`.

## 2. Landed Fixes (`77/77` tests, `0` TP loss)
1. **Dense SAM 2.1 + NVOF Buttocks Contour Tracking (`a3b7f9c`, `43e8fea`, `vlm_verifier.py`):** Resizes SAM masks to `(mask_h, mask_w)` matching `propagation_scale`, filters tile-seam boxes, and densifies sparse `0.5s` hits every 3 frames with `640m` — eliminates `00:02:25` face drift & `00:13:34` blink gaps (`172f, 0 gaps`).
2. **Exact PIL OpenCLIP Preprocess + Memo Cache (`43e8fea`, `clip_verifier.py`):** Restores exact `open_clip` PIL BICUBIC preprocess (fixes `00:02:30–38` `ANUS_EXPOSED` drop) with 512-entry exact memo cache.
3. **Swimwear Rejection, Cross-Cut Guard & VLM Prune (`f46a18f`, `6a0d1ae`, `vlm_verifier.py`):** Rejects clothed bikinis/swimsuits (preserves topless/pasties); same-shot histogram check on `R_CB8x`; raises `near_strong` `>=0.95` clothed bypass to `max_conf < 0.62` (fixes `00:27:39–43` FP).
4. **Plex Auto-Title Labeling & Zero-Loss Speedups (`cd644cb`, `567c4e7`):** Auto-updates & locks Plex title to `[Censored and Blurred]` or `[Censored]`; `R_CB8x` 1/2 FPS split + `MAD<3.5`, VLM `--parallel 6` + `280px` panels, bright-dialogue `0.5 FPS` tiled skip, decoded-PTS `SMART_SEGMENT_COPY_NVENC`.

## 3. Feedback Logs & Ledger (`E:\movie-content-filter\reports\`)
- `tp-fp-baseline.json` (`636` records: `106` protected positives including *Wolf of Wall Street*, `508` FP, `22` optional).
- `the-devils-advocate-v29-feedback.md`, `12-years-a-slave-v29-feedback.md`, `21-jump-street-v29-feedback.md`, `wolf-of-wall-street-v29-feedback.md`.
