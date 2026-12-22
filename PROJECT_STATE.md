# SafeVision Project State (v2.9 Production — Isolated Wolf Reprocess)

**Updated:** 2026-12-22 | **Prod:** `release/portable-v2.3` | **Tests:** `tests/v2` `77/77` passing

## 1. Mandatory Policy & Hardware Constraints
- **MANDATORY LEDGER GATE (EVERY CODE CHANGE):** After **ANY** code/config edit, **ALWAYS** verify against `E:\movie-content-filter\reports\v2-full-library\tp-fp-baseline.json` (`95 TP + 11 PARTIAL = 106` protected positives + `31/31` *Eyes Wide Shut* TPs) and confirm zero confirmed TPs are removed or vetoed.
- **Hardware & Model Rules:** `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**, 2-process VRAM isolation (`v29_post_stage3_worker.py`). Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9):** `Whisper large-v3-turbo`, RTX 5070 FP16 TRT `b16` engines (`erax_nsfw_yolo11m_fp16_s512_b16.engine`, `yolo26s-nsfw_v2_fp16_s640_b16.engine`), `nudenet_640m_fp16_s640_b32.engine`, `R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine`, Hybrid `Qwen3-VL-4B` (`R_CB8x` pre-screen) + `Qwen3-VL-8B` (Buttocks Verify, Grounding, `R_CB8x`, 2-pass VLM Prune, `Zoom8B`).
- **Live Batch Status:** Full library **PAUSED** pending *Wolf of Wall Street* (`#2096`) isolated validation (`1,418 ALREADY_DEPLOYED` untouched; *A Clockwork Orange* `#35` & *12 Years a Slave* `#5` queued at `priority=1`).

## 2. Landed Fixes (`77/77` tests, `0` TP loss, `0` new FP risk)
1. **Buttocks SAM 2.1 + NVOF & Close-up Screen-Rescue Guard (`fp_filter.py`, `vlm_verifier.py`):** Multi-person SAM 2.1 + NVOF buttocks contour union (`kernel=401, dilation=18, feather=12`) + blocks giant OpenCLIP screen-rescue over close-up buttocks (*Wolf* `00:02:21–27`).
2. **Tightened Bikini/Swimwear VLM Rejection & Cross-Cut Guard (`vlm_verifier.py`):** Rejects clothed bikinis/swimsuits (preserves topless-in-bikini-bottoms & pasties/tassels); same-shot histogram check (`corr>=0.72`) + overlapping-only box union on `R_CB8x` hits + `0.85s` cut-aware hold.
3. **Plex Auto-Title Labeling (`library_deployer.py`, `full_library_runner.py`):** Updates & locks Plex title on both normal deploy and backup reprocess to `[Censored and Blurred]` (both) or `[Censored]` (muted only), replacing legacy tags cleanly.
4. **Zero-Loss Speedups (`clip_verifier.py`, `recall_upgrade.py`, `vlm_verifier.py`, `v29_post_stage3_worker.py`, `library_deployer.py`):** Direct OpenCV+GPU OpenCLIP preprocess + 512-entry chest memo cache, `R_CB8x` 1 FPS outside / 2 FPS inside candidate windows + `MAD<3.5` carry-forward, `llama-server --parallel 6` + `280px` verify panels, bright empty-dialogue `0.5 FPS` tiled skip + empty pitch-black zoom skip, decoded-PTS `SMART_SEGMENT_COPY_NVENC`.

## 3. Feedback Logs & Ledger (`E:\movie-content-filter\reports\`)
- `tp-fp-baseline.json` (`635` records: `106` protected positives including *Wolf of Wall Street*, `507` FP, `22` optional).
- `the-devils-advocate-v29-feedback.md`, `12-years-a-slave-v29-feedback.md`, `21-jump-street-v29-feedback.md`, `wolf-of-wall-street-v29-feedback.md`.
