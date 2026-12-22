# SafeVision Project State (v2.9 Production — Batch PAUSED)

**Updated:** 2026-12-22 | **Prod:** `release/portable-v2.3` | **Tests:** `tests/v2` `76/76` passing

## 1. Mandatory Policy & Hardware Constraints
- **MANDATORY LEDGER GATE (EVERY CODE CHANGE):** After **ANY** code/config edit, **ALWAYS** verify against `E:\movie-content-filter\reports\v2-full-library\tp-fp-baseline.json` (`95 TP + 11 PARTIAL = 106` protected positives + `31/31` *Eyes Wide Shut* TPs) and confirm zero confirmed TPs are removed or vetoed.
- **Hardware & Model Rules:** `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**, 2-process VRAM isolation (`v29_post_stage3_worker.py`). Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9):** `Whisper large-v3-turbo`, RTX 5070 FP16 TRT `b16` engines (`erax_nsfw_yolo11m_fp16_s512_b16.engine`, `yolo26s-nsfw_v2_fp16_s640_b16.engine`), `nudenet_640m_fp16_s640_b32.engine`, `R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine`, Hybrid `Qwen3-VL-4B` (`R_CB8x` pre-screen) + `Qwen3-VL-8B` (Buttocks Verify, Grounding, `R_CB8x`, 2-pass VLM Prune, `Zoom8B`).
- **Live Batch Status:** **PAUSED** (`full_library_runner.py` stopped). Queue (`safevision-v2-full-library-queue.sqlite`): `61 COMPLETE`, `972 QUEUED` (includes requeued *A Clockwork Orange* & *12 Years a Slave* at `priority=1` + `1` interrupted *Do the Right Thing*), `2 FAILED` (*The Last Duel* dup, *Anna* hash), `1,418 ALREADY_DEPLOYED` (untouched), `20 BLOCKED`, `2,030 SKIPPED`.

## 2. Landed Fixes (`76/76` tests)
1. **Buttocks Contour SAM 2.1 + NVOF & Close-up Screen-Rescue Guard (`fp_filter.py`, `vlm_verifier.py`):** Blocks OpenCLIP TV-screen rescue when `640m` sees `BUTTOCKS_EXPOSED >= 0.35` without `FEMALE_BREAST_EXPOSED` (eliminates *Wolf* `00:02:21–27` full-face smear); confirmed buttocks tracks now segment tightly with SAM 2.1 + NVOF propagation (`post_sec=6.5s`, hard-cut gated, `kernel=401, dilation=18, feather=12`).
2. **Ledger TP Protection (`vlm_verifier.py`):** Brightens dark prune frames (`3.0 <= luma < 65.0`), dark/indistinct fail-open guard on strong Stage 3 tracks (`>=0.72, >=15` dets), and `VLM_SHIRTLESS_MALE_VETO` restricted strictly to `NIPPLE_EXPOSED`.
3. **True decoded-PTS `SMART_SEGMENT_COPY_NVENC` (`library_deployer.py`):** `-copyts` + `showinfo` per-frame decoded PTS (`~4.8×` faster Stage 4, `0` B-frame drift).
4. **Cut-aware holds, VLM Prune precision & Bright-crowd recall (`full_movie_qualifier.py`, `vlm_verifier.py`, `recall_upgrade.py`, `clip_verifier.py`):** Hard-cut stops on holds, `strictly_exposed`-only `strong_intervals` + 3rd-frame midpoint tie-breaker, bright-crowd recall, static-dup carry-forward, thread-local CLAHE.

## 3. Feedback Logs & Ledger (`E:\movie-content-filter\reports\`)
- `tp-fp-baseline.json` (`635` records: `106` protected positives including *Wolf of Wall Street*, `507` FP, `22` optional).
- `the-devils-advocate-v29-feedback.md`, `12-years-a-slave-v29-feedback.md`, `21-jump-street-v29-feedback.md`, `wolf-of-wall-street-v29-feedback.md`.
