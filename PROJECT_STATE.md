# SafeVision Project State (v2.9 Production — Full Library RUNNING)

**Updated:** 2026-12-23 | **Prod:** `release/portable-v2.3` (pushed to `origin`) | **Tests:** `tests/v2` passing

## 1. Mandatory Policy & Hardware Constraints
- **MANDATORY LEDGER GATE (EVERY CODE CHANGE):** After **ANY** code/config edit, **ALWAYS** verify against `E:\movie-content-filter\reports\v2-full-library\tp-fp-baseline.json` (`112 TP + 16 PARTIAL = 128` protected positives + `31/31` *Eyes Wide Shut* TPs) and confirm zero confirmed TPs are removed or vetoed.
- **Hardware & Model Rules:** `SAFEVISION_SAM_BF16=1`, `SAFEVISION_AUTO_UPDATE_MODELS=0`, keep **EraX V1.0**, 2-process VRAM isolation (`v29_post_stage3_worker.py`). Precision > raw speed. **Never save outputs/reports to `C:` — always save under `E:\movie-content-filter\reports\`.**
- **Weights (v2.9):** `Whisper large-v3-turbo`, RTX 5070 FP16 TRT `b16` engines (`erax_nsfw_yolo11m_fp16_s512_b16.engine`, `yolo26s-nsfw_v2_fp16_s640_b16.engine`), `nudenet_640m_fp16_s640_b32.engine`, `R_CockAndBallYolo8x_v1_fp16_s1280_b4.engine`, Hybrid `Qwen3-VL-4B` (`R_CB8x` pre-screen) + `Qwen3-VL-8B` (Buttocks Verify, Grounding, `R_CB8x`, 2-pass VLM Prune, `Zoom8B`).
- **Output, Backup & Plex Title Tagging:** Post-processed movie folders deploy to `D:\Edited Movies\<Folder>\<stem>_censored<ext>` (moving all sidecars/subtitles/nfo/art), originals back up to `E:\Original unblurred movies\` (relative structure preserved, never overwrite), and Plex titles are auto-tagged `<Movie Title> [muted]` (muted only) or `<Movie Title> [censored]` (muted + blurred) without duplicating tags. Backfill/migration CLI: `safevision migrate-movies [--dry-run] [--update-plex]` (or `python -m movie_content_filter.v2.migrate_edited_movies`), writing manifests strictly under `E:\movie-content-filter\reports\v2-full-library\`.
- **Live Batch Status:** **RUNNING** (`full_library_runner.py` daemon on `release/portable-v2.3`). `1,418 ALREADY_DEPLOYED` untouched. 9 previously Phase-2-failed movies (`#409, #418, #435, #449, #457, #471, #484, #485, #488`, incl. *Drive* & *Dying Young*) requeued at `priority=1`.

## 2. Landed Fixes (`79/79` tests, `0` TP loss)
1. **Overlapping VLM-Vetoed Tail Fix & Weak Singleton Guard (`vlm_verifier.py`):** Unions `all_vetoed_tids` across all vetoed tracks before deleting orphan `frame_masks` (fixes *Dying Young* `01:19:10` `55,56` overlap tail); adds `VLM_WEAK_SINGLETON_UNCERTAIN_VETO` (`det_count==1, max_conf<0.35`, outside `±16s` of nudity, `0/124` TP loss).
2. **Incomplete Cache Reuse Fix (`full_library_runner.py`):** `_find_reusable_cache` rejects any cache where `v29_phase1_state.json` exists without `v29_phase2_state.json`.
3. **Macro Close-Up Breast Safety Net & Lookalike Guards (`0c0e21f`, `7c4e04c`, `cf5f5dc`):** 1 FPS outside-window `640m` (`classes=[3]`) seeds `Zoom8B` (`-10..+12s`); adds `low-cut/cropped/crop/halter/tube top` + `ear/earlobe/fingers/thumb/knuckles` guards; `_run_phase2` smoke test.
4. **Dense SAM 2.1 + NVOF Buttocks, Exact PIL OpenCLIP, Swimwear & VLM Prune (`43e8fea`, `195d361`), Plex Auto-Title & Scrollable Dashboard (`cd644cb`, `567c4e7`, `cca5787`).**

## 3. Feedback Logs & Ledger (`E:\movie-content-filter\reports\`)
- **Feedback Logger CLI:** Always log pasted movie feedback via `.\.venv\Scripts\python.exe scripts\log_movie_feedback.py` (1-turn SQLite lookup + ledger update + `reports/<slug>-v29-feedback.md`).
- `tp-fp-baseline.json` (`692` records: `128` protected positives, `542` FP, `22` optional across `24` movies).
- Feedback logs: `the-devils-advocate`, `12-years-a-slave`, `21-jump-street`, `wolf-of-wall-street`, `do-the-right-thing`, `event-horizon`, `election`, `dying-young`, `drive`, `dont-look-up` (`-v29-feedback.md`).
