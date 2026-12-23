# SafeVision v2.9 (`movie-content-filter`)

Portable, GPU-accelerated profanity muting and nudity blurring pipeline for movie and TV collections on **Windows and Linux** (NVIDIA RTX / CUDA / TensorRT / NVDEC / NVOF / NVENC). Works standalone on plain media folders, with Plex, or with Plex + Kometa.

---

## Prerequisites

- **OS:** Windows 10/11 or Linux (x86_64)
- **GPU:** NVIDIA GPU with CUDA (8 GB+ VRAM; **12 GB+ recommended** for v2.9 `Qwen3-VL-8B` verification)
- **Python:** Python `3.10` – `3.12`
- **FFmpeg & FFprobe:** Installed and available on `PATH` (with NVDEC/NVENC support for GPU acceleration)
- *(Optional)* **TensorRT 10/11** for compiled FP16 `.engine` acceleration (automatically falls back to PyTorch/ONNX if not installed)

---

## Install & First-Time Setup (Step-by-Step)

### 1. Clone & Create a Virtual Environment
```bash
git clone https://github.com/supertweak15/movie-content-filter.git
cd movie-content-filter
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
```

### 2. Install PyTorch (CUDA) First, Then SafeVision
Install a CUDA-enabled PyTorch build matching your driver **before** `pip install -e .` so `pip` does not pull CPU-only PyTorch:
```bash
# Example for CUDA 12.4 (use cu128 for RTX 50-series / Blackwell):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e .
```

### 3. Download Model Weights
Model weights are git-ignored because of their size. Place them under `models/` in the repository root:

| Model | Required? | Local Path | Source / How to Get |
| --- | --- | --- | --- |
| **NudeNet 640m** | Required | `models/640m.onnx` | Auto-downloaded via `safevision check-models --force` (or [NudeNet v3.4-weights](https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/640m.onnx)) |
| **EraX YOLO11m** | Required | `models/erax_nsfw_yolo11m.pt` | Auto-downloaded via `safevision check-models --force` (or [EraX-Anti-NSFW on HuggingFace](https://huggingface.co/erax-ai/EraX-Anti-NSFW-V1.1)) |
| **YOLO26s NSFW v2** | Required | `models/v2/yolo26s-nsfw_v2.pt` | Place your YOLO26s NSFW `.pt` weight here (or set `SAFEVISION_YOLO26_MODEL_URL`) |
| **SAM 2.1** | Required | `models/sam2.1_b.pt` (or `sam2.1_t.pt`) | Auto-downloaded by Ultralytics on first run, or place directly in `models/` |
| **Whisper `large-v3-turbo`** | Auto | HuggingFace cache | Auto-downloaded automatically by `faster-whisper` on first run |
| **OpenCLIP `ViT-B-16`** | Auto | HuggingFace cache | Auto-downloaded automatically by `open_clip` on first run |
| **R_CockAndBallYolo8x** | Optional (v2.9 genitalia) | `models/adetailer/R_CockAndBallYolo8x_v1.pt` | Optional genitalia detector for Phase 1 |
| **llama.cpp + Qwen3-VL-8B** | Recommended (v2.9 VLM) | `tools/llama-cpp/llama-server` + `models/vlm/Qwen3-VL-8B-Instruct-abliterated-v2.Q4_K_M.gguf` (+ `.mmproj-Q8_0.gguf`) | On Windows, run `pwsh -File scripts/Install-SafeVisionVlmRuntime.ps1` for `llama-server.exe` + CUDA DLLs, then place the `Qwen3-VL-8B` GGUF + mmproj in `models/vlm/` |

To auto-download NudeNet 640m + EraX weights in one command:
```bash
safevision check-models --force
```

### 4. Run the Setup Wizard (Config Scaffold + Local TensorRT Build)
```bash
safevision setup
# Or skip TensorRT compilation (uses PyTorch/ONNX):
safevision setup --skip-trt
```
This creates `safevision.config.json` and `.env` from templates, verifies CUDA/FFmpeg/NVENC/weights, and compiles GPU-specific TensorRT FP16 engines under `models/trt/`.

### 5. Configure Your Folders & Mode
Edit `safevision.config.json` (git-ignored) and set your folders and `library_mode`:
- **`"folder"`** *(default — easiest)*: Plain local movie/TV folders (no Plex or Kometa required). Untouched originals are backed up to `movies_backup_dir` (preserving relative folder structure, never overwritten) and edited movie folders are deployed to `movies_output_dir` as `<Folder>\<stem>_censored<ext>`.
- **`"plex"`**: Integrates with Plex metadata, refreshes Plex after deployment, and auto-tags titles `<Movie Title> [muted]` (muted only) or `<Movie Title> [censored]` (muted + blurred) without duplicating tags.
- **`"plex+kometa"`**: Runs Kometa first to refresh Plex `Nudity:Severe` / `Nudity:Moderate` labels, then processes via Plex.

*(If using `plex` or `plex+kometa`, add `SAFEVISION_PLEX_TOKEN=your_token` to `.env`.)*

### 6. Run, Migrate, or Monitor
```bash
safevision run                                    # Run or resume full library
safevision run --mode folder                      # Force plain folder mode
safevision run --skip-kometa                      # Skip Kometa pre-step
safevision process "path/to/movie.mp4"            # Process a single standalone movie
safevision migrate-movies --dry-run               # Preview moving already-processed movie folders
safevision migrate-movies --update-plex           # Move folders + apply Plex [muted]/[censored] tags
safevision dashboard                              # Live read-only terminal dashboard
safevision status                                 # One-shot read-only progress snapshot
```

---

## Pipeline Features (v2.9)

- **Profanity Muting (Whisper `large-v3-turbo`):**
  - Automatic 5.1/7.1 center-channel (`FC`) dialogue extraction (`pan=mono|c0=0.8*FC+0.1*FL+0.1*FR`) so dialogue isn't drowned out by music/SFX.
  - Expanded compound f-word matching + sidecar `.srt` subtitle-guided unbatched (`vad_filter=False`) rescue pass for missed exclamations.
  - Approved mute timing (`20 ms` lead / `60 ms` tail / `1200 ms` max / `80 ms` dedupe).
- **2-Process VRAM-Isolated Nudity Pipeline (`v29_post_stage3_worker.py`):**
  - **Phase 1:** 2 FPS TensorRT FP16 discovery (`EraX` + `YOLO26`) → dense `C4_fp_filtered` analysis (`NudeNet 640m` + OpenCLIP `ViT-B-16` + SAM 2.1 + Hardware NVOF) → GPU-downscaled 4K→1080p tiled Buttocks + `R_CB8x` genitalia scan.
  - **Phase 2:** Fresh OS process (100% VRAM free) running `Qwen3-VL-8B` (`llama-server`) for Buttocks verify, grounding, `R_CB8x` verify, `Zoom8B` recovery, and 2-pass VLM Prune with lookalike guards.
- **Smart Segment-Copy GPU Rendering & 14-Step Verified Deployment:**
  - Losslessly stream-copies untouched keyframe segments and NVENC-encodes (`-bf 0`) only blurred segments with a PyAV splice-freeze guard.
  - SHA-256 verifies untouched original backups (never overwrites!) before atomically deploying edited movie folders + sidecars and updating Plex titles (`[muted]` / `[censored]`).

---

## Read-Only Monitoring (Windows PowerShell)

Opening or closing the dashboard never starts, stops, or affects the background processor:
```powershell
# Full scrollable read-only PowerShell 7 dashboard (press P to pause scrolling, Ctrl+C to exit)
pwsh -NoProfile -ExecutionPolicy Bypass -File "scripts\SafeVision2-LiveDashboard.ps1"

# Cross-platform Python read-only dashboard / snapshot
safevision dashboard
safevision status
```

---

## Default Directory & Backup Safety Layout

| Purpose | Default Path (Configurable in `safevision.config.json`) |
| --- | --- |
| Movies Source Library | `D:\Movies` |
| Edited Movies Output (`<Folder>\<stem>_censored<ext>`, full folder + sidecars) | `D:\Edited Movies` |
| Untouched Original Movie Backups (relative structure preserved, no overwrite) | `E:\Original unblurred movies` |
| TV Shows Library | `E:\TV SHOWS` |
| Untouched Original TV Backups | `E:\Unedited TV Shows` |
| NVMe Scratch / Temp Render | `C:\SafeVisionTemp` (or `<repo>/tmp`) |
| Durable Processing Queue DB | `<repo>/cache/v2-metadata/safevision-v2-full-library-queue.sqlite` |
| Deployment Journal, Telemetry & Manifests | `<repo>/reports/v2-full-library/` |

> **Safety Guarantee:** Untouched original files in the backup directory are SHA-256 verified before deployment and are never modified or overwritten.

---

## Running the Unit Tests

```powershell
$env:PYTHONPATH = "src;."
python -m pytest tests/v2 -q
```
