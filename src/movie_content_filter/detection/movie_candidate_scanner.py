from __future__ import annotations

import argparse
import json
import math
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

MODEL_PATH = Path("models/erax_nsfw_yolo11m.pt")
TARGET_CLASSES = {"anus", "nipple", "penis", "vagina", "make_love"}

@dataclass
class Hit:
    frame_number: int
    movie_seconds: float
    source_class: str
    confidence: float
    box: list[int]

@dataclass
class CandidateWindow:
    window_id: int
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    hit_count: int
    maximum_confidence: float
    classes: list[str]

def progress(done: int, total: int, started: float) -> None:
    elapsed = max(time.perf_counter() - started, 1e-9)
    fps = done / elapsed
    eta = (total - done) / fps if fps else 0
    # Single self-updating status line instead of a new line every 100 samples.
    end = "\n" if done >= total else ""
    print(f"\rScan: {done}/{total} | {fps:.2f} sampled FPS | ETA {eta:.0f}s   ", end=end, flush=True)

def merge_hits(hits: list[Hit], duration: float, maximum_gap: float, pre_roll: float, post_roll: float, minimum_hits: int) -> list[CandidateWindow]:
    if not hits:
        return []
    hits = sorted(hits, key=lambda h: h.movie_seconds)
    groups = [[hits[0]]]
    for hit in hits[1:]:
        if hit.movie_seconds - groups[-1][-1].movie_seconds <= maximum_gap:
            groups[-1].append(hit)
        else:
            groups.append([hit])
    windows = []
    for group in groups:
        if len(group) < minimum_hits:
            continue
        start = max(0.0, group[0].movie_seconds - pre_roll)
        end = min(duration, group[-1].movie_seconds + post_roll)
        windows.append(CandidateWindow(len(windows)+1, round(start,3), round(end,3), round(end-start,3), len(group), round(max(h.confidence for h in group),4), sorted({h.source_class for h in group})))

    # Padded candidate windows may overlap even when the original hit groups did not.
    # Merge those overlaps so downstream dense processing never scans the same frames twice.
    merged: list[CandidateWindow] = []
    for window in windows:
        if not merged or window.start_seconds > merged[-1].end_seconds:
            merged.append(window)
            continue
        previous = merged[-1]
        previous.end_seconds = max(previous.end_seconds, window.end_seconds)
        previous.duration_seconds = round(previous.end_seconds - previous.start_seconds, 3)
        previous.hit_count += window.hit_count
        previous.maximum_confidence = max(previous.maximum_confidence, window.maximum_confidence)
        previous.classes = sorted(set(previous.classes) | set(window.classes))

    for index, window in enumerate(merged, start=1):
        window.window_id = index
    return merged

def main() -> None:
    parser = argparse.ArgumentParser(description="Coarse full-movie EraX candidate-window scanner.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--minimum-confidence", type=float, default=0.12)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--decoder", choices=("nvdec", "cpu"), default="nvdec")
    parser.add_argument("--sample-width", type=int, default=1152, help="NVDEC output width; 0 = native resolution (matches CPU path)")
    parser.add_argument("--gpu-interp", choices=("bilinear", "bicubic", "lanczos", "nearest", "default"), default="bilinear",
                        help="scale_cuda resize method; bilinear is closest to the CPU path's OpenCV resize")
    parser.add_argument("--frame-select", choices=("exact", "fps"), default="exact",
                        help="exact = same frame numbers as CPU path (every Nth frame); fps = legacy fps filter")
    parser.add_argument("--maximum-gap", type=float, default=3.0)
    parser.add_argument("--pre-roll", type=float, default=3.0)
    parser.add_argument("--post-roll", type=float, default=5.0)
    parser.add_argument("--minimum-hits", type=int, default=2)
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True, help="FP16 inference (default on; use --no-half for diagnostics)")
    parser.add_argument("--prefetch-batches", type=int, default=4, help="Decoded batches buffered ahead of inference (NVDEC only)")
    parser.add_argument("--output", type=Path, default=Path("movie-candidate-windows.json"))
    args = parser.parse_args()

    if not args.video.is_file():
        raise FileNotFoundError(args.video)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.video}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / source_fps
    step = max(1, round(source_fps / args.sample_fps))
    total = math.ceil(frame_count / step)
    model = YOLO(str(args.model))
    class_names = model.names
    hits: list[Hit] = []
    started = time.perf_counter()
    sampled = 0
    batch_frames: list = []
    batch_numbers: list[int] = []

    def run_inference(frames: list, numbers: list[int]) -> None:
        nonlocal sampled
        if not frames:
            return
        predict_options = dict(
            source=frames, imgsz=args.image_size,
            conf=args.minimum_confidence, device=0,
            verbose=False, save=False, batch=len(frames),
        )
        if args.half:
            predict_options["half"] = True
        results = model.predict(**predict_options)
        for frame_number, result in zip(numbers, results):
            if result.boxes is None:
                continue
            boxes = result.boxes.xyxy.detach().cpu().numpy()
            confidences = result.boxes.conf.detach().cpu().numpy()
            class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
            for box, score, class_id in zip(boxes, confidences, class_ids):
                source_class = str(class_names[int(class_id)]).lower()
                if source_class in TARGET_CLASSES:
                    hits.append(Hit(
                        frame_number, round(frame_number/source_fps,3),
                        source_class, round(float(score),4),
                        [round(v) for v in box],
                    ))
        sampled += len(frames)
        if sampled % 100 < len(frames) or sampled == total:
            progress(sampled, total, started)

    def infer_batch() -> None:
        nonlocal batch_frames, batch_numbers
        run_inference(batch_frames, batch_numbers)
        batch_frames = []
        batch_numbers = []

    decoder_process = None
    try:
        if args.decoder == "nvdec":
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("ffmpeg must be on PATH for --decoder nvdec")
            native_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            native_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if args.sample_width <= 0 or args.sample_width == native_width:
                args.sample_width = native_width
                sample_height = native_height
                scale_filter = ""
            else:
                sample_height = max(2, round((native_height * args.sample_width / native_width) / 2) * 2)
                interp = "" if args.gpu_interp == "default" else f":interp_algo={args.gpu_interp}"
                scale_filter = f"scale_cuda={args.sample_width}:{sample_height}{interp}:format=nv12,"
            if args.frame_select == "exact":
                # Keep frame 0, N, 2N ... exactly like the CPU path (frame_number % step == 0).
                select_filter = f"select=not(mod(n\\,{step})),"
                timing = ["-fps_mode", "passthrough"]
            else:
                select_filter = f"fps={source_fps/step:.12f},"
                timing = []
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                "-i", str(args.video), "-an",
                "-vf", f"{select_filter}{scale_filter}hwdownload,format=nv12,format=bgr24",
                *timing,
                "-f", "rawvideo", "pipe:1",
            ]
            print("FFmpeg filter:", command[command.index("-vf") + 1], flush=True)
            decoder_process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=args.sample_width * sample_height * 3 * args.batch_size,
            )
            if decoder_process.stdout is None:
                raise RuntimeError("Could not open FFmpeg NVDEC frame pipe")
            frame_bytes = args.sample_width * sample_height * 3
            # Decode runs in a background thread so NVDEC/FFmpeg keeps working
            # while the GPU is busy with the previous EraX batch.
            batches: queue.Queue = queue.Queue(maxsize=max(1, args.prefetch_batches))
            reader_error: list[BaseException] = []
            stop_reader = threading.Event()

            def read_exact(stream, wanted: int) -> bytes:
                chunks: list[bytes] = []
                received = 0
                while received < wanted:
                    part = stream.read(wanted - received)
                    if not part:
                        break
                    chunks.append(part)
                    received += len(part)
                return b"".join(chunks)

            def reader() -> None:
                try:
                    stream = decoder_process.stdout
                    sample_index = 0
                    batch_bytes = frame_bytes * args.batch_size
                    while not stop_reader.is_set():
                        payload = read_exact(stream, batch_bytes)
                        if not payload:
                            break
                        if len(payload) % frame_bytes != 0:
                            raise RuntimeError(
                                f"Raw chunk is not frame aligned: {len(payload)} bytes for {frame_bytes}-byte frames"
                            )
                        count = len(payload) // frame_bytes
                        array = np.frombuffer(payload, dtype=np.uint8).reshape(
                            count, sample_height, args.sample_width, 3
                        )
                        frames = [array[i] for i in range(count)]
                        numbers = [(sample_index + i) * step for i in range(count)]
                        sample_index += count
                        batches.put((frames, numbers))
                        if count < args.batch_size:
                            break
                except BaseException as error:  # surfaced on the main thread
                    reader_error.append(error)
                finally:
                    batches.put(None)

            reader_thread = threading.Thread(target=reader, name="nvdec-reader", daemon=True)
            reader_thread.start()
            try:
                while True:
                    item = batches.get()
                    if item is None:
                        break
                    run_inference(*item)
            finally:
                stop_reader.set()
                reader_thread.join(timeout=5)
            if reader_error:
                raise reader_error[0]
            stderr = decoder_process.stderr.read().decode("utf-8", errors="replace") if decoder_process.stderr else ""
            rc = decoder_process.wait()
            if rc != 0:
                raise RuntimeError(f"FFmpeg NVDEC sampler failed with exit code {rc}: {stderr[-2000:]}")
        else:
            frame_number = 0
            while frame_number < frame_count:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_number % step == 0:
                    batch_frames.append(frame)
                    batch_numbers.append(frame_number)
                    if len(batch_frames) >= args.batch_size:
                        infer_batch()
                frame_number += 1
            infer_batch()
    finally:
        capture.release()

    windows = merge_hits(hits, duration, args.maximum_gap, args.pre_roll, args.post_roll, args.minimum_hits)
    elapsed = time.perf_counter() - started
    payload = {
        "video": str(args.video.resolve()),
        "gpu": torch.cuda.get_device_name(0),
        "source_fps": source_fps,
        "sample_fps": source_fps / step,
        "duration_seconds": round(duration,3),
        "sampled_frames": sampled,
        "processing_sample_fps": round(sampled/max(elapsed,1e-9),3),
        "decoder": args.decoder,
        "batch_size": args.batch_size,
        "half": bool(args.half),
        "frame_select": args.frame_select,
        "gpu_interp": args.gpu_interp,
        "sample_width": args.sample_width,
        "read_chunk_frames": args.batch_size,
        "production_profile": "recall-safe-1152-bgr24-fp16-chunk32-v1",
        "candidate_window_count": len(windows),
        "candidate_duration_seconds": round(sum(w.duration_seconds for w in windows),3),
        "candidate_windows": [asdict(w) for w in windows],
        "windows": [asdict(w) for w in windows],
        "hits": [asdict(h) for h in hits],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n\nMovie candidate scan complete")
    print("="*78)
    print(f"Movie duration:     {duration:.2f} sec")
    print(f"Sampled frames:     {sampled}")
    print(f"Processing speed:   {payload['processing_sample_fps']:.2f} sampled FPS")
    print(f"Candidate windows:  {len(windows)}")
    print(f"Candidate duration: {payload['candidate_duration_seconds']:.2f} sec")
    for window in windows:
        print(f"Window {window.window_id:02}: {window.start_seconds:.3f} -> {window.end_seconds:.3f} sec | hits={window.hit_count} | classes={','.join(window.classes)}")
    print(f"Report: {args.output.resolve()}")

if __name__ == "__main__":
    main()
