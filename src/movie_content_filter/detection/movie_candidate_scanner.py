from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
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
    print(f"Scan: {done}/{total} | {fps:.2f} sampled FPS | ETA {eta:.0f}s", flush=True)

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
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument("--minimum-confidence", type=float, default=0.20)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--decoder", choices=("nvdec", "cpu"), default="nvdec")
    parser.add_argument("--sample-width", type=int, default=640)
    parser.add_argument("--maximum-gap", type=float, default=3.0)
    parser.add_argument("--pre-roll", type=float, default=3.0)
    parser.add_argument("--post-roll", type=float, default=5.0)
    parser.add_argument("--minimum-hits", type=int, default=2)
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

    def infer_batch() -> None:
        nonlocal sampled, batch_frames, batch_numbers
        if not batch_frames:
            return
        results = model.predict(
            source=batch_frames, imgsz=args.image_size,
            conf=args.minimum_confidence, device=0,
            verbose=False, save=False, batch=len(batch_frames),
        )
        for frame_number, result in zip(batch_numbers, results):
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
        sampled += len(batch_frames)
        if sampled % 100 < len(batch_frames) or sampled == total:
            progress(sampled, total, started)
        batch_frames = []
        batch_numbers = []

    decoder_process = None
    try:
        if args.decoder == "nvdec":
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("ffmpeg must be on PATH for --decoder nvdec")
            sample_height = max(2, round((capture.get(cv2.CAP_PROP_FRAME_HEIGHT) * args.sample_width / capture.get(cv2.CAP_PROP_FRAME_WIDTH)) / 2) * 2)
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                "-i", str(args.video), "-an",
                "-vf", f"fps={source_fps/step:.12f},scale_cuda={args.sample_width}:{sample_height}:format=nv12,hwdownload,format=nv12,format=bgr24",
                "-f", "rawvideo", "pipe:1",
            ]
            decoder_process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=args.sample_width * sample_height * 3 * args.batch_size,
            )
            if decoder_process.stdout is None:
                raise RuntimeError("Could not open FFmpeg NVDEC frame pipe")
            frame_bytes = args.sample_width * sample_height * 3
            sample_index = 0
            while True:
                payload = decoder_process.stdout.read(frame_bytes)
                if not payload:
                    break
                if len(payload) != frame_bytes:
                    raise RuntimeError(f"Short raw frame from FFmpeg: {len(payload)} of {frame_bytes} bytes")
                frame = np.frombuffer(payload, dtype=np.uint8).reshape(sample_height, args.sample_width, 3).copy()
                batch_frames.append(frame)
                batch_numbers.append(sample_index * step)
                sample_index += 1
                if len(batch_frames) >= args.batch_size:
                    infer_batch()
            infer_batch()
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
        "candidate_window_count": len(windows),
        "candidate_duration_seconds": round(sum(w.duration_seconds for w in windows),3),
        "candidate_windows": [asdict(w) for w in windows],
        "hits": [asdict(h) for h in hits],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nMovie candidate scan complete")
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
