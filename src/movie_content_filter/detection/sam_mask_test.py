from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import SAM


@dataclass
class SamMaskResult:
    source: str
    timestamp_seconds: float
    model: str
    device: str
    image_width: int
    image_height: int
    prompt_box: list[int]
    inference_ms: float
    peak_vram_mb: float | None
    mask_count: int
    mask_width: int | None
    mask_height: int | None
    mask_pixels: int | None
    mask_percent_of_frame: float | None
    mask_percent_of_prompt_box: float | None


def extract_frame(
    video_path: Path,
    timestamp_seconds: float,
) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    try:
        capture.set(
            cv2.CAP_PROP_POS_MSEC,
            timestamp_seconds * 1000.0,
        )

        success, frame = capture.read()

        if not success or frame is None:
            raise RuntimeError(
                f"Could not read frame at "
                f"{timestamp_seconds:.3f} seconds."
            )

        return frame

    finally:
        capture.release()


def clamp_box(
    box: list[int],
    width: int,
    height: int,
) -> list[int]:
    x1, y1, x2, y2 = box

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))

    return [x1, y1, x2, y2]


def run_sam_test(
    video_path: Path,
    timestamp_seconds: float,
    box: list[int],
    model_name: str,
) -> SamMaskResult:
    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This test requires "
            "GPU execution."
        )

    frame = extract_frame(
        video_path=video_path,
        timestamp_seconds=timestamp_seconds,
    )

    height, width = frame.shape[:2]

    box = clamp_box(
        box=box,
        width=width,
        height=height,
    )

    x1, y1, x2, y2 = box
    prompt_area = max(
        1,
        (x2 - x1) * (y2 - y1),
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = SAM(model_name)

    # Warm-up on the actual frame and prompt.
    model.predict(
        source=frame,
        bboxes=[box],
        device=0,
        verbose=False,
        save=False,
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()

    results = model.predict(
        source=frame,
        bboxes=[box],
        device=0,
        verbose=False,
        save=False,
    )

    torch.cuda.synchronize()

    inference_ms = (
        time.perf_counter() - started
    ) * 1000.0

    peak_vram_mb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    if not results:
        raise RuntimeError(
            "SAM returned no result object."
        )

    result = results[0]

    if result.masks is None:
        raise RuntimeError(
            "SAM returned no segmentation mask "
            "for the supplied box."
        )

    masks = result.masks.data

    mask_count = int(masks.shape[0])

    if mask_count < 1:
        raise RuntimeError(
            "SAM returned an empty mask collection."
        )

    # For this first benchmark there is one prompt box.
    # If SAM supplies multiple candidate masks, choose
    # the one with the largest segmented area.
    mask_areas = masks.sum(
        dim=(1, 2)
    )

    best_index = int(
        torch.argmax(mask_areas).item()
    )

    mask = masks[best_index]

    mask_height = int(mask.shape[0])
    mask_width = int(mask.shape[1])

    mask_pixels = int(
        mask.sum().item()
    )

    frame_area = width * height

    mask_percent_of_frame = (
        mask_pixels / frame_area
    ) * 100.0

    mask_percent_of_prompt_box = (
        mask_pixels / prompt_area
    ) * 100.0

    return SamMaskResult(
        source=str(video_path.resolve()),
        timestamp_seconds=timestamp_seconds,
        model=model_name,
        device=torch.cuda.get_device_name(0),
        image_width=width,
        image_height=height,
        prompt_box=box,
        inference_ms=round(
            inference_ms,
            2,
        ),
        peak_vram_mb=round(
            peak_vram_mb,
            2,
        ),
        mask_count=mask_count,
        mask_width=mask_width,
        mask_height=mask_height,
        mask_pixels=mask_pixels,
        mask_percent_of_frame=round(
            mask_percent_of_frame,
            4,
        ),
        mask_percent_of_prompt_box=round(
            mask_percent_of_prompt_box,
            2,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Test SAM box-prompt segmentation "
            "on a video frame."
        )
    )

    parser.add_argument(
        "video",
        type=Path,
    )

    parser.add_argument(
        "--timestamp",
        type=float,
        default=15.500,
    )

    parser.add_argument(
        "--box",
        type=int,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        default=[828, 730, 1193, 920],
    )

    parser.add_argument(
        "--model",
        default="sam2.1_t.pt",
    )

    args = parser.parse_args()

    result = run_sam_test(
        video_path=args.video,
        timestamp_seconds=args.timestamp,
        box=list(args.box),
        model_name=args.model,
    )

    print()
    print("SAM mask test")
    print("=" * 60)
    print(
        f"Model:             {result.model}"
    )
    print(
        f"GPU:               {result.device}"
    )
    print(
        f"Frame:             "
        f"{result.image_width}x{result.image_height}"
    )
    print(
        f"Prompt box:        {result.prompt_box}"
    )
    print(
        f"Inference:         "
        f"{result.inference_ms:.2f} ms"
    )
    print(
        f"Peak VRAM:         "
        f"{result.peak_vram_mb:.2f} MB"
    )
    print(
        f"Masks returned:    {result.mask_count}"
    )
    print(
        f"Mask dimensions:   "
        f"{result.mask_width}x{result.mask_height}"
    )
    print(
        f"Mask pixels:       {result.mask_pixels}"
    )
    print(
        f"Frame coverage:    "
        f"{result.mask_percent_of_frame:.4f}%"
    )
    print(
        f"Prompt coverage:   "
        f"{result.mask_percent_of_prompt_box:.2f}%"
    )

    print()
    print("JSON")
    print("-" * 60)

    print(
        json.dumps(
            asdict(result),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
