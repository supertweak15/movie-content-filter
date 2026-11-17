from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import SAM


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


def get_sam_mask(
    frame: np.ndarray,
    box: list[int],
    model_name: str,
) -> np.ndarray:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable."
        )

    model = SAM(model_name)

    results = model.predict(
        source=frame,
        bboxes=[box],
        device=0,
        verbose=False,
        save=False,
    )

    if not results:
        raise RuntimeError(
            "SAM returned no result object."
        )

    result = results[0]

    if result.masks is None:
        raise RuntimeError(
            "SAM returned no masks."
        )

    masks = result.masks.data

    if masks.shape[0] < 1:
        raise RuntimeError(
            "SAM returned an empty mask collection."
        )

    areas = masks.sum(dim=(1, 2))

    best_index = int(
        torch.argmax(areas).item()
    )

    mask = masks[best_index]

    mask = mask.detach().float().cpu().numpy()

    return mask > 0.5


def save_detector_box(
    frame: np.ndarray,
    box: list[int],
    output_path: Path,
) -> None:
    image = frame.copy()

    x1, y1, x2, y2 = box

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 255),
        3,
    )

    cv2.putText(
        image,
        "Detector prompt box",
        (x1, max(30, y1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if not cv2.imwrite(
        str(output_path),
        image,
    ):
        raise RuntimeError(
            f"Could not save {output_path}"
        )


def save_mask_overlay(
    frame: np.ndarray,
    mask: np.ndarray,
    box: list[int],
    output_path: Path,
) -> None:
    image = frame.copy()

    overlay = image.copy()

    # Bright cyan mask visualization.
    overlay[mask] = (255, 255, 0)

    image = cv2.addWeighted(
        image,
        0.55,
        overlay,
        0.45,
        0.0,
    )

    x1, y1, x2, y2 = box

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 255),
        2,
    )

    cv2.putText(
        image,
        "SAM mask overlay",
        (x1, max(30, y1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if not cv2.imwrite(
        str(output_path),
        image,
    ):
        raise RuntimeError(
            f"Could not save {output_path}"
        )


def feather_mask(
    mask: np.ndarray,
    feather_pixels: int,
) -> np.ndarray:
    mask_float = (
        mask.astype(np.float32) * 255.0
    )

    kernel_size = max(
        3,
        feather_pixels * 2 + 1,
    )

    if kernel_size % 2 == 0:
        kernel_size += 1

    softened = cv2.GaussianBlur(
        mask_float,
        (kernel_size, kernel_size),
        0,
    )

    return np.clip(
        softened / 255.0,
        0.0,
        1.0,
    )


def save_blur_preview(
    frame: np.ndarray,
    mask: np.ndarray,
    output_path: Path,
    blur_kernel: int,
    feather_pixels: int,
) -> None:
    if blur_kernel % 2 == 0:
        blur_kernel += 1

    blurred = cv2.GaussianBlur(
        frame,
        (blur_kernel, blur_kernel),
        0,
    )

    alpha = feather_mask(
        mask,
        feather_pixels,
    )

    alpha_3 = np.repeat(
        alpha[:, :, None],
        3,
        axis=2,
    )

    result = (
        frame.astype(np.float32)
        * (1.0 - alpha_3)
        + blurred.astype(np.float32)
        * alpha_3
    )

    result = np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)

    if not cv2.imwrite(
        str(output_path),
        result,
    ):
        raise RuntimeError(
            f"Could not save {output_path}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create visual validation artifacts "
            "for detector-box-to-SAM segmentation."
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

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "reports/mask-validation"
        ),
    )

    parser.add_argument(
        "--blur-kernel",
        type=int,
        default=61,
    )

    parser.add_argument(
        "--feather-pixels",
        type=int,
        default=12,
    )

    args = parser.parse_args()

    if not args.video.is_file():
        raise FileNotFoundError(
            f"Video not found: {args.video}"
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame = extract_frame(
        video_path=args.video,
        timestamp_seconds=args.timestamp,
    )

    height, width = frame.shape[:2]

    box = clamp_box(
        list(args.box),
        width,
        height,
    )

    print(
        f"Running {args.model} "
        f"on {torch.cuda.get_device_name(0)}..."
    )

    mask = get_sam_mask(
        frame=frame,
        box=box,
        model_name=args.model,
    )

    detector_path = (
        args.output_dir
        / "detector-box.jpg"
    )

    overlay_path = (
        args.output_dir
        / "sam-overlay.jpg"
    )

    blur_path = (
        args.output_dir
        / "blur-preview.jpg"
    )

    save_detector_box(
        frame,
        box,
        detector_path,
    )

    save_mask_overlay(
        frame,
        mask,
        box,
        overlay_path,
    )

    save_blur_preview(
        frame,
        mask,
        blur_path,
        blur_kernel=args.blur_kernel,
        feather_pixels=args.feather_pixels,
    )

    mask_pixels = int(
        np.count_nonzero(mask)
    )

    x1, y1, x2, y2 = box

    prompt_pixels = (
        (x2 - x1)
        * (y2 - y1)
    )

    print()
    print("Visual validation complete")
    print("=" * 60)

    print(
        f"Frame:          "
        f"{width}x{height}"
    )

    print(
        f"Timestamp:      "
        f"{args.timestamp:.3f} sec"
    )

    print(
        f"Prompt box:     "
        f"{box}"
    )

    print(
        f"Mask pixels:    "
        f"{mask_pixels:,}"
    )

    print(
        f"Prompt pixels:  "
        f"{prompt_pixels:,}"
    )

    print(
        f"Mask / prompt:  "
        f"{mask_pixels / prompt_pixels * 100:.2f}%"
    )

    print()
    print("Created:")

    print(
        f"  {detector_path.resolve()}"
    )

    print(
        f"  {overlay_path.resolve()}"
    )

    print(
        f"  {blur_path.resolve()}"
    )

    print()
    print(
        "Review the SAM overlay first, "
        "then inspect the blur preview."
    )


if __name__ == "__main__":
    main()
