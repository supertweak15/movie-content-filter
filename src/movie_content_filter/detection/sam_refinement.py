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
class CandidateResult:
    name: str
    prompt_box: list[int]
    positive_points: list[list[int]]
    negative_points: list[list[int]]
    mask_pixels: int
    box_pixels: int
    mask_to_box_percent: float
    inside_original_box_percent: float
    outside_original_box_percent: float
    boundary_touch_count: int
    inference_ms: float
    score: float


@dataclass
class RefinementReport:
    model: str
    gpu: str
    timestamp_seconds: float
    frame_width: int
    frame_height: int
    original_box: list[int]
    candidates: list[CandidateResult]
    selected_candidate: str
    selected_score: float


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


def shrink_box(
    box: list[int],
    fraction: float,
) -> list[int]:
    x1, y1, x2, y2 = box

    width = x2 - x1
    height = y2 - y1

    dx = int(width * fraction)
    dy = int(height * fraction)

    return [
        x1 + dx,
        y1 + dy,
        x2 - dx,
        y2 - dy,
    ]


def point_prompts(
    box: list[int],
) -> tuple[list[list[int]], list[list[int]]]:
    x1, y1, x2, y2 = box

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    width = x2 - x1
    height = y2 - y1

    positive = [[cx, cy]]

    inset_x = max(5, int(width * 0.08))
    inset_y = max(5, int(height * 0.08))

    negative = [
        [x1 + inset_x, y1 + inset_y],
        [x2 - inset_x, y1 + inset_y],
        [x1 + inset_x, y2 - inset_y],
        [x2 - inset_x, y2 - inset_y],
    ]

    return positive, negative


def select_largest_mask(
    results,
    prompt_name: str,
) -> np.ndarray:
    if not results or results[0].masks is None:
        raise RuntimeError(
            f"SAM returned no mask for {prompt_name}."
        )

    masks = results[0].masks.data

    if masks.shape[0] < 1:
        raise RuntimeError(
            f"SAM returned an empty mask collection "
            f"for {prompt_name}."
        )

    areas = masks.sum(dim=(1, 2))
    index = int(torch.argmax(areas).item())

    return (
        masks[index]
        .detach()
        .float()
        .cpu()
        .numpy()
        > 0.5
    )


def run_box_prompt(
    model: SAM,
    frame: np.ndarray,
    box: list[int],
) -> tuple[np.ndarray, float]:
    torch.cuda.synchronize()

    started = time.perf_counter()

    results = model.predict(
        source=frame,
        bboxes=[box],
        device=0,
        verbose=False,
        save=False,
    )

    torch.cuda.synchronize()

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000.0

    mask = select_largest_mask(
        results,
        "box prompt",
    )

    return mask, elapsed_ms


def run_point_prompt(
    model: SAM,
    frame: np.ndarray,
    positive: list[list[int]],
    negative: list[list[int]],
) -> tuple[np.ndarray, float]:
    points = positive + negative

    labels = (
        [1] * len(positive)
        + [0] * len(negative)
    )

    torch.cuda.synchronize()

    started = time.perf_counter()

    results = model.predict(
        source=frame,
        points=points,
        labels=labels,
        device=0,
        verbose=False,
        save=False,
    )

    torch.cuda.synchronize()

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000.0

    mask = select_largest_mask(
        results,
        "point prompt",
    )

    return mask, elapsed_ms


def mask_metrics(
    mask: np.ndarray,
    candidate_box: list[int],
    original_box: list[int],
) -> tuple[int, int, float, float, float, int]:
    mask_pixels = int(
        np.count_nonzero(mask)
    )

    x1, y1, x2, y2 = candidate_box

    box_pixels = max(
        1,
        (x2 - x1) * (y2 - y1),
    )

    mask_to_box = (
        mask_pixels / box_pixels
    ) * 100.0

    ox1, oy1, ox2, oy2 = original_box

    inside_mask = mask[
        oy1:oy2,
        ox1:ox2,
    ]

    inside_pixels = int(
        np.count_nonzero(inside_mask)
    )

    outside_pixels = max(
        0,
        mask_pixels - inside_pixels,
    )

    inside_percent = (
        inside_pixels / max(mask_pixels, 1)
    ) * 100.0

    outside_percent = (
        outside_pixels / max(mask_pixels, 1)
    ) * 100.0

    touches = 0

    if np.any(mask[oy1, ox1:ox2]):
        touches += 1

    if np.any(mask[oy2 - 1, ox1:ox2]):
        touches += 1

    if np.any(mask[oy1:oy2, ox1]):
        touches += 1

    if np.any(mask[oy1:oy2, ox2 - 1]):
        touches += 1

    return (
        mask_pixels,
        box_pixels,
        mask_to_box,
        inside_percent,
        outside_percent,
        touches,
    )


def candidate_score(
    mask_to_box_percent: float,
    inside_percent: float,
    outside_percent: float,
    boundary_touch_count: int,
) -> float:
    score = 100.0

    if mask_to_box_percent > 95:
        score -= 40

    elif mask_to_box_percent > 85:
        score -= 25

    elif mask_to_box_percent > 70:
        score -= 8

    score -= min(
        35.0,
        outside_percent * 1.5,
    )

    if inside_percent >= 98:
        score += 10

    elif inside_percent >= 95:
        score += 5

    score -= boundary_touch_count * 3

    return round(score, 2)


def evaluate_candidate(
    name: str,
    mask: np.ndarray,
    candidate_box: list[int],
    original_box: list[int],
    positive: list[list[int]],
    negative: list[list[int]],
    inference_ms: float,
) -> CandidateResult:
    (
        mask_pixels,
        box_pixels,
        mask_to_box,
        inside_percent,
        outside_percent,
        boundary_touches,
    ) = mask_metrics(
        mask,
        candidate_box,
        original_box,
    )

    score = candidate_score(
        mask_to_box_percent=mask_to_box,
        inside_percent=inside_percent,
        outside_percent=outside_percent,
        boundary_touch_count=boundary_touches,
    )

    return CandidateResult(
        name=name,
        prompt_box=candidate_box,
        positive_points=positive,
        negative_points=negative,
        mask_pixels=mask_pixels,
        box_pixels=box_pixels,
        mask_to_box_percent=round(
            mask_to_box,
            2,
        ),
        inside_original_box_percent=round(
            inside_percent,
            2,
        ),
        outside_original_box_percent=round(
            outside_percent,
            2,
        ),
        boundary_touch_count=boundary_touches,
        inference_ms=round(
            inference_ms,
            2,
        ),
        score=score,
    )


def save_diagnostic(
    frame: np.ndarray,
    mask: np.ndarray,
    original_box: list[int],
    name: str,
    output_dir: Path,
) -> None:
    # Deliberately obscure the source frame.
    # Diagnostic output is intended to show mask geometry,
    # not the original image content.
    background = cv2.GaussianBlur(
        frame,
        (101, 101),
        0,
    )

    diagnostic = background.copy()

    # Replace selected mask pixels with solid cyan.
    diagnostic[mask] = (
        255,
        255,
        0,
    )

    x1, y1, x2, y2 = original_box

    cv2.rectangle(
        diagnostic,
        (x1, y1),
        (x2, y2),
        (0, 255, 255),
        3,
    )

    cv2.putText(
        diagnostic,
        name,
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    output_path = (
        output_dir
        / f"{name}.jpg"
    )

    if not cv2.imwrite(
        str(output_path),
        diagnostic,
    ):
        raise RuntimeError(
            f"Could not save {output_path}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare multiple SAM prompting strategies."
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
            "reports/sam-refinement"
        ),
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this test."
        )

    if not args.video.is_file():
        raise FileNotFoundError(
            f"Video not found: {args.video}"
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame = extract_frame(
        args.video,
        args.timestamp,
    )

    height, width = frame.shape[:2]

    original_box = clamp_box(
        list(args.box),
        width,
        height,
    )

    print(
        f"Loading {args.model} on "
        f"{torch.cuda.get_device_name(0)}..."
    )

    model = SAM(args.model)

    # Warm up CUDA/model on the actual frame.
    model.predict(
        source=frame,
        bboxes=[original_box],
        device=0,
        verbose=False,
        save=False,
    )

    candidates: list[CandidateResult] = []

    masks_for_diagnostics: dict[
        str,
        np.ndarray,
    ] = {}

    box_variants = {
        "box-original": original_box,
        "box-shrink-05": shrink_box(
            original_box,
            0.05,
        ),
        "box-shrink-10": shrink_box(
            original_box,
            0.10,
        ),
        "box-shrink-15": shrink_box(
            original_box,
            0.15,
        ),
    }

    for name, box in box_variants.items():
        mask, inference_ms = run_box_prompt(
            model=model,
            frame=frame,
            box=box,
        )

        candidate = evaluate_candidate(
            name=name,
            mask=mask,
            candidate_box=box,
            original_box=original_box,
            positive=[],
            negative=[],
            inference_ms=inference_ms,
        )

        candidates.append(candidate)

        masks_for_diagnostics[name] = mask

    positive, negative = point_prompts(
        original_box
    )

    try:
        point_mask, point_ms = run_point_prompt(
            model=model,
            frame=frame,
            positive=positive,
            negative=negative,
        )

        point_candidate = evaluate_candidate(
            name="center-positive-edge-negative",
            mask=point_mask,
            candidate_box=original_box,
            original_box=original_box,
            positive=positive,
            negative=negative,
            inference_ms=point_ms,
        )

        candidates.append(
            point_candidate
        )

        masks_for_diagnostics[
            "center-positive-edge-negative"
        ] = point_mask

    except Exception as exc:
        print()
        print(
            "Point-prompt candidate skipped: "
            f"{type(exc).__name__}: {exc}"
        )

    if not candidates:
        raise RuntimeError(
            "No SAM refinement candidate succeeded."
        )

    candidates.sort(
        key=lambda item: item.score,
        reverse=True,
    )

    selected = candidates[0]

    for candidate in candidates:
        save_diagnostic(
            frame=frame,
            mask=masks_for_diagnostics[
                candidate.name
            ],
            original_box=original_box,
            name=candidate.name,
            output_dir=args.output_dir,
        )

    report = RefinementReport(
        model=args.model,
        gpu=torch.cuda.get_device_name(0),
        timestamp_seconds=args.timestamp,
        frame_width=width,
        frame_height=height,
        original_box=original_box,
        candidates=candidates,
        selected_candidate=selected.name,
        selected_score=selected.score,
    )

    report_path = (
        args.output_dir
        / "report.json"
    )

    report_path.write_text(
        json.dumps(
            asdict(report),
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("SAM refinement results")
    print("=" * 78)

    for candidate in candidates:
        print(
            f"{candidate.name:32} "
            f"score={candidate.score:6.2f}  "
            f"mask/box="
            f"{candidate.mask_to_box_percent:6.2f}%  "
            f"outside="
            f"{candidate.outside_original_box_percent:6.2f}%  "
            f"edges="
            f"{candidate.boundary_touch_count}  "
            f"time="
            f"{candidate.inference_ms:7.2f}ms"
        )

    print()
    print(
        f"Selected: {selected.name}"
    )

    print(
        f"Score:    {selected.score:.2f}"
    )

    print(
        f"Report:   {report_path.resolve()}"
    )

    print()
    print(
        "Privacy-safe diagnostic images were "
        "written to:"
    )

    print(
        f"  {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
