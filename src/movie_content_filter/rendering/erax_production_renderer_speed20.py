from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import SAM


@dataclass
class Detection:
    frame_number: int
    confidence: float
    box: list[int]
    class_name: str


@dataclass
class Keyframe:
    local_index: int
    confidence: float
    box: list[int]
    mask: np.ndarray
    class_name: str


@dataclass
class Timings:
    keyframes_seconds: float
    flow_seconds: float
    render_seconds: float
    mux_seconds: float
    total_seconds: float


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Report not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_manual_overrides(
    path: Path | None,
    fps: float,
    start_frame: int,
    end_frame: int,
) -> list[Detection]:
    if path is None:
        return []
    payload = load_json(path)
    detections: list[Detection] = []
    for item in payload.get("overrides", []):
        frame = round(float(item["clip_seconds"]) * fps)
        if not start_frame <= frame <= end_frame:
            continue
        detections.append(
            Detection(
                frame_number=frame,
                confidence=1.0,
                box=[int(value) for value in item["box"]],
                class_name=str(item.get("class_name", "NIPPLE_EXPOSED")),
            )
        )
    return detections


def elapsed_text(seconds: float) -> str:
    seconds = max(0, round(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def progress(stage: str, done: int, total: int, started: float, source_fps: float | None = None) -> None:
    elapsed = max(time.perf_counter() - started, 1e-9)
    fps = done / elapsed
    remaining = (total - done) / fps if fps > 0 else 0.0
    realtime = fps / source_fps if source_fps else 0.0
    extra = f" | {realtime:.3f}x realtime" if source_fps else ""
    print(f"{stage}: {done}/{total} | {fps:.2f} FPS{extra} | ETA {elapsed_text(remaining)}", flush=True)


def clamp_box(box: list[int], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = box
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return [x1, y1, x2, y2]


def shrink_box(box: list[int], fraction: float) -> list[int]:
    x1, y1, x2, y2 = box
    dx = int((x2 - x1) * fraction)
    dy = int((y2 - y1) * fraction)
    return [x1 + dx, y1 + dy, x2 - dx, y2 - dy]


def expand_box_fraction(box: list[int], fraction: float, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = box
    dx = round((x2 - x1) * fraction / 2.0)
    dy = round((y2 - y1) * fraction / 2.0)
    return clamp_box([x1 - dx, y1 - dy, x2 + dx, y2 + dy], width, height)


def box_mask(height: int, width: int, box: list[int]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.bool_)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    return mask


def select_mask(results) -> np.ndarray:
    if not results or results[0].masks is None:
        raise RuntimeError("SAM returned no mask")
    masks = results[0].masks.data
    index = int(torch.argmax(masks.sum(dim=(1, 2))).item())
    return masks[index].detach().float().cpu().numpy() > 0.5


def valid_mask(mask: np.ndarray, box: list[int]) -> bool:
    pixels = int(np.count_nonzero(mask))
    x1, y1, x2, y2 = box
    coverage = pixels / max(1, (x2 - x1) * (y2 - y1)) * 100.0
    return pixels >= 100 and 10.0 <= coverage <= 220.0


def gaussian_kernel_1d(size: int, device: torch.device) -> torch.Tensor:
    if size % 2 == 0:
        size += 1
    sigma = 0.3 * (((size - 1) * 0.5) - 1) + 0.8
    coordinates = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    kernel = torch.exp(-(coordinates * coordinates) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def separable_gaussian(tensor: torch.Tensor, size: int) -> torch.Tensor:
    if size % 2 == 0:
        size += 1
    channels = tensor.shape[1]
    kernel = gaussian_kernel_1d(size, tensor.device)
    horizontal = kernel.view(1, 1, 1, size).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, size, 1).repeat(channels, 1, 1, 1)
    tensor = F.conv2d(tensor, horizontal, padding=(0, size // 2), groups=channels)
    return F.conv2d(tensor, vertical, padding=(size // 2, 0), groups=channels)


def gpu_blur_frame(
    frame: np.ndarray,
    mask: np.ndarray,
    kernel: int,
    feather: int,
    dilation: int,
    device: torch.device,
) -> np.ndarray:
    if kernel % 2 == 0:
        kernel += 1
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return frame

    height, width = mask.shape
    padding = dilation + kernel // 2 + feather + 2
    x1 = max(0, int(xs.min()) - padding)
    y1 = max(0, int(ys.min()) - padding)
    x2 = min(width, int(xs.max()) + 1 + padding)
    y2 = min(height, int(ys.max()) + 1 + padding)

    frame_roi = np.ascontiguousarray(frame[y1:y2, x1:x2])
    mask_roi = np.ascontiguousarray(mask[y1:y2, x1:x2].astype(np.float32))

    with torch.inference_mode():
        image = (
            torch.from_numpy(frame_roi)
            .to(device=device, dtype=torch.float32, non_blocking=True)
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        )
        alpha = (
            torch.from_numpy(mask_roi)
            .to(device=device, dtype=torch.float32, non_blocking=True)
            .unsqueeze(0)
            .unsqueeze(0)
        )

        if dilation > 0:
            dilation_size = dilation * 2 + 1
            alpha = F.max_pool2d(alpha, dilation_size, stride=1, padding=dilation)

        blurred = separable_gaussian(image, kernel)
        feather_size = max(3, feather * 2 + 1)
        alpha = separable_gaussian(alpha, feather_size).clamp_(0.0, 1.0)
        composited = image * (1.0 - alpha) + blurred * alpha
        composited_roi = (
            composited.squeeze(0)
            .permute(1, 2, 0)
            .mul_(255.0)
            .clamp_(0.0, 255.0)
            .to(dtype=torch.uint8)
            .cpu()
            .numpy()
        )

    output = frame.copy()
    output[y1:y2, x1:x2] = composited_roi
    return output

def box_iou(first: list[int], second: list[int]) -> float:
    ix1, iy1 = max(first[0], second[0]), max(first[1], second[1])
    ix2, iy2 = min(first[2], second[2]), min(first[3], second[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    aa = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    ab = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = aa + ab - inter
    return inter / union if union else 0.0


def box_size_similarity(first: list[int], second: list[int]) -> float:
    first_width = max(1, first[2] - first[0])
    first_height = max(1, first[3] - first[1])
    second_width = max(1, second[2] - second[0])
    second_height = max(1, second[3] - second[1])
    width_ratio = min(first_width, second_width) / max(first_width, second_width)
    height_ratio = min(first_height, second_height) / max(first_height, second_height)
    return min(width_ratio, height_ratio)


def consolidate_same_frame_nipples(
    detections: list[Detection],
    maximum_center_distance: float = 60.0,
    minimum_size_similarity: float = 0.70,
) -> tuple[list[Detection], int]:
    by_frame: dict[int, list[Detection]] = {}
    passthrough: list[Detection] = []
    for detection in detections:
        if detection.class_name == "NIPPLE_EXPOSED":
            by_frame.setdefault(detection.frame_number, []).append(detection)
        else:
            passthrough.append(detection)

    consolidated: list[Detection] = []
    removed = 0
    for frame_number in sorted(by_frame):
        frame_detections = sorted(
            by_frame[frame_number],
            key=lambda item: item.confidence,
            reverse=True,
        )
        representatives: list[Detection] = []
        for detection in frame_detections:
            duplicate = any(
                box_center_distance(detection.box, representative.box)
                <= maximum_center_distance
                and box_size_similarity(detection.box, representative.box)
                >= minimum_size_similarity
                for representative in representatives
            )
            if duplicate:
                removed += 1
            else:
                representatives.append(detection)
        consolidated.extend(representatives)

    result = passthrough + consolidated
    result.sort(key=lambda item: (item.frame_number, -item.confidence))
    return result, removed


def load_detections(report: dict[str, Any], start_frame: int, end_frame: int, confidence: float) -> list[Detection]:
    raw = []
    for item in report.get("detections", []):
        class_name = str(item.get("normalized_class", ""))
        if class_name not in {
            "NIPPLE_EXPOSED",
            "MALE_GENITALIA_EXPOSED",
            "FEMALE_GENITALIA_EXPOSED",
            "ANUS_EXPOSED",
            "BUTTOCKS_EXPOSED",
        }:
            continue
        frame = int(item["frame_number"])
        conf = float(item.get("confidence", 0.0))
        if start_frame <= frame <= end_frame and conf >= confidence:
            raw.append(Detection(frame, conf, [int(v) for v in item["box"]], class_name))
    scene_evidence_frames = [
        int(item["frame_number"])
        for item in report.get("detections", [])
        if item.get("normalized_class") == "SEXUAL_ACTIVITY_EVIDENCE"
        and float(item.get("confidence", 0.0)) >= 0.12
    ]
    recovered_nipple_frames = {
        detection.frame_number
        for detection in raw
        if detection.class_name == "NIPPLE_EXPOSED"
        and detection.confidence >= 0.18
        and any(
            abs(frame - detection.frame_number) <= 12
            for frame in scene_evidence_frames
        )
    }

    raw.sort(key=lambda d: (d.frame_number, -d.confidence))

    strong_confidence = max(confidence, 0.25)
    support_frame_gap = 12
    support_iou = 0.10
    filtered: list[Detection] = []

    for detection in raw:
        if (
            detection.confidence >= strong_confidence
            or detection.frame_number in recovered_nipple_frames
        ):
            filtered.append(detection)
            continue

        supported = any(
            other is not detection
            and other.class_name == detection.class_name
            and abs(other.frame_number - detection.frame_number) <= support_frame_gap
            and box_iou(other.box, detection.box) >= support_iou
            for other in raw
        )
        if supported:
            filtered.append(detection)

    raw = filtered
    kept: list[Detection] = []
    for detection in raw:
        same_frame = [
            d for d in kept
            if d.frame_number == detection.frame_number and d.class_name == detection.class_name
        ]
        if not any(box_iou(detection.box, other.box) >= 0.20 for other in same_frame):
            kept.append(detection)
    return kept


def box_center_distance(first: list[int], second: list[int]) -> float:
    first_center = ((first[0] + first[2]) / 2.0, (first[1] + first[3]) / 2.0)
    second_center = ((second[0] + second[2]) / 2.0, (second[1] + second[3]) / 2.0)
    dx = first_center[0] - second_center[0]
    dy = first_center[1] - second_center[1]
    return (dx * dx + dy * dy) ** 0.5


def thin_detections(
    detections: list[Detection],
    minimum_frame_gap: int,
    movement_pixels: float,
    confidence_gain: float,
    match_iou: float,
) -> list[Detection]:
    if minimum_frame_gap <= 1 or not detections:
        return detections

    selected: list[Detection] = []
    tracks: list[Detection] = []
    for detection in detections:
        candidates = [
            previous for previous in tracks
            if previous.class_name == detection.class_name
            and box_iou(previous.box, detection.box) >= match_iou
        ]
        previous = (
            max(candidates, key=lambda item: box_iou(item.box, detection.box))
            if candidates else None
        )
        keep = previous is None
        if previous is not None:
            frame_gap = detection.frame_number - previous.frame_number
            moved = box_center_distance(previous.box, detection.box) >= movement_pixels
            improved = detection.confidence >= previous.confidence + confidence_gain
            keep = frame_gap >= minimum_frame_gap or moved or improved
        if keep:
            selected.append(detection)
            if previous is not None:
                tracks.remove(previous)
            tracks.append(detection)
    return selected


def load_frames(source: Path, start_frame: int, end_frame: int) -> tuple[list[np.ndarray], float, int, int]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {source}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(start_frame, end_frame + 1):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames, fps, width, height


def create_keyframes(frames: list[np.ndarray], detections: list[Detection], start_frame: int,
                     model_name: str, width: int, height: int, prompt_shrink: float) -> tuple[list[Keyframe], int, float]:
    model = SAM(model_name)
    keyframes = []
    failures = 0
    started = time.perf_counter()
    total = len(detections)
    for index, detection in enumerate(detections, 1):
        local = detection.frame_number - start_frame
        if not 0 <= local < len(frames):
            continue
        box = clamp_box(detection.box, width, height)
        if detection.class_name in {"ANUS_EXPOSED", "BUTTOCKS_EXPOSED"}:
            box = expand_box_fraction(box, 0.15, width, height)
        prompt = clamp_box(shrink_box(box, prompt_shrink), width, height)
        try:
            results = model.predict(source=frames[local], bboxes=[prompt], device=0, verbose=False, save=False)
            mask = select_mask(results)
            if not valid_mask(mask, prompt):
                raise ValueError("SAM geometry rejected")
        except Exception:
            failures += 1
            expanded = clamp_box([box[0] - 12, box[1] - 12, box[2] + 12, box[3] + 12], width, height)
            mask = box_mask(height, width, expanded)
        keyframes.append(Keyframe(local, detection.confidence, box, mask, detection.class_name))
        if index % 10 == 0 or index == total:
            progress("SAM keyframes", index, total, started)
    return keyframes, failures, time.perf_counter() - started


def farneback(current_gray: np.ndarray, source_gray: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        current_gray, source_gray, None,
        pyr_scale=0.5, levels=3, winsize=21, iterations=3,
        poly_n=5, poly_sigma=1.2, flags=0,
    )


def precompute_flows(
    frames: list[np.ndarray],
    fps: float,
    flow_scale: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[bool], float]:
    """Build a low-memory optical-flow cache.

    Avoids retaining full-resolution and scaled grayscale copies of the entire
    scene. Each adjacent frame pair is converted on demand, and cached flow is
    stored as float16. OpenCV calculations still run in float32.
    """
    if not 0.25 <= flow_scale <= 1.0:
        raise ValueError("--flow-scale must be between 0.25 and 1.0")
    if len(frames) < 2:
        return [], [], [], 0.0

    full_height, full_width = frames[0].shape[:2]
    flow_width = max(16, round(full_width * flow_scale))
    flow_height = max(16, round(full_height * flow_scale))
    forward: list[np.ndarray] = []
    backward: list[np.ndarray] = []
    cuts: list[bool] = []
    started = time.perf_counter()
    total = len(frames) - 1

    previous_full = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    previous_scaled = cv2.resize(
        previous_full, (flow_width, flow_height), interpolation=cv2.INTER_AREA
    )
    previous_cut = cv2.resize(previous_full, (160, 90), interpolation=cv2.INTER_AREA)

    for index in range(total):
        current_full = cv2.cvtColor(frames[index + 1], cv2.COLOR_BGR2GRAY)
        current_scaled = cv2.resize(
            current_full, (flow_width, flow_height), interpolation=cv2.INTER_AREA
        )
        current_cut = cv2.resize(
            current_full, (160, 90), interpolation=cv2.INTER_AREA
        )
        cuts.append(float(np.mean(cv2.absdiff(previous_cut, current_cut))) >= 35.0)

        # Farneback works in float32 internally. float16 storage halves cache RAM.
        forward.append(farneback(current_scaled, previous_scaled).astype(np.float16))
        backward.append(farneback(previous_scaled, current_scaled).astype(np.float16))

        previous_full = current_full
        previous_scaled = current_scaled
        previous_cut = current_cut
        done = index + 1
        if done % 25 == 0 or done == total:
            progress("Optical flow", done, total, started, fps)

    return forward, backward, cuts, time.perf_counter() - started

def warp(mask: np.ndarray, flow: np.ndarray) -> np.ndarray:
    full_height, full_width = mask.shape
    flow_height, flow_width = flow.shape[:2]
    working_mask = (
        cv2.resize(mask.astype(np.uint8), (flow_width, flow_height), interpolation=cv2.INTER_NEAREST)
        if (flow_width, flow_height) != (full_width, full_height)
        else mask.astype(np.uint8)
    )
    gx, gy = np.meshgrid(np.arange(flow_width, dtype=np.float32), np.arange(flow_height, dtype=np.float32))
    flow_x = flow[..., 0].astype(np.float32, copy=False)
    flow_y = flow[..., 1].astype(np.float32, copy=False)
    warped = cv2.remap(
        working_mask, gx + flow_x, gy + flow_y, cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    warped = cv2.morphologyEx(
        warped, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    if (flow_width, flow_height) != (full_width, full_height):
        warped = cv2.resize(warped, (full_width, full_height), interpolation=cv2.INTER_NEAREST)
    return warped > 0

def propagate(keyframe: Keyframe, target: int, forward: list[np.ndarray], backward: list[np.ndarray],
              cuts: list[bool]) -> np.ndarray | None:
    mask = keyframe.mask.copy()
    initial = max(1, int(np.count_nonzero(mask)))
    if target > keyframe.local_index:
        for index in range(keyframe.local_index, target):
            if cuts[index]:
                return None
            mask = warp(mask, forward[index])
    elif target < keyframe.local_index:
        for index in range(keyframe.local_index - 1, target - 1, -1):
            if cuts[index]:
                return None
            mask = warp(mask, backward[index])
    area = int(np.count_nonzero(mask))
    return mask if area >= 100 and 0.30 <= area / initial <= 3.0 else None


def nearest(keyframes: list[Keyframe], index: int, max_distance: int) -> tuple[Keyframe | None, Keyframe | None]:
    before = [k for k in keyframes if k.local_index <= index and index - k.local_index <= max_distance]
    after = [k for k in keyframes if k.local_index >= index and k.local_index - index <= max_distance]
    return (max(before, key=lambda k: k.local_index) if before else None,
            min(after, key=lambda k: k.local_index) if after else None)


def torso_mask(height: int, width: int) -> np.ndarray:
    return box_mask(height, width, [width // 5, height // 4, width * 4 // 5, height * 4 // 5])


def build_spatial_tracks(
    keyframes: list[Keyframe],
    maximum_frame_gap: int = 12,
    minimum_iou: float = 0.10,
    maximum_center_distance: float = 220.0,
) -> list[list[Keyframe]]:
    tracks: list[list[Keyframe]] = []

    for keyframe in sorted(keyframes, key=lambda item: item.local_index):
        candidates: list[tuple[float, float, list[Keyframe]]] = []

        for track in tracks:
            previous = track[-1]
            frame_gap = keyframe.local_index - previous.local_index
            # Same-frame anatomy detections must never share one spatial track.
            # propagate_track_masks stores exact masks by frame index, so allowing
            # frame_gap == 0 would cause one simultaneous region to overwrite another.
            if frame_gap <= 0 or frame_gap > maximum_frame_gap:
                continue
            if previous.class_name != keyframe.class_name:
                continue

            overlap = box_iou(previous.box, keyframe.box)
            distance = box_center_distance(previous.box, keyframe.box)
            if overlap >= minimum_iou or distance <= maximum_center_distance:
                candidates.append((overlap, -distance, track))

        if candidates:
            _, _, best_track = max(
                candidates,
                key=lambda item: (item[0], item[1]),
            )
            best_track.append(keyframe)
        else:
            tracks.append([keyframe])

    return tracks


def mask_geometry(mask: np.ndarray) -> tuple[float, float, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0, 0.0, 0
    return float(xs.mean()), float(ys.mean()), int(len(xs))


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = int(np.count_nonzero(first & second))
    union = int(np.count_nonzero(first | second))
    return intersection / union if union else 0.0


def mask_transition_valid(
    previous: np.ndarray,
    candidate: np.ndarray,
    maximum_centroid_jump: float = 45.0,
    minimum_area_ratio: float = 0.55,
    maximum_area_ratio: float = 1.80,
) -> bool:
    previous_x, previous_y, previous_area = mask_geometry(previous)
    candidate_x, candidate_y, candidate_area = mask_geometry(candidate)
    if previous_area < 100 or candidate_area < 100:
        return False
    dx = candidate_x - previous_x
    dy = candidate_y - previous_y
    distance = (dx * dx + dy * dy) ** 0.5
    area_ratio = candidate_area / previous_area
    return (
        distance <= maximum_centroid_jump
        and minimum_area_ratio <= area_ratio <= maximum_area_ratio
    )


def propagate_track_masks(
    track: list[Keyframe],
    total: int,
    forward: list[np.ndarray],
    backward: list[np.ndarray],
    cuts: list[bool],
    height: int,
    width: int,
    max_distance: int,
) -> list[np.ndarray | None]:
    exact: dict[int, np.ndarray] = {}
    for keyframe in track:
        if keyframe.local_index in exact:
            raise RuntimeError(
                "Spatial track contains duplicate frame index "
                f"{keyframe.local_index}; simultaneous regions must be separate tracks"
            )
        exact[keyframe.local_index] = keyframe.mask

    forward_masks: list[np.ndarray | None] = [None] * total
    current_mask: np.ndarray | None = None
    last_seed = -10**9

    for index in range(total):
        seed = exact.get(index)
        if seed is not None:
            selected_seed = seed.copy()
            if (
                current_mask is not None
                and index > 0
                and not cuts[index - 1]
            ):
                predicted = warp(current_mask, forward[index - 1])
                if (
                    mask_transition_valid(current_mask, predicted)
                    and mask_iou(predicted, selected_seed) < 0.15
                ):
                    selected_seed = predicted
            current_mask = selected_seed
            last_seed = index
            forward_masks[index] = current_mask.copy()
            continue
        if (
            current_mask is not None
            and index - last_seed <= max_distance
            and index > 0
            and not cuts[index - 1]
        ):
            previous_mask = current_mask
            candidate_mask = warp(previous_mask, forward[index - 1])
            if mask_transition_valid(previous_mask, candidate_mask):
                current_mask = candidate_mask
                forward_masks[index] = current_mask.copy()
            else:
                current_mask = None
        else:
            current_mask = None

    backward_masks: list[np.ndarray | None] = [None] * total
    current_mask = None
    next_seed = 10**9

    for index in range(total - 1, -1, -1):
        seed = exact.get(index)
        if seed is not None:
            selected_seed = seed.copy()
            if (
                current_mask is not None
                and index < total - 1
                and not cuts[index]
            ):
                predicted = warp(current_mask, backward[index])
                if (
                    mask_transition_valid(current_mask, predicted)
                    and mask_iou(predicted, selected_seed) < 0.15
                ):
                    selected_seed = predicted
            current_mask = selected_seed
            next_seed = index
            backward_masks[index] = current_mask.copy()
            continue
        if (
            current_mask is not None
            and next_seed - index <= max_distance
            and index < total - 1
            and not cuts[index]
        ):
            previous_mask = current_mask
            candidate_mask = warp(previous_mask, backward[index])
            if mask_transition_valid(previous_mask, candidate_mask):
                current_mask = candidate_mask
                backward_masks[index] = current_mask.copy()
            else:
                current_mask = None
        else:
            current_mask = None

    result: list[np.ndarray | None] = [None] * total
    for index in range(total):
        masks = [
            mask
            for mask in (forward_masks[index], backward_masks[index])
            if mask is not None
        ]
        if not masks:
            continue
        combined = np.zeros((height, width), dtype=np.bool_)
        for mask in masks:
            combined |= mask
        result[index] = combined

    return result


def render(
    frames: list[np.ndarray],
    fps: float,
    keyframes: list[Keyframe],
    forward: list[np.ndarray],
    backward: list[np.ndarray],
    cuts: list[bool],
    silent: Path,
    width: int,
    height: int,
    max_flow_seconds: float,
    nipple_max_flow_seconds: float | None,
    dilation: int,
    blur_kernel: int,
    feather: int,
    failsafe_start: float,
    device: torch.device,
) -> tuple[int, int, int, int, int, float]:
    writer = cv2.VideoWriter(
        str(silent), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create intermediate video")

    max_distance = round(max_flow_seconds * fps)
    total = len(frames)
    started = time.perf_counter()
    blurred = forward_uses = backward_uses = failsafe = 0

    spatial_tracks = build_spatial_tracks(keyframes)
    propagated_tracks = []
    nipple_max_distance = (
        round(nipple_max_flow_seconds * fps)
        if nipple_max_flow_seconds is not None
        else max_distance
    )
    for track in spatial_tracks:
        track_max_distance = (
            nipple_max_distance
            if track and track[0].class_name == "NIPPLE_EXPOSED"
            else max_distance
        )
        propagated_tracks.append(
            propagate_track_masks(
                track=track,
                total=total,
                forward=forward,
                backward=backward,
                cuts=cuts,
                height=height,
                width=width,
                max_distance=track_max_distance,
            )
        )

    print(
        f"Spatial mask tracks: {len(spatial_tracks)} "
        f"from {len(keyframes)} retained keyframes",
        flush=True,
    )

    try:
        for index, frame in enumerate(frames):
            masks = [
                track_masks[index]
                for track_masks in propagated_tracks
                if track_masks[index] is not None
            ]

            if (
                failsafe_start >= 0.0
                and index / fps >= failsafe_start
                and not masks
            ):
                masks.append(torso_mask(height, width))
                failsafe += 1

            output = frame
            if masks:
                combined = np.zeros((height, width), dtype=np.bool_)
                for mask in masks:
                    combined |= mask
                combined = cv2.morphologyEx(
                    combined.astype(np.uint8),
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                ) > 0
                output = gpu_blur_frame(
                    frame, combined, blur_kernel, feather, dilation, device
                )
                blurred += 1

            writer.write(output)

            done = index + 1
            if done % 25 == 0 or done == total:
                progress("Render", done, total, started, fps)
    finally:
        writer.release()

    return total, blurred, forward_uses, backward_uses, failsafe, time.perf_counter() - started

def run_command(command: list[str], description: str) -> subprocess.CompletedProcess:
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"{description} failed:\n{result.stderr}")
    return result


def validate_media(ffprobe: str, path: Path) -> dict[str, Any]:
    probe = run_command([
        ffprobe, "-v", "error", "-print_format", "json", "-show_streams",
        "-show_format", str(path),
    ], "ffprobe")
    payload = json.loads(probe.stdout)
    streams = payload.get("streams", [])
    if not any(stream.get("codec_type") == "video" for stream in streams):
        raise RuntimeError(f"Validated media has no video stream: {path}")
    if path.stat().st_size <= 0:
        raise RuntimeError(f"Validated media is empty: {path}")
    return payload


def mux(source: Path, silent: Path, output: Path, start: float, end: float) -> tuple[dict[str, Any], float]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe must be on PATH")
    duration = end - start
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial.mkv")
    started = time.perf_counter()
    last_error: Exception | None = None
    with tempfile.TemporaryDirectory(prefix="clean-audio-mux-") as temporary:
        clean_audio = Path(temporary) / "clean-audio.m4a"
        run_command([
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-i", str(source), "-t", f"{duration:.6f}",
            "-map", "0:a:0?", "-map_metadata", "-1", "-map_chapters", "-1",
            "-af", "asetpts=PTS-STARTPTS", "-c:a", "aac", "-b:a", "640k",
            str(clean_audio),
        ], "Clean audio extraction")
        audio_probe = run_command([
            ffprobe, "-v", "error", "-print_format", "json", "-show_streams",
            "-show_format", str(clean_audio),
        ], "clean audio ffprobe")
        audio_payload = json.loads(audio_probe.stdout)
        if not any(stream.get("codec_type") == "audio" for stream in audio_payload.get("streams", [])):
            raise RuntimeError("Clean audio extraction produced no audio stream")
        for attempt in range(1, 3):
            partial.unlink(missing_ok=True)
            try:
                run_command([
                    ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
                    "-i", str(silent), "-i", str(clean_audio),
                    "-map", "0:v:0", "-map", "1:a:0?",
                    "-map_metadata", "-1", "-map_chapters", "-1",
                    "-c:v", "hevc_nvenc", "-preset", "p6", "-cq", "20",
                    "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", str(partial),
                ], f"Clean-audio NVENC output attempt {attempt}")
                probe = validate_media(ffprobe, partial)
                output.unlink(missing_ok=True)
                partial.replace(output)
                return probe, time.perf_counter() - started
            except Exception as error:
                last_error = error
                partial.unlink(missing_ok=True)
                if attempt < 2:
                    print(
                        f"Clean-audio mux validation failed on attempt {attempt}; "
                        f"retrying once: {error}", flush=True,
                    )
    raise RuntimeError(f"Clean-audio atomic mux failed after 2 attempts: {last_error}")



def create_keyframes_from_source(
    source: Path, detections: list[Detection], start_frame: int, end_frame: int,
    model_name: str, width: int, height: int, prompt_shrink: float,
) -> tuple[list[Keyframe], int, float]:
    """Create SAM anchors while retaining only requested source frames."""
    model = SAM(model_name)
    wanted: dict[int, list[Detection]] = {}
    for detection in detections:
        wanted.setdefault(detection.frame_number, []).append(detection)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {source}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    keyframes: list[Keyframe] = []
    failures = 0
    processed = 0
    total = len(detections)
    started = time.perf_counter()
    try:
        for absolute_frame in range(start_frame, end_frame + 1):
            ok, frame = capture.read()
            if not ok:
                break
            for detection in wanted.get(absolute_frame, []):
                local = absolute_frame - start_frame
                box = clamp_box(detection.box, width, height)
                if detection.class_name in {"ANUS_EXPOSED", "BUTTOCKS_EXPOSED"}:
                    box = expand_box_fraction(box, 0.15, width, height)
                prompt = clamp_box(shrink_box(box, prompt_shrink), width, height)
                try:
                    results = model.predict(source=frame, bboxes=[prompt], device=0, verbose=False, save=False)
                    mask = select_mask(results)
                    if not valid_mask(mask, prompt):
                        raise ValueError("SAM geometry rejected")
                except Exception:
                    failures += 1
                    expanded = clamp_box([box[0]-12, box[1]-12, box[2]+12, box[3]+12], width, height)
                    mask = box_mask(height, width, expanded)
                keyframes.append(Keyframe(local, detection.confidence, box, mask, detection.class_name))
                processed += 1
                if processed % 10 == 0 or processed == total:
                    progress("SAM keyframes", processed, total, started)
    finally:
        capture.release()
    return keyframes, failures, time.perf_counter() - started


def render_chunked(
    source: Path, start_frame: int, end_frame: int, fps: float,
    keyframes: list[Keyframe], silent: Path, width: int, height: int,
    flow_scale: float, chunk_seconds: float, overlap_seconds: float,
    max_flow_seconds: float, nipple_max_flow_seconds: float | None,
    dilation: int, blur_kernel: int, feather: int, failsafe_start: float,
    device: torch.device,
) -> tuple[int, int, int, int, int, float, float, int]:
    """Bound RAM by decoding, flowing, rendering, and releasing one chunk at a time."""
    total = end_frame - start_frame + 1
    chunk_frames = max(2, round(chunk_seconds * fps))
    overlap_frames = max(1, round(overlap_seconds * fps))
    writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not create intermediate video")
    tracks = build_spatial_tracks(keyframes)
    print(f"Spatial mask tracks: {len(tracks)} from {len(keyframes)} retained keyframes", flush=True)
    written = blurred = failsafe = 0
    flow_seconds = render_seconds = 0.0
    chunk_count = 0
    try:
        for core_start in range(0, total, chunk_frames):
            core_end = min(total, core_start + chunk_frames)
            ext_start = max(0, core_start - overlap_frames)
            ext_end = min(total, core_end + overlap_frames)
            frames, _, _, _ = load_frames(
                source, start_frame + ext_start, start_frame + ext_end - 1
            )
            if not frames:
                raise RuntimeError(f"Could not decode chunk beginning at scene frame {core_start}")
            forward, backward, cuts, chunk_flow_seconds = precompute_flows(frames, fps, flow_scale)
            flow_seconds += chunk_flow_seconds
            propagated_tracks: list[list[np.ndarray | None]] = []
            normal_distance = round(max_flow_seconds * fps)
            nipple_distance = round((nipple_max_flow_seconds if nipple_max_flow_seconds is not None else max_flow_seconds) * fps)
            for track in tracks:
                local_track = [
                    Keyframe(k.local_index - ext_start, k.confidence, k.box, k.mask, k.class_name)
                    for k in track
                    if ext_start <= k.local_index < ext_end
                ]
                if not local_track:
                    continue
                distance = nipple_distance if local_track[0].class_name == "NIPPLE_EXPOSED" else normal_distance
                propagated_tracks.append(propagate_track_masks(
                    local_track, len(frames), forward, backward, cuts,
                    height, width, distance,
                ))
            render_started = time.perf_counter()
            for global_index in range(core_start, core_end):
                local_index = global_index - ext_start
                frame = frames[local_index]
                masks = [m[local_index] for m in propagated_tracks if m[local_index] is not None]
                if failsafe_start >= 0.0 and global_index / fps >= failsafe_start and not masks:
                    masks.append(torso_mask(height, width)); failsafe += 1
                output = frame
                if masks:
                    combined = np.zeros((height, width), dtype=np.bool_)
                    for mask in masks:
                        combined |= mask
                    combined = cv2.morphologyEx(
                        combined.astype(np.uint8), cv2.MORPH_CLOSE,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                    ) > 0
                    output = gpu_blur_frame(frame, combined, blur_kernel, feather, dilation, device)
                    blurred += 1
                writer.write(output); written += 1
            render_seconds += time.perf_counter() - render_started
            chunk_count += 1
            print(
                f"Chunk {chunk_count}: core {core_start}:{core_end} | "
                f"extended {ext_start}:{ext_end} | written {written}/{total}",
                flush=True,
            )
            del frames, forward, backward, cuts, propagated_tracks
    finally:
        writer.release()
    return written, blurred, 0, 0, failsafe, render_seconds, flow_seconds, chunk_count

def main() -> None:
    parser = argparse.ArgumentParser(description="GPU render + Sequential propagation + GPU render + ROI + half-resolution-flow renderer with FPS metrics.")
    parser.add_argument("source_video", type=Path)
    parser.add_argument("--detections", type=Path, default=Path("erax-lowlight-results.json"))
    parser.add_argument("--movie-offset", type=float, default=170.0)
    parser.add_argument("--scene-start", type=float, default=8.0)
    parser.add_argument("--scene-end", type=float, default=38.0)
    parser.add_argument(
        "--manual-overrides",
        type=Path,
        default=None,
        help=(
            "Optional JSON containing narrow manual spatial keyframes "
            "for known detector blind spots."
        ),
    )
    parser.add_argument("--model", default="sam2.1_t.pt")
    parser.add_argument("--minimum-keyframe-confidence", type=float, default=0.12)
    parser.add_argument("--keyframe-min-gap", type=int, default=6)
    parser.add_argument("--keyframe-movement-pixels", type=float, default=48.0)
    parser.add_argument("--keyframe-confidence-gain", type=float, default=0.08)
    parser.add_argument("--keyframe-match-iou", type=float, default=0.20)
    parser.add_argument("--prompt-shrink", type=float, default=0.05)
    parser.add_argument(
        "--max-flow-seconds",
        type=float,
        default=0.5,
        help=(
            "Maximum propagation distance from an exact SAM keyframe. "
            "Short-propagation test profile defaults to 0.5 seconds."
        ),
    )
    parser.add_argument(
        "--nipple-max-flow-seconds",
        type=float,
        default=None,
        help=(
            "Optional scene-cut-bounded propagation distance for NIPPLE_EXPOSED "
            "tracks only. Defaults to --max-flow-seconds when omitted."
        ),
    )
    parser.add_argument("--flow-scale", type=float, default=0.333)
    parser.add_argument("--flow-chunk-seconds", type=float, default=20.0)
    parser.add_argument(
        "--flow-overlap-seconds", type=float, default=None,
        help="Chunk overlap; defaults to the largest configured propagation distance.",
    )
    parser.add_argument("--safety-dilation", type=int, default=18)
    parser.add_argument("--blur-kernel", type=int, default=401)
    parser.add_argument("--feather", type=int, default=12)
    parser.add_argument(
        "--late-failsafe-start",
        type=float,
        default=-1.0,
        help=(
            "Enable broad torso fallback at this scene-relative second. "
            "Disabled by default; pass a non-negative value explicitly."
        ),
    )
    parser.add_argument("--output", type=Path,
                        default=Path("reports/lowlight-scene/erax-production-thinned-401-d18.mkv"))
    parser.add_argument("--report", type=Path,
                        default=Path("reports/lowlight-scene/erax-production-thinned-401-d18-report.json"))
    args = parser.parse_args()

    if args.max_flow_seconds < 0:
        raise ValueError("--max-flow-seconds must be non-negative")
    if args.nipple_max_flow_seconds is not None and args.nipple_max_flow_seconds < 0:
        raise ValueError("--nipple-max-flow-seconds must be non-negative")
    if args.flow_chunk_seconds <= 0:
        raise ValueError("--flow-chunk-seconds must be greater than zero")
    if args.flow_overlap_seconds is not None and args.flow_overlap_seconds < 0:
        raise ValueError("--flow-overlap-seconds must be non-negative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda:0")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    overall_started = time.perf_counter()
    capture = cv2.VideoCapture(str(args.source_video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {args.source_video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    start_frame = round(args.scene_start * fps)
    end_frame = round(args.scene_end * fps)
    probe_capture = cv2.VideoCapture(str(args.source_video))
    width = int(probe_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(probe_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    probe_capture.release()
    total_scene_frames = end_frame - start_frame + 1
    raw_detections = load_detections(
        load_json(args.detections), start_frame, end_frame,
        args.minimum_keyframe_confidence,
    )
    manual_overrides = load_manual_overrides(
        args.manual_overrides,
        fps,
        start_frame,
        end_frame,
    )
    raw_detections.extend(manual_overrides)
    raw_detections.sort(key=lambda item: (item.frame_number, -item.confidence))
    raw_detection_count_before_consolidation = len(raw_detections)
    raw_detections, same_frame_nipple_duplicates_removed = (
        consolidate_same_frame_nipples(raw_detections)
    )

    detections = thin_detections(
        raw_detections,
        args.keyframe_min_gap,
        args.keyframe_movement_pixels,
        args.keyframe_confidence_gain,
        args.keyframe_match_iou,
    )

    print("EraX production GPU renderer - flow050 + anchor stabilization")
    print("=" * 78)
    print(
        f"Frames: {total_scene_frames} | Source FPS: {fps:.2f} | "
        f"Raw keyframes: {len(raw_detections)} | Retained: {len(detections)} | "
        f"Removed: {len(raw_detections) - len(detections)}"
    )
    keyframes, failures, keyframe_seconds = create_keyframes_from_source(
        args.source_video, detections, start_frame, end_frame,
        args.model, width, height, args.prompt_shrink,
    )
    print(f"Optical-flow scale:      {args.flow_scale:.2f} ({round(width * args.flow_scale)}x{round(height * args.flow_scale)})")
    overlap_seconds = (
        args.flow_overlap_seconds
        if args.flow_overlap_seconds is not None
        else max(args.max_flow_seconds, args.nipple_max_flow_seconds or args.max_flow_seconds)
    )
    with tempfile.TemporaryDirectory(prefix="optimized-flow-chunked-") as temporary:
        silent = Path(temporary) / "silent.avi"
        (written, blurred, forward_uses, backward_uses, failsafe,
         render_seconds, flow_seconds, flow_chunk_count) = render_chunked(
            args.source_video, start_frame, end_frame, fps, keyframes, silent, width, height,
            args.flow_scale, args.flow_chunk_seconds, overlap_seconds,
            args.max_flow_seconds, args.nipple_max_flow_seconds,
            args.safety_dilation, args.blur_kernel, args.feather,
            args.late_failsafe_start, device,
        )
        probe, mux_seconds = mux(args.source_video, silent, args.output,
                                 args.scene_start, args.scene_end)

    total_seconds = time.perf_counter() - overall_started
    processing_fps = written / total_seconds
    realtime = processing_fps / fps
    timings = Timings(keyframe_seconds, flow_seconds, render_seconds, mux_seconds, total_seconds)
    payload = {
        "source_fps": fps,
        "production_profile": "erax_sam_sequential_cuda_chunked_speed20",
        "supported_spatial_classes": [
            "NIPPLE_EXPOSED",
            "MALE_GENITALIA_EXPOSED",
            "FEMALE_GENITALIA_EXPOSED",
            "ANUS_EXPOSED",
            "BUTTOCKS_EXPOSED",
        ],
        "temporal_smoothing_frames": 0,
        "same_frame_nipple_consolidation": {
            "enabled": True,
            "input_detections": raw_detection_count_before_consolidation,
            "duplicates_removed": same_frame_nipple_duplicates_removed,
            "minimum_iou": None,
            "maximum_center_distance_pixels": 60.0,
            "minimum_size_similarity": 0.70,
            "representative": "highest_confidence",
        },
        "keyframe_thinning": {
            "raw_detections": len(raw_detections),
            "retained_detections": len(detections),
            "removed_detections": len(raw_detections) - len(detections),
            "minimum_frame_gap": args.keyframe_min_gap,
            "movement_pixels": args.keyframe_movement_pixels,
            "confidence_gain": args.keyframe_confidence_gain,
            "match_iou": args.keyframe_match_iou,
        },
        "context_guessing": False,
        "seed_filter": {
            "strong_confidence": 0.25,
            "weak_support_frame_gap": 12,
            "weak_support_iou": 0.10,
        },
        "propagation_mode": "independent_spatial_tracks",
        "nipple_scene_evidence_recovery": {
            "minimum_confidence": 0.18,
            "scene_evidence_frame_radius": 12,
            "minimum_scene_evidence_confidence": 0.12,
            "maximum_flow_seconds": (
                args.nipple_max_flow_seconds
                if args.nipple_max_flow_seconds is not None
                else args.max_flow_seconds
            ),
            "scene_cut_bounded": True,
        },
        "spatial_track_maximum_frame_gap": 12,
        "spatial_track_minimum_iou": 0.10,
        "spatial_track_maximum_center_distance": 220.0,
        "broad_torso_failsafe_enabled": args.late_failsafe_start >= 0.0,
        "maximum_flow_seconds": args.max_flow_seconds,
        "short_propagation_test_profile": args.nipple_max_flow_seconds is None,
        "exact_anchor_stabilization": {
            "enabled": True,
            "minimum_predicted_vs_sam_iou": 0.15,
            "disagreement_action": "keep_flow_prediction",
            "default_anchor_gap_frames": args.keyframe_min_gap,
        },
        "mask_transition_stabilization": {
            "enabled": True,
            "maximum_centroid_jump_pixels": 45.0,
            "minimum_area_ratio": 0.55,
            "maximum_area_ratio": 1.80,
            "extends_mask_lifetime": False,
        },
        "supplemental_detectors": [],
        "manual_overrides": {
            "path": str(args.manual_overrides) if args.manual_overrides else None,
            "count": len(manual_overrides),
        },
        "flow_scale": args.flow_scale,
        "flow_memory_profile": {
            "mode": "true_chunked_pairwise_flow",
            "cache_dtype": "float16",
            "full_scene_frame_cache": False,
            "full_scene_flow_cache": False,
            "chunk_seconds": args.flow_chunk_seconds,
            "overlap_seconds": overlap_seconds,
            "chunk_count": flow_chunk_count,
        },
        "render_device": torch.cuda.get_device_name(0),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "processing_fps": round(processing_fps, 3),
        "realtime_factor": round(realtime, 4),
        "frames_written": written,
        "frames_blurred": blurred,
        "keyframes": len(keyframes),
        "keyframe_failures": failures,
        "forward_flow_uses": forward_uses,
        "backward_flow_uses": backward_uses,
        "torso_failsafe_frames": failsafe,
        "estimated_two_hour_seconds": round(7200 / max(realtime, 1e-9), 1),
        "timings": asdict(timings),
        "ffprobe": probe,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nSequential propagation + GPU render complete")
    print("=" * 78)
    print(f"Source FPS:             {fps:.2f}")
    print(f"Render device:          {torch.cuda.get_device_name(0)}")
    print(f"Peak GPU memory:        {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")
    print(f"Overall processing FPS: {processing_fps:.2f}")
    print(f"Realtime factor:        {realtime:.3f}x")
    print(f"Elapsed wall time:      {total_seconds:.2f} sec")
    print(f"SAM keyframes:          {keyframe_seconds:.2f} sec")
    print(f"Optical-flow cache:     {flow_seconds:.2f} sec")
    print(f"Render/composite:       {render_seconds:.2f} sec")
    print(f"NVENC mux:              {mux_seconds:.2f} sec")
    print(f"Estimated 2-hour movie: {elapsed_text(7200 / max(realtime, 1e-9))}")
    print(f"Output: {args.output.resolve()}")
    print(f"Report: {args.report.resolve()}")


if __name__ == "__main__":
    main()









