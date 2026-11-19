from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import SAM


@dataclass
class SpatialKeyframe:
    movie_seconds: float
    clip_seconds: float
    boxes: list[list[int]]


@dataclass
class SceneTrack:
    track_id: int
    class_name: str
    decision: str
    start_movie_seconds: float
    end_movie_seconds: float
    start_clip_seconds: float
    end_clip_seconds: float
    original_start_clip_seconds: float
    original_end_clip_seconds: float
    first_box: list[int]
    last_box: list[int]
    median_box: list[int]
    maximum_confidence: float
    maximum_evidence_score: float
    spatial_keyframes: list[SpatialKeyframe]


@dataclass
class TrackMetric:
    track_id: int
    class_name: str
    frames_active: int
    sam_frames: int
    fallback_frames: int


@dataclass
class SceneReport:
    source_video: str
    output_video: str
    model: str
    gpu: str
    source_fps: float
    scene_start_seconds: float
    scene_end_seconds: float
    frames_written: int
    frames_blurred: int
    active_track_ids: list[int]
    blur_kernel: int
    safety_dilation_pixels: int
    feather_pixels: int
    track_metrics: list[TrackMetric]


def load_json(
    path: Path,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Report not found: {path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8",
        )
    )


def load_scene_tracks(
    report: dict[str, Any],
    source_track_report: dict[str, Any],
    movie_offset_seconds: float,
    include_review: bool,
) -> list[SceneTrack]:
    allowed = {
        "AUTO_APPROVE",
    }

    if include_review:
        allowed.add(
            "REVIEW_DURING_CALIBRATION"
        )

    tracks: list[SceneTrack] = []

    source_tracks_by_id = {
        int(item["track_id"]): item
        for item in source_track_report.get(
            "tracks",
            [],
        )
    }

    for item in report.get(
        "protected_tracks",
        [],
    ):
        decision = str(
            item.get(
                "protected_decision",
                "",
            )
        )

        if decision not in allowed:
            continue

        protected_start_movie = float(
            item[
                "protected_start_movie_seconds"
            ]
        )

        protected_end_movie = float(
            item[
                "protected_end_movie_seconds"
            ]
        )

        grouped_boxes: dict[float, list[list[int]]] = {}

        for source_track_id in item.get(
            "source_track_ids",
            [item["track_id"]],
        ):
            source_track = source_tracks_by_id.get(
                int(source_track_id)
            )

            if source_track is None:
                continue

            samples = [
                (
                    float(source_track["start_movie_seconds"]),
                    source_track["first_box"],
                ),
                (
                    float(source_track["end_movie_seconds"]),
                    source_track["last_box"],
                ),
            ]

            for movie_seconds, raw_box in samples:
                timestamp = round(movie_seconds, 3)
                box = [int(value) for value in raw_box]
                boxes = grouped_boxes.setdefault(timestamp, [])

                if box not in boxes:
                    boxes.append(box)

        spatial_keyframes = [
            SpatialKeyframe(
                movie_seconds=movie_seconds,
                clip_seconds=round(
                    movie_seconds - movie_offset_seconds,
                    3,
                ),
                boxes=boxes,
            )
            for movie_seconds, boxes in sorted(
                grouped_boxes.items()
            )
        ]

        tracks.append(
            SceneTrack(
                track_id=int(
                    item[
                        "track_id"
                    ]
                ),
                class_name=str(
                    item[
                        "class_name"
                    ]
                ),
                decision=decision,
                start_movie_seconds=(
                    protected_start_movie
                ),
                end_movie_seconds=(
                    protected_end_movie
                ),
                start_clip_seconds=round(
                    protected_start_movie
                    - movie_offset_seconds,
                    3,
                ),
                end_clip_seconds=round(
                    protected_end_movie
                    - movie_offset_seconds,
                    3,
                ),
                original_start_clip_seconds=round(
                    float(item["start_movie_seconds"])
                    - movie_offset_seconds,
                    3,
                ),
                original_end_clip_seconds=round(
                    float(item["end_movie_seconds"])
                    - movie_offset_seconds,
                    3,
                ),
                first_box=[
                    int(value)
                    for value in item[
                        "first_box"
                    ]
                ],
                last_box=[
                    int(value)
                    for value in item[
                        "last_box"
                    ]
                ],
                median_box=[
                    int(value)
                    for value in item[
                        "median_box"
                    ]
                ],
                maximum_confidence=float(
                    item[
                        "maximum_confidence"
                    ]
                ),
                maximum_evidence_score=float(
                    item[
                        "maximum_evidence_score"
                    ]
                ),
                spatial_keyframes=spatial_keyframes,
            )
        )

    tracks.sort(
        key=lambda item:
        item.start_clip_seconds
    )

    return tracks


def clamp_box(
    box: list[int],
    width: int,
    height: int,
) -> list[int]:
    x1, y1, x2, y2 = box

    x1 = max(
        0,
        min(
            x1,
            width - 1,
        ),
    )

    y1 = max(
        0,
        min(
            y1,
            height - 1,
        ),
    )

    x2 = max(
        x1 + 1,
        min(
            x2,
            width,
        ),
    )

    y2 = max(
        y1 + 1,
        min(
            y2,
            height,
        ),
    )

    return [
        x1,
        y1,
        x2,
        y2,
    ]


def shrink_box(
    box: list[int],
    fraction: float,
) -> list[int]:
    x1, y1, x2, y2 = box

    width = x2 - x1
    height = y2 - y1

    dx = int(
        width * fraction
    )

    dy = int(
        height * fraction
    )

    return [
        x1 + dx,
        y1 + dy,
        x2 - dx,
        y2 - dy,
    ]


def interpolate_box(
    track: SceneTrack,
    clip_seconds: float,
) -> list[int]:
    duration = (
        track.original_end_clip_seconds
        - track.original_start_clip_seconds
    )

    if duration <= 0:
        return track.median_box

    progress = (
        clip_seconds
        - track.original_start_clip_seconds
    ) / duration

    progress = max(
        0.0,
        min(
            1.0,
            progress,
        ),
    )

    return [
        int(
            round(
                first
                + (
                    last - first
                )
                * progress
            )
        )
        for first, last
        in zip(
            track.first_box,
            track.last_box,
        )
    ]


def spatial_boxes(
    track: SceneTrack,
    clip_seconds: float,
) -> list[list[int]]:
    keyframes = track.spatial_keyframes

    if not keyframes:
        return [
            interpolate_box(
                track,
                clip_seconds,
            )
        ]

    if clip_seconds <= keyframes[0].clip_seconds:
        return [box.copy() for box in keyframes[0].boxes]

    if clip_seconds >= keyframes[-1].clip_seconds:
        return [box.copy() for box in keyframes[-1].boxes]

    previous = keyframes[0]

    for following in keyframes[1:]:
        if clip_seconds <= following.clip_seconds:
            boxes: list[list[int]] = []

            for box in previous.boxes + following.boxes:
                candidate = box.copy()

                if candidate not in boxes:
                    boxes.append(candidate)

            return boxes

        previous = following

    return [box.copy() for box in keyframes[-1].boxes]


def active_tracks(
    tracks: list[SceneTrack],
    clip_seconds: float,
) -> list[SceneTrack]:
    return [
        track
        for track in tracks
        if (
            track.start_clip_seconds
            <= clip_seconds
            <= track.end_clip_seconds
        )
    ]


def select_largest_mask(
    result,
) -> np.ndarray:
    if (
        not result
        or result[0].masks is None
    ):
        raise RuntimeError(
            "SAM returned no mask."
        )

    masks = result[0].masks.data

    if masks.shape[0] < 1:
        raise RuntimeError(
            "SAM returned an empty mask."
        )

    areas = masks.sum(
        dim=(1, 2)
    )

    index = int(
        torch.argmax(
            areas
        ).item()
    )

    return (
        masks[index]
        .detach()
        .float()
        .cpu()
        .numpy()
        > 0.5
    )


def run_sam_mask(
    model: SAM,
    frame: np.ndarray,
    box: list[int],
) -> np.ndarray:
    results = model.predict(
        source=frame,
        bboxes=[box],
        device=0,
        verbose=False,
        save=False,
    )

    return select_largest_mask(
        results
    )


def box_mask(
    height: int,
    width: int,
    box: list[int],
) -> np.ndarray:
    mask = np.zeros(
        (height, width),
        dtype=np.bool_,
    )

    x1, y1, x2, y2 = box

    mask[
        y1:y2,
        x1:x2,
    ] = True

    return mask


def validate_mask(
    mask: np.ndarray,
    prompt_box: list[int],
) -> bool:
    mask_pixels = int(
        np.count_nonzero(mask)
    )

    if mask_pixels < 100:
        return False

    x1, y1, x2, y2 = prompt_box

    box_pixels = max(
        1,
        (x2 - x1)
        * (y2 - y1),
    )

    coverage = (
        mask_pixels
        / box_pixels
        * 100.0
    )

    if coverage < 15.0:
        return False

    if coverage > 150.0:
        return False

    return True


def dilate_mask(
    mask: np.ndarray,
    pixels: int,
) -> np.ndarray:
    if pixels <= 0:
        return mask

    kernel_size = (
        pixels * 2 + 1
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            kernel_size,
            kernel_size,
        ),
    )

    result = cv2.dilate(
        mask.astype(np.uint8),
        kernel,
        iterations=1,
    )

    return result > 0


def feather_mask(
    mask: np.ndarray,
    pixels: int,
) -> np.ndarray:
    mask_float = (
        mask.astype(np.float32)
        * 255.0
    )

    kernel_size = max(
        3,
        pixels * 2 + 1,
    )

    if kernel_size % 2 == 0:
        kernel_size += 1

    softened = cv2.GaussianBlur(
        mask_float,
        (
            kernel_size,
            kernel_size,
        ),
        0,
    )

    return np.clip(
        softened / 255.0,
        0.0,
        1.0,
    )


def apply_combined_blur(
    frame: np.ndarray,
    mask: np.ndarray,
    blur_kernel: int,
    feather_pixels: int,
) -> np.ndarray:
    if blur_kernel % 2 == 0:
        blur_kernel += 1

    blurred = cv2.GaussianBlur(
        frame,
        (
            blur_kernel,
            blur_kernel,
        ),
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

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def farneback(
    current_gray: np.ndarray,
    source_gray: np.ndarray,
) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        current_gray,
        source_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def precompute_flows(
    frames: list[np.ndarray],
    flow_scale: float,
) -> tuple[list[np.ndarray], list[np.ndarray], list[bool]]:
    if not 0.25 <= flow_scale <= 1.0:
        raise ValueError(
            "--flow-scale must be between 0.25 and 1.0."
        )

    grays = [
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for frame in frames
    ]
    height, width = grays[0].shape
    flow_width = max(16, round(width * flow_scale))
    flow_height = max(16, round(height * flow_scale))
    scaled = [
        cv2.resize(
            gray,
            (flow_width, flow_height),
            interpolation=cv2.INTER_AREA,
        )
        for gray in grays
    ]

    forward: list[np.ndarray] = []
    backward: list[np.ndarray] = []
    cuts: list[bool] = []

    for index in range(len(frames) - 1):
        small_a = cv2.resize(
            grays[index],
            (160, 90),
            interpolation=cv2.INTER_AREA,
        )
        small_b = cv2.resize(
            grays[index + 1],
            (160, 90),
            interpolation=cv2.INTER_AREA,
        )
        cuts.append(
            float(np.mean(cv2.absdiff(small_a, small_b)))
            >= 35.0
        )
        forward.append(
            farneback(scaled[index + 1], scaled[index])
        )
        backward.append(
            farneback(scaled[index], scaled[index + 1])
        )

    return forward, backward, cuts


def warp_mask(
    mask: np.ndarray,
    flow: np.ndarray,
) -> np.ndarray:
    full_height, full_width = mask.shape
    flow_height, flow_width = flow.shape[:2]
    working = (
        cv2.resize(
            mask.astype(np.uint8),
            (flow_width, flow_height),
            interpolation=cv2.INTER_NEAREST,
        )
        if (flow_width, flow_height)
        != (full_width, full_height)
        else mask.astype(np.uint8)
    )
    grid_x, grid_y = np.meshgrid(
        np.arange(flow_width, dtype=np.float32),
        np.arange(flow_height, dtype=np.float32),
    )
    warped = cv2.remap(
        working,
        grid_x + flow[..., 0],
        grid_y + flow[..., 1],
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped = cv2.morphologyEx(
        warped,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5),
        ),
    )
    if (flow_width, flow_height) != (full_width, full_height):
        warped = cv2.resize(
            warped,
            (full_width, full_height),
            interpolation=cv2.INTER_NEAREST,
        )
    return warped > 0


def create_scene_frames(
    source_video: Path,
    tracks: list[SceneTrack],
    model_name: str,
    scene_start: float,
    scene_end: float,
    output_path: Path,
    prompt_shrink: float,
    safety_dilation: int,
    feather_pixels: int,
    blur_kernel: int,
    flow_scale: float,
) -> tuple[
    float,
    int,
    int,
    list[TrackMetric],
]:
    if not source_video.is_file():
        raise FileNotFoundError(
            f"Source video not found: {source_video}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for the multi-track preview."
        )

    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open source video: {source_video}"
        )

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        capture.release()
        raise RuntimeError("Could not determine video FPS.")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_frame = max(0, int(round(scene_start * fps)))
    end_frame = max(
        start_frame + 1,
        int(round(scene_end * fps)),
    )
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames: list[np.ndarray] = []
    for _ in range(start_frame, end_frame + 1):
        success, frame = capture.read()
        if not success:
            break
        frames.append(frame)
    capture.release()

    if not frames:
        raise RuntimeError("No scene frames were decoded.")

    print(
        f"Loading {model_name} on "
        f"{torch.cuda.get_device_name(0)}..."
    )
    model = SAM(model_name)

    exact_masks: dict[int, list[np.ndarray]] = {}
    seed_failures = 0

    for track in tracks:
        for keyframe in track.spatial_keyframes:
            local_index = int(round(
                keyframe.clip_seconds * fps
            )) - start_frame
            if not 0 <= local_index < len(frames):
                continue

            for raw_box in keyframe.boxes:
                box = clamp_box(raw_box, width, height)
                prompt = clamp_box(
                    shrink_box(box, prompt_shrink),
                    width,
                    height,
                )
                try:
                    mask = run_sam_mask(
                        model=model,
                        frame=frames[local_index],
                        box=prompt,
                    )
                    if not validate_mask(mask, prompt):
                        raise ValueError(
                            "SAM mask failed geometry validation."
                        )
                except Exception:
                    seed_failures += 1
                    expanded = clamp_box(
                        [
                            box[0] - 12,
                            box[1] - 12,
                            box[2] + 12,
                            box[3] + 12,
                        ],
                        width,
                        height,
                    )
                    mask = box_mask(height, width, expanded)

                exact_masks.setdefault(local_index, []).append(mask)

    print(
        f"SAM keyframes: {sum(len(v) for v in exact_masks.values())} "
        f"masks across {len(exact_masks)} frames "
        f"({seed_failures} fallbacks)"
    )
    print(
        f"Precomputing bidirectional optical flow at "
        f"{flow_scale:.3f} scale..."
    )
    forward, backward, cuts = precompute_flows(
        frames,
        flow_scale,
    )

    total = len(frames)
    forward_masks: list[np.ndarray | None] = [None] * total
    current_mask: np.ndarray | None = None

    for index in range(total):
        seeds = exact_masks.get(index, [])
        if seeds:
            current_mask = np.zeros(
                (height, width),
                dtype=np.bool_,
            )
            for seed in seeds:
                current_mask |= seed
            forward_masks[index] = current_mask.copy()
        elif (
            current_mask is not None
            and index > 0
            and not cuts[index - 1]
        ):
            current_mask = warp_mask(
                current_mask,
                forward[index - 1],
            )
            if np.count_nonzero(current_mask) >= 100:
                forward_masks[index] = current_mask.copy()
            else:
                current_mask = None
        else:
            current_mask = None

    backward_masks: list[np.ndarray | None] = [None] * total
    current_mask = None

    for index in range(total - 1, -1, -1):
        seeds = exact_masks.get(index, [])
        if seeds:
            current_mask = np.zeros(
                (height, width),
                dtype=np.bool_,
            )
            for seed in seeds:
                current_mask |= seed
            backward_masks[index] = current_mask.copy()
        elif (
            current_mask is not None
            and index < total - 1
            and not cuts[index]
        ):
            current_mask = warp_mask(
                current_mask,
                backward[index],
            )
            if np.count_nonzero(current_mask) >= 100:
                backward_masks[index] = current_mask.copy()
            else:
                current_mask = None
        else:
            current_mask = None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create {output_path}")

    frames_blurred = 0
    active_counts = {track.track_id: 0 for track in tracks}
    propagated_counts = {track.track_id: 0 for track in tracks}

    try:
        for index, frame in enumerate(frames):
            absolute_frame = start_frame + index
            clip_seconds = absolute_frame / fps
            current_tracks = active_tracks(tracks, clip_seconds)
            output_frame = frame

            if current_tracks:
                combined = np.zeros(
                    (height, width),
                    dtype=np.bool_,
                )
                for mask in (
                    forward_masks[index],
                    backward_masks[index],
                ):
                    if mask is not None:
                        combined |= mask

                if np.count_nonzero(combined) >= 100:
                    combined = dilate_mask(
                        combined,
                        safety_dilation,
                    )
                    output_frame = apply_combined_blur(
                        frame=frame,
                        mask=combined,
                        blur_kernel=blur_kernel,
                        feather_pixels=feather_pixels,
                    )
                    frames_blurred += 1

                for track in current_tracks:
                    active_counts[track.track_id] += 1
                    if np.count_nonzero(combined) >= 100:
                        propagated_counts[track.track_id] += 1

            writer.write(output_frame)
            if (index + 1) % 50 == 0:
                print(
                    f"Rendered {index + 1} frames...",
                    flush=True,
                )
    finally:
        writer.release()

    metrics = [
        TrackMetric(
            track_id=track.track_id,
            class_name=track.class_name,
            frames_active=active_counts[track.track_id],
            sam_frames=propagated_counts[track.track_id],
            fallback_frames=(
                active_counts[track.track_id]
                - propagated_counts[track.track_id]
            ),
        )
        for track in tracks
    ]

    return fps, total, frames_blurred, metrics

def run_command(
    command: list[str],
    description: str,
) -> subprocess.CompletedProcess:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{description} failed.\n"
            f"{result.stderr}"
        )

    return result


def create_final_video(
    source_video: Path,
    silent_video: Path,
    output_video: Path,
    scene_start: float,
    scene_end: float,
) -> None:
    ffmpeg = shutil.which(
        "ffmpeg"
    )

    if ffmpeg is None:
        raise RuntimeError(
            "ffmpeg is not available on PATH."
        )

    duration = max(
        0.001,
        scene_end - scene_start,
    )

    output_video.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y",
        "-i",
        str(silent_video),
        "-ss",
        f"{scene_start:.6f}",
        "-t",
        f"{duration:.6f}",
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "hevc_nvenc",
        "-preset",
        "p6",
        "-cq",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-shortest",
        str(output_video),
    ]

    run_command(
        command,
        "Final scene preview creation",
    )


def probe_video(
    video_path: Path,
) -> dict[str, Any]:
    ffprobe = shutil.which(
        "ffprobe"
    )

    if ffprobe is None:
        raise RuntimeError(
            "ffprobe is not available on PATH."
        )

    command = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]

    result = run_command(
        command,
        "Scene preview validation",
    )

    return json.loads(
        result.stdout
    )


def validate_final_video(
    probe: dict[str, Any],
) -> None:
    streams = probe.get(
        "streams",
        [],
    )

    video_streams = [
        stream
        for stream in streams
        if stream.get(
            "codec_type"
        ) == "video"
    ]

    audio_streams = [
        stream
        for stream in streams
        if stream.get(
            "codec_type"
        ) == "audio"
    ]

    if len(video_streams) != 1:
        raise RuntimeError(
            "Expected exactly one video stream."
        )

    if len(audio_streams) != 1:
        raise RuntimeError(
            "Expected exactly one audio stream."
        )

    video = video_streams[0]
    audio = audio_streams[0]

    if video.get(
        "codec_name"
    ) != "hevc":
        raise RuntimeError(
            "Final scene video is not HEVC."
        )

    if audio.get(
        "codec_name"
    ) != "aac":
        raise RuntimeError(
            "Final scene audio is not AAC."
        )

    channels = int(
        audio.get(
            "channels",
            0,
        )
    )

    if channels != 6:
        raise RuntimeError(
            "Final scene preview did not "
            "preserve AAC 5.1 audio."
        )


def write_report(
    output_path: Path,
    report: SceneReport,
    probe: dict[str, Any],
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "scene_preview": asdict(
            report
        ),
        "ffprobe_validation": probe,
    }

    output_path.write_text(
        json.dumps(
            payload,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render a multi-track SAM blur preview "
            "for a calibration scene."
        )
    )

    parser.add_argument(
        "source_video",
        type=Path,
        help="Calibration video containing the scene.",
    )

    parser.add_argument(
        "--tracks",
        type=Path,
        default=Path(
            "protected-track-results.json"
        ),
    )

    parser.add_argument(
        "--source-tracks",
        type=Path,
        default=Path(
            "track-consolidation-results.json"
        ),
        help=(
            "Original consolidated tracks used to "
            "preserve constituent spatial geometry."
        ),
    )

    parser.add_argument(
        "--movie-offset",
        type=float,
        default=170.0,
        help=(
            "Movie time represented by calibration "
            "clip time zero. 170 seconds is 00:02:50."
        ),
    )

    parser.add_argument(
        "--scene-start",
        type=float,
        default=13.0,
        help=(
            "Scene start in calibration-clip seconds. "
            "13 seconds corresponds to movie 00:03:03."
        ),
    )

    parser.add_argument(
        "--scene-end",
        type=float,
        default=35.0,
        help=(
            "Scene end in calibration-clip seconds. "
            "35 seconds corresponds to movie 00:03:25."
        ),
    )

    parser.add_argument(
        "--model",
        default="sam2.1_t.pt",
    )

    parser.add_argument(
        "--include-review",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include REVIEW_DURING_CALIBRATION tracks. "
            "Enabled by default for this evaluation."
        ),
    )

    parser.add_argument(
        "--prompt-shrink",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--safety-dilation",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--feather-pixels",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--blur-kernel",
        type=int,
        default=401,
    )

    parser.add_argument(
        "--flow-scale",
        type=float,
        default=0.375,
        help=(
            "Optical-flow resolution scale between "
            "0.25 and 1.0."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/scene-blur-preview/"
            "scene-blurred-401.mkv"
        ),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "reports/scene-blur-preview/"
            "scene-blurred-401-report.json"
        ),
    )

    args = parser.parse_args()

    if not args.source_video.is_file():
        raise FileNotFoundError(
            f"Source video not found: "
            f"{args.source_video}"
        )

    if args.scene_start < 0:
        raise ValueError(
            "--scene-start cannot be negative."
        )

    if args.scene_end <= args.scene_start:
        raise ValueError(
            "--scene-end must be greater "
            "than --scene-start."
        )

    if not (
        0.0
        <= args.prompt_shrink
        < 0.45
    ):
        raise ValueError(
            "--prompt-shrink must be between "
            "0 and 0.45."
        )

    if args.blur_kernel < 3:
        raise ValueError(
            "--blur-kernel must be at least 3."
        )

    source_report = load_json(
        args.tracks
    )

    source_track_report = load_json(
        args.source_tracks
    )

    tracks = load_scene_tracks(
        report=source_report,
        source_track_report=source_track_report,
        movie_offset_seconds=args.movie_offset,
        include_review=args.include_review,
    )

    tracks = [
        track
        for track in tracks
        if (
            track.end_clip_seconds
            >= args.scene_start
            and track.start_clip_seconds
            <= args.scene_end
        )
    ]

    if not tracks:
        raise RuntimeError(
            "No approved or calibration-review "
            "tracks overlap the requested scene."
        )

    print()
    print("Multi-track scene blur preview")
    print("=" * 78)

    print(
        f"Scene clip time: "
        f"{args.scene_start:.3f}"
        f" -> "
        f"{args.scene_end:.3f}"
    )

    print(
        f"Scene movie time: "
        f"{args.scene_start + args.movie_offset:.3f}"
        f" -> "
        f"{args.scene_end + args.movie_offset:.3f}"
    )

    print(
        f"Blur kernel:     "
        f"{args.blur_kernel}x{args.blur_kernel}"
    )

    print(
        f"Include review:  "
        f"{args.include_review}"
    )

    print(
        f"Active tracks:   "
        f"{[track.track_id for track in tracks]}"
    )

    print()

    for track in tracks:
        print(
            f"Track {track.track_id}: "
            f"{track.class_name}"
        )

        print(
            f"  Decision: "
            f"{track.decision}"
        )

        print(
            f"  Clip:     "
            f"{track.start_clip_seconds:.3f}"
            f" -> "
            f"{track.end_clip_seconds:.3f}"
        )

        print(
            f"  Evidence: "
            f"{track.maximum_evidence_score:.2f}"
        )

    print()

    with tempfile.TemporaryDirectory(
        prefix="movie-filter-scene-preview-"
    ) as temporary_directory:
        temporary_path = Path(
            temporary_directory
        )

        silent_video = (
            temporary_path
            / "scene-blurred-silent.avi"
        )

        (
            source_fps,
            frames_written,
            frames_blurred,
            track_metrics,
        ) = create_scene_frames(
            source_video=args.source_video,
            tracks=tracks,
            model_name=args.model,
            scene_start=args.scene_start,
            scene_end=args.scene_end,
            output_path=silent_video,
            prompt_shrink=args.prompt_shrink,
            safety_dilation=args.safety_dilation,
            feather_pixels=args.feather_pixels,
            blur_kernel=args.blur_kernel,
            flow_scale=args.flow_scale,
        )

        print()
        print(
            "Creating HEVC/NVENC scene preview "
            "with original AAC 5.1 audio..."
        )

        create_final_video(
            source_video=args.source_video,
            silent_video=silent_video,
            output_video=args.output,
            scene_start=args.scene_start,
            scene_end=args.scene_end,
        )

    print(
        "Validating final scene preview..."
    )

    probe = probe_video(
        args.output
    )

    validate_final_video(
        probe
    )

    report = SceneReport(
        source_video=str(
            args.source_video.resolve()
        ),
        output_video=str(
            args.output.resolve()
        ),
        model=args.model,
        gpu=torch.cuda.get_device_name(
            0
        ),
        source_fps=round(
            source_fps,
            4,
        ),
        scene_start_seconds=round(
            args.scene_start,
            3,
        ),
        scene_end_seconds=round(
            args.scene_end,
            3,
        ),
        frames_written=frames_written,
        frames_blurred=frames_blurred,
        active_track_ids=[
            track.track_id
            for track in tracks
        ],
        blur_kernel=args.blur_kernel,
        safety_dilation_pixels=(
            args.safety_dilation
        ),
        feather_pixels=args.feather_pixels,
        track_metrics=track_metrics,
    )

    write_report(
        output_path=args.report,
        report=report,
        probe=probe,
    )

    print()
    print("Scene preview complete")
    print("=" * 78)

    print(
        f"Scene duration:  "
        f"{args.scene_end - args.scene_start:.3f} sec"
    )

    print(
        f"Frames written:  "
        f"{frames_written}"
    )

    print(
        f"Frames blurred:  "
        f"{frames_blurred}"
    )

    print(
        f"Output FPS:      "
        f"{source_fps:.4f}"
    )

    print(
        f"Active tracks:   "
        f"{[track.track_id for track in tracks]}"
    )

    print()
    print("Per-track mask results")
    print("-" * 78)

    for metric in track_metrics:
        print(
            f"Track {metric.track_id}: "
            f"{metric.class_name}"
        )

        print(
            f"  Active frames:   "
            f"{metric.frames_active}"
        )

        print(
            f"  SAM frames:      "
            f"{metric.sam_frames}"
        )

        print(
            f"  Fallback frames: "
            f"{metric.fallback_frames}"
        )

    print()
    print(
        f"Output: "
        f"{args.output.resolve()}"
    )

    print(
        f"Report: "
        f"{args.report.resolve()}"
    )


if __name__ == "__main__":
    main()
