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
class SourceTrack:
    track_id: int
    class_name: str
    start_movie_seconds: float
    end_movie_seconds: float
    start_clip_seconds: float
    end_clip_seconds: float
    median_box: list[int]
    first_box: list[int]
    last_box: list[int]
    frame_count: int
    confidence: float
    evidence_score: float


@dataclass
class FrameMaskMetric:
    frame_number: int
    clip_seconds: float
    movie_seconds: float
    prompt_box: list[int]
    mask_pixels: int
    mask_percent_of_frame: float
    mask_percent_of_box: float
    selected_strategy: str


@dataclass
class PreviewReport:
    source_video: str
    output_video: str
    track_id: int
    class_name: str
    model: str
    gpu: str
    source_fps: float
    output_fps: float
    preview_start_clip_seconds: float
    preview_end_clip_seconds: float
    blur_start_clip_seconds: float
    blur_end_clip_seconds: float
    frames_written: int
    frames_blurred: int
    blur_kernel: int
    feather_pixels: int
    safety_dilation_pixels: int
    frame_metrics: list[FrameMaskMetric]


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


def find_track(
    report: dict[str, Any],
    track_id: int,
    movie_offset_seconds: float,
) -> SourceTrack:
    for item in report.get(
        "tracks",
        [],
    ):
        if int(
            item.get(
                "track_id",
                -1,
            )
        ) != track_id:
            continue

        start_movie = float(
            item[
                "start_movie_seconds"
            ]
        )

        end_movie = float(
            item[
                "end_movie_seconds"
            ]
        )

        return SourceTrack(
            track_id=track_id,
            class_name=str(
                item[
                    "class_name"
                ]
            ),
            start_movie_seconds=(
                start_movie
            ),
            end_movie_seconds=(
                end_movie
            ),
            start_clip_seconds=round(
                start_movie
                - movie_offset_seconds,
                3,
            ),
            end_clip_seconds=round(
                end_movie
                - movie_offset_seconds,
                3,
            ),
            median_box=[
                int(value)
                for value in item[
                    "median_box"
                ]
            ],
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
            frame_count=int(
                item[
                    "unique_frame_count"
                ]
            ),
            confidence=float(
                item[
                    "maximum_confidence"
                ]
            ),
            evidence_score=float(
                item[
                    "maximum_evidence_score"
                ]
            ),
        )

    raise ValueError(
        f"Track {track_id} was not found."
    )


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
    first: list[int],
    last: list[int],
    progress: float,
) -> list[int]:
    progress = max(
        0.0,
        min(
            1.0,
            progress,
        ),
    )

    return [
        int(round(
            start
            + (
                end - start
            )
            * progress
        ))
        for start, end
        in zip(
            first,
            last,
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
            "SAM returned an empty mask collection."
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
        bboxes=[
            box
        ],
        device=0,
        verbose=False,
        save=False,
    )

    return select_largest_mask(
        results
    )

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

    dilated = cv2.dilate(
        mask.astype(
            np.uint8
        ),
        kernel,
        iterations=1,
    )

    return dilated > 0


def feather_mask(
    mask: np.ndarray,
    feather_pixels: int,
) -> np.ndarray:
    mask_float = (
        mask.astype(
            np.float32
        )
        * 255.0
    )

    kernel_size = max(
        3,
        feather_pixels * 2 + 1,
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


def apply_masked_blur(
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

    alpha = np.repeat(
        alpha[
            :,
            :,
            None,
        ],
        3,
        axis=2,
    )

    result = (
        frame.astype(
            np.float32
        )
        * (
            1.0 - alpha
        )
        + blurred.astype(
            np.float32
        )
        * alpha
    )

    return np.clip(
        result,
        0,
        255,
    ).astype(
        np.uint8
    )


def box_mask(
    height: int,
    width: int,
    box: list[int],
) -> np.ndarray:
    mask = np.zeros(
        (
            height,
            width,
        ),
        dtype=np.bool_,
    )

    x1, y1, x2, y2 = box

    mask[
        y1:y2,
        x1:x2,
    ] = True

    return mask


def mask_quality(
    mask: np.ndarray,
    box: list[int],
) -> tuple[int, float, float]:
    height, width = mask.shape

    mask_pixels = int(
        np.count_nonzero(
            mask
        )
    )

    frame_pixels = max(
        1,
        height * width,
    )

    x1, y1, x2, y2 = box

    box_pixels = max(
        1,
        (x2 - x1)
        * (y2 - y1),
    )

    frame_percent = (
        mask_pixels
        / frame_pixels
        * 100.0
    )

    box_percent = (
        mask_pixels
        / box_pixels
        * 100.0
    )

    return (
        mask_pixels,
        frame_percent,
        box_percent,
    )


def validate_sam_mask(
    mask: np.ndarray,
    box: list[int],
) -> bool:
    (
        mask_pixels,
        _,
        box_percent,
    ) = mask_quality(
        mask,
        box,
    )

    if mask_pixels < 100:
        return False

    # Very small masks may miss the intended region.
    if box_percent < 15.0:
        return False

    # A mask dramatically larger than its prompt
    # likely selected the wrong connected region.
    if box_percent > 150.0:
        return False

    return True


def smooth_mask(
    current_mask: np.ndarray,
    previous_mask_alpha: np.ndarray | None,
    current_weight: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    current_alpha = (
        current_mask.astype(
            np.float32
        )
    )

    if previous_mask_alpha is None:
        combined = current_alpha

    else:
        previous_weight = (
            1.0 - current_weight
        )

        combined = (
            current_alpha
            * current_weight
            + previous_mask_alpha
            * previous_weight
        )

    combined = np.clip(
        combined,
        0.0,
        1.0,
    )

    # The threshold remains below 0.5 so that a
    # briefly weaker mask does not expose an edge.
    stable_mask = (
        combined >= 0.40
    )

    return (
        stable_mask,
        combined,
    )


def calculate_track_progress(
    clip_seconds: float,
    track: SourceTrack,
) -> float:
    duration = (
        track.end_clip_seconds
        - track.start_clip_seconds
    )

    if duration <= 0:
        return 0.0

    return (
        clip_seconds
        - track.start_clip_seconds
    ) / duration


def create_preview_frames(
    source_video: Path,
    track: SourceTrack,
    model_name: str,
    context_seconds: float,
    output_path: Path,
    blur_kernel: int,
    feather_pixels: int,
    safety_dilation_pixels: int,
    prompt_shrink_fraction: float,
) -> tuple[
    list[FrameMaskMetric],
    int,
    int,
    float,
    float,
    float,
]:
    if not source_video.is_file():
        raise FileNotFoundError(
            f"Source video not found: "
            f"{source_video}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for the "
            "SAM preview test."
        )

    capture = cv2.VideoCapture(
        str(source_video)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open source video: "
            f"{source_video}"
        )

    source_fps = capture.get(
        cv2.CAP_PROP_FPS
    )

    if not source_fps or source_fps <= 0:
        capture.release()

        raise RuntimeError(
            "Could not determine source FPS."
        )

    width = int(
        capture.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        capture.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    total_frames = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    source_duration = (
        total_frames / source_fps
        if total_frames > 0
        else track.end_clip_seconds
    )

    preview_start = max(
        0.0,
        track.start_clip_seconds
        - context_seconds,
    )

    preview_end = min(
        source_duration,
        track.end_clip_seconds
        + context_seconds,
    )

    start_frame = max(
        0,
        int(round(
            preview_start
            * source_fps
        )),
    )

    end_frame = max(
        start_frame + 1,
        int(round(
            preview_end
            * source_fps
        )),
    )

    capture.set(
        cv2.CAP_PROP_POS_FRAMES,
        start_frame,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(
            *"MJPG"
        ),
        source_fps,
        (
            width,
            height,
        ),
    )

    if not writer.isOpened():
        capture.release()

        raise RuntimeError(
            f"Could not create intermediate "
            f"video: {output_path}"
        )

    print(
        f"Loading {model_name} on "
        f"{torch.cuda.get_device_name(0)}..."
    )

    model = SAM(
        model_name
    )

    # Warm up using the track median box.
    warmup_box = clamp_box(
        shrink_box(
            track.median_box,
            prompt_shrink_fraction,
        ),
        width,
        height,
    )

    success, warmup_frame = (
        capture.read()
    )

    if not success:
        writer.release()
        capture.release()

        raise RuntimeError(
            "Could not read the preview "
            "warm-up frame."
        )

    run_sam_mask(
        model=model,
        frame=warmup_frame,
        box=warmup_box,
    )

    capture.set(
        cv2.CAP_PROP_POS_FRAMES,
        start_frame,
    )

    frame_metrics: list[
        FrameMaskMetric
    ] = []

    frames_written = 0
    frames_blurred = 0
    current_frame = start_frame

    previous_mask_alpha: (
        np.ndarray | None
    ) = None

    try:
        while current_frame <= end_frame:
            success, frame = (
                capture.read()
            )

            if not success:
                break

            clip_seconds = (
                current_frame
                / source_fps
            )

            output_frame = frame

            blur_active = (
                track.start_clip_seconds
                <= clip_seconds
                <= track.end_clip_seconds
            )

            if blur_active:
                progress = (
                    calculate_track_progress(
                        clip_seconds,
                        track,
                    )
                )

                interpolated = (
                    interpolate_box(
                        first=track.first_box,
                        last=track.last_box,
                        progress=progress,
                    )
                )

                interpolated = clamp_box(
                    interpolated,
                    width,
                    height,
                )

                prompt_box = clamp_box(
                    shrink_box(
                        interpolated,
                        prompt_shrink_fraction,
                    ),
                    width,
                    height,
                )

                selected_strategy = (
                    "sam-box-shrink"
                )

                try:
                    mask = run_sam_mask(
                        model=model,
                        frame=frame,
                        box=prompt_box,
                    )

                    if not validate_sam_mask(
                        mask,
                        prompt_box,
                    ):
                        raise ValueError(
                            "SAM mask failed "
                            "geometry validation."
                        )

                except Exception:
                    # Conservative safety fallback for
                    # this calibration preview.
                    mask = box_mask(
                        height=height,
                        width=width,
                        box=interpolated,
                    )

                    selected_strategy = (
                        "box-fallback"
                    )

                (
                    stable_mask,
                    previous_mask_alpha,
                ) = smooth_mask(
                    current_mask=mask,
                    previous_mask_alpha=(
                        previous_mask_alpha
                    ),
                )

                stable_mask = dilate_mask(
                    stable_mask,
                    safety_dilation_pixels,
                )

                (
                    mask_pixels,
                    frame_percent,
                    box_percent,
                ) = mask_quality(
                    stable_mask,
                    prompt_box,
                )

                output_frame = (
                    apply_masked_blur(
                        frame=frame,
                        mask=stable_mask,
                        blur_kernel=blur_kernel,
                        feather_pixels=(
                            feather_pixels
                        ),
                    )
                )

                movie_seconds = (
                    clip_seconds
                    + (
                        track.start_movie_seconds
                        - track.start_clip_seconds
                    )
                )

                frame_metrics.append(
                    FrameMaskMetric(
                        frame_number=(
                            current_frame
                        ),
                        clip_seconds=round(
                            clip_seconds,
                            3,
                        ),
                        movie_seconds=round(
                            movie_seconds,
                            3,
                        ),
                        prompt_box=prompt_box,
                        mask_pixels=(
                            mask_pixels
                        ),
                        mask_percent_of_frame=round(
                            frame_percent,
                            4,
                        ),
                        mask_percent_of_box=round(
                            box_percent,
                            2,
                        ),
                        selected_strategy=(
                            selected_strategy
                        ),
                    )
                )

                frames_blurred += 1

            else:
                # Context frames should not inherit
                # the active track mask.
                previous_mask_alpha = None

            writer.write(
                output_frame
            )

            frames_written += 1
            current_frame += 1

            if (
                frames_written % 25
                == 0
            ):
                print(
                    f"Rendered "
                    f"{frames_written} frames...",
                    flush=True,
                )

    finally:
        writer.release()
        capture.release()

    return (
        frame_metrics,
        frames_written,
        frames_blurred,
        source_fps,
        preview_start,
        preview_end,
    )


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
    preview_start: float,
    preview_end: float,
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
        preview_end
        - preview_start,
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

        # Video generated by OpenCV.
        "-i",
        str(silent_video),

        # Original source for audio.
        "-ss",
        f"{preview_start:.6f}",
        "-t",
        f"{duration:.6f}",
        "-i",
        str(source_video),

        # Generated blurred video.
        "-map",
        "0:v:0",

        # Original AAC audio.
        "-map",
        "1:a:0",

        # Hardware HEVC encoding.
        "-c:v",
        "hevc_nvenc",

        "-preset",
        "p6",

        "-cq",
        "20",

        "-pix_fmt",
        "yuv420p",

        # Preserve original audio exactly.
        "-c:a",
        "copy",

        "-shortest",

        str(output_video),
    ]

    run_command(
        command,
        "Final NVENC preview creation",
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
        "Preview validation",
    )

    return json.loads(
        result.stdout
    )


def validate_preview(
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
            "Expected exactly one video "
            "stream in preview."
        )

    if len(audio_streams) != 1:
        raise RuntimeError(
            "Expected exactly one audio "
            "stream in preview."
        )

    video = video_streams[0]
    audio = audio_streams[0]

    if (
        video.get(
            "codec_name"
        )
        != "hevc"
    ):
        raise RuntimeError(
            "Preview video is not HEVC."
        )

    if (
        audio.get(
            "codec_name"
        )
        != "aac"
    ):
        raise RuntimeError(
            "Preview audio is not AAC."
        )

    channels = int(
        audio.get(
            "channels",
            0,
        )
    )

    if channels != 6:
        raise RuntimeError(
            "Preview did not preserve "
            "the 5.1 audio layout."
        )


def write_report(
    path: Path,
    report: PreviewReport,
    probe: dict[str, Any],
) -> None:
    payload = {
        "preview": asdict(
            report
        ),
        "ffprobe_validation": probe,
    }

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            payload,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a dynamic SAM-mask blur preview "
            "from an approved detector track."
        )
    )

    parser.add_argument(
        "source_video",
        type=Path,
        help="Calibration video containing the track.",
    )

    parser.add_argument(
        "--tracks",
        type=Path,
        default=Path(
            "track-consolidation-results.json"
        ),
    )

    parser.add_argument(
        "--track-id",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--movie-offset",
        type=float,
        default=170.0,
        help=(
            "Movie time represented by calibration "
            "clip time zero. 170 seconds = 00:02:50."
        ),
    )

    parser.add_argument(
        "--model",
        default="sam2.1_t.pt",
    )

    parser.add_argument(
        "--context-seconds",
        type=float,
        default=1.0,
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
        default=61,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/track-blur-preview/"
            "track-2-blurred.mkv"
        ),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=Path(
            "reports/track-blur-preview/"
            "track-2-report.json"
        ),
    )

    args = parser.parse_args()

    if not args.source_video.is_file():
        raise FileNotFoundError(
            f"Source video not found: "
            f"{args.source_video}"
        )

    track_report = load_json(
        args.tracks
    )

    track = find_track(
        report=track_report,
        track_id=args.track_id,
        movie_offset_seconds=(
            args.movie_offset
        ),
    )

    print()
    print("Dynamic blur preview")
    print("=" * 72)

    print(
        f"Track:       "
        f"{track.track_id}"
    )

    print(
        f"Class:       "
        f"{track.class_name}"
    )

    print(
        f"Movie time:  "
        f"{track.start_movie_seconds:.3f}"
        f" -> "
        f"{track.end_movie_seconds:.3f}"
    )

    print(
        f"Clip time:   "
        f"{track.start_clip_seconds:.3f}"
        f" -> "
        f"{track.end_clip_seconds:.3f}"
    )

    print(
        f"Median box:  "
        f"{track.median_box}"
    )

    print(
        f"Evidence:    "
        f"{track.evidence_score:.2f}"
    )

    print()

    with tempfile.TemporaryDirectory(
        prefix="movie-filter-track-preview-"
    ) as temporary_directory:
        temporary_path = Path(
            temporary_directory
        )

        silent_video = (
            temporary_path
            / "blurred-silent.avi"
        )

        (
            frame_metrics,
            frames_written,
            frames_blurred,
            source_fps,
            preview_start,
            preview_end,
        ) = create_preview_frames(
            source_video=args.source_video,
            track=track,
            model_name=args.model,
            context_seconds=(
                args.context_seconds
            ),
            output_path=silent_video,
            blur_kernel=args.blur_kernel,
            feather_pixels=(
                args.feather_pixels
            ),
            safety_dilation_pixels=(
                args.safety_dilation
            ),
            prompt_shrink_fraction=(
                args.prompt_shrink
            ),
        )

        print()
        print(
            "Creating HEVC/NVENC preview "
            "with original AAC 5.1 audio..."
        )

        create_final_video(
            source_video=args.source_video,
            silent_video=silent_video,
            output_video=args.output,
            preview_start=preview_start,
            preview_end=preview_end,
        )

    print(
        "Validating final preview..."
    )

    probe = probe_video(
        args.output
    )

    validate_preview(
        probe
    )

    report = PreviewReport(
        source_video=str(
            args.source_video.resolve()
        ),
        output_video=str(
            args.output.resolve()
        ),
        track_id=track.track_id,
        class_name=track.class_name,
        model=args.model,
        gpu=torch.cuda.get_device_name(
            0
        ),
        source_fps=round(
            source_fps,
            4,
        ),
        output_fps=round(
            source_fps,
            4,
        ),
        preview_start_clip_seconds=round(
            preview_start,
            3,
        ),
        preview_end_clip_seconds=round(
            preview_end,
            3,
        ),
        blur_start_clip_seconds=(
            track.start_clip_seconds
        ),
        blur_end_clip_seconds=(
            track.end_clip_seconds
        ),
        frames_written=frames_written,
        frames_blurred=frames_blurred,
        blur_kernel=args.blur_kernel,
        feather_pixels=(
            args.feather_pixels
        ),
        safety_dilation_pixels=(
            args.safety_dilation
        ),
        frame_metrics=frame_metrics,
    )

    write_report(
        path=args.report,
        report=report,
        probe=probe,
    )

    strategies: dict[
        str,
        int,
    ] = {}

    for metric in frame_metrics:
        strategies[
            metric.selected_strategy
        ] = (
            strategies.get(
                metric.selected_strategy,
                0,
            )
            + 1
        )

    print()
    print("Preview complete")
    print("=" * 72)

    print(
        f"Preview window: "
        f"{preview_start:.3f}"
        f" -> "
        f"{preview_end:.3f} sec"
    )

    print(
        f"Frames written: "
        f"{frames_written}"
    )

    print(
        f"Frames blurred: "
        f"{frames_blurred}"
    )

    print(
        f"Source/output FPS: "
        f"{source_fps:.4f}"
    )

    print(
        f"Mask strategies: "
        f"{strategies}"
    )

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
