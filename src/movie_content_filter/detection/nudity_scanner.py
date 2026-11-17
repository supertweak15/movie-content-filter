from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
from nudenet import NudeDetector


DEFAULT_BLUR_CLASSES = {
    "FEMALE_BREAST_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
}


@dataclass
class Detection:
    frame_number: int
    clip_seconds: float
    clip_time: str
    movie_seconds: float
    movie_time: str
    class_name: str
    confidence: float
    box_x: int
    box_y: int
    box_width: int
    box_height: int
    detector: str
    model: str


@dataclass
class DetectionEvent:
    class_name: str
    start_clip_seconds: float
    end_clip_seconds: float
    start_clip_time: str
    end_clip_time: str
    start_movie_seconds: float
    end_movie_seconds: float
    start_movie_time: str
    end_movie_time: str
    detection_count: int
    maximum_confidence: float
    mean_confidence: float


@dataclass
class ScanReport:
    source: str
    detector: str
    model: str
    inference_provider: list[str]
    video_fps: float
    video_frames: int
    duration_seconds: float
    sample_fps: float
    sample_interval_frames: int
    movie_offset_seconds: float
    minimum_confidence: float
    blur_classes: list[str]
    scanned_frames: int
    detection_count: int
    elapsed_seconds: float
    effective_scan_fps: float
    detections: list[Detection]
    events: list[DetectionEvent]


def seconds_to_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)

    hours = int(seconds // 3600)
    remainder = seconds - hours * 3600

    minutes = int(remainder // 60)
    seconds_remaining = remainder - minutes * 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds_remaining:06.3f}"
    )


def parse_timestamp(value: str) -> float:
    parts = value.split(":")

    if len(parts) == 1:
        return float(parts[0])

    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)

    if len(parts) == 3:
        hours, minutes, seconds = parts
        return (
            int(hours) * 3600
            + int(minutes) * 60
            + float(seconds)
        )

    raise ValueError(
        f"Invalid timestamp: {value}"
    )


def group_events(
    detections: list[Detection],
    maximum_gap_seconds: float,
) -> list[DetectionEvent]:

    grouped: dict[str, list[Detection]] = {}

    for detection in detections:
        grouped.setdefault(
            detection.class_name,
            [],
        ).append(detection)

    events: list[DetectionEvent] = []

    for class_name, class_detections in grouped.items():

        class_detections.sort(
            key=lambda item: item.clip_seconds
        )

        current_group: list[Detection] = []

        for detection in class_detections:

            if not current_group:
                current_group.append(detection)
                continue

            gap = (
                detection.clip_seconds
                - current_group[-1].clip_seconds
            )

            if gap <= maximum_gap_seconds:
                current_group.append(detection)
                continue

            events.append(
                create_event(
                    class_name,
                    current_group,
                )
            )

            current_group = [detection]

        if current_group:
            events.append(
                create_event(
                    class_name,
                    current_group,
                )
            )

    events.sort(
        key=lambda item: item.start_clip_seconds
    )

    return events


def create_event(
    class_name: str,
    detections: list[Detection],
) -> DetectionEvent:

    confidences = [
        detection.confidence
        for detection in detections
    ]

    first = detections[0]
    last = detections[-1]

    return DetectionEvent(
        class_name=class_name,
        start_clip_seconds=round(
            first.clip_seconds,
            3,
        ),
        end_clip_seconds=round(
            last.clip_seconds,
            3,
        ),
        start_clip_time=first.clip_time,
        end_clip_time=last.clip_time,
        start_movie_seconds=round(
            first.movie_seconds,
            3,
        ),
        end_movie_seconds=round(
            last.movie_seconds,
            3,
        ),
        start_movie_time=first.movie_time,
        end_movie_time=last.movie_time,
        detection_count=len(detections),
        maximum_confidence=round(
            max(confidences),
            4,
        ),
        mean_confidence=round(
            sum(confidences) / len(confidences),
            4,
        ),
    )


def scan_video(
    video_path: Path,
    movie_offset_seconds: float,
    sample_fps: float,
    minimum_confidence: float,
    blur_classes: set[str],
    providers: list[str] | None = None,
) -> ScanReport:

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    video_fps = capture.get(
        cv2.CAP_PROP_FPS
    )

    if not video_fps or video_fps <= 0:
        capture.release()
        raise RuntimeError(
            "Could not determine video frame rate."
        )

    frame_count = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    duration_seconds = (
        frame_count / video_fps
        if frame_count > 0
        else 0.0
    )

    sample_interval_frames = max(
        1,
        round(video_fps / sample_fps),
    )

    detector = NudeDetector(
        providers=providers,
    )

    actual_providers = (
        detector.onnx_session.get_providers()
    )

    detections: list[Detection] = []

    frame_number = 0
    scanned_frames = 0

    started = time.perf_counter()

    try:
        while True:

            success, frame = capture.read()

            if not success:
                break

            if (
                frame_number
                % sample_interval_frames
                != 0
            ):
                frame_number += 1
                continue

            clip_seconds = (
                frame_number / video_fps
            )

            movie_seconds = (
                movie_offset_seconds
                + clip_seconds
            )

            raw_detections = (
                detector.detect(frame)
            )

            scanned_frames += 1

            for item in raw_detections:

                class_name = item.get("class")
                confidence = float(
                    item.get("score", 0.0)
                )

                if class_name not in blur_classes:
                    continue

                if confidence < minimum_confidence:
                    continue

                box = item.get(
                    "box",
                    [0, 0, 0, 0],
                )

                if len(box) != 4:
                    continue

                x, y, width, height = (
                    int(value)
                    for value in box
                )

                detections.append(
                    Detection(
                        frame_number=frame_number,
                        clip_seconds=round(
                            clip_seconds,
                            3,
                        ),
                        clip_time=seconds_to_timestamp(
                            clip_seconds
                        ),
                        movie_seconds=round(
                            movie_seconds,
                            3,
                        ),
                        movie_time=seconds_to_timestamp(
                            movie_seconds
                        ),
                        class_name=class_name,
                        confidence=round(
                            confidence,
                            4,
                        ),
                        box_x=x,
                        box_y=y,
                        box_width=width,
                        box_height=height,
                        detector="NudeNet",
                        model="bundled-320n",
                    )
                )

            frame_number += 1

    finally:
        capture.release()

    elapsed_seconds = (
        time.perf_counter() - started
    )

    effective_scan_fps = (
        scanned_frames / elapsed_seconds
        if elapsed_seconds > 0
        else 0.0
    )

    maximum_gap_seconds = max(
        0.75,
        2.5 / sample_fps,
    )

    events = group_events(
        detections=detections,
        maximum_gap_seconds=maximum_gap_seconds,
    )

    return ScanReport(
        source=str(video_path.resolve()),
        detector="NudeNet",
        model="bundled-320n",
        inference_provider=actual_providers,
        video_fps=round(video_fps, 4),
        video_frames=frame_count,
        duration_seconds=round(
            duration_seconds,
            3,
        ),
        sample_fps=sample_fps,
        sample_interval_frames=(
            sample_interval_frames
        ),
        movie_offset_seconds=(
            movie_offset_seconds
        ),
        minimum_confidence=(
            minimum_confidence
        ),
        blur_classes=sorted(
            blur_classes
        ),
        scanned_frames=scanned_frames,
        detection_count=len(detections),
        elapsed_seconds=round(
            elapsed_seconds,
            3,
        ),
        effective_scan_fps=round(
            effective_scan_fps,
            2,
        ),
        detections=detections,
        events=events,
    )


def print_summary(
    report: ScanReport,
) -> None:

    print()
    print("Nudity scan summary")
    print("=" * 60)

    print(
        f"Detector:        "
        f"{report.detector}"
    )

    print(
        f"Model:           "
        f"{report.model}"
    )

    print(
        f"Provider:        "
        f"{', '.join(report.inference_provider)}"
    )

    print(
        f"Video FPS:       "
        f"{report.video_fps}"
    )

    print(
        f"Sample FPS:      "
        f"{report.sample_fps}"
    )

    print(
        f"Frames scanned:  "
        f"{report.scanned_frames}"
    )

    print(
        f"Detections:      "
        f"{report.detection_count}"
    )

    print(
        f"Events:          "
        f"{len(report.events)}"
    )

    print(
        f"Scan speed:      "
        f"{report.effective_scan_fps} sampled FPS"
    )

    print()

    if not report.events:
        print(
            "No configured exposed-body events "
            "were detected."
        )
        return

    print("Detected events")
    print("-" * 60)

    for event in report.events:

        print(
            f"{event.class_name}"
        )

        print(
            f"  Clip:       "
            f"{event.start_clip_time}"
            f" -> "
            f"{event.end_clip_time}"
        )

        print(
            f"  Movie:      "
            f"{event.start_movie_time}"
            f" -> "
            f"{event.end_movie_time}"
        )

        print(
            f"  Detections: "
            f"{event.detection_count}"
        )

        print(
            f"  Max conf:   "
            f"{event.maximum_confidence:.4f}"
        )

        print(
            f"  Mean conf:  "
            f"{event.mean_confidence:.4f}"
        )

        print()


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Scan a video for configured "
            "exposed-body classes."
        )
    )

    parser.add_argument(
        "video",
        type=Path,
    )

    parser.add_argument(
        "--movie-offset",
        default="00:00:00",
        help=(
            "Original movie timestamp "
            "corresponding to clip time zero."
        ),
    )

    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--minimum-confidence",
        type=float,
        default=0.35,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "nudity-scan-results.json"
        ),
    )

    args = parser.parse_args()

    if args.sample_fps <= 0:
        raise ValueError(
            "--sample-fps must be greater than zero."
        )

    if not (
        0.0
        <= args.minimum_confidence
        <= 1.0
    ):
        raise ValueError(
            "--minimum-confidence must "
            "be between 0 and 1."
        )

    report = scan_video(
        video_path=args.video,
        movie_offset_seconds=parse_timestamp(
            args.movie_offset
        ),
        sample_fps=args.sample_fps,
        minimum_confidence=(
            args.minimum_confidence
        ),
        blur_classes=DEFAULT_BLUR_CLASSES,
        providers=[
            "CPUExecutionProvider",
        ],
    )

    args.output.write_text(
        json.dumps(
            asdict(report),
            indent=2,
        ),
        encoding="utf-8",
    )

    print_summary(report)

    print(
        f"Full report: "
        f"{args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
