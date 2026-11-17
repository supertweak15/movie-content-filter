from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
from nudenet import NudeDetector


BLUR_CLASSES = {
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
    movie_seconds: float
    class_name: str
    confidence: float
    box: list[int]


@dataclass
class Event:
    class_name: str
    start_movie_seconds: float
    end_movie_seconds: float
    detection_count: int
    max_confidence: float
    mean_confidence: float


def timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    seconds -= hours * 3600
    minutes = int(seconds // 60)
    seconds -= minutes * 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:06.3f}"
    )


def parse_timestamp(value: str) -> float:
    parts = value.split(":")

    if len(parts) == 3:
        return (
            int(parts[0]) * 3600
            + int(parts[1]) * 60
            + float(parts[2])
        )

    return float(value)


def create_event(
    class_name: str,
    detections: list[Detection],
) -> Event:
    confidences = [
        item.confidence
        for item in detections
    ]

    return Event(
        class_name=class_name,
        start_movie_seconds=detections[0].movie_seconds,
        end_movie_seconds=detections[-1].movie_seconds,
        detection_count=len(detections),
        max_confidence=round(max(confidences), 4),
        mean_confidence=round(
            sum(confidences) / len(confidences),
            4,
        ),
    )


def group_events(
    detections: list[Detection],
    max_gap: float = 0.75,
) -> list[Event]:
    events = []

    for class_name in BLUR_CLASSES:
        items = sorted(
            [
                item
                for item in detections
                if item.class_name == class_name
            ],
            key=lambda item: item.movie_seconds,
        )

        current = []

        for detection in items:
            if (
                current
                and detection.movie_seconds
                - current[-1].movie_seconds
                > max_gap
            ):
                events.append(
                    create_event(
                        class_name,
                        current,
                    )
                )
                current = []

            current.append(detection)

        if current:
            events.append(
                create_event(
                    class_name,
                    current,
                )
            )

    return sorted(
        events,
        key=lambda item: item.start_movie_seconds,
    )


def scan_video(
    video_path: Path,
    model_path: Path,
    movie_offset_seconds: float,
    sample_fps: float,
    minimum_confidence: float,
) -> tuple[list[Detection], list[Event], dict]:

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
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
            "Could not determine video FPS."
        )

    frame_count = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    sample_interval = max(
        1,
        round(video_fps / sample_fps),
    )

    print(
        f"Loading 640m model: "
        f"{model_path.resolve()}"
    )

    detector = NudeDetector(
        model_path=str(model_path),
        providers=[
            "CPUExecutionProvider",
        ],
        inference_resolution=640,
    )

    providers = (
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
                frame_number % sample_interval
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

            results = detector.detect(
                frame
            )

            scanned_frames += 1

            for item in results:
                class_name = item.get(
                    "class"
                )

                confidence = float(
                    item.get(
                        "score",
                        0.0,
                    )
                )

                if class_name not in BLUR_CLASSES:
                    continue

                if (
                    confidence
                    < minimum_confidence
                ):
                    continue

                box = item.get(
                    "box",
                    [0, 0, 0, 0],
                )

                detections.append(
                    Detection(
                        frame_number=frame_number,
                        clip_seconds=round(
                            clip_seconds,
                            3,
                        ),
                        movie_seconds=round(
                            movie_seconds,
                            3,
                        ),
                        class_name=class_name,
                        confidence=round(
                            confidence,
                            4,
                        ),
                        box=[
                            int(value)
                            for value in box
                        ],
                    )
                )

            frame_number += 1

    finally:
        capture.release()

    elapsed = (
        time.perf_counter()
        - started
    )

    events = group_events(
        detections
    )

    metadata = {
        "model": "NudeNet-640m",
        "model_path": str(
            model_path.resolve()
        ),
        "inference_resolution": 640,
        "providers": providers,
        "video_fps": video_fps,
        "video_frames": frame_count,
        "sample_fps": sample_fps,
        "sample_interval_frames": (
            sample_interval
        ),
        "scanned_frames": scanned_frames,
        "detection_count": len(
            detections
        ),
        "event_count": len(
            events
        ),
        "elapsed_seconds": round(
            elapsed,
            3,
        ),
        "effective_scan_fps": round(
            scanned_frames / elapsed,
            2,
        ) if elapsed > 0 else 0.0,
    }

    return (
        detections,
        events,
        metadata,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone NudeNet 640m comparison scanner."
        )
    )

    parser.add_argument(
        "video",
        type=Path,
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path(
            "models/640m.onnx"
        ),
    )

    parser.add_argument(
        "--movie-offset",
        default="00:02:50",
    )

    parser.add_argument(
        "--sample-fps",
        type=float,
        default=12.0,
    )

    parser.add_argument(
        "--minimum-confidence",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "nudity-scan-results-640m.json"
        ),
    )

    args = parser.parse_args()

    detections, events, metadata = scan_video(
        video_path=args.video,
        model_path=args.model,
        movie_offset_seconds=parse_timestamp(
            args.movie_offset
        ),
        sample_fps=args.sample_fps,
        minimum_confidence=args.minimum_confidence,
    )

    report = {
        "metadata": metadata,
        "detections": [
            asdict(item)
            for item in detections
        ],
        "events": [
            asdict(item)
            for item in events
        ],
    }

    args.output.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("NudeNet 640m comparison")
    print("=" * 64)

    print(
        f"Model:          "
        f"{metadata['model']}"
    )

    print(
        f"Resolution:     "
        f"{metadata['inference_resolution']}"
    )

    print(
        f"Provider:       "
        f"{', '.join(metadata['providers'])}"
    )

    print(
        f"Video FPS:      "
        f"{metadata['video_fps']}"
    )

    print(
        f"Sample FPS:     "
        f"{metadata['sample_fps']}"
    )

    print(
        f"Frames scanned: "
        f"{metadata['scanned_frames']}"
    )

    print(
        f"Detections:     "
        f"{metadata['detection_count']}"
    )

    print(
        f"Events:         "
        f"{metadata['event_count']}"
    )

    print(
        f"Scan speed:     "
        f"{metadata['effective_scan_fps']} "
        f"sampled FPS"
    )

    print()

    if events:
        print("Detected events")
        print("-" * 64)

        for event in events:
            print(
                event.class_name
            )

            print(
                "  Movie:      "
                f"{timestamp(event.start_movie_seconds)}"
                " -> "
                f"{timestamp(event.end_movie_seconds)}"
            )

            print(
                "  Detections: "
                f"{event.detection_count}"
            )

            print(
                "  Max conf:   "
                f"{event.max_confidence:.4f}"
            )

            print(
                "  Mean conf:  "
                f"{event.mean_confidence:.4f}"
            )

            print()

    else:
        print(
            "No configured exposed-body "
            "events detected."
        )

    print(
        f"Full report: "
        f"{args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
