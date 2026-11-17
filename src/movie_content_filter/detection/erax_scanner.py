from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


MODEL_PATH = Path(
    "models/erax_nsfw_yolo11m.pt"
)

# EraX classes:
# 0 anus
# 1 make_love
# 2 nipple
# 3 penis
# 4 vagina

SPATIAL_CLASS_MAP = {
    "anus": "ANUS_EXPOSED",
    "nipple": "NIPPLE_EXPOSED",
    "penis": "MALE_GENITALIA_EXPOSED",
    "vagina": "FEMALE_GENITALIA_EXPOSED",
}

SCENE_EVIDENCE_CLASSES = {
    "make_love",
}


@dataclass
class Detection:
    frame_number: int
    clip_seconds: float
    movie_seconds: float
    source_class: str
    normalized_class: str
    confidence: float
    box: list[int]
    spatial_candidate: bool


@dataclass
class Event:
    normalized_class: str
    start_movie_seconds: float
    end_movie_seconds: float
    detection_count: int
    max_confidence: float
    mean_confidence: float
    spatial_candidate: bool


@dataclass
class ScanReport:
    model: str
    device: str
    precision: str
    inference_resolution: int
    video_fps: float
    sample_fps: float
    frames_scanned: int
    detection_count: int
    spatial_detection_count: int
    scene_evidence_count: int
    event_count: int
    elapsed_seconds: float
    effective_scan_fps: float
    detections: list[Detection]
    events: list[Event]


def timestamp(
    seconds: float,
) -> str:
    seconds = max(
        0.0,
        seconds,
    )

    hours = int(
        seconds // 3600
    )

    seconds -= hours * 3600

    minutes = int(
        seconds // 60
    )

    seconds -= minutes * 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:06.3f}"
    )


def parse_timestamp(
    value: str,
) -> float:
    parts = value.split(":")

    if len(parts) == 3:
        return (
            int(parts[0]) * 3600
            + int(parts[1]) * 60
            + float(parts[2])
        )

    if len(parts) == 2:
        return (
            int(parts[0]) * 60
            + float(parts[1])
        )

    if len(parts) == 1:
        return float(
            parts[0]
        )

    raise ValueError(
        f"Invalid timestamp: {value}"
    )


def normalize_class(
    source_class: str,
) -> tuple[str, bool]:
    if source_class in SPATIAL_CLASS_MAP:
        return (
            SPATIAL_CLASS_MAP[
                source_class
            ],
            True,
        )

    if (
        source_class
        in SCENE_EVIDENCE_CLASSES
    ):
        return (
            "SEXUAL_ACTIVITY_EVIDENCE",
            False,
        )

    return (
        source_class.upper(),
        False,
    )


def create_event(
    normalized_class: str,
    detections: list[Detection],
) -> Event:
    confidences = [
        detection.confidence
        for detection in detections
    ]

    return Event(
        normalized_class=normalized_class,
        start_movie_seconds=round(
            detections[
                0
            ].movie_seconds,
            3,
        ),
        end_movie_seconds=round(
            detections[
                -1
            ].movie_seconds,
            3,
        ),
        detection_count=len(
            detections
        ),
        max_confidence=round(
            max(
                confidences
            ),
            4,
        ),
        mean_confidence=round(
            sum(
                confidences
            )
            / len(
                confidences
            ),
            4,
        ),
        spatial_candidate=any(
            detection.spatial_candidate
            for detection in detections
        ),
    )


def group_events(
    detections: list[Detection],
    maximum_gap_seconds: float = 0.75,
) -> list[Event]:
    grouped: dict[
        str,
        list[Detection],
    ] = {}

    for detection in detections:
        grouped.setdefault(
            detection.normalized_class,
            [],
        ).append(
            detection
        )

    events: list[Event] = []

    for (
        normalized_class,
        class_detections,
    ) in grouped.items():
        class_detections.sort(
            key=lambda item:
            item.movie_seconds
        )

        current: list[
            Detection
        ] = []

        for detection in class_detections:
            if not current:
                current.append(
                    detection
                )
                continue

            gap = (
                detection.movie_seconds
                - current[
                    -1
                ].movie_seconds
            )

            if (
                gap
                <= maximum_gap_seconds
            ):
                current.append(
                    detection
                )
                continue
            events.append(
                create_event(
                    normalized_class,
                    current,
                )
            )

            current = [
                detection
            ]

        if current:
            events.append(
                create_event(
                    normalized_class,
                    current,
                )
            )

    events.sort(
        key=lambda event:
        event.start_movie_seconds
    )

    return events


def scan_video(
    video_path: Path,
    model_path: Path,
    movie_offset_seconds: float,
    sample_fps: float,
    minimum_confidence: float,
    inference_resolution: int = 640,
) -> ScanReport:
    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. "
            "The EraX comparison requires GPU inference."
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

    sample_interval_frames = max(
        1,
        round(video_fps / sample_fps),
    )

    print(
        f"Loading EraX model: "
        f"{model_path.resolve()}"
    )

    print(
        f"CUDA device: "
        f"{torch.cuda.get_device_name(0)}"
    )

    model = YOLO(
        str(model_path)
    )

    class_names = model.names

    detections: list[Detection] = []

    frame_number = 0
    scanned_frames = 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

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

            results = model.predict(
                source=frame,
                imgsz=inference_resolution,
                conf=minimum_confidence,
                device=0,
                verbose=False,
                save=False,
            )

            scanned_frames += 1

            if (
                scanned_frames % 50
                == 0
            ):
                print(
                    f"Scanned "
                    f"{scanned_frames} frames...",
                    flush=True,
                )

            for result in results:
                if result.boxes is None:
                    continue

                boxes = (
                    result.boxes
                    .xyxy
                    .detach()
                    .cpu()
                    .numpy()
                )

                confidences = (
                    result.boxes
                    .conf
                    .detach()
                    .cpu()
                    .numpy()
                )

                class_ids = (
                    result.boxes
                    .cls
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                for (
                    box,
                    confidence,
                    class_id,
                ) in zip(
                    boxes,
                    confidences,
                    class_ids,
                ):
                    source_class = str(
                        class_names[
                            int(class_id)
                        ]
                    ).lower()

                    if (
                        source_class
                        not in SPATIAL_CLASS_MAP
                        and source_class
                        not in SCENE_EVIDENCE_CLASSES
                    ):
                        continue

                    (
                        normalized_class,
                        spatial_candidate,
                    ) = normalize_class(
                        source_class
                    )

                    x1, y1, x2, y2 = [
                        int(round(value))
                        for value in box
                    ]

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
                            source_class=source_class,
                            normalized_class=(
                                normalized_class
                            ),
                            confidence=round(
                                float(confidence),
                                4,
                            ),
                            box=[
                                x1,
                                y1,
                                x2,
                                y2,
                            ],
                            spatial_candidate=(
                                spatial_candidate
                            ),
                        )
                    )

            frame_number += 1

    finally:
        capture.release()

    torch.cuda.synchronize()

    elapsed_seconds = (
        time.perf_counter()
        - started
    )

    events = group_events(
        detections=detections,
        maximum_gap_seconds=max(
            0.75,
            2.5 / sample_fps,
        ),
    )

    spatial_detection_count = sum(
        1
        for item in detections
        if item.spatial_candidate
    )

    scene_evidence_count = sum(
        1
        for item in detections
        if not item.spatial_candidate
    )

    effective_scan_fps = (
        scanned_frames / elapsed_seconds
        if elapsed_seconds > 0
        else 0.0
    )

    return ScanReport(
        model=model_path.name,
        device=torch.cuda.get_device_name(0),
        precision="fp32",
        inference_resolution=(
            inference_resolution
        ),
        video_fps=round(
            video_fps,
            4,
        ),
        sample_fps=sample_fps,
        frames_scanned=scanned_frames,
        detection_count=len(
            detections
        ),
        spatial_detection_count=(
            spatial_detection_count
        ),
        scene_evidence_count=(
            scene_evidence_count
        ),
        event_count=len(
            events
        ),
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark EraX NSFW detection "
            "on a calibration video."
        )
    )

    parser.add_argument(
        "video",
        type=Path,
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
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
        "--inference-resolution",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "erax-scan-results.json"
        ),
    )

    args = parser.parse_args()

    report = scan_video(
        video_path=args.video,
        model_path=args.model,
        movie_offset_seconds=parse_timestamp(
            args.movie_offset
        ),
        sample_fps=args.sample_fps,
        minimum_confidence=(
            args.minimum_confidence
        ),
        inference_resolution=(
            args.inference_resolution
        ),
    )

    args.output.write_text(
        json.dumps(
            asdict(report),
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("EraX CUDA comparison")
    print("=" * 72)

    print(
        f"Model:              "
        f"{report.model}"
    )

    print(
        f"GPU:                "
        f"{report.device}"
    )

    print(
        f"Precision:          "
        f"{report.precision}"
    )

    print(
        f"Resolution:         "
        f"{report.inference_resolution}"
    )

    print(
        f"Video FPS:          "
        f"{report.video_fps}"
    )

    print(
        f"Sample FPS:         "
        f"{report.sample_fps}"
    )

    print(
        f"Frames scanned:     "
        f"{report.frames_scanned}"
    )

    print(
        f"Total detections:   "
        f"{report.detection_count}"
    )

    print(
        f"Spatial detections: "
        f"{report.spatial_detection_count}"
    )

    print(
        f"Scene evidence:     "
        f"{report.scene_evidence_count}"
    )

    print(
        f"Events:             "
        f"{report.event_count}"
    )

    print(
        f"Elapsed:            "
        f"{report.elapsed_seconds:.3f} sec"
    )

    print(
        f"Scan speed:         "
        f"{report.effective_scan_fps:.2f} "
        f"sampled FPS"
    )

    print()

    if report.events:
        print("Detected events")
        print("-" * 72)

        for event in report.events:
            print(
                event.normalized_class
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

            print(
                "  Spatial:    "
                f"{event.spatial_candidate}"
            )

            print()

    else:
        print(
            "No EraX events exceeded "
            "the configured threshold."
        )

    print(
        f"Full report: "
        f"{args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
