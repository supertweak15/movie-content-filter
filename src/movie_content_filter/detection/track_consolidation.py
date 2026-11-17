from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class FrameCandidate:
    frame_number: int
    movie_seconds: float
    class_name: str
    confidence: float
    box: list[int]
    evidence_score: float
    scene_support: bool
    nudenet_match: bool
    box_iou: float | None
    decision: str


@dataclass
class DetectionTrack:
    track_id: int
    class_name: str
    start_movie_seconds: float
    end_movie_seconds: float
    duration_seconds: float
    frame_count: int
    unique_frame_count: int
    start_frame: int
    end_frame: int
    maximum_confidence: float
    mean_confidence: float
    maximum_evidence_score: float
    mean_evidence_score: float
    scene_supported_frames: int
    nudenet_matched_frames: int
    median_cross_detector_iou: float | None
    first_box: list[int]
    last_box: list[int]
    union_box: list[int]
    median_box: list[int]
    decision: str
    decision_reason: str


@dataclass
class ConsolidationReport:
    source_detection_count: int
    track_count: int
    auto_approved_track_count: int
    calibration_review_track_count: int
    rejected_track_count: int
    tracks: list[DetectionTrack]


def load_json(
    path: Path,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Agreement report not found: {path}"
        )

    return json.loads(
        path.read_text(
            encoding="utf-8",
        )
    )


def seconds_to_timestamp(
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


def box_area(
    box: list[int],
) -> float:
    if len(box) != 4:
        return 0.0

    x1, y1, x2, y2 = box

    return float(
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )


def intersection_over_union(
    first: list[int],
    second: list[int],
) -> float:
    if (
        len(first) != 4
        or len(second) != 4
    ):
        return 0.0

    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = float(
        max(0, ix2 - ix1)
        * max(0, iy2 - iy1)
    )

    if intersection <= 0:
        return 0.0

    union = (
        box_area(first)
        + box_area(second)
        - intersection
    )

    if union <= 0:
        return 0.0

    return intersection / union


def box_center(
    box: list[int],
) -> tuple[float, float]:
    x1, y1, x2, y2 = box

    return (
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0,
    )


def center_distance_ratio(
    first: list[int],
    second: list[int],
) -> float:
    first_x, first_y = box_center(
        first
    )

    second_x, second_y = box_center(
        second
    )

    distance = (
        (first_x - second_x) ** 2
        + (first_y - second_y) ** 2
    ) ** 0.5

    first_width = max(
        1,
        first[2] - first[0],
    )

    first_height = max(
        1,
        first[3] - first[1],
    )

    reference_diagonal = (
        first_width ** 2
        + first_height ** 2
    ) ** 0.5

    return (
        distance
        / max(reference_diagonal, 1.0)
    )


def union_box(
    boxes: list[list[int]],
) -> list[int]:
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def median_box(
    boxes: list[list[int]],
) -> list[int]:
    return [
        int(round(statistics.median(
            box[index]
            for box in boxes
        )))
        for index in range(4)
    ]


def normalize_candidates(
    report: dict[str, Any],
) -> list[FrameCandidate]:
    candidates: list[FrameCandidate] = []

    for item in report.get(
        "matches",
        [],
    ):
        box = item.get(
            "erax_box",
            [0, 0, 0, 0],
        )

        if len(box) != 4:
            continue

        candidates.append(
            FrameCandidate(
                frame_number=int(
                    item.get(
                        "erax_frame_number",
                        -1,
                    )
                ),
                movie_seconds=float(
                    item.get(
                        "erax_movie_seconds",
                        0.0,
                    )
                ),
                class_name=str(
                    item.get(
                        "erax_class",
                        "",
                    )
                ),
                confidence=float(
                    item.get(
                        "erax_confidence",
                        0.0,
                    )
                ),
                box=[
                    int(value)
                    for value in box
                ],
                evidence_score=float(
                    item.get(
                        "evidence_score",
                        0.0,
                    )
                ),
                scene_support=bool(
                    item.get(
                        "scene_evidence_support",
                        False,
                    )
                ),
                nudenet_match=(
                    item.get(
                        "nudenet_frame_number"
                    )
                    is not None
                ),
                box_iou=(
                    float(
                        item["box_iou"]
                    )
                    if item.get(
                        "box_iou"
                    )
                    is not None
                    else None
                ),
                decision=str(
                    item.get(
                        "decision",
                        "",
                    )
                ),
            )
        )

    candidates.sort(
        key=lambda item: (
            item.movie_seconds,
            item.frame_number,
        )
    )

    return candidates


def same_track(
    previous: FrameCandidate,
    current: FrameCandidate,
    maximum_time_gap: float,
    minimum_iou: float,
    maximum_center_distance_ratio: float,
) -> bool:
    if (
        previous.class_name
        != current.class_name
    ):
        return False

    time_gap = (
        current.movie_seconds
        - previous.movie_seconds
    )

    if (
        time_gap < 0
        or time_gap > maximum_time_gap
    ):
        return False

    iou = intersection_over_union(
        previous.box,
        current.box,
    )

    movement = center_distance_ratio(
        previous.box,
        current.box,
    )

    # Strong box overlap alone is enough.
    if iou >= minimum_iou:
        return True

    # Allow lower overlap when the center moved only
    # a small amount. This helps with body motion,
    # detector jitter, and rapid box-size changes.
    if (
        movement
        <= maximum_center_distance_ratio
        and iou >= 0.05
    ):
        return True

    return False


def split_into_tracks(
    candidates: list[FrameCandidate],
    maximum_time_gap: float,
    minimum_iou: float,
    maximum_center_distance_ratio: float,
) -> list[list[FrameCandidate]]:
    if not candidates:
        return []

    grouped_by_class: dict[
        str,
        list[FrameCandidate],
    ] = {}

    for candidate in candidates:
        grouped_by_class.setdefault(
            candidate.class_name,
            [],
        ).append(
            candidate
        )

    raw_tracks: list[
        list[FrameCandidate]
    ] = []

    for class_candidates in (
        grouped_by_class.values()
    ):
        class_candidates.sort(
            key=lambda item: (
                item.movie_seconds,
                item.frame_number,
            )
        )

        current_track: list[
            FrameCandidate
        ] = []

        for candidate in class_candidates:
            if not current_track:
                current_track.append(
                    candidate
                )
                continue

            if same_track(
                previous=current_track[-1],
                current=candidate,
                maximum_time_gap=(
                    maximum_time_gap
                ),
                minimum_iou=minimum_iou,
                maximum_center_distance_ratio=(
                    maximum_center_distance_ratio
                ),
            ):
                current_track.append(
                    candidate
                )
                continue

            raw_tracks.append(
                current_track
            )
            current_track = [
                candidate
            ]

        if current_track:
            raw_tracks.append(
                current_track
            )

    raw_tracks.sort(
        key=lambda track:
        track[0].movie_seconds
    )

    return raw_tracks


def consecutive_frame_run(
    track: list[FrameCandidate],
    maximum_frame_gap: int,
) -> int:
    if not track:
        return 0

    frame_numbers = sorted(
        {
            item.frame_number
            for item in track
        }
    )

    if not frame_numbers:
        return 0

    longest = 1
    current = 1

    for previous, frame in zip(
        frame_numbers,
        frame_numbers[1:],
    ):
        frame_gap = (
            frame - previous
        )

        if frame_gap <= maximum_frame_gap:
            current += 1

            longest = max(
                longest,
                current,
            )
        else:
            current = 1

    return longest


def decide_track(
    track: list[FrameCandidate],
    consecutive_run: int,
) -> tuple[str, str]:
    confidences = [
        item.confidence
        for item in track
    ]

    evidence_scores = [
        item.evidence_score
        for item in track
    ]

    maximum_confidence = max(
        confidences
    )

    maximum_score = max(
        evidence_scores
    )

    mean_score = statistics.mean(
        evidence_scores
    )

    scene_frames = sum(
        1
        for item in track
        if item.scene_support
    )

    nudenet_frames = sum(
        1
        for item in track
        if item.nudenet_match
    )

    # Deliberately conservative first-pass
    # automatic approval rules.
    auto_approve = (
        maximum_score >= 78.0
        and maximum_confidence >= 0.28
        and len(track) >= 4
        and consecutive_run >= 3
        and scene_frames >= 1
        and nudenet_frames >= 1
    )

    if auto_approve:
        return (
            "AUTO_APPROVE",
            (
                "Track passed strict calibration rules: "
                f"max score {maximum_score:.2f}, "
                f"max confidence {maximum_confidence:.4f}, "
                f"{len(track)} detections, "
                f"consecutive run {consecutive_run}, "
                f"{scene_frames} scene-supported frames, "
                f"{nudenet_frames} NudeNet-matched frames."
            ),
        )

    review = (
        maximum_score >= 45.0
        and len(track) >= 2
        and consecutive_run >= 2
    )

    if review:
        return (
            "REVIEW_DURING_CALIBRATION",
            (
                "Track has meaningful evidence but "
                "did not satisfy every automatic rule: "
                f"max score {maximum_score:.2f}, "
                f"mean score {mean_score:.2f}, "
                f"max confidence {maximum_confidence:.4f}, "
                f"{len(track)} detections, "
                f"consecutive run {consecutive_run}."
            ),
        )

    return (
        "REJECT_LOW_EVIDENCE",
        (
            "Track did not meet minimum event-level "
            "evidence requirements: "
            f"max score {maximum_score:.2f}, "
            f"mean score {mean_score:.2f}, "
            f"{len(track)} detections, "
            f"consecutive run {consecutive_run}."
        ),
    )


def summarize_track(
    track_id: int,
    track: list[FrameCandidate],
    maximum_frame_gap: int,
) -> DetectionTrack:
    if not track:
        raise ValueError(
            "Cannot summarize an empty track."
        )

    ordered = sorted(
        track,
        key=lambda item: (
            item.movie_seconds,
            item.frame_number,
        ),
    )

    confidences = [
        item.confidence
        for item in ordered
    ]

    evidence_scores = [
        item.evidence_score
        for item in ordered
    ]

    boxes = [
        item.box
        for item in ordered
    ]

    iou_values = [
        item.box_iou
        for item in ordered
        if item.box_iou is not None
    ]

    scene_supported_frames = sum(
        1
        for item in ordered
        if item.scene_support
    )

    nudenet_matched_frames = sum(
        1
        for item in ordered
        if item.nudenet_match
    )

    unique_frames = {
        item.frame_number
        for item in ordered
    }

    consecutive_run = (
        consecutive_frame_run(
            ordered,
            maximum_frame_gap=(
                maximum_frame_gap
            ),
        )
    )

    decision, reason = decide_track(
        ordered,
        consecutive_run,
    )

    start_seconds = (
        ordered[0].movie_seconds
    )

    end_seconds = (
        ordered[-1].movie_seconds
    )

    median_iou = (
        round(
            statistics.median(
                iou_values
            ),
            4,
        )
        if iou_values
        else None
    )

    return DetectionTrack(
        track_id=track_id,
        class_name=(
            ordered[0].class_name
        ),
        start_movie_seconds=round(
            start_seconds,
            3,
        ),
        end_movie_seconds=round(
            end_seconds,
            3,
        ),
        duration_seconds=round(
            max(
                0.0,
                end_seconds
                - start_seconds,
            ),
            3,
        ),
        frame_count=len(
            ordered
        ),
        unique_frame_count=len(
            unique_frames
        ),
        start_frame=(
            ordered[0].frame_number
        ),
        end_frame=(
            ordered[-1].frame_number
        ),
        maximum_confidence=round(
            max(
                confidences
            ),
            4,
        ),
        mean_confidence=round(
            statistics.mean(
                confidences
            ),
            4,
        ),
        maximum_evidence_score=round(
            max(
                evidence_scores
            ),
            2,
        ),
        mean_evidence_score=round(
            statistics.mean(
                evidence_scores
            ),
            2,
        ),
        scene_supported_frames=(
            scene_supported_frames
        ),
        nudenet_matched_frames=(
            nudenet_matched_frames
        ),
        median_cross_detector_iou=(
            median_iou
        ),
        first_box=ordered[0].box,
        last_box=ordered[-1].box,
        union_box=union_box(
            boxes
        ),
        median_box=median_box(
            boxes
        ),
        decision=decision,
        decision_reason=reason,
    )


def consolidate_tracks(
    report: dict[str, Any],
    maximum_time_gap: float,
    minimum_iou: float,
    maximum_center_distance_ratio: float,
    maximum_frame_gap: int,
) -> ConsolidationReport:
    candidates = normalize_candidates(
        report
    )

    raw_tracks = split_into_tracks(
        candidates=candidates,
        maximum_time_gap=(
            maximum_time_gap
        ),
        minimum_iou=minimum_iou,
        maximum_center_distance_ratio=(
            maximum_center_distance_ratio
        ),
    )

    tracks = [
        summarize_track(
            track_id=index + 1,
            track=raw_track,
            maximum_frame_gap=(
                maximum_frame_gap
            ),
        )
        for index, raw_track
        in enumerate(
            raw_tracks
        )
    ]

    tracks.sort(
        key=lambda item: (
            item.start_movie_seconds,
            item.track_id,
        )
    )

    auto_approved = sum(
        1
        for track in tracks
        if track.decision
        == "AUTO_APPROVE"
    )

    calibration_review = sum(
        1
        for track in tracks
        if track.decision
        == "REVIEW_DURING_CALIBRATION"
    )

    rejected = sum(
        1
        for track in tracks
        if track.decision
        == "REJECT_LOW_EVIDENCE"
    )

    return ConsolidationReport(
        source_detection_count=len(
            candidates
        ),
        track_count=len(
            tracks
        ),
        auto_approved_track_count=(
            auto_approved
        ),
        calibration_review_track_count=(
            calibration_review
        ),
        rejected_track_count=(
            rejected
        ),
        tracks=tracks,
    )


def print_summary(
    report: ConsolidationReport,
) -> None:
    print()
    print("Track consolidation")
    print("=" * 78)

    print(
        f"Source detections:          "
        f"{report.source_detection_count}"
    )

    print(
        f"Consolidated tracks:        "
        f"{report.track_count}"
    )

    print()
    print("Track decisions")
    print("-" * 78)

    print(
        f"AUTO_APPROVE:               "
        f"{report.auto_approved_track_count}"
    )

    print(
        f"REVIEW_DURING_CALIBRATION:  "
        f"{report.calibration_review_track_count}"
    )

    print(
        f"REJECT_LOW_EVIDENCE:        "
        f"{report.rejected_track_count}"
    )

    print()
    print("Tracks")
    print("-" * 78)

    for track in report.tracks:
        print(
            f"Track {track.track_id}: "
            f"{track.class_name}"
        )

        print(
            "  Movie:       "
            f"{seconds_to_timestamp(track.start_movie_seconds)}"
            " -> "
            f"{seconds_to_timestamp(track.end_movie_seconds)}"
        )

        print(
            f"  Duration:    "
            f"{track.duration_seconds:.3f} sec"
        )

        print(
            f"  Frames:      "
            f"{track.unique_frame_count}"
        )

        print(
            f"  Confidence:  "
            f"mean={track.mean_confidence:.4f}, "
            f"max={track.maximum_confidence:.4f}"
        )

        print(
            f"  Evidence:    "
            f"mean={track.mean_evidence_score:.2f}, "
            f"max={track.maximum_evidence_score:.2f}"
        )

        print(
            f"  Scene frames:"
            f" {track.scene_supported_frames}"
        )

        print(
            f"  NudeNet:     "
            f"{track.nudenet_matched_frames} "
            f"matched frames"
        )

        median_iou_text = (
            str(track.median_cross_detector_iou)
            if track.median_cross_detector_iou is not None
            else "N/A"
        )
        print(f"  Median IoU:  {median_iou_text}")

        print(
            f"  Median box:  "
            f"{track.median_box}"
        )

        print(
            f"  Decision:    "
            f"{track.decision}"
        )

        print(
            f"  Reason:      "
            f"{track.decision_reason}"
        )

        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Consolidate frame-level detector agreement "
            "into stable spatial tracks."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "detector-agreement-results.json"
        ),
    )

    parser.add_argument(
        "--maximum-time-gap",
        type=float,
        default=0.25,
        help=(
            "Maximum time gap between detections "
            "belonging to the same track."
        ),
    )

    parser.add_argument(
        "--minimum-iou",
        type=float,
        default=0.20,
        help=(
            "Minimum adjacent-box IoU that directly "
            "qualifies detections for the same track."
        ),
    )

    parser.add_argument(
        "--maximum-center-distance-ratio",
        type=float,
        default=0.40,
        help=(
            "Maximum normalized box-center movement "
            "allowed when IoU is low."
        ),
    )

    parser.add_argument(
        "--maximum-frame-gap",
        type=int,
        default=4,
        help=(
            "Maximum source-frame gap considered "
            "continuous for approval."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "track-consolidation-results.json"
        ),
    )

    args = parser.parse_args()

    source_report = load_json(
        args.input
    )

    report = consolidate_tracks(
        report=source_report,
        maximum_time_gap=(
            args.maximum_time_gap
        ),
        minimum_iou=args.minimum_iou,
        maximum_center_distance_ratio=(
            args.maximum_center_distance_ratio
        ),
        maximum_frame_gap=(
            args.maximum_frame_gap
        ),
    )

    args.output.write_text(
        json.dumps(
            asdict(report),
            indent=2,
        ),
        encoding="utf-8",
    )

    print_summary(
        report
    )

    print(
        f"Full report: "
        f"{args.output.resolve()}"
    )


if __name__ == "__main__":
    main()
