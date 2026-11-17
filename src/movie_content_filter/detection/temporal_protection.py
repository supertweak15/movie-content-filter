from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ProtectedTrack:
    track_id: int
    source_track_ids: list[int]
    class_name: str
    original_decision: str
    protected_decision: str
    start_movie_seconds: float
    end_movie_seconds: float
    protected_start_movie_seconds: float
    protected_end_movie_seconds: float
    original_duration_seconds: float
    protected_duration_seconds: float
    pre_roll_seconds: float
    post_roll_seconds: float
    source_detection_count: int
    maximum_confidence: float
    maximum_evidence_score: float
    scene_evidence_supported: bool
    nudenet_supported: bool
    first_box: list[int]
    last_box: list[int]
    median_box: list[int]
    union_box: list[int]
    recovery_reason: str


@dataclass
class ProtectionReport:
    source_track_count: int
    protected_track_count: int
    merged_track_count: int
    recovered_breast_track_count: int
    auto_approved_count: int
    calibration_review_count: int
    rejected_count: int
    pre_roll_seconds: float
    post_roll_seconds: float
    maximum_bridge_gap_seconds: float
    protected_tracks: list[ProtectedTrack]


def load_json(
    path: Path,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required report not found: {path}"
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


def union_box(
    boxes: list[list[int]],
) -> list[int]:
    valid_boxes = [
        box
        for box in boxes
        if len(box) == 4
    ]

    if not valid_boxes:
        return [
            0,
            0,
            1,
            1,
        ]

    return [
        min(box[0] for box in valid_boxes),
        min(box[1] for box in valid_boxes),
        max(box[2] for box in valid_boxes),
        max(box[3] for box in valid_boxes),
    ]


def box_area(
    box: list[int],
) -> int:
    if len(box) != 4:
        return 0

    return (
        max(
            0,
            box[2] - box[0],
        )
        * max(
            0,
            box[3] - box[1],
        )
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

    intersection_x1 = max(
        first[0],
        second[0],
    )

    intersection_y1 = max(
        first[1],
        second[1],
    )

    intersection_x2 = min(
        first[2],
        second[2],
    )

    intersection_y2 = min(
        first[3],
        second[3],
    )

    intersection = (
        max(
            0,
            intersection_x2
            - intersection_x1,
        )
        * max(
            0,
            intersection_y2
            - intersection_y1,
        )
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

    return (
        intersection / union
    )


def boxes_compatible(
    first: list[int],
    second: list[int],
    minimum_iou: float,
) -> bool:
    return (
        intersection_over_union(
            first,
            second,
        )
        >= minimum_iou
    )


def source_track_to_protected(
    item: dict[str, Any],
    pre_roll_seconds: float,
    post_roll_seconds: float,
) -> ProtectedTrack:
    start_seconds = float(
        item["start_movie_seconds"]
    )

    end_seconds = float(
        item["end_movie_seconds"]
    )

    decision = str(
        item["decision"]
    )

    class_name = str(
        item["class_name"]
    )

    scene_supported = (
        int(
            item.get(
                "scene_supported_frames",
                0,
            )
        )
        > 0
    )

    nudenet_supported = (
        int(
            item.get(
                "nudenet_matched_frames",
                0,
            )
        )
        > 0
    )

    return ProtectedTrack(
        track_id=int(
            item["track_id"]
        ),
        source_track_ids=[
            int(
                item["track_id"]
            )
        ],
        class_name=class_name,
        original_decision=decision,
        protected_decision=decision,
        start_movie_seconds=round(
            start_seconds,
            3,
        ),
        end_movie_seconds=round(
            end_seconds,
            3,
        ),
        protected_start_movie_seconds=round(
            max(
                0.0,
                start_seconds
                - pre_roll_seconds,
            ),
            3,
        ),
        protected_end_movie_seconds=round(
            end_seconds
            + post_roll_seconds,
            3,
        ),
        original_duration_seconds=round(
            max(
                0.0,
                end_seconds
                - start_seconds,
            ),
            3,
        ),
        protected_duration_seconds=round(
            (
                end_seconds
                + post_roll_seconds
            )
            - max(
                0.0,
                start_seconds
                - pre_roll_seconds,
            ),
            3,
        ),
        pre_roll_seconds=(
            pre_roll_seconds
        ),
        post_roll_seconds=(
            post_roll_seconds
        ),
        source_detection_count=int(
            item.get(
                "unique_frame_count",
                item.get(
                    "frame_count",
                    0,
                ),
            )
        ),
        maximum_confidence=float(
            item.get(
                "maximum_confidence",
                0.0,
            )
        ),
        maximum_evidence_score=float(
            item.get(
                "maximum_evidence_score",
                0.0,
            )
        ),
        scene_evidence_supported=(
            scene_supported
        ),
        nudenet_supported=(
            nudenet_supported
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
        union_box=[
            int(value)
            for value in item[
                "union_box"
            ]
        ],
        recovery_reason=(
            "Original consolidated track."
        ),
    )


def recover_breast_track(
    track: ProtectedTrack,
    minimum_confidence: float,
    minimum_detection_count: int,
) -> ProtectedTrack:
    if (
        track.class_name
        != "NIPPLE_EXPOSED"
    ):
        return track

    if (
        track.protected_decision
        != "REJECT_LOW_EVIDENCE"
    ):
        return track

    enough_detections = (
        track.source_detection_count
        >= minimum_detection_count
    )

    confidence_pass = (
        track.maximum_confidence
        >= minimum_confidence
    )

    if not (
        track.scene_evidence_supported
        and (
            enough_detections
            or confidence_pass
        )
    ):
        return track

    track.protected_decision = (
        "REVIEW_DURING_CALIBRATION"
    )

    track.recovery_reason = (
        "Recovered fragmented breast track: "
        "scene evidence was active and the track "
        "met the calibration confidence/detection rule."
    )

    return track


def tracks_can_bridge(
    first: ProtectedTrack,
    second: ProtectedTrack,
    maximum_gap_seconds: float,
    minimum_iou: float,
) -> bool:
    if (
        first.class_name
        != second.class_name
    ):
        return False

    gap = (
        second.start_movie_seconds
        - first.end_movie_seconds
    )

    if (
        gap < 0
        or gap > maximum_gap_seconds
    ):
        return False

    # For breast recovery during calibration, scene
    # evidence permits bridging fragmented observations
    # even when rapid motion reduces spatial overlap.
    if (
        first.class_name
        == "NIPPLE_EXPOSED"
        and first.scene_evidence_supported
        and second.scene_evidence_supported
    ):
        return True

    return boxes_compatible(
        first.last_box,
        second.first_box,
        minimum_iou,
    )


def merge_tracks(
    first: ProtectedTrack,
    second: ProtectedTrack,
    pre_roll_seconds: float,
    post_roll_seconds: float,
) -> ProtectedTrack:
    source_ids = sorted(
        set(
            first.source_track_ids
            + second.source_track_ids
        )
    )

    original_start = min(
        first.start_movie_seconds,
        second.start_movie_seconds,
    )

    original_end = max(
        first.end_movie_seconds,
        second.end_movie_seconds,
    )

    protected_start = max(
        0.0,
        original_start
        - pre_roll_seconds,
    )

    protected_end = (
        original_end
        + post_roll_seconds
    )

    decisions = {
        first.protected_decision,
        second.protected_decision,
    }

    if "AUTO_APPROVE" in decisions:
        protected_decision = (
            "AUTO_APPROVE"
        )

    elif (
        "REVIEW_DURING_CALIBRATION"
        in decisions
    ):
        protected_decision = (
            "REVIEW_DURING_CALIBRATION"
        )

    else:
        protected_decision = (
            "REJECT_LOW_EVIDENCE"
        )

    boxes = [
        first.union_box,
        second.union_box,
    ]

    return ProtectedTrack(
        track_id=min(
            source_ids
        ),
        source_track_ids=(
            source_ids
        ),
        class_name=(
            first.class_name
        ),
        original_decision=(
            "MERGED"
        ),
        protected_decision=(
            protected_decision
        ),
        start_movie_seconds=round(
            original_start,
            3,
        ),
        end_movie_seconds=round(
            original_end,
            3,
        ),
        protected_start_movie_seconds=round(
            protected_start,
            3,
        ),
        protected_end_movie_seconds=round(
            protected_end,
            3,
        ),
        original_duration_seconds=round(
            original_end
            - original_start,
            3,
        ),
        protected_duration_seconds=round(
            protected_end
            - protected_start,
            3,
        ),
        pre_roll_seconds=(
            pre_roll_seconds
        ),
        post_roll_seconds=(
            post_roll_seconds
        ),
        source_detection_count=(
            first.source_detection_count
            + second.source_detection_count
        ),
        maximum_confidence=max(
            first.maximum_confidence,
            second.maximum_confidence,
        ),
        maximum_evidence_score=max(
            first.maximum_evidence_score,
            second.maximum_evidence_score,
        ),
        scene_evidence_supported=(
            first.scene_evidence_supported
            or second.scene_evidence_supported
        ),
        nudenet_supported=(
            first.nudenet_supported
            or second.nudenet_supported
        ),
        first_box=(
            first.first_box
        ),
        last_box=(
            second.last_box
        ),
        median_box=(
            first.median_box
            if first.source_detection_count
            >= second.source_detection_count
            else second.median_box
        ),
        union_box=union_box(
            boxes
        ),
        recovery_reason=(
            "Merged temporally adjacent compatible "
            f"tracks {source_ids} across a short gap."
        ),
    )


def apply_temporal_protection(
    consolidation_report: dict[str, Any],
    pre_roll_seconds: float,
    post_roll_seconds: float,
    maximum_bridge_gap_seconds: float,
    minimum_bridge_iou: float,
    breast_minimum_confidence: float,
    breast_minimum_detection_count: int,
) -> list[ProtectedTrack]:
    tracks = [
        source_track_to_protected(
            item=item,
            pre_roll_seconds=(
                pre_roll_seconds
            ),
            post_roll_seconds=(
                post_roll_seconds
            ),
        )
        for item in consolidation_report.get(
            "tracks",
            [],
        )
    ]

    tracks = [
        recover_breast_track(
            track=track,
            minimum_confidence=(
                breast_minimum_confidence
            ),
            minimum_detection_count=(
                breast_minimum_detection_count
            ),
        )
        for track in tracks
    ]

    tracks = recover_breast_clusters(
        tracks=tracks,
        maximum_gap_seconds=(
            maximum_bridge_gap_seconds
        ),
        minimum_confidence=(
            breast_minimum_confidence
        ),
        minimum_detection_count=(
            breast_minimum_detection_count
        ),
        pre_roll_seconds=(
            pre_roll_seconds
        ),
        post_roll_seconds=(
            post_roll_seconds
        ),
    )


    tracks.sort(
        key=lambda track: (
            track.class_name,
            track.start_movie_seconds,
        )
    )

    merged: list[
        ProtectedTrack
    ] = []

    for track in tracks:
        if not merged:
            merged.append(
                track
            )
            continue

        previous = merged[-1]

        if tracks_can_bridge(
            first=previous,
            second=track,
            maximum_gap_seconds=(
                maximum_bridge_gap_seconds
            ),
            minimum_iou=(
                minimum_bridge_iou
            ),
        ):
            merged[-1] = merge_tracks(
                first=previous,
                second=track,
                pre_roll_seconds=(
                    pre_roll_seconds
                ),
                post_roll_seconds=(
                    post_roll_seconds
                ),
            )

        else:
            merged.append(
                track
            )

    merged.sort(
        key=lambda track:
        track.start_movie_seconds
    )

    return merged


def build_report(
    source_track_count: int,
    tracks: list[ProtectedTrack],
    pre_roll_seconds: float,
    post_roll_seconds: float,
    maximum_bridge_gap_seconds: float,
) -> ProtectionReport:
    recovered_breast_count = sum(
        1
        for track in tracks
        if (
            track.class_name
            == "NIPPLE_EXPOSED"
            and "Recovered" in track.recovery_reason
        )
    )

    merged_count = sum(
        1
        for track in tracks
        if len(
            track.source_track_ids
        ) > 1
    )

    auto_count = sum(
        1
        for track in tracks
        if track.protected_decision
        == "AUTO_APPROVE"
    )

    review_count = sum(
        1
        for track in tracks
        if track.protected_decision
        == "REVIEW_DURING_CALIBRATION"
    )

    rejected_count = sum(
        1
        for track in tracks
        if track.protected_decision
        == "REJECT_LOW_EVIDENCE"
    )

    return ProtectionReport(
        source_track_count=(
            source_track_count
        ),
        protected_track_count=len(
            tracks
        ),
        merged_track_count=(
            merged_count
        ),
        recovered_breast_track_count=(
            recovered_breast_count
        ),
        auto_approved_count=(
            auto_count
        ),
        calibration_review_count=(
            review_count
        ),
        rejected_count=(
            rejected_count
        ),
        pre_roll_seconds=(
            pre_roll_seconds
        ),
        post_roll_seconds=(
            post_roll_seconds
        ),
        maximum_bridge_gap_seconds=(
            maximum_bridge_gap_seconds
        ),
        protected_tracks=tracks,
    )


def print_summary(
    report: ProtectionReport,
) -> None:
    print()
    print("Temporal protection")
    print("=" * 78)

    print(
        f"Source tracks:              "
        f"{report.source_track_count}"
    )

    print(
        f"Protected tracks:           "
        f"{report.protected_track_count}"
    )

    print(
        f"Merged tracks:              "
        f"{report.merged_track_count}"
    )

    print(
        f"Recovered breast tracks:    "
        f"{report.recovered_breast_track_count}"
    )

    print()
    print("Timing protection")
    print("-" * 78)

    print(
        f"Pre-roll:                   "
        f"{report.pre_roll_seconds:.3f} sec"
    )

    print(
        f"Post-roll:                  "
        f"{report.post_roll_seconds:.3f} sec"
    )

    print(
        f"Maximum bridge gap:         "
        f"{report.maximum_bridge_gap_seconds:.3f} sec"
    )

    print()
    print("Protected decisions")
    print("-" * 78)

    print(
        f"AUTO_APPROVE:               "
        f"{report.auto_approved_count}"
    )

    print(
        f"REVIEW_DURING_CALIBRATION:  "
        f"{report.calibration_review_count}"
    )

    print(
        f"REJECT_LOW_EVIDENCE:        "
        f"{report.rejected_count}"
    )

    print()
    print("Tracks")
    print("-" * 78)

    for track in report.protected_tracks:
        print(
            f"Track {track.track_id}: "
            f"{track.class_name}"
        )

        print(
            f"  Sources:      "
            f"{track.source_track_ids}"
        )

        print(
            "  Original:     "
            f"{seconds_to_timestamp(track.start_movie_seconds)}"
            " -> "
            f"{seconds_to_timestamp(track.end_movie_seconds)}"
        )

        print(
            "  Protected:    "
            f"{seconds_to_timestamp(track.protected_start_movie_seconds)}"
            " -> "
            f"{seconds_to_timestamp(track.protected_end_movie_seconds)}"
        )

        print(
            f"  Duration:     "
            f"{track.original_duration_seconds:.3f}"
            f" -> "
            f"{track.protected_duration_seconds:.3f} sec"
        )

        print(
            f"  Detections:   "
            f"{track.source_detection_count}"
        )

        print(
            f"  Max conf:     "
            f"{track.maximum_confidence:.4f}"
        )

        print(
            f"  Max evidence: "
            f"{track.maximum_evidence_score:.2f}"
        )

        print(
            f"  Scene:        "
            f"{track.scene_evidence_supported}"
        )

        print(
            f"  NudeNet:      "
            f"{track.nudenet_supported}"
        )

        print(
            f"  Decision:     "
            f"{track.protected_decision}"
        )

        print(
            f"  Reason:       "
            f"{track.recovery_reason}"
        )

        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Apply temporal protection and "
            "breast-track recovery to consolidated tracks."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "track-consolidation-results.json"
        ),
    )

    parser.add_argument(
        "--pre-roll",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--post-roll",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--maximum-bridge-gap",
        type=float,
        default=0.75,
    )

    parser.add_argument(
        "--minimum-bridge-iou",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--breast-minimum-confidence",
        type=float,
        default=0.27,
    )

    parser.add_argument(
        "--breast-minimum-detections",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "protected-track-results.json"
        ),
    )

    args = parser.parse_args()

    if args.pre_roll < 0:
        raise ValueError(
            "--pre-roll cannot be negative."
        )

    if args.post_roll < 0:
        raise ValueError(
            "--post-roll cannot be negative."
        )

    if args.maximum_bridge_gap < 0:
        raise ValueError(
            "--maximum-bridge-gap cannot be negative."
        )

    source_report = load_json(
        args.input
    )

    protected_tracks = (
        apply_temporal_protection(
            consolidation_report=source_report,
            pre_roll_seconds=args.pre_roll,
            post_roll_seconds=args.post_roll,
            maximum_bridge_gap_seconds=(
                args.maximum_bridge_gap
            ),
            minimum_bridge_iou=(
                args.minimum_bridge_iou
            ),
            breast_minimum_confidence=(
                args.breast_minimum_confidence
            ),
            breast_minimum_detection_count=(
                args.breast_minimum_detections
            ),
        )
    )

    report = build_report(
        source_track_count=len(
            source_report.get(
                "tracks",
                [],
            )
        ),
        tracks=protected_tracks,
        pre_roll_seconds=args.pre_roll,
        post_roll_seconds=args.post_roll,
        maximum_bridge_gap_seconds=(
            args.maximum_bridge_gap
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




def breast_tracks_can_cluster(
    first: ProtectedTrack,
    second: ProtectedTrack,
    maximum_gap_seconds: float,
) -> bool:
    if (
        first.class_name != "NIPPLE_EXPOSED"
        or second.class_name != "NIPPLE_EXPOSED"
    ):
        return False

    gap = (
        second.start_movie_seconds
        - first.end_movie_seconds
    )

    return (
        0.0
        <= gap
        <= maximum_gap_seconds
    )


def recover_breast_clusters(
    tracks: list[ProtectedTrack],
    maximum_gap_seconds: float,
    minimum_confidence: float,
    minimum_detection_count: int,
    pre_roll_seconds: float,
    post_roll_seconds: float,
) -> list[ProtectedTrack]:
    breast_tracks = sorted(
        [
            track
            for track in tracks
            if track.class_name
            == "NIPPLE_EXPOSED"
        ],
        key=lambda track:
        track.start_movie_seconds,
    )

    non_breast_tracks = [
        track
        for track in tracks
        if track.class_name
        != "NIPPLE_EXPOSED"
    ]

    if not breast_tracks:
        return tracks

    clusters: list[
        list[ProtectedTrack]
    ] = []

    current_cluster: list[
        ProtectedTrack
    ] = []

    for track in breast_tracks:
        if not current_cluster:
            current_cluster.append(
                track
            )
            continue

        previous = current_cluster[-1]

        if breast_tracks_can_cluster(
            first=previous,
            second=track,
            maximum_gap_seconds=(
                maximum_gap_seconds
            ),
        ):
            current_cluster.append(
                track
            )
        else:
            clusters.append(
                current_cluster
            )

            current_cluster = [
                track
            ]

    if current_cluster:
        clusters.append(
            current_cluster
        )

    recovered: list[
        ProtectedTrack
    ] = []

    for cluster in clusters:
        if len(cluster) == 1:
            recovered.append(
                cluster[0]
            )
            continue

        detection_count = sum(
            track.source_detection_count
            for track in cluster
        )

        maximum_confidence = max(
            track.maximum_confidence
            for track in cluster
        )

        qualifies = (
            detection_count
            >= minimum_detection_count
            and maximum_confidence
            >= minimum_confidence
        )

        if not qualifies:
            recovered.extend(
                cluster
            )
            continue

        merged = cluster[0]

        for next_track in cluster[1:]:
            merged = merge_tracks(
                first=merged,
                second=next_track,
                pre_roll_seconds=(
                    pre_roll_seconds
                ),
                post_roll_seconds=(
                    post_roll_seconds
                ),
            )

        if (
            merged.protected_decision
            == "REJECT_LOW_EVIDENCE"
        ):
            merged.protected_decision = (
                "REVIEW_DURING_CALIBRATION"
            )

        merged.recovery_reason = (
            "Recovered fragmented breast cluster: "
            f"{len(cluster)} source tracks, "
            f"{detection_count} detections, "
            f"maximum confidence "
            f"{maximum_confidence:.4f}, "
            f"maximum inter-track gap "
            f"{maximum_gap_seconds:.3f} sec."
        )

        recovered.append(
            merged
        )

    result = (
        non_breast_tracks
        + recovered
    )

    result.sort(
        key=lambda track: track.start_movie_seconds
    )

    return result

if __name__ == "__main__":
    main()
