from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


NUDENET_CLASS_MAP = {
    "ANUS_EXPOSED": "ANUS_EXPOSED",
    "BUTTOCKS_EXPOSED": "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED": "NIPPLE_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED": "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED": "MALE_GENITALIA_EXPOSED",
}

ERAX_CLASS_MAP = {
    "ANUS_EXPOSED": "ANUS_EXPOSED",
    "NIPPLE_EXPOSED": "NIPPLE_EXPOSED",
    "MALE_GENITALIA_EXPOSED": "MALE_GENITALIA_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED": "FEMALE_GENITALIA_EXPOSED",
    "SEXUAL_ACTIVITY_EVIDENCE": "SEXUAL_ACTIVITY_EVIDENCE",
}

COMPATIBLE_CLASSES = {
    ("ANUS_EXPOSED", "ANUS_EXPOSED"),
    ("BUTTOCKS_EXPOSED", "ANUS_EXPOSED"),
    ("NIPPLE_EXPOSED", "NIPPLE_EXPOSED"),
    (
        "MALE_GENITALIA_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
    ),
    (
        "FEMALE_GENITALIA_EXPOSED",
        "FEMALE_GENITALIA_EXPOSED",
    ),
}


@dataclass
class NormalizedDetection:
    detector: str
    frame_number: int
    movie_seconds: float
    class_name: str
    confidence: float
    box: list[int]
    spatial_candidate: bool


@dataclass
class AgreementMatch:
    erax_frame_number: int
    erax_movie_seconds: float
    erax_class: str
    erax_confidence: float
    erax_box: list[int]
    nudenet_frame_number: int | None
    nudenet_movie_seconds: float | None
    nudenet_class: str | None
    nudenet_confidence: float | None
    nudenet_box: list[int] | None
    time_difference_seconds: float | None
    box_iou: float | None
    scene_evidence_support: bool
    temporal_support_count: int
    evidence_score: float
    decision: str
    decision_reason: str


@dataclass
class AgreementReport:
    erax_detection_count: int
    erax_spatial_detection_count: int
    nudenet_detection_count: int
    matched_detection_count: int
    unmatched_erax_count: int
    scene_supported_count: int
    auto_approve_count: int
    calibration_review_count: int
    rejected_count: int
    matches: list[AgreementMatch]


def seconds_to_timestamp(
    seconds: float | None,
) -> str:
    if seconds is None:
        return "N/A"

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


def xywh_to_xyxy(
    box: list[int],
) -> list[int]:
    if len(box) != 4:
        raise ValueError(
            f"Expected four box values: {box}"
        )

    x, y, width, height = box

    return [
        int(x),
        int(y),
        int(x + width),
        int(y + height),
    ]


def clamp_confidence(
    value: Any,
) -> float:
    try:
        return max(
            0.0,
            min(
                1.0,
                float(value),
            ),
        )
    except (
        TypeError,
        ValueError,
    ):
        return 0.0


def normalize_nudenet(
    report: dict[str, Any],
) -> list[NormalizedDetection]:
    normalized: list[NormalizedDetection] = []

    detections = report.get(
        "detections",
        [],
    )

    for item in detections:
        source_class = str(
            item.get(
                "class_name",
                "",
            )
        )

        class_name = (
            NUDENET_CLASS_MAP.get(
                source_class,
                source_class,
            )
        )

        if "box" in item:
            raw_box = item["box"]

            if len(raw_box) != 4:
                continue

            box = xywh_to_xyxy(
                [
                    int(value)
                    for value in raw_box
                ]
            )

        else:
            x = int(
                item.get(
                    "box_x",
                    0,
                )
            )

            y = int(
                item.get(
                    "box_y",
                    0,
                )
            )

            width = int(
                item.get(
                    "box_width",
                    0,
                )
            )

            height = int(
                item.get(
                    "box_height",
                    0,
                )
            )

            box = xywh_to_xyxy(
                [
                    x,
                    y,
                    width,
                    height,
                ]
            )

        normalized.append(
            NormalizedDetection(
                detector="NudeNet-640m",
                frame_number=int(
                    item.get(
                        "frame_number",
                        -1,
                    )
                ),
                movie_seconds=float(
                    item.get(
                        "movie_seconds",
                        0.0,
                    )
                ),
                class_name=class_name,
                confidence=clamp_confidence(
                    item.get(
                        "confidence",
                        0.0,
                    )
                ),
                box=box,
                spatial_candidate=True,
            )
        )

    return normalized


def normalize_erax(
    report: dict[str, Any],
) -> list[NormalizedDetection]:
    normalized: list[NormalizedDetection] = []

    detections = report.get(
        "detections",
        [],
    )

    for item in detections:
        source_class = str(
            item.get(
                "normalized_class",
                "",
            )
        )

        class_name = (
            ERAX_CLASS_MAP.get(
                source_class,
                source_class,
            )
        )

        raw_box = item.get(
            "box",
            [0, 0, 0, 0],
        )

        if len(raw_box) != 4:
            continue

        normalized.append(
            NormalizedDetection(
                detector="EraX",
                frame_number=int(
                    item.get(
                        "frame_number",
                        -1,
                    )
                ),
                movie_seconds=float(
                    item.get(
                        "movie_seconds",
                        0.0,
                    )
                ),
                class_name=class_name,
                confidence=clamp_confidence(
                    item.get(
                        "confidence",
                        0.0,
                    )
                ),
                box=[
                    int(value)
                    for value in raw_box
                ],
                spatial_candidate=bool(
                    item.get(
                        "spatial_candidate",
                        False,
                    )
                ),
            )
        )

    return normalized


def box_area(
    box: list[int],
) -> float:
    if len(box) != 4:
        return 0.0

    x1, y1, x2, y2 = box

    width = max(
        0,
        x2 - x1,
    )

    height = max(
        0,
        y2 - y1,
    )

    return float(
        width * height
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

    ix1 = max(
        ax1,
        bx1,
    )

    iy1 = max(
        ay1,
        by1,
    )

    ix2 = min(
        ax2,
        bx2,
    )

    iy2 = min(
        ay2,
        by2,
    )

    intersection_width = max(
        0,
        ix2 - ix1,
    )

    intersection_height = max(
        0,
        iy2 - iy1,
    )

    intersection = float(
        intersection_width
        * intersection_height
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


def classes_compatible(
    nudenet_class: str,
    erax_class: str,
) -> bool:
    return (
        nudenet_class,
        erax_class,
    ) in COMPATIBLE_CLASSES


def scene_evidence_near(
    erax_detections: list[NormalizedDetection],
    movie_seconds: float,
    time_tolerance: float,
) -> bool:
    for detection in erax_detections:
        if (
            detection.class_name
            != "SEXUAL_ACTIVITY_EVIDENCE"
        ):
            continue

        time_difference = abs(
            detection.movie_seconds
            - movie_seconds
        )

        if (
            time_difference
            <= time_tolerance
        ):
            return True

    return False


def temporal_support_count(
    erax_spatial: list[NormalizedDetection],
    target: NormalizedDetection,
    time_tolerance: float,
) -> int:
    count = 0

    for candidate in erax_spatial:
        if (
            candidate.class_name
            != target.class_name
        ):
            continue

        if abs(
            candidate.movie_seconds
            - target.movie_seconds
        ) <= time_tolerance:
            count += 1

    return count


def best_nudenet_match(
    target: NormalizedDetection,
    nudenet_detections: list[NormalizedDetection],
    time_tolerance: float,
) -> tuple[
    NormalizedDetection | None,
    float | None,
    float | None,
]:
    best_detection = None
    best_time_difference = None
    best_iou = None

    best_rank = None

    for candidate in nudenet_detections:
        if not classes_compatible(
            candidate.class_name,
            target.class_name,
        ):
            continue

        time_difference = abs(
            candidate.movie_seconds
            - target.movie_seconds
        )

        if time_difference > time_tolerance:
            continue

        iou = intersection_over_union(
            target.box,
            candidate.box,
        )

        # Prefer spatial agreement first,eNet confidence.
        rank = (
            iou,
            -time_difference,
            candidate.confidence,
        )

        if (
            best_rank is None
            or rank > best_rank
        ):
            best_rank = rank
            best_detection = candidate
            best_time_difference = (
                time_difference
            )
            best_iou = iou

    return (
        best_detection,
        best_time_difference,
        best_iou,
    )


def calculate_evidence_score(
    erax_detection: NormalizedDetection,
    nudenet_detection: NormalizedDetection | None,
    time_difference: float | None,
    iou: float | None,
    scene_support: bool,
    temporal_count: int,
) -> tuple[float, str, str]:
    score = 0.0
    reasons: list[str] = []

    # EraX confidence contributes up to 35 points.
    confidence_points = (
        erax_detection.confidence
        * 35.0
    )

    score += confidence_points

    reasons.append(
        "EraX confidence "
        f"{erax_detection.confidence:.4f}"
    )

    # Persistent detections are more credible than
    # isolated single-frame detections.
    if temporal_count >= 8:
        score += 25.0

        reasons.append(
            f"strong temporal support "
            f"({temporal_count} detections)"
        )

    elif temporal_count >= 4:
        score += 18.0

        reasons.append(
            f"moderate temporal support "
            f"({temporal_count} detections)"
        )

    elif temporal_count >= 2:
        score += 10.0

        reasons.append(
            f"limited temporal support "
            f"({temporal_count} detections)"
        )

    else:
        reasons.append(
            "isolated spatial detection"
        )

    # EraX scene evidence supports the interval,
    # but never creates a blur region by itself.
    if scene_support:
        score += 12.0

        reasons.append(
            "nearby sexual-activity evidence"
        )

    # Cross-detector agreement is strong evidence.
    if nudenet_detection is not None:
        score += 15.0

        reasons.append(
            "compatible NudeNet detection"
        )

        if time_difference is not None:
            if time_difference <= 0.10:
                score += 8.0

                reasons.append(
                    "very close timestamp agreement"
                )

            elif time_difference <= 0.25:
                score += 5.0

                reasons.append(
                    "close timestamp agreement"
                )

            elif time_difference <= 0.50:
                score += 2.0

                reasons.append(
                    "nearby timestamp agreement"
                )

        if iou is not None:
            if iou >= 0.50:
                score += 15.0

                reasons.append(
                    f"strong box overlap "
                    f"(IoU {iou:.3f})"
                )

            elif iou >= 0.25:
                score += 10.0

                reasons.append(
                    f"moderate box overlap "
                    f"(IoU {iou:.3f})"
                )

            elif iou >= 0.05:
                score += 4.0

                reasons.append(
                    f"limited box overlap "
                    f"(IoU {iou:.3f})"
                )

            else:
                reasons.append(
                    "timestamp agreement without "
                    "meaningful box overlap"
                )

    else:
        reasons.append(
            "no compatible NudeNet match"
        )

    # Low confidence and isolated evidence require
    # additional support before automatic handling.
    if (
        erax_detection.confidence < 0.25
        and temporal_count < 3
    ):
        score -= 12.0

        reasons.append(
            "low-confidence isolated penalty"
        )

    score = round(
        max(
            0.0,
            min(
                100.0,
                score,
            ),
        ),
        2,
    )

    if (
        score >= 68.0
        and temporal_count >= 3
    ):
        decision = "AUTO_APPROVE"

        decision_reason = (
            "Strong combined evidence. "
            "Eligible for automatic SAM refinement."
        )

    elif score >= 38.0:
        decision = (
            "REVIEW_DURING_CALIBRATION"
        )

        decision_reason = (
            "Potentially valid detection, but "
            "additional calibration evidence is required."
        )

    else:
        decision = (
            "REJECT_LOW_EVIDENCE"
        )

        decision_reason = (
            "Evidence is currently insufficient "
            "for an automatic blur decision."
        )

    reason_text = "; ".join(
        reasons
    )

    return (
        score,
        decision,
        f"{decision_reason} Evidence: {reason_text}.",
    )


def analyze_agreement(
    erax_report: dict[str, Any],
    nudenet_report: dict[str, Any],
    match_time_tolerance: float,
    scene_time_tolerance: float,
    temporal_time_tolerance: float,
) -> AgreementReport:
    erax_detections = normalize_erax(
        erax_report
    )

    nudenet_detections = (
        normalize_nudenet(
            nudenet_report
        )
    )

    erax_spatial = [
        detection
        for detection in erax_detections
        if detection.spatial_candidate
    ]

    matches: list[
        AgreementMatch
    ] = []

    for erax_detection in erax_spatial:
        (
            nudenet_match,
            time_difference,
            iou,
        ) = best_nudenet_match(
            target=erax_detection,
            nudenet_detections=(
                nudenet_detections
            ),
            time_tolerance=(
                match_time_tolerance
            ),
        )

        scene_support = scene_evidence_near(
            erax_detections=erax_detections,
            movie_seconds=(
                erax_detection.movie_seconds
            ),
            time_tolerance=(
                scene_time_tolerance
            ),
        )

        temporal_count = (
            temporal_support_count(
                erax_spatial=erax_spatial,
                target=erax_detection,
                time_tolerance=(
                    temporal_time_tolerance
                ),
            )
        )

        (
            evidence_score,
            decision,
            decision_reason,
        ) = calculate_evidence_score(
            erax_detection=erax_detection,
            nudenet_detection=(
                nudenet_match
            ),
            time_difference=(
                time_difference
            ),
            iou=iou,
            scene_support=(
                scene_support
            ),
            temporal_count=(
                temporal_count
            ),
        )

        matches.append(
            AgreementMatch(
                erax_frame_number=(
                    erax_detection.frame_number
                ),
                erax_movie_seconds=(
                    erax_detection.movie_seconds
                ),
                erax_class=(
                    erax_detection.class_name
                ),
                erax_confidence=(
                    erax_detection.confidence
                ),
                erax_box=(
                    erax_detection.box
                ),
                nudenet_frame_number=(
                    nudenet_match.frame_number
                    if nudenet_match
                    else None
                ),
                nudenet_movie_seconds=(
                    nudenet_match.movie_seconds
                    if nudenet_match
                    else None
                ),
                nudenet_class=(
                    nudenet_match.class_name
                    if nudenet_match
                    else None
                ),
                nudenet_confidence=(
                    nudenet_match.confidence
                    if nudenet_match
                    else None
                ),
                nudenet_box=(
                    nudenet_match.box
                    if nudenet_match
                    else None
                ),
                time_difference_seconds=(
                    round(
                        time_difference,
                        3,
                    )
                    if time_difference
                    is not None
                    else None
                ),
                box_iou=(
                    round(
                        iou,
                        4,
                    )
                    if iou is not None
                    else None
                ),
                scene_evidence_support=(
                    scene_support
                ),
                temporal_support_count=(
                    temporal_count
                ),
                evidence_score=(
                    evidence_score
                ),
                decision=decision,
                decision_reason=(
                    decision_reason
                ),
            )
        )

    matches.sort(
        key=lambda item: (
            item.erax_movie_seconds,
            item.erax_class,
        )
    )

    matched_detection_count = sum(
        1
        for match in matches
        if match.nudenet_frame_number
        is not None
    )

    scene_supported_count = sum(
        1
        for match in matches
        if match.scene_evidence_support
    )

    auto_approve_count = sum(
        1
        for match in matches
        if match.decision
        == "AUTO_APPROVE"
    )

    calibration_review_count = sum(
        1
        for match in matches
        if match.decision
        == "REVIEW_DURING_CALIBRATION"
    )

    rejected_count = sum(
        1
        for match in matches
        if match.decision
        == "REJECT_LOW_EVIDENCE"
    )

    return AgreementReport(
        erax_detection_count=len(
            erax_detections
        ),
        erax_spatial_detection_count=len(
            erax_spatial
        ),
        nudenet_detection_count=len(
            nudenet_detections
        ),
        matched_detection_count=(
            matched_detection_count
        ),
        unmatched_erax_count=(
            len(erax_spatial)
            - matched_detection_count
        ),
        scene_supported_count=(
            scene_supported_count
        ),
        auto_approve_count=(
            auto_approve_count
        ),
        calibration_review_count=(
            calibration_review_count
        ),
        rejected_count=rejected_count,
        matches=matches,
    )


def print_summary(
    report: AgreementReport,
) -> None:
    print()
    print("Detector agreement analysis")
    print("=" * 78)

    print(
        f"EraX detections:            "
        f"{report.erax_detection_count}"
    )

    print(
        f"EraX spatial detections:    "
        f"{report.erax_spatial_detection_count}"
    )

    print(
        f"NudeNet detections:         "
        f"{report.nudenet_detection_count}"
    )

    print(
        f"Cross-detector matches:     "
        f"{report.matched_detection_count}"
    )

    print(
        f"Unmatched EraX spatial:     "
        f"{report.unmatched_erax_count}"
    )

    print(
        f"Scene-supported detections: "
        f"{report.scene_supported_count}"
    )

    print()
    print("Decision totals")
    print("-" * 78)

    print(
        f"AUTO_APPROVE:               "
        f"{report.auto_approve_count}"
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
    print("Strongest candidates")
    print("-" * 78)

    strongest = sorted(
        report.matches,
        key=lambda item: (
            item.evidence_score,
            item.temporal_support_count,
            item.erax_confidence,
        ),
        reverse=True,
    )

    for match in strongest[:20]:
        print(
            f"{seconds_to_timestamp(match.erax_movie_seconds)}  "
            f"{match.erax_class}"
        )

        print(
            f"  Decision:    "
            f"{match.decision}"
        )

        print(
            f"  Score:       "
            f"{match.evidence_score:.2f}"
        )

        print(
            f"  EraX conf:   "
            f"{match.erax_confidence:.4f}"
        )

        print(
            f"  Temporal:    "
            f"{match.temporal_support_count}"
        )

        print(
            f"  Scene:       "
            f"{match.scene_evidence_support}"
        )

        print(
            f"  NudeNet:     "
            f"{match.nudenet_class or 'None'}"
        )

        print(
            f"  NudeNet conf:"
            f" "
            f"{match.nudenet_confidence if match.nudenet_confidence is not None else 'N/A'}"
        )

        print(
            f"  Time diff:   "
            f"{match.time_difference_seconds if match.time_difference_seconds is not None else 'N/A'}"
        )

        print(
            f"  IoU:         "
            f"{match.box_iou if match.box_iou is not None else 'N/A'}"
        )

        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze agreement between EraX "
            "and NudeNet 640m detections."
        )
    )

    parser.add_argument(
        "--erax",
        type=Path,
        default=Path(
            "erax-scan-results.json"
        ),
    )

    parser.add_argument(
        "--nudenet",
        type=Path,
        default=Path(
            "nudity-scan-results-640m.json"
        ),
    )

    parser.add_argument(
        "--match-time-tolerance",
        type=float,
        default=0.50,
        help=(
            "Maximum timestamp difference "
            "for cross-detector matching."
        ),
    )

    parser.add_argument(
        "--scene-time-tolerance",
        type=float,
        default=0.75,
        help=(
            "Time window for nearby EraX "
            "scene-evidence support."
        ),
    )

    parser.add_argument(
        "--temporal-time-tolerance",
        type=float,
        default=0.50,
        help=(
            "Window used to count nearby "
            "same-class EraX detections."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "detector-agreement-results.json"
        ),
    )

    args = parser.parse_args()

    erax_report = load_json(
        args.erax
    )

    nudenet_report = load_json(
        args.nudenet
    )

    report = analyze_agreement(
        erax_report=erax_report,
        nudenet_report=nudenet_report,
        match_time_tolerance=(
            args.match_time_tolerance
        ),
        scene_time_tolerance=(
            args.scene_time_tolerance
        ),
        temporal_time_tolerance=(
            args.temporal_time_tolerance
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
