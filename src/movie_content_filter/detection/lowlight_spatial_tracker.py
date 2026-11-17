from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class Detection:
    frame_number: int
    movie_seconds: float
    class_name: str
    confidence: float
    box: list[int]
    variants: list[str]


@dataclass
class Track:
    track_id: int
    class_name: str
    start_movie_seconds: float
    end_movie_seconds: float
    protected_start_movie_seconds: float
    protected_end_movie_seconds: float
    detection_count: int
    duration_seconds: float
    maximum_confidence: float
    mean_confidence: float
    first_box: list[int]
    last_box: list[int]
    median_box: list[int]
    union_box: list[int]
    variants: list[str]
    decision: str
    reason: str


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Input report not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def box_area(box: list[int]) -> float:
    x1, y1, x2, y2 = box
    return float(max(0, x2 - x1) * max(0, y2 - y1))


def iou(first: list[int], second: list[int]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
    if inter <= 0:
        return 0.0
    union = box_area(first) + box_area(second) - inter
    return inter / union if union > 0 else 0.0


def center_distance_ratio(first: list[int], second: list[int]) -> float:
    fcx, fcy = (first[0] + first[2]) / 2.0, (first[1] + first[3]) / 2.0
    scx, scy = (second[0] + second[2]) / 2.0, (second[1] + second[3]) / 2.0
    distance = math.hypot(fcx - scx, fcy - scy)
    width = max(1, first[2] - first[0])
    height = max(1, first[3] - first[1])
    return distance / max(1.0, math.hypot(width, height))


def union_box(boxes: list[list[int]]) -> list[int]:
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def median(values: list[int]) -> int:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return round((ordered[middle - 1] + ordered[middle]) / 2)


def median_box(boxes: list[list[int]]) -> list[int]:
    return [median([box[index] for box in boxes]) for index in range(4)]


def normalize(report: dict[str, Any]) -> list[Detection]:
    detections: list[Detection] = []
    for item in report.get("detections", []):
        if not item.get("spatial_candidate", False):
            continue
        detections.append(
            Detection(
                frame_number=int(item["frame_number"]),
                movie_seconds=float(item["movie_seconds"]),
                class_name=str(item["normalized_class"]),
                confidence=float(item["confidence"]),
                box=[int(value) for value in item["box"]],
                variants=[str(value) for value in item.get("variants", [])],
            )
        )
    detections.sort(key=lambda item: (item.movie_seconds, item.class_name, item.box[0]))
    return detections


def same_track(previous: Detection, current: Detection, max_gap: float, min_iou: float,
               max_center_ratio: float) -> bool:
    if previous.class_name != current.class_name:
        return False
    gap = current.movie_seconds - previous.movie_seconds
    if gap < 0 or gap > max_gap:
        return False
    overlap = iou(previous.box, current.box)
    if overlap >= min_iou:
        return True
    return overlap >= 0.03 and center_distance_ratio(previous.box, current.box) <= max_center_ratio


def build_raw_tracks(detections: list[Detection], max_gap: float, min_iou: float,
                     max_center_ratio: float) -> list[list[Detection]]:
    active: list[list[Detection]] = []
    finished: list[list[Detection]] = []
    for detection in detections:
        best_index: int | None = None
        best_score = -1.0
        for index, track in enumerate(active):
            previous = track[-1]
            if not same_track(previous, detection, max_gap, min_iou, max_center_ratio):
                continue
            score = iou(previous.box, detection.box) - 0.1 * center_distance_ratio(previous.box, detection.box)
            if score > best_score:
                best_score = score
                best_index = index
        if best_index is None:
            active.append([detection])
        else:
            active[best_index].append(detection)

        cutoff = detection.movie_seconds - max_gap
        still_active: list[list[Detection]] = []
        for track in active:
            if track[-1].movie_seconds < cutoff:
                finished.append(track)
            else:
                still_active.append(track)
        active = still_active
    finished.extend(active)
    return finished


def summarize(track_id: int, detections: list[Detection], pre_roll: float, post_roll: float,
              review_min_count: int, auto_min_count: int, auto_min_duration: float) -> Track:
    detections = sorted(detections, key=lambda item: item.movie_seconds)
    start = detections[0].movie_seconds
    end = detections[-1].movie_seconds
    duration = max(0.0, end - start)
    confidences = [item.confidence for item in detections]
    boxes = [item.box for item in detections]
    variants = sorted({variant for item in detections for variant in item.variants})

    if len(detections) >= auto_min_count and duration >= auto_min_duration:
        decision = "AUTO_APPROVE"
        reason = f"Persistent dense track: {len(detections)} detections across {duration:.3f} sec."
    elif len(detections) >= review_min_count:
        decision = "REVIEW_DURING_CALIBRATION"
        reason = f"Short but repeated dense track: {len(detections)} detections across {duration:.3f} sec."
    else:
        decision = "REJECT_LOW_EVIDENCE"
        reason = f"Isolated dense detection track: {len(detections)} detection(s)."

    return Track(
        track_id=track_id,
        class_name=detections[0].class_name,
        start_movie_seconds=round(start, 3),
        end_movie_seconds=round(end, 3),
        protected_start_movie_seconds=round(max(0.0, start - pre_roll), 3),
        protected_end_movie_seconds=round(end + post_roll, 3),
        detection_count=len(detections),
        duration_seconds=round(duration, 3),
        maximum_confidence=round(max(confidences), 4),
        mean_confidence=round(sum(confidences) / len(confidences), 4),
        first_box=boxes[0],
        last_box=boxes[-1],
        median_box=median_box(boxes),
        union_box=union_box(boxes),
        variants=variants,
        decision=decision,
        reason=reason,
    )


def print_summary(tracks: list[Track]) -> None:
    print("\nLow-light spatial tracks")
    print("=" * 78)
    print(f"Tracks: {len(tracks)}")
    print(f"AUTO_APPROVE: {sum(t.decision == 'AUTO_APPROVE' for t in tracks)}")
    print(f"REVIEW_DURING_CALIBRATION: {sum(t.decision == 'REVIEW_DURING_CALIBRATION' for t in tracks)}")
    print(f"REJECT_LOW_EVIDENCE: {sum(t.decision == 'REJECT_LOW_EVIDENCE' for t in tracks)}")
    print("\nRetained nipple tracks")
    print("-" * 78)
    for track in tracks:
        if track.class_name != "NIPPLE_EXPOSED" or track.decision == "REJECT_LOW_EVIDENCE":
            continue
        print(
            f"Track {track.track_id}: {track.start_movie_seconds:.3f}->{track.end_movie_seconds:.3f}  "
            f"protected={track.protected_start_movie_seconds:.3f}->{track.protected_end_movie_seconds:.3f}  "
            f"n={track.detection_count}  max={track.maximum_confidence:.4f}  "
            f"median_box={track.median_box}  variants={','.join(track.variants)}  {track.decision}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Track dense low-light EraX spatial detections.")
    parser.add_argument("--input", type=Path, default=Path("erax-lowlight-results.json"))
    parser.add_argument("--output", type=Path, default=Path("lowlight-track-results.json"))
    parser.add_argument("--maximum-gap", type=float, default=0.25)
    parser.add_argument("--minimum-iou", type=float, default=0.15)
    parser.add_argument("--maximum-center-ratio", type=float, default=0.50)
    parser.add_argument("--pre-roll", type=float, default=0.60)
    parser.add_argument("--post-roll", type=float, default=1.50)
    parser.add_argument("--review-min-count", type=int, default=2)
    parser.add_argument("--auto-min-count", type=int, default=4)
    parser.add_argument("--auto-min-duration", type=float, default=0.20)
    args = parser.parse_args()

    report = load_json(args.input)
    detections = normalize(report)
    raw_tracks = build_raw_tracks(
        detections,
        max_gap=args.maximum_gap,
        min_iou=args.minimum_iou,
        max_center_ratio=args.maximum_center_ratio,
    )
    tracks = [
        summarize(
            index + 1,
            raw,
            pre_roll=args.pre_roll,
            post_roll=args.post_roll,
            review_min_count=args.review_min_count,
            auto_min_count=args.auto_min_count,
            auto_min_duration=args.auto_min_duration,
        )
        for index, raw in enumerate(sorted(raw_tracks, key=lambda track: track[0].movie_seconds))
    ]
    payload = {
        "source_detection_count": len(detections),
        "track_count": len(tracks),
        "protected_tracks": [asdict(track) for track in tracks],
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_summary(tracks)
    print(f"\nFull report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
