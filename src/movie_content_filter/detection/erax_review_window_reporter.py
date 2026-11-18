from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SPATIAL_CLASSES = {
    "NIPPLE_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "FEMALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED",
}

@dataclass
class ReviewWindow:
    start_seconds: float
    end_seconds: float
    reason: str
    evidence_count: int
    maximum_confidence: float
    action: str = "REVIEW"


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def merge_points(points: list[tuple[float, float]], pre: float, post: float, gap: float) -> list[ReviewWindow]:
    if not points:
        return []
    points.sort()
    groups: list[list[tuple[float, float]]] = [[points[0]]]
    for point in points[1:]:
        if point[0] - groups[-1][-1][0] <= gap:
            groups[-1].append(point)
        else:
            groups.append([point])
    windows = []
    for group in groups:
        windows.append(ReviewWindow(
            start_seconds=round(max(0.0, group[0][0] - pre), 3),
            end_seconds=round(group[-1][0] + post, 3),
            reason="sexual_activity_evidence_without_spatial_localization",
            evidence_count=len(group),
            maximum_confidence=round(max(conf for _, conf in group), 4),
        ))
    return windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Create manual-review windows from EraX contextual evidence that lacks nearby spatial localization.")
    parser.add_argument("dense_report", type=Path)
    parser.add_argument("--spatial-radius", type=float, default=2.0, help="Seconds around context evidence considered spatially localized.")
    parser.add_argument("--pre-roll", type=float, default=1.0)
    parser.add_argument("--post-roll", type=float, default=2.0)
    parser.add_argument("--merge-gap", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("review-windows.json"))
    args = parser.parse_args()

    report = load_json(args.dense_report)
    detections = report.get("detections", [])
    spatial_times = [
        float(item["movie_seconds"])
        for item in detections
        if str(item.get("normalized_class", "")) in SPATIAL_CLASSES
    ]
    unresolved: list[tuple[float, float]] = []
    for item in detections:
        if str(item.get("normalized_class", "")) != "SEXUAL_ACTIVITY_EVIDENCE":
            continue
        timestamp = float(item["movie_seconds"])
        if any(abs(timestamp - spatial) <= args.spatial_radius for spatial in spatial_times):
            continue
        unresolved.append((timestamp, float(item.get("confidence", 0.0))))

    windows = merge_points(unresolved, args.pre_roll, args.post_roll, args.merge_gap)
    payload = {
        "source_report": str(args.dense_report.resolve()),
        "policy": {
            "spatial_radius_seconds": args.spatial_radius,
            "pre_roll_seconds": args.pre_roll,
            "post_roll_seconds": args.post_roll,
            "merge_gap_seconds": args.merge_gap,
        },
        "review_window_count": len(windows),
        "review_windows": [asdict(window) for window in windows],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("EraX review-window report")
    print("=" * 72)
    print(f"Unresolved contextual detections: {len(unresolved)}")
    print(f"Review windows: {len(windows)}")
    for index, window in enumerate(windows, start=1):
        print(
            f"REVIEW {index:02}: {window.start_seconds:.3f} -> {window.end_seconds:.3f} sec | "
            f"evidence={window.evidence_count} | max_conf={window.maximum_confidence:.4f}"
        )
    print(f"Report: {args.output.resolve()}")

if __name__ == "__main__":
    main()
