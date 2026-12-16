"""Unit tests for v2.7 dark-scene raw multi-scale EraX recovery and neighbor refinement."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from movie_content_filter.v2.recall_upgrade import make_zoom_tiles, run_tiled_pass


def test_make_zoom_tiles_1080p_coverage_and_overlap() -> None:
    """v2.7: 4x3 zoom tiles cover 1920x1080 with 540x420 crops and overlapping seams."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    tiles = make_zoom_tiles(frame)
    assert len(tiles) == 12
    xs = sorted({x1 for x1, _, _ in tiles})
    ys = sorted({y1 for _, y1, _ in tiles})
    assert xs[0] == 0 and xs[-1] == 1920 - 540
    assert ys[0] == 0 and ys[-1] == 1080 - 420
    assert all(crop.shape == (420, 540, 3) for _, _, crop in tiles)
    assert all(xs[i + 1] < xs[i] + 540 for i in range(len(xs) - 1))
    assert all(ys[i + 1] < ys[i] + 420 for i in range(len(ys) - 1))


def test_dark_raw_multiscale_erax_pass_gating_and_neighbor_refinement() -> None:
    """v2.7: Dark-raw multi-scale EraX pass is luma-gated, drops seam/full-tile noise, and refines neighbors."""

    class _FakeTensor:
        def __init__(self, data):
            self._data = data

        def cpu(self):
            return self

        def tolist(self):
            return list(self._data)

    class _FakeBoxes:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = _FakeTensor(xyxy)
            self.conf = _FakeTensor(conf)
            self.cls = _FakeTensor(cls)

    class _FakeYolo:
        names = {0: "nipple"}

        def predict(self, source, **_kwargs):
            out = []
            for img in source:
                # Enhanced frames are brighter than raw dark frames (mean > 40)
                is_raw_dark = float(np.mean(img)) < 35.0
                if is_raw_dark and img.shape[:2] == (420, 540):
                    boxes = _FakeBoxes(
                        xyxy=[
                            [180.0, 140.0, 240.0, 200.0],  # valid interior hit
                            [1.0, 100.0, 50.0, 150.0],     # seam-sliced (dropped when tile x1 > 0)
                            [10.0, 10.0, 520.0, 410.0],    # full-tile bogus (> 0.85 tile dims, dropped)
                        ],
                        conf=[0.28, 0.35, 0.40],
                        cls=[0, 0, 0],
                    )
                    out.append(SimpleNamespace(boxes=boxes))
                else:
                    out.append(SimpleNamespace(boxes=None))
            return out

    class _EmptyY26:
        names = {0: "FEMALE_BREAST_EXPOSED"}

        def predict(self, source, **_kwargs):
            return [SimpleNamespace(boxes=None) for _ in source]

    # 1. Bright frames (luma=120 >= 70.0): dark-raw pass must NOT run
    bright_frames = [np.full((1080, 1920, 3), 120, dtype=np.uint8) for _ in range(10)]
    pts = [int(i * 41.7) for i in range(10)]
    enh_bright: dict = {}
    run_tiled_pass(
        frames=bright_frames,
        frame_pts_ms=pts,
        fps=24.0,
        erax_model=_FakeYolo(),
        yolo26_model=_EmptyY26(),
        enhanced_per_frame=enh_bright,
        y26_dets=[],
        y26_context_by_frame={},
        verifier_640m=None,
    )
    assert enh_bright == {}

    # 2. Dark frames (luma=25 < 70.0): coarse dark-raw pass + neighbor refinement fires and forms multi-frame track
    dark_frames = [np.full((1080, 1920, 3), 25, dtype=np.uint8) for _ in range(10)]
    enh_dark: dict = {}
    run_tiled_pass(
        frames=dark_frames,
        frame_pts_ms=pts,
        fps=24.0,
        erax_model=_FakeYolo(),
        yolo26_model=_EmptyY26(),
        enhanced_per_frame=enh_dark,
        y26_dets=[],
        y26_context_by_frame={},
        verifier_640m=None,
        dark_raw_stride=6,
    )
    assert 0 in enh_dark and 6 in enh_dark
    assert any(nfi in enh_dark for nfi in (1, 3, 5, 7, 9))
    all_dets = [d for v in enh_dark.values() for d in v]
    assert all((d.box[2] - d.box[0]) < 450 for d in all_dets)
    assert all(d.variant in ("tiled_raw", "tiled_zoom_raw") for d in all_dets)


def test_build_stage2_chunks_merges_close_gaps_and_pads_overlap() -> None:
    """v2.7.1: Nearby spans (<=3.0s) merge and interior chunk splits carry 2.0s overlap."""
    from movie_content_filter.v2.full_movie_qualifier import _build_stage2_chunks

    # Two spans separated by 2.5s (<= 3.0s) merge into [4841.5, 4901.5], then split with 2.0s overlap
    chunks = _build_stage2_chunks(
        [(4841.5, 4870.0), (4872.5, 4901.5)],
        adaptive_chunk_sec=30.0,
        duration_sec=9541.6,
        overlap_sec=2.0,
        merge_gap_sec=3.0,
    )
    assert len(chunks) >= 2
    # Chunk 1 ends at 4871.5 and Chunk 2 starts at 4869.5 (2.0s overlap across 4871.5 seam)
    assert chunks[0][1] == 4841.5 and chunks[0][2] == 4871.5
    assert chunks[1][1] == 4869.5
    assert chunks[-1][2] == 4901.5

