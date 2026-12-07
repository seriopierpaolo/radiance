"""The temporal block must not read a frame that has not happened yet.

A detection at time t cannot be classified using sweeps at t+1 or t+2: on a
recorded dataset those frames are on disk, on a vehicle they do not exist.
"""

from __future__ import annotations

import torch

from fusion.protocol import DetectionCache, Frame, PostProcess
from fusion.temporal import CAUSAL_OFFSETS, SYMMETRIC_OFFSETS, temporal_features


def _frame(token: str, boxes: torch.Tensor, scores: torch.Tensor) -> Frame:
    return Frame(
        token=token,
        sequence="seq",
        weather="clear",
        image_size=(512, 512),
        pred_boxes=boxes,
        pred_scores=scores,
        pred_labels=torch.ones(len(boxes), dtype=torch.int64),
        gt_boxes=torch.zeros((0, 4)),
        gt_labels=torch.zeros(0, dtype=torch.int64),
    )


def _cache(future_scores: torch.Tensor) -> DetectionCache:
    """Five frames in acquisition order; only the last two carry `future_scores`."""
    box = torch.tensor([[100.0, 100.0, 140.0, 140.0]])
    frames = [
        _frame("t0", box.clone(), torch.tensor([0.4])),
        _frame("t1", box.clone(), torch.tensor([0.5])),
        _frame("t2", box.clone(), torch.tensor([0.6])),
        _frame("t3", box.clone(), future_scores[:1]),
        _frame("t4", box.clone(), future_scores[1:]),
    ]
    return DetectionCache("radar_bev", "test", ("car", "van", "truck", "bus"), frames)


def test_offsets_are_all_in_the_past() -> None:
    assert all(offset < 0 for offset in CAUSAL_OFFSETS)


def test_features_do_not_change_when_the_future_changes() -> None:
    post = PostProcess(0.001, 0.3, 100)
    quiet = temporal_features(_cache(torch.tensor([0.05, 0.05])), post)
    loud = temporal_features(_cache(torch.tensor([0.99, 0.99])), post)
    # t2 is the frame under test: t3 and t4 are its future and must not reach it.
    assert torch.equal(quiet["t2"], loud["t2"])
    assert torch.equal(quiet["t1"], loud["t1"])


def test_the_symmetric_window_does_change_and_is_why_it_was_removed() -> None:
    post = PostProcess(0.001, 0.3, 100)
    quiet = temporal_features(_cache(torch.tensor([0.05, 0.05])), post, SYMMETRIC_OFFSETS)
    loud = temporal_features(_cache(torch.tensor([0.99, 0.99])), post, SYMMETRIC_OFFSETS)
    assert not torch.equal(quiet["t2"], loud["t2"])


def test_the_first_frame_of_a_sequence_has_no_history() -> None:
    post = PostProcess(0.001, 0.3, 100)
    features = temporal_features(_cache(torch.tensor([0.5, 0.5])), post)
    # No earlier frame exists, so every offset reports no support rather than
    # borrowing from the previous sequence.
    assert torch.count_nonzero(features["t0"]) == 0


def _roi_rows(future_label: float) -> dict[str, torch.Tensor]:
    """One visible detection per frame; the future frames' camera says `future_label`."""
    from fusion.camera_roi import CAMERA_ROI_FEATURE_NAMES

    names = list(CAMERA_ROI_FEATURE_NAMES)
    rows = {}
    for token, value in (("t0", 0.2), ("t1", 0.3), ("t2", 0.4), ("t3", future_label), ("t4", future_label)):
        row = torch.zeros(1, len(names))
        row[0, names.index("cam_roi_visible")] = 1.0
        row[0, names.index("cam_roi_p_label")] = value
        row[0, names.index("cam_roi_p_background")] = 1.0 - value
        rows[token] = row
    return rows


def test_camera_history_does_not_change_when_the_future_changes() -> None:
    from fusion.camera_roi import CAMERA_ROI_FEATURE_NAMES
    from fusion.temporal import camera_history_features

    post = PostProcess(0.001, 0.3, 100)
    cache = _cache(torch.tensor([0.5, 0.5]))
    quiet = camera_history_features(cache, post, _roi_rows(0.0), CAMERA_ROI_FEATURE_NAMES)
    loud = camera_history_features(cache, post, _roi_rows(1.0), CAMERA_ROI_FEATURE_NAMES)
    assert torch.equal(quiet["t2"], loud["t2"])
    # and it does read the past: t2 sees t0 and t1
    assert torch.allclose(quiet["t2"][0, :3], torch.tensor([2.0, 0.25, 0.3]))


def test_camera_history_refuses_a_future_offset() -> None:
    import pytest

    from fusion.camera_roi import CAMERA_ROI_FEATURE_NAMES
    from fusion.temporal import camera_history_features

    with pytest.raises(ValueError):
        camera_history_features(
            _cache(torch.tensor([0.5, 0.5])), PostProcess(0.001, 0.3, 100), _roi_rows(0.0), CAMERA_ROI_FEATURE_NAMES, (-1, 1)
        )
