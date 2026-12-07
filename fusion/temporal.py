"""Causal temporal blocks: radar temporal support and camera history (paper, Table I).

For each candidate, the best-overlapping same-class detection is retrieved in each of
the four previous sweeps (``CAUSAL_OFFSETS``, one second at 4 Hz). Its overlap and
score form the radar temporal block; when it was visible and overlaps by at least 0.3,
its camera RoI posterior contributes to the camera history block. Only past sweeps are
read (``tests/test_causal_temporal.py``). ``SYMMETRIC_OFFSETS`` is a non-causal window
kept only so that the test can check the causality guard.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torchvision.ops import box_iou

from fusion.protocol import DetectionCache, PostProcess

CAUSAL_OFFSETS = (-1, -2, -3, -4)
SYMMETRIC_OFFSETS = (-2, -1, 1, 2)


def temporal_feature_names(offsets: Sequence[int] = CAUSAL_OFFSETS) -> tuple[str, ...]:
    return tuple(
        name
        for offset in offsets
        for name in (f"iou_at_t{offset:+d}", f"score_at_t{offset:+d}")
    ) + ("neighbour_mean_score", "neighbour_persistence")


TEMPORAL_FEATURE_NAMES = temporal_feature_names()
NUM_TEMPORAL_FEATURES = len(TEMPORAL_FEATURE_NAMES)


def temporal_features(
    cache: DetectionCache,
    post: PostProcess,
    offsets: Sequence[int] = CAUSAL_OFFSETS,
) -> dict[str, Tensor]:
    """Per-token temporal support for every detection surviving post-processing."""
    kept: dict[int, tuple[Tensor, Tensor, Tensor]] = {}
    for index, frame in enumerate(cache.frames):
        kept[index] = post.apply(frame.pred_boxes, frame.pred_scores, frame.pred_labels)

    order_in_sequence: dict[str, list[int]] = {}
    for index, frame in enumerate(cache.frames):
        order_in_sequence.setdefault(frame.sequence, []).append(index)

    width = len(temporal_feature_names(offsets))
    result: dict[str, Tensor] = {}
    for indices in order_in_sequence.values():
        for position, index in enumerate(indices):
            boxes, _, labels = kept[index]
            token = cache.frames[index].token
            if not len(boxes):
                result[token] = boxes.new_zeros((0, width))
                continue
            columns: list[Tensor] = []
            for offset in offsets:
                neighbour = position + offset
                if 0 <= neighbour < len(indices):
                    other_boxes, other_scores, other_labels = kept[indices[neighbour]]
                    if len(other_boxes):
                        overlap = box_iou(boxes, other_boxes) * (
                            labels[:, None] == other_labels[None, :]
                        )
                        best, argument = overlap.max(dim=1)
                        columns.append(best)
                        columns.append(torch.where(best > 0, other_scores[argument], torch.zeros_like(best)))
                        continue
                # The first frames of a sequence have no history; an absent
                # neighbour reads as no support, which is what it is.
                columns.append(boxes.new_zeros(len(boxes)))
                columns.append(boxes.new_zeros(len(boxes)))
            stacked = torch.stack(columns, dim=-1)
            scores_at_offsets = stacked[:, 1::2]
            ious_at_offsets = stacked[:, 0::2]
            result[token] = torch.cat(
                (
                    stacked,
                    scores_at_offsets.mean(dim=1, keepdim=True),
                    (ious_at_offsets > 0.5).to(boxes.dtype).sum(dim=1, keepdim=True),
                ),
                dim=-1,
            )
    return result


CAMERA_HISTORY_FEATURE_NAMES = (
    "cam_hist_frames_seen",
    "cam_hist_mean_p_label",
    "cam_hist_max_p_label",
    "cam_hist_mean_p_background",
    "cam_hist_frames_confirming",
)


def camera_history_features(
    cache: DetectionCache,
    post: PostProcess,
    roi_rows: dict[str, Tensor],
    roi_names: Sequence[str],
    offsets: Sequence[int] = CAUSAL_OFFSETS,
    min_iou: float = 0.3,
) -> dict[str, Tensor]:
    """What the camera said about this radar track in the **past** sweeps.

    For each detection, the same-class detection at the same place in each earlier frame
    (the matching `temporal_features` uses) is looked up, and the camera RoI posterior that
    was computed for *that* detection is read back. At night and in fog the camera's
    opinion of a single frame is noisy; its opinion accumulated along a radar track is
    less so. Only frames strictly before the current one are read.
    """
    if any(offset >= 0 for offset in offsets):
        raise ValueError("camera history must be causal: every offset has to be negative")
    visible = list(roi_names).index("cam_roi_visible")
    p_label = list(roi_names).index("cam_roi_p_label")
    p_background = list(roi_names).index("cam_roi_p_background")
    kept = {index: post.apply(f.pred_boxes, f.pred_scores, f.pred_labels) for index, f in enumerate(cache.frames)}
    order: dict[str, list[int]] = {}
    for index, frame in enumerate(cache.frames):
        order.setdefault(frame.sequence, []).append(index)
    width = len(CAMERA_HISTORY_FEATURE_NAMES)
    result: dict[str, Tensor] = {}
    for indices in order.values():
        for position, index in enumerate(indices):
            boxes, _, labels = kept[index]
            token = cache.frames[index].token
            count = len(boxes)
            if not count:
                result[token] = boxes.new_zeros((0, width))
                continue
            seen = boxes.new_zeros(count)
            label_sum = boxes.new_zeros(count)
            label_max = boxes.new_zeros(count)
            background_sum = boxes.new_zeros(count)
            confirming = boxes.new_zeros(count)
            for offset in offsets:
                neighbour = position + offset
                if neighbour < 0:
                    continue
                past_index = indices[neighbour]
                past_boxes, _, past_labels = kept[past_index]
                past_rows = roi_rows.get(cache.frames[past_index].token)
                if not len(past_boxes) or past_rows is None:
                    continue
                overlap = box_iou(boxes, past_boxes) * (labels[:, None] == past_labels[None, :])
                best, argument = overlap.max(dim=1)
                rows = past_rows[argument].to(boxes.dtype)
                use = (best >= min_iou) & (rows[:, visible] > 0.5)
                weight = use.to(boxes.dtype)
                seen += weight
                label_sum += weight * rows[:, p_label]
                label_max = torch.maximum(label_max, weight * rows[:, p_label])
                background_sum += weight * rows[:, p_background]
                confirming += weight * (rows[:, p_label] > 0.5).to(boxes.dtype)
            denominator = seen.clamp_min(1.0)
            result[token] = torch.stack(
                (seen, label_sum / denominator, label_max, background_sum / denominator, confirming), dim=-1
            )
    return result
