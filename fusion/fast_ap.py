"""Reference COCO-style AP@0.5 (greedy score-ordered matching, 101-point interpolation).

Used by the tests to check ``fusion.cached_ap`` against the TorchMetrics evaluation.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torchvision.ops import box_iou

RECALL_THRESHOLDS = torch.linspace(0.0, 1.0, 101)


def _average_precision(scores: Tensor, matched: Tensor, num_ground_truth: int) -> float:
    """COCO's interpolated AP for one class."""
    if num_ground_truth == 0:
        return float("nan")
    if not len(scores):
        return 0.0
    order = torch.argsort(scores, descending=True)
    matched = matched[order].to(torch.float64)
    true_positives = torch.cumsum(matched, dim=0)
    false_positives = torch.cumsum(1.0 - matched, dim=0)
    recall = true_positives / num_ground_truth
    precision = true_positives / (true_positives + false_positives).clamp_min(1e-12)
    # COCO makes precision monotone non-increasing from the tail backwards before
    # sampling it, so a later high-precision point cannot be undercut by noise.
    precision = torch.flip(torch.cummax(torch.flip(precision, [0]), dim=0).values, [0])
    indices = torch.searchsorted(recall.contiguous(), RECALL_THRESHOLDS.to(recall.dtype), right=False)
    sampled = torch.where(
        indices < len(precision), precision[indices.clamp(max=len(precision) - 1)], torch.zeros_like(RECALL_THRESHOLDS, dtype=precision.dtype)
    )
    return float(sampled.mean())


def mean_average_precision_50(
    predictions: Sequence[tuple[Tensor, Tensor, Tensor]],
    targets: Sequence[tuple[Tensor, Tensor]],
    num_classes: int = 4,
    iou_threshold: float = 0.5,
) -> float:
    """Class-averaged AP at a single IoU, over classes that appear in the ground truth."""
    scores_by_class: list[list[Tensor]] = [[] for _ in range(num_classes)]
    matched_by_class: list[list[Tensor]] = [[] for _ in range(num_classes)]
    counts = [0] * num_classes

    for (boxes, scores, labels), (gt_boxes, gt_labels) in zip(predictions, targets, strict=True):
        for class_index in range(num_classes):
            class_id = class_index + 1
            gt_mask = gt_labels == class_id
            num_gt = int(gt_mask.sum())
            counts[class_index] += num_gt
            pred_mask = labels == class_id
            if not int(pred_mask.sum()):
                continue
            class_scores = scores[pred_mask]
            class_boxes = boxes[pred_mask]
            if num_gt == 0:
                scores_by_class[class_index].append(class_scores)
                matched_by_class[class_index].append(torch.zeros(len(class_scores), dtype=torch.bool))
                continue
            order = torch.argsort(class_scores, descending=True)
            class_scores, class_boxes = class_scores[order], class_boxes[order]
            ious = box_iou(class_boxes, gt_boxes[gt_mask])
            matched = torch.zeros(len(class_scores), dtype=torch.bool)
            available = torch.ones(num_gt, dtype=torch.bool)
            for index in range(len(class_scores)):
                candidates = torch.where(available, ious[index], torch.full_like(ious[index], -1.0))
                best = int(torch.argmax(candidates))
                if float(candidates[best]) >= iou_threshold:
                    matched[index] = True
                    available[best] = False
            scores_by_class[class_index].append(class_scores)
            matched_by_class[class_index].append(matched)

    per_class = []
    for class_index in range(num_classes):
        if counts[class_index] == 0:
            continue
        scores = torch.cat(scores_by_class[class_index]) if scores_by_class[class_index] else torch.zeros(0)
        matched = torch.cat(matched_by_class[class_index]) if matched_by_class[class_index] else torch.zeros(0, dtype=torch.bool)
        per_class.append(_average_precision(scores, matched, counts[class_index]))
    return float(torch.tensor(per_class).mean()) if per_class else float("nan")
