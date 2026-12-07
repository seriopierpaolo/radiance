"""AP@0.5 over a fixed box set, with the detection/ground-truth overlaps precomputed.

Rescoring never moves a box, so the overlap structure of a split is constant and is
computed once; evaluating a new score vector is then cheap enough to run every epoch.
Matching is greedy in score order within each frame (``tests/test_cached_ap.py``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor
from torchvision.ops import box_iou

RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)


def _average_precision(scores: np.ndarray, matched: np.ndarray, num_ground_truth: int) -> float:
    if num_ground_truth == 0:
        return float("nan")
    if not len(scores):
        return 0.0
    order = np.argsort(-scores, kind="stable")
    matched = matched[order].astype(np.float64)
    true_positives = np.cumsum(matched)
    false_positives = np.cumsum(1.0 - matched)
    recall = true_positives / num_ground_truth
    precision = true_positives / np.maximum(true_positives + false_positives, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, RECALL_THRESHOLDS, side="left")
    sampled = np.where(indices < len(precision), precision[np.minimum(indices, len(precision) - 1)], 0.0)
    return float(sampled.mean())


class CachedAP:
    """Class-averaged AP@0.5 for one split, reusable across arbitrary score vectors."""

    def __init__(
        self,
        detections: Sequence[tuple[Tensor, Tensor]],
        targets: Sequence[tuple[Tensor, Tensor]],
        num_classes: int = 4,
        iou_threshold: float = 0.5,
    ) -> None:
        """`detections` are (boxes, labels) per frame; `targets` are (boxes, labels)."""
        self.num_classes = num_classes
        self.counts = np.zeros(num_classes, dtype=np.int64)
        # Per frame and class: which detections belong to it, and which ground-truth
        # objects each of them may claim.
        self.index: list[list[tuple[np.ndarray, np.ndarray]]] = []
        for (boxes, labels), (gt_boxes, gt_labels) in zip(detections, targets, strict=True):
            per_class: list[tuple[np.ndarray, np.ndarray]] = []
            for class_index in range(num_classes):
                class_id = class_index + 1
                gt_mask = gt_labels == class_id
                num_gt = int(gt_mask.sum())
                self.counts[class_index] += num_gt
                selected = torch.nonzero(labels == class_id, as_tuple=False).squeeze(-1)
                if not len(selected):
                    per_class.append((np.zeros(0, dtype=np.int64), np.zeros((0, num_gt), dtype=bool)))
                    continue
                if num_gt == 0:
                    overlap = np.zeros((len(selected), 0), dtype=bool)
                else:
                    overlap = (
                        box_iou(boxes[selected], gt_boxes[gt_mask]) >= iou_threshold
                    ).numpy()
                per_class.append((selected.numpy(), overlap))
            self.index.append(per_class)

    def __call__(self, scores: Sequence[Tensor]) -> float:
        return self.evaluate(scores)["overall"]

    def evaluate(
        self,
        scores: Sequence[Tensor],
        groups: dict[str, list[int]] | None = None,
        class_names: Sequence[str] | None = None,
    ) -> dict[str, float]:
        """Overall AP, plus one AP per named subset of frame indices."""
        arrays = [item.detach().numpy() if isinstance(item, Tensor) else np.asarray(item) for item in scores]
        subsets: dict[str, list[int]] = {"overall": list(range(len(arrays)))}
        if groups:
            subsets.update(groups)
        result: dict[str, float] = {}
        for name, frame_indices in subsets.items():
            result[name] = self._average_over_classes(arrays, frame_indices)
            if not class_names:
                continue
            # mAP averages the four classes equally, and on this dataset the adverse
            # subsets are not balanced: the rain partition holds 4,858 cars against 126
            # instances of the other three classes together, so three nearly empty
            # classes decide three quarters of a "rain" number. Every subset therefore
            # reports its per-class terms and their support beside the mean.
            per_class = self._average_over_classes(arrays, frame_indices, per_class=True)
            prefix = "" if name == "overall" else f"{name}/"
            for class_name, value in zip(class_names, per_class, strict=False):
                result[f"{prefix}class/{class_name}"] = value
            for index, class_name in enumerate(class_names):
                result[f"{prefix}support/{class_name}"] = float(
                    sum(self.index[frame][index][1].shape[1] for frame in frame_indices)
                )
        return result

    def _average_over_classes(
        self, arrays: list[np.ndarray], frame_indices: Sequence[int], per_class: bool = False
    ) -> float | list[float]:
        values: list[float] = []
        for class_index in range(self.num_classes):
            pooled_scores: list[np.ndarray] = []
            pooled_matched: list[np.ndarray] = []
            total_gt = 0
            for frame in frame_indices:
                selected, overlap = self.index[frame][class_index]
                total_gt += overlap.shape[1]
                if not len(selected):
                    continue
                frame_scores = arrays[frame][selected]
                order = np.argsort(-frame_scores, kind="stable")
                matched = _greedy(overlap[order])
                pooled_scores.append(frame_scores[order])
                pooled_matched.append(matched)
            if total_gt == 0:
                # Keep the position so a per-class list stays aligned with the
                # class names even when a subset contains none of that class.
                if per_class:
                    values.append(float("nan"))
                continue
            if pooled_scores:
                values.append(
                    _average_precision(
                        np.concatenate(pooled_scores), np.concatenate(pooled_matched), total_gt
                    )
                )
            else:
                values.append(0.0)
        if per_class:
            return values
        return float(np.mean(values)) if values else float("nan")


def _greedy(overlap: np.ndarray) -> np.ndarray:
    """Assign each detection, in the given order, to an unclaimed object it covers."""
    detections, objects = overlap.shape
    matched = np.zeros(detections, dtype=bool)
    if objects == 0 or detections == 0:
        return matched
    available = np.ones(objects, dtype=bool)
    for index in range(detections):
        candidates = overlap[index] & available
        if candidates.any():
            best = int(np.argmax(candidates))
            matched[index] = True
            available[best] = False
    return matched
