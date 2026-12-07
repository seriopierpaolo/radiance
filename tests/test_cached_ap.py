"""`fusion.cached_ap` must agree with the evaluation it is an optimization of."""

from __future__ import annotations

import torch

from fusion.cached_ap import CachedAP
from fusion.fast_ap import mean_average_precision_50


def _random_frame(generator: torch.Generator, detections: int, objects: int):
    centres = torch.rand((detections, 2), generator=generator) * 400
    sizes = 10 + torch.rand((detections, 2), generator=generator) * 40
    boxes = torch.cat((centres, centres + sizes), dim=-1)
    labels = torch.randint(1, 5, (detections,), generator=generator)
    scores = torch.rand(detections, generator=generator)
    order = torch.argsort(scores, descending=True)
    gt_centres = torch.rand((objects, 2), generator=generator) * 400
    gt_sizes = 10 + torch.rand((objects, 2), generator=generator) * 40
    gt_boxes = torch.cat((gt_centres, gt_centres + gt_sizes), dim=-1)
    gt_labels = torch.randint(1, 5, (objects,), generator=generator)
    return boxes[order], scores[order], labels[order], gt_boxes, gt_labels


def test_matches_fast_ap_on_random_frames() -> None:
    generator = torch.Generator().manual_seed(11)
    frames = [_random_frame(generator, detections, objects) for detections, objects in
              ((30, 5), (0, 3), (12, 0), (50, 12), (7, 7))]
    predictions = [(boxes, scores, labels) for boxes, scores, labels, _, _ in frames]
    targets = [(gt_boxes, gt_labels) for _, _, _, gt_boxes, gt_labels in frames]

    metric = CachedAP([(boxes, labels) for boxes, _, labels, _, _ in frames], targets)
    cached = metric([scores for _, scores, _, _, _ in frames])
    reference = mean_average_precision_50(predictions, targets)
    assert abs(cached - reference) < 1e-6


def test_reuses_the_geometry_for_a_different_score_vector() -> None:
    """Rescoring never moves a box, so one index must serve any scores."""
    generator = torch.Generator().manual_seed(3)
    frames = [_random_frame(generator, 25, 6) for _ in range(4)]
    targets = [(gt_boxes, gt_labels) for _, _, _, gt_boxes, gt_labels in frames]
    metric = CachedAP([(boxes, labels) for boxes, _, labels, _, _ in frames], targets)

    replacement = [torch.rand(len(scores), generator=generator) for _, scores, _, _, _ in frames]
    cached = metric(replacement)
    reference = mean_average_precision_50(
        [(boxes, new, labels) for (boxes, _, labels, _, _), new in zip(frames, replacement)],
        targets,
    )
    assert abs(cached - reference) < 1e-6


def test_subsets_are_scored_independently() -> None:
    generator = torch.Generator().manual_seed(5)
    frames = [_random_frame(generator, 20, 4) for _ in range(6)]
    targets = [(gt_boxes, gt_labels) for _, _, _, gt_boxes, gt_labels in frames]
    metric = CachedAP([(boxes, labels) for boxes, _, labels, _, _ in frames], targets)
    scores = [item for _, item, _, _, _ in frames]

    subset = [0, 2, 4]
    values = metric.evaluate(scores, {"subset": subset})
    reference = mean_average_precision_50(
        [(frames[i][0], frames[i][1], frames[i][2]) for i in subset],
        [targets[i] for i in subset],
    )
    assert abs(values["subset"] - reference) < 1e-6
