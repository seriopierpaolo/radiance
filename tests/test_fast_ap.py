"""Pin the fast AP@0.5 to the TorchMetrics evaluation the project reports."""

from __future__ import annotations

import torch

from evaluation import DetectionMetricAccumulator
from fusion.fast_ap import mean_average_precision_50

CLASS_NAMES = ("car", "van", "truck", "bus")


def _random_frame(generator: torch.Generator) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    num_gt = int(torch.randint(0, 6, (1,), generator=generator))
    num_pred = int(torch.randint(0, 12, (1,), generator=generator))
    gt_xy = torch.rand((num_gt, 2), generator=generator) * 400
    gt_boxes = torch.cat((gt_xy, gt_xy + 20 + torch.rand((num_gt, 2), generator=generator) * 40), dim=1)
    gt_labels = torch.randint(1, 5, (num_gt,), generator=generator)
    # Half the predictions are jittered ground truth so true positives exist.
    if num_gt and num_pred:
        source = gt_boxes[torch.randint(0, num_gt, (num_pred,), generator=generator)]
        jitter = (torch.rand((num_pred, 4), generator=generator) - 0.5) * 30
        pred_boxes = source + jitter
    else:
        xy = torch.rand((num_pred, 2), generator=generator) * 400
        pred_boxes = torch.cat((xy, xy + 20 + torch.rand((num_pred, 2), generator=generator) * 40), dim=1)
    pred_boxes[:, 2:] = torch.maximum(pred_boxes[:, 2:], pred_boxes[:, :2] + 1.0)
    pred_labels = torch.randint(1, 5, (num_pred,), generator=generator)
    pred_scores = torch.rand((num_pred,), generator=generator)
    return (pred_boxes, pred_scores, pred_labels), (gt_boxes, gt_labels)


def test_matches_torchmetrics_on_random_scenes() -> None:
    generator = torch.Generator().manual_seed(7)
    predictions, targets = [], []
    for _ in range(120):
        prediction, target = _random_frame(generator)
        predictions.append(prediction)
        targets.append(target)

    accumulator = DetectionMetricAccumulator(CLASS_NAMES)
    for (boxes, scores, labels), (gt_boxes, gt_labels) in zip(predictions, targets):
        accumulator.update(
            [{"boxes": boxes, "scores": scores, "labels": labels}],
            [{"boxes": gt_boxes, "labels": gt_labels}],
            ["clear"],
        )
    reference = accumulator.compute()["overall"]["map_50"]
    assert reference is not None
    assert mean_average_precision_50(predictions, targets) == pytest_approx(reference)


def pytest_approx(value: float, tolerance: float = 2e-3):
    class _Approx:
        def __eq__(self, other: object) -> bool:
            return abs(float(other) - value) <= tolerance  # type: ignore[arg-type]

        def __repr__(self) -> str:
            return f"approx({value} +- {tolerance})"

    return _Approx()
