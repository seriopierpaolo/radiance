from __future__ import annotations

import pytest
import torch

from evaluation import DetectionMetricAccumulator


def _perfect_record() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    boxes = torch.tensor(
        [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50], [60, 60, 70, 70]],
        dtype=torch.float32,
    )
    labels = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    prediction = {"boxes": boxes.clone(), "labels": labels.clone(), "scores": torch.ones(4)}
    target = {"boxes": boxes, "labels": labels}
    return prediction, target


def test_metric_accumulator_reports_weather_class_and_corrupted_ap() -> None:
    accumulator = DetectionMetricAccumulator(("car", "van", "truck", "bus"))
    records = [_perfect_record() for _ in range(3)]
    accumulator.update(
        [prediction for prediction, _ in records],
        [target for _, target in records],
        ["clear", "fog", "rain"],
    )

    report = accumulator.compute()

    assert report["overall"]["map_50"] == pytest.approx(1.0)
    assert report["corrupted"]["images"] == 2
    assert report["corrupted"]["map_50"] == pytest.approx(1.0)
    assert set(report["weather"]) == {"clear", "fog", "rain"}
    for summary in report["weather"].values():
        assert summary["map_50"] == pytest.approx(1.0)
        assert all(value == pytest.approx(1.0) for value in summary["per_class"].values())
    assert report["corrupted"]["per_class"]["car"] == pytest.approx(1.0)


def test_metric_accumulator_rejects_misaligned_metadata() -> None:
    prediction, target = _perfect_record()
    accumulator = DetectionMetricAccumulator(("car", "van", "truck", "bus"))

    with pytest.raises(ValueError, match="equal lengths"):
        accumulator.update([prediction], [target], [])
