"""Reusable AP@0.5 aggregation for RADIATE detection evaluation."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import TypedDict

from torch import Tensor
from torchmetrics.detection.mean_ap import MeanAveragePrecision

CLEAN_WEATHER = "clear"


class MapSummary(TypedDict):
    images: int
    map_50: float | None
    per_class: dict[str, float | None]


class EvaluationReport(TypedDict):
    definition: dict[str, str]
    overall: MapSummary
    corrupted: MapSummary
    weather: dict[str, MapSummary]


def _valid_ap(value: Tensor | float) -> float | None:
    number = float(value)
    return number if number >= 0 and math.isfinite(number) else None


def summarize_map_result(result: dict[str, Tensor], class_names: Sequence[str], images: int) -> MapSummary:
    """Convert a TorchMetrics result into stable class-name keyed JSON data."""
    per_class: dict[str, float | None] = {name: None for name in class_names}
    for class_id, value in zip(result["classes"].tolist(), result["map_per_class"]):
        if 1 <= int(class_id) <= len(class_names):
            per_class[class_names[int(class_id) - 1]] = _valid_ap(value)
    return {"images": images, "map_50": _valid_ap(result["map_50"]), "per_class": per_class}


class DetectionMetricAccumulator:
    """Store predictions once, then compute overall, weather, class, and corrupted AP."""

    def __init__(self, class_names: Sequence[str]) -> None:
        self.class_names = tuple(class_names)
        self.records: list[tuple[dict[str, Tensor], dict[str, Tensor], str]] = []

    @staticmethod
    def _cpu_prediction(prediction: dict[str, Tensor]) -> dict[str, Tensor]:
        return {key: prediction[key].detach().cpu() for key in ("boxes", "scores", "labels")}

    @staticmethod
    def _cpu_target(target: dict[str, Tensor]) -> dict[str, Tensor]:
        return {key: target[key].detach().cpu() for key in ("boxes", "labels")}

    def update(
        self,
        predictions: Sequence[dict[str, Tensor]],
        targets: Sequence[dict[str, Tensor]],
        weather: Sequence[str],
    ) -> None:
        if not (len(predictions) == len(targets) == len(weather)):
            raise ValueError("predictions, targets, and weather must have equal lengths")
        self.records.extend(
            (self._cpu_prediction(prediction), self._cpu_target(target), condition)
            for prediction, target, condition in zip(predictions, targets, weather)
        )

    def _compute(self, indices: Sequence[int]) -> MapSummary:
        if not indices:
            return {
                "images": 0,
                "map_50": None,
                "per_class": {name: None for name in self.class_names},
            }
        metric = MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.5], class_metrics=True)
        for start in range(0, len(indices), 256):
            records = [self.records[index] for index in indices[start : start + 256]]
            metric.update(
                [prediction for prediction, _, _ in records],
                [target for _, target, _ in records],
            )
        return summarize_map_result(metric.compute(), self.class_names, len(indices))

    def compute(self) -> EvaluationReport:
        weather_counts = Counter(condition for _, _, condition in self.records)
        all_indices = list(range(len(self.records)))
        corrupted_indices = [
            index for index, (_, _, condition) in enumerate(self.records) if condition != CLEAN_WEATHER
        ]
        weather = {
            condition: self._compute(
                [index for index, (_, _, value) in enumerate(self.records) if value == condition]
            )
            for condition in sorted(weather_counts)
        }
        return {
            "definition": {
                "metric": "TorchMetrics/COCO-style AP at IoU=0.5",
                "clean_weather": CLEAN_WEATHER,
                "corrupted_weather": f"weather != {CLEAN_WEATHER!r}",
            },
            "overall": self._compute(all_indices),
            "corrupted": self._compute(corrupted_indices),
            "weather": weather,
        }

