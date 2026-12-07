"""Detection caches, explicit post-processing and scoring shared by the fusion code.

Every comparison applies the same explicit ``PostProcess`` to both sides; the paper
uses ``PostProcess(0.001, 0.3, 100)`` for all baselines and ablations.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torchvision.ops import batched_nms, box_iou

from evaluation import DetectionMetricAccumulator, EvaluationReport


@dataclass(frozen=True)
class PostProcess:
    """The three knobs that turn raw detector output into a scored detection set."""

    score_threshold: float = 0.05
    nms_iou: float = 0.5
    detections_per_image: int = 100

    def __post_init__(self) -> None:
        if not 0.0 <= self.score_threshold < 1.0:
            raise ValueError("score_threshold must be in [0, 1)")
        if not 0.0 < self.nms_iou <= 1.0:
            raise ValueError("nms_iou must be in (0, 1]")
        if self.detections_per_image < 1:
            raise ValueError("detections_per_image must be at least 1")

    def apply(self, boxes: Tensor, scores: Tensor, labels: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        keep = scores >= self.score_threshold
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if boxes.numel():
            keep = batched_nms(boxes, scores, labels.to(torch.int64), self.nms_iou)
            keep = keep[: self.detections_per_image]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        return boxes, scores, labels


def greedy_match(
    boxes: Tensor, labels: Tensor, gt_boxes: Tensor, gt_labels: Tensor, iou_threshold: float
) -> Tensor:
    """Label each detection a true positive exactly as COCO would, in score order.

    Detections must already be sorted by descending score, which is what the
    detector emits and what NMS preserves.
    """
    matched = torch.zeros(len(boxes), dtype=torch.bool)
    if not len(boxes) or not len(gt_boxes):
        return matched
    ious = box_iou(boxes, gt_boxes)
    # A detection may only claim ground truth of its own class.
    ious = torch.where(labels[:, None] == gt_labels[None, :], ious, torch.zeros_like(ious))
    available = torch.ones(len(gt_boxes), dtype=torch.bool)
    for index in range(len(boxes)):
        candidates = torch.where(available, ious[index], torch.full_like(ious[index], -1.0))
        best = int(torch.argmax(candidates))
        if float(candidates[best]) >= iou_threshold:
            matched[index] = True
            available[best] = False
    return matched


@dataclass
class Frame:
    """One synchronized sample: what a detector predicted and what was labelled."""

    token: str
    sequence: str
    weather: str
    image_size: tuple[int, int]
    pred_boxes: Tensor
    pred_scores: Tensor
    pred_labels: Tensor
    gt_boxes: Tensor
    gt_labels: Tensor


@dataclass
class DetectionCache:
    modality: str
    split: str
    class_names: tuple[str, ...]
    frames: list[Frame]

    @property
    def by_token(self) -> dict[str, Frame]:
        return {frame.token: frame for frame in self.frames}


def shuffled_partners(frames: Sequence[Frame], seed: int) -> dict[str, str]:
    """Pair every frame with another frame of its own sequence, by a random rotation.

    The shuffled-camera control and augmentation read the camera from the partner frame,
    so any camera gain that survives it did not come from the two sensors looking at the
    same moment. Every block that uses a partner must use this one pairing.
    """
    rng = random.Random(seed)
    by_sequence: dict[str, list[str]] = {}
    for item in frames:
        by_sequence.setdefault(item.sequence, []).append(item.token)
    partner: dict[str, str] = {}
    for tokens in by_sequence.values():
        rotation = rng.randrange(1, len(tokens)) if len(tokens) > 1 else 0
        for position, token in enumerate(tokens):
            partner[token] = tokens[(position + rotation) % len(tokens)]
    return partner


def load_cache(path: Path) -> DetectionCache:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    frames = [
        Frame(
            token=str(row["token"]),
            sequence=str(row["sequence"]),
            weather=str(row["weather"]),
            image_size=(int(row["image_size"][0]), int(row["image_size"][1])),
            pred_boxes=row["pred_boxes"].to(torch.float32),
            pred_scores=row["pred_scores"].to(torch.float32),
            pred_labels=row["pred_labels"].to(torch.int64),
            gt_boxes=row["gt_boxes"].to(torch.float32),
            gt_labels=row["gt_labels"].to(torch.int64),
        )
        for row in payload["frames"]
    ]
    return DetectionCache(
        modality=str(payload["modality"]),
        split=str(payload["split"]),
        class_names=tuple(payload["class_names"]),
        frames=frames,
    )


def score_detections(
    frames: Sequence[Frame],
    detections: Iterable[tuple[Tensor, Tensor, Tensor]],
    class_names: Sequence[str],
) -> EvaluationReport:
    """Run the repository's evaluation on an arbitrary set of per-frame detections."""
    accumulator = DetectionMetricAccumulator(class_names)
    for frame, (boxes, scores, labels) in zip(frames, detections, strict=True):
        accumulator.update(
            [{"boxes": boxes, "scores": scores, "labels": labels}],
            [{"boxes": frame.gt_boxes, "labels": frame.gt_labels}],
            [frame.weather],
        )
    return accumulator.compute()


def score_cache(cache: DetectionCache, post: PostProcess) -> EvaluationReport:
    """Evaluate one modality's cache under an explicit post-processing choice."""
    return score_detections(
        cache.frames,
        (post.apply(frame.pred_boxes, frame.pred_scores, frame.pred_labels) for frame in cache.frames),
        cache.class_names,
    )

