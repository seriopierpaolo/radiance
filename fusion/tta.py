"""Radar flip views and their weighted box fusion (paper, Section III-B, Step 1).

The radar detector was trained with horizontal flips, vertical flips and 180-degree
rotations (``dataset.JointAugment``), so the same checkpoint applied to a flipped sweep
gives a second estimate of the same frame with different errors. Each view's boxes
are mapped back to the original frame and the views are merged with weighted box
fusion (Eq. 3). Every view reads only the current sweep.

This module provides the flips (used by ``fusion.cache_detections``), the fusion of the
per-view caches into one detection set (CLI), and the view-agreement feature block
(used by ``fusion.build_features``).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor
from torchvision.ops import box_iou

from fusion.protocol import DetectionCache, PostProcess, load_cache

# A flip applied twice is the identity, and "hv" is the 180-degree rotation.
VIEWS = ("id", "h", "v", "hv")
# The camera was trained with horizontal flips only.
CAMERA_VIEWS = ("id", "h")


def weighted_box_fusion(
    boxes: Tensor,
    scores: Tensor,
    labels: Tensor,
    sources: Tensor,
    iou_threshold: float,
    models: int,
    average_boxes: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted box fusion (paper, Eq. 3).

    In descending score order, each unassigned box forms a cluster with the same-class
    boxes overlapping it at ``iou_threshold``; the cluster box is the score-weighted
    mean and its score the mean score scaled by min(distinct sources, models) / models.
    With ``average_boxes=False`` the highest-scoring box is kept unchanged.
    """
    if not len(boxes):
        return boxes, scores, labels
    order = torch.argsort(scores, descending=True)
    boxes, scores, labels, sources = boxes[order], scores[order], labels[order], sources[order]
    taken = torch.zeros(len(boxes), dtype=torch.bool)
    fused_boxes, fused_scores, fused_labels = [], [], []
    ious = box_iou(boxes, boxes)
    same = labels[:, None] == labels[None, :]
    for index in range(len(boxes)):
        if taken[index]:
            continue
        members = torch.nonzero((ious[index] >= iou_threshold) & same[index] & ~taken).squeeze(-1)
        taken[members] = True
        weights = scores[members]
        fused_boxes.append(
            (boxes[members] * weights[:, None]).sum(0) / weights.sum().clamp_min(1e-9)
            if average_boxes
            else boxes[members[0]]
        )
        distinct = int(torch.unique(sources[members]).numel())
        fused_scores.append(weights.mean() * min(distinct, models) / models)
        fused_labels.append(labels[members[0]])
    return torch.stack(fused_boxes), torch.stack(fused_scores), torch.stack(fused_labels)


def flip_image(image: Tensor, view: str) -> Tensor:
    """Flip a [C, H, W] detector input for one view."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; choose from {VIEWS}")
    if "h" in view:
        image = image.flip(-1)
    if "v" in view:
        image = image.flip(-2)
    return image


def unflip_boxes(boxes: Tensor, view: str, width: int, height: int) -> Tensor:
    """Map boxes predicted on a flipped input back to the original frame."""
    boxes = boxes.clone()
    if "h" in view:
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    if "v" in view:
        boxes[:, [1, 3]] = height - boxes[:, [3, 1]]
    return boxes


def view_agreement_feature_names(count: int) -> tuple[str, ...]:
    return tuple(
        name for index in range(count) for name in (f"view{index}_iou", f"view{index}_score")
    ) + ("views_mean_score", "views_agreeing", "views_centre_spread", "views_size_spread")


def view_agreement(
    boxes: Tensor, labels: Tensor, views: Sequence[tuple[Tensor, Tensor, Tensor]]
) -> Tensor:
    """How each final detection is supported by every individual view.

    For each view: overlap and score of its best same-class detection. Then the mean of
    those scores, how many views agree at IoU 0.5, and how far the agreeing boxes spread
    in centre and size relative to the detection --- a direct estimate of how uncertain
    its geometry is, which no single forward pass provides.
    """
    count = len(boxes)
    width = 2 * len(views) + 4
    if count == 0:
        return boxes.new_zeros((0, width))
    columns: list[Tensor] = []
    centres: list[Tensor] = []
    sizes: list[Tensor] = []
    agree: list[Tensor] = []
    own_centre = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    own_size = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1e-3)
    for view_boxes, view_scores, view_labels in views:
        if len(view_boxes):
            overlap = box_iou(boxes, view_boxes) * (labels[:, None] == view_labels[None, :])
            best, argument = overlap.max(dim=1)
            matched = view_boxes[argument]
            score = torch.where(best > 0, view_scores[argument], torch.zeros_like(best))
        else:
            best = boxes.new_zeros(count)
            score = boxes.new_zeros(count)
            matched = boxes.clone()
        columns += [best, score]
        hit = best >= 0.5
        agree.append(hit)
        centre = (matched[:, :2] + matched[:, 2:]) * 0.5
        size = (matched[:, 2:] - matched[:, :2]).clamp_min(1e-3)
        centres.append(torch.where(hit[:, None], (centre - own_centre) / own_size, torch.zeros_like(centre)))
        sizes.append(torch.where(hit[:, None], torch.log(size / own_size), torch.zeros_like(size)))
    stacked = torch.stack(columns, dim=-1)
    hits = torch.stack(agree, dim=-1).to(boxes.dtype)
    denominator = hits.sum(dim=1).clamp_min(1.0)
    centre_spread = torch.stack(centres, dim=1).norm(dim=-1).sum(dim=1) / denominator
    size_spread = torch.stack(sizes, dim=1).abs().sum(dim=-1).sum(dim=1) / denominator
    return torch.cat(
        (
            stacked,
            stacked[:, 1::2].mean(dim=1, keepdim=True),
            hits.sum(dim=1, keepdim=True),
            centre_spread[:, None],
            size_spread[:, None],
        ),
        dim=-1,
    )


def fuse_views(
    caches: Sequence[DetectionCache], post: PostProcess, iou_threshold: float
) -> DetectionCache:
    """One detection set per frame from several views of the same frame.

    Each view is post-processed on its own first (`post`), so the fused set is built
    from the same candidates a single view would have offered.
    """
    primary, *others = caches
    lookups = [cache.by_token for cache in others]
    frames = []
    for frame in primary.frames:
        parts = [post.apply(frame.pred_boxes, frame.pred_scores, frame.pred_labels)]
        for lookup in lookups:
            other = lookup[frame.token]
            parts.append(post.apply(other.pred_boxes, other.pred_scores, other.pred_labels))
        boxes = torch.cat([part[0] for part in parts])
        scores = torch.cat([part[1] for part in parts])
        labels = torch.cat([part[2] for part in parts])
        sources = torch.cat([torch.full((len(part[0]),), index) for index, part in enumerate(parts)])
        fused = weighted_box_fusion(boxes, scores, labels, sources, iou_threshold, len(caches))
        order = torch.argsort(fused[1], descending=True)
        frames.append(
            type(frame)(
                token=frame.token,
                sequence=frame.sequence,
                weather=frame.weather,
                image_size=frame.image_size,
                pred_boxes=fused[0][order],
                pred_scores=fused[1][order],
                pred_labels=fused[2][order],
                gt_boxes=frame.gt_boxes,
                gt_labels=frame.gt_labels,
            )
        )
    return DetectionCache(primary.modality, primary.split, primary.class_names, frames)


def save_cache(cache: DetectionCache, path: Path, **metadata: object) -> None:
    """Write a cache in the format `fusion.protocol.load_cache` reads."""
    torch.save(
        {
            "modality": cache.modality,
            "split": cache.split,
            "class_names": list(cache.class_names),
            **metadata,
            "frames": [
                {
                    "token": frame.token,
                    "sequence": frame.sequence,
                    "weather": frame.weather,
                    "image_size": frame.image_size,
                    "pred_boxes": frame.pred_boxes,
                    "pred_scores": frame.pred_scores,
                    "pred_labels": frame.pred_labels.to(torch.int16),
                    "gt_boxes": frame.gt_boxes,
                    "gt_labels": frame.gt_labels.to(torch.int16),
                }
                for frame in cache.frames
            ],
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse the flip views of one detector into one detection set")
    parser.add_argument("--cache_dir", type=Path, default=Path("runs/fusion_cache"))
    parser.add_argument("--modality", default="radar_bev", choices=("radar_bev", "camera_left"))
    parser.add_argument("--base_suffix", default="_det", help="the identity view's cache suffix")
    parser.add_argument("--views", default="h,v,hv", help="extra views, cached as <base>_<view>")
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--output_suffix", default="_tta")
    parser.add_argument("--wbf_iou", type=float, default=0.6, help="Weighted-box-fusion IoU (selected on validation)")
    parser.add_argument("--score_threshold", type=float, default=0.001)
    parser.add_argument("--nms_iou", type=float, default=0.5)
    parser.add_argument("--detections_per_image", type=int, default=300)
    args = parser.parse_args()
    post = PostProcess(args.score_threshold, args.nms_iou, args.detections_per_image)
    extra = [item.strip() for item in args.views.split(",") if item.strip()]
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        caches = [load_cache(args.cache_dir / f"{split}_{args.modality}{args.base_suffix}.pt")] + [
            load_cache(args.cache_dir / f"{split}_{args.modality}{args.base_suffix}_{view}.pt") for view in extra
        ]
        fused = fuse_views(caches, post, args.wbf_iou)
        output = args.cache_dir / f"{split}_{args.modality}{args.output_suffix}.pt"
        save_cache(fused, output, views=["id", *extra], wbf_iou=args.wbf_iou, view_post=repr(post))
        print(f"{split}: {len(fused.frames)} frames -> {output}", flush=True)


if __name__ == "__main__":
    main()
