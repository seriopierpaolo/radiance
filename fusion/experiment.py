"""Train and evaluate the fusion head on precomputed features (paper, Steps 4-5).

Reads the feature files written by ``fusion.build_features``, trains one head per seed,
selects the epoch on validation, and reports val/test mAP@0.5 overall, on adverse
weather, per condition and per class. Writes a JSON summary and one checkpoint per seed
(``<output dir>/<tag>_seed<N>.pt``). Runs on CPU.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torchvision.ops import box_iou

from fusion.cached_ap import CachedAP
from fusion.protocol import greedy_match
from fusion.relational import (
    binary_loss,
    box_loss,
    build_head,
    encode_box_deltas,
    gate_loss,
    gated_box_deltas,
    masked_standardizer,
    pairwise_loss,
    split_box_output,
)

WEATHER_ORDER = ("clear", "rain", "fog", "snow", "night")
NUM_CLASSES = 4
# Minimum same-class IoU for a candidate to receive a box-regression target.
BOX_TARGET_MIN_IOU = 0.3


@dataclass
class Split:
    """One split, pre-arranged for padded batching and repeated evaluation."""

    name: str
    features: list[Tensor]
    labels: list[Tensor]
    context: Tensor
    weather: list[str]
    sequence: list[str]
    metric: CachedAP
    groups: dict[str, list[int]]
    multiclass: bool = False
    detector_scores: list[Tensor] = field(default_factory=list)
    batches: list[list[int]] = field(default_factory=list)
    # Everything below is needed only when the head also moves boxes.
    boxes: list[Tensor] = field(default_factory=list)
    det_labels: list[Tensor] = field(default_factory=list)
    targets: list[tuple[Tensor, Tensor]] = field(default_factory=list)
    box_targets: list[Tensor] = field(default_factory=list)
    box_match_iou: list[Tensor] = field(default_factory=list)
    # One weight per frame, multiplying everything that frame contributes to the loss.
    frame_weight: Tensor = field(default_factory=lambda: torch.zeros(0))

    @property
    def num_features(self) -> int:
        return self.features[0].shape[1]

    @property
    def outputs(self) -> int:
        return NUM_CLASSES if self.multiclass else 1


def _multiclass_labels(frame, iou_threshold: float = 0.5) -> Tensor:
    """True-positive label for every (candidate, class) pair.

    Matching runs per class in the detector's own score order, which is the order
    average precision would use before any rescoring, so the label does not depend
    on the model being trained.
    """
    count = len(frame.boxes)
    labels = torch.zeros(count, NUM_CLASSES)
    for index in range(NUM_CLASSES):
        assumed = torch.full((count,), index + 1, dtype=torch.int64)
        labels[:, index] = greedy_match(
            frame.boxes, assumed, frame.ground_truth_boxes, frame.ground_truth_labels, iou_threshold
        ).to(torch.float32)
    return labels


def box_regression_targets(frame, iou_threshold: float = BOX_TARGET_MIN_IOU) -> tuple[Tensor, Tensor]:
    """Encoded deltas towards the best same-class vehicle, and the overlap they start from.

    The match is `argmax` overlap rather than the greedy assignment the metric uses:
    two candidates on one vehicle should both be pulled onto it, and which of them
    survives is then a question for non-maximum suppression, not for the regressor.

    The overlap is returned so that near misses (IoU 0.3-0.5), matched boxes and
    background can be weighted differently in the box loss.
    """
    count = len(frame.boxes)
    if count == 0 or not len(frame.ground_truth_boxes):
        return torch.zeros(count, 4), torch.zeros(count)
    overlap = box_iou(frame.boxes, frame.ground_truth_boxes)
    overlap = torch.where(
        frame.labels[:, None] == frame.ground_truth_labels[None, :], overlap, torch.zeros_like(overlap)
    )
    best, argument = overlap.max(dim=1)
    keep = (best >= iou_threshold).to(torch.float32)
    deltas = encode_box_deltas(frame.boxes, frame.ground_truth_boxes[argument])
    return deltas * keep[:, None], best


def weather_context(weather: Sequence[str]) -> Tensor:
    """One-hot ground-truth weather (``--context oracle``; not used by the paper model)."""
    table = {name: index for index, name in enumerate(WEATHER_ORDER)}
    context = torch.zeros(len(weather), len(WEATHER_ORDER))
    for row, name in enumerate(weather):
        context[row, table.get(name, 0)] = 1.0
    return context


def load_split(
    path: Path,
    name: str,
    *,
    context_mode: str,
    external_context: dict[str, Tensor] | None = None,
    columns: Tensor | None = None,
    multiclass: bool = False,
) -> Split:
    frames = torch.load(path, weights_only=False)
    features = [frame.features.to(torch.float32) for frame in frames]
    if columns is not None:
        features = [feature[:, columns] for feature in features]
    labels = [frame.is_true_positive.to(torch.float32) for frame in frames]
    weather = [frame.weather for frame in frames]
    sequence = [frame.sequence for frame in frames]
    if context_mode == "none":
        context = torch.zeros(len(frames), 0)
    elif context_mode == "oracle":
        context = weather_context(weather)
    elif context_mode == "external":
        if external_context is None:
            raise ValueError("context_mode='external' needs a per-token context table")
        width = next(iter(external_context.values())).numel()
        context = torch.stack(
            [external_context.get(frame.token, torch.zeros(width)) for frame in frames]
        )
    else:
        raise ValueError(f"unknown context mode {context_mode!r}")

    if multiclass:
        # Every candidate box is offered under every class, so a vehicle the
        # detector labelled `car` can still be recovered as the `van` it is. The
        # class-agnostic recall ceiling is 0.824 against 0.788 class-aware, and the
        # gap is largest exactly on the rare classes mAP averages over.
        labels = [_multiclass_labels(frame) for frame in frames]
        detections = [
            (
                frame.boxes.repeat(NUM_CLASSES, 1),
                torch.cat([
                    torch.full((len(frame.boxes),), index + 1, dtype=torch.int64)
                    for index in range(NUM_CLASSES)
                ]),
            )
            for frame in frames
        ]
    else:
        detections = [(frame.boxes, frame.labels) for frame in frames]
    metric = CachedAP(
        detections,
        [(frame.ground_truth_boxes, frame.ground_truth_labels) for frame in frames],
    )
    groups: dict[str, list[int]] = {}
    for index, frame in enumerate(frames):
        groups.setdefault(frame.weather, []).append(index)
    groups["corrupted"] = [index for index, item in enumerate(weather) if item != "clear"]
    detector = [_baseline_scores(frame, multiclass) for frame in frames]
    split = Split(
        name, features, labels, context, weather, sequence, metric, groups, multiclass, detector
    )
    split.boxes = [frame.boxes.to(torch.float32) for frame in frames]
    split.det_labels = [frame.labels for frame in frames]
    split.targets = [(frame.ground_truth_boxes, frame.ground_truth_labels) for frame in frames]
    encoded = [box_regression_targets(frame) for frame in frames]
    split.box_targets = [item[0] for item in encoded]
    split.box_match_iou = [item[1] for item in encoded]
    split.frame_weight = torch.ones(len(frames))
    return split


def extend_training_split(base: Split, extra: Split) -> None:
    """Append another split's frames to a training split, in place.

    Used to add synthetically degraded copies of the clear frames. Only the fields the
    training loop reads are extended; `metric` and `groups` describe the original frames
    and are never consulted for the training split, which is fitted, not scored.
    """
    if base.num_features != extra.num_features:
        raise ValueError(
            f"feature width differs: {base.num_features} against {extra.num_features}"
        )
    if base.multiclass != extra.multiclass:
        raise ValueError("cannot mix multiclass and single-class training splits")
    base.features.extend(extra.features)
    base.labels.extend(extra.labels)
    base.weather.extend(extra.weather)
    base.sequence.extend(extra.sequence)
    base.detector_scores.extend(extra.detector_scores)
    base.boxes.extend(extra.boxes)
    base.det_labels.extend(extra.det_labels)
    base.targets.extend(extra.targets)
    base.box_targets.extend(extra.box_targets)
    base.box_match_iou.extend(extra.box_match_iou)
    base.context = torch.cat((base.context, extra.context))
    base.frame_weight = torch.cat((base.frame_weight, extra.frame_weight))


def _baseline_scores(frame, multiclass: bool) -> Tensor:
    """The detector's own scores, laid out the way the metric expects them."""
    if not multiclass:
        return frame.scores.to(torch.float32)
    count = len(frame.scores)
    table = torch.zeros(count, NUM_CLASSES)
    valid = (frame.labels >= 1) & (frame.labels <= NUM_CLASSES)
    table[valid, (frame.labels[valid] - 1).to(torch.int64)] = frame.scores[valid].to(torch.float32)
    return table.t().reshape(-1)


def make_batches(split: Split, batch_size: int, generator: torch.Generator | None = None) -> None:
    """Shuffle frames, then bucket by detection count inside a window.

    Sorting globally by count would keep the same frames together in every epoch,
    which correlates the gradients and measurably costs accuracy. Shuffling first
    and only sorting inside a window of a few batches keeps the composition random
    while padding stays close to the sorted-order cost.
    """
    count = len(split.features)
    if generator is None:
        order = list(range(count))
    else:
        order = torch.randperm(count, generator=generator).tolist()
    window = batch_size * 16
    bucketed: list[int] = []
    for start in range(0, count, window):
        chunk = order[start : start + window]
        bucketed.extend(sorted(chunk, key=lambda index: len(split.features[index])))
    split.batches = [bucketed[start : start + batch_size] for start in range(0, count, batch_size)]


def collate(
    split: Split, indices: Sequence[int], device: torch.device | None = None
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    width = max(len(split.features[index]) for index in indices)
    width = max(width, 1)
    features = torch.zeros(len(indices), width, split.num_features)
    labels = torch.zeros(len(indices), width, split.outputs).squeeze(-1)
    valid = torch.zeros(len(indices), width)
    box_targets = torch.zeros(len(indices), width, 4)
    box_match_iou = torch.zeros(len(indices), width)
    for row, index in enumerate(indices):
        count = len(split.features[index])
        if count:
            features[row, :count] = split.features[index]
            labels[row, :count] = split.labels[index]
            valid[row, :count] = 1.0
            if split.box_targets:
                box_targets[row, :count] = split.box_targets[index]
                box_match_iou[row, :count] = split.box_match_iou[index]
    context = split.context[list(indices)]
    frame_weight = (
        split.frame_weight[list(indices)]
        if len(split.frame_weight)
        else torch.ones(len(indices))
    )
    if device is not None:
        features, labels, valid, context, box_targets, box_match_iou, frame_weight = (
            features.to(device), labels.to(device), valid.to(device), context.to(device),
            box_targets.to(device), box_match_iou.to(device), frame_weight.to(device),
        )
    return features, labels, valid, context, box_targets, box_match_iou, frame_weight


@torch.no_grad()
def predict(
    model: torch.nn.Module, split: Split, batch_size: int, device: torch.device | None = None
) -> tuple[list[Tensor], list[Tensor] | None]:
    """New confidences for every detection, and new boxes when the head moves them."""
    model.eval()
    scores: list[Tensor] = [torch.zeros(0) for _ in split.features]
    refined: list[Tensor] | None = None
    order = sorted(range(len(split.features)), key=lambda index: len(split.features[index]))
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        features, _, valid, context, _, _, _ = collate(split, indices, device)
        output = model(features, valid < 0.5, context if context.numel() else None)
        logits, deltas = output if isinstance(output, tuple) else (output, None)
        probability = torch.sigmoid(logits).float().cpu()
        if deltas is not None and refined is None:
            refined = [item.clone() for item in split.boxes]
        for row, index in enumerate(indices):
            count = len(split.features[index])
            values = probability[row, :count]
            # The metric indexes a frame's detections class by class, so a
            # multi-class head's output is laid out the same way.
            scores[index] = values.t().reshape(-1).clone() if split.multiclass else values.clone()
            if deltas is not None and count:
                refined[index] = gated_box_deltas(
                    split.boxes[index], deltas[row, :count].float().cpu()
                )
    return scores, refined


def train_one(
    train: Split,
    selection: Split,
    selection_frames: list[int],
    *,
    head: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    dim: int,
    layers: int,
    dropout: float,
    residual: bool,
    batch_norm: bool,
    summary_token: bool,
    pairwise_weight: float,
    pairs_per_frame: int,
    binary_weight: float,
    box_weight: float = 0.0,
    box_background_weight: float = 0.05,
    box_hit_weight: float = 0.3,
    select: str = "best",
    device: torch.device | None = None,
    verbose: bool = True,
    on_epoch: Callable[[int, float, float], None] | None = None,
) -> tuple[torch.nn.Module, list[float]]:
    torch.manual_seed(seed)
    mean, std = masked_standardizer(train.features)
    model = build_head(
        head,
        train.num_features,
        mean,
        std,
        context_features=train.context.shape[1],
        dim=dim,
        layers=layers,
        dropout=dropout,
        residual=residual,
        batch_norm=batch_norm,
        summary_token=summary_token,
        outputs=train.outputs,
        box_outputs=box_weight > 0.0,
    )
    if device is not None:
        model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    flat_labels = torch.cat([item.reshape(-1) for item in train.labels])
    positive_rate = flat_labels.mean().clamp(1e-4, 1 - 1e-4)
    pos_weight = ((1 - positive_rate) / positive_rate).to(device) if device else (1 - positive_rate) / positive_rate

    generator = torch.Generator().manual_seed(seed)
    best_state = {key: value.clone() for key, value in model.state_dict().items()}
    best_score = -1.0
    history: list[float] = []
    for epoch in range(epochs):
        model.train()
        make_batches(train, batch_size, generator)
        order = torch.randperm(len(train.batches), generator=generator).tolist()
        total = 0.0
        for step in order:
            indices = train.batches[step]
            features, labels, valid, context, box_targets, match_iou, frame_weight = collate(
                train, indices, device
            )
            optimizer.zero_grad(set_to_none=True)
            pad_mask = valid < 0.5
            output = model(features, pad_mask, context if context.numel() else None)
            # Every loss below normalizes by the weights it is given, so scaling the
            # valid mask per frame turns each term into a weighted mean rather than
            # changing its scale.
            valid = valid * frame_weight[:, None]
            logits, deltas = output if isinstance(output, tuple) else (output, None)
            # Three populations, three weights. Near misses are what a correction is
            # for. Boxes already above IoU 0.5 and clutter that overlaps nothing both
            # want to stay put, and both outnumber the near misses by a wide margin, so
            # they are held down rather than silenced: at equal weight they flatten the
            # regressor to zero, and at zero weight it moves clutter wherever it likes.
            box_term = None
            if deltas is not None:
                offsets, gate = split_box_output(deltas)
                near = ((match_iou >= BOX_TARGET_MIN_IOU) & (match_iou < 0.5)).to(offsets.dtype)
                hit = (match_iou >= 0.5).to(offsets.dtype)
                weights = near + box_hit_weight * hit + box_background_weight * (1.0 - near - hit)
                box_term = box_loss(offsets, box_targets, valid * weights) + gate_loss(
                    gate, near * valid, valid
                )
            if train.multiclass:
                # One row per (frame, class): the ranking term then compares
                # candidates inside a class, which is what average precision does.
                logits = logits.permute(0, 2, 1).reshape(-1, logits.shape[1])
                labels = labels.permute(0, 2, 1).reshape(-1, labels.shape[1])
                valid = valid.repeat_interleave(NUM_CLASSES, dim=0)
            loss = binary_weight * binary_loss(logits, labels, valid, pos_weight)
            if pairwise_weight:
                loss = loss + pairwise_weight * pairwise_loss(
                    logits, labels, valid, pairs_per_frame, generator
                )
            if box_term is not None:
                loss = loss + box_weight * box_term
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        scheduler.step()
        scores, refined = predict(model, selection, batch_size, device)
        metric = selection.metric if refined is None else metric_for(selection, refined)
        current = metric.evaluate(scores, {"selected": selection_frames})["selected"]
        history.append(current)
        marker = ""
        if select == "last" or current > best_score:
            best_score, marker = current, "  <- best"
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        if verbose:
            print(
                f"  epoch {epoch + 1}/{epochs} loss={total / len(order):.4f} select={current:.4f}{marker}",
                flush=True,
            )
        if on_epoch is not None:
            on_epoch(epoch + 1, total / len(order), current)
    model.load_state_dict(best_state)
    return model, history


VEHICLE_NAMES = ("car", "van", "truck", "bus")


def metric_for(split: Split, boxes: list[Tensor]) -> CachedAP:
    """Average precision over a corrected box set (the overlap index is rebuilt)."""
    return CachedAP(list(zip(boxes, split.det_labels, strict=True)), split.targets)


def report(split: Split, scores: list[Tensor], boxes: list[Tensor] | None = None) -> dict[str, Any]:
    metric = split.metric if boxes is None else metric_for(split, boxes)
    values = metric.evaluate(scores, split.groups, VEHICLE_NAMES)
    values["images"] = len(split.features)
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feature_dir", type=Path, default=Path("runs/features"))
    parser.add_argument("--feature_prefix", default="feat")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--head", default="set", choices=("mlp", "set"))
    parser.add_argument(
        "--context",
        default="none",
        choices=("none", "oracle", "external"),
        help="Optional frame-level context vector; the paper model uses none",
    )
    parser.add_argument("--context_file", type=Path, default=None)
    parser.add_argument(
        "--names_file",
        type=Path,
        default=None,
        help="JSON list of feature names written by fusion.build_features",
    )
    parser.add_argument(
        "--drop",
        default="",
        help="Comma-separated regular expressions; matching feature columns are removed "
        "(needs --names_file). Used for the ablations",
    )
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--no_residual", action="store_true")
    parser.add_argument("--batch_norm", action="store_true")
    parser.add_argument(
        "--multiclass",
        action="store_true",
        help="Score every candidate under every class (not used by the paper model)",
    )
    parser.add_argument("--no_summary_token", action="store_true")
    parser.add_argument(
        "--box_weight",
        type=float,
        default=0.0,
        help="Weight of the auxiliary box objective (2.0 in the paper); 0 disables the box correction",
    )
    parser.add_argument(
        "--box_background_weight",
        type=float,
        default=0.05,
        help="Box-loss weight of candidates below IoU 0.3",
    )
    parser.add_argument(
        "--box_hit_weight",
        type=float,
        default=0.3,
        help="Box-loss weight of candidates already above IoU 0.5 (near misses weigh 1)",
    )
    parser.add_argument("--pairwise", type=float, default=0.0)
    parser.add_argument("--pairs_per_frame", type=int, default=32)
    parser.add_argument("--binary", type=float, default=1.0)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument(
        "--select",
        default="best",
        choices=("best", "last"),
        help="Keep the epoch with the best validation score, or the last one",
    )
    parser.add_argument(
        "--extra_train",
        default="",
        help="Comma-separated extra training feature files appended to the training split "
        "(the synthetic-night features)",
    )
    parser.add_argument(
        "--adverse_weight",
        type=float,
        default=1.0,
        help="Loss weight of non-clear training frames (1.0 in the paper)",
    )
    parser.add_argument(
        "--selection_weather",
        default="all",
        choices=("all", "adverse", "clear"),
        help="Which validation frames select the epoch ('adverse' in the paper)",
    )
    parser.add_argument(
        "--selection_exclude",
        default="",
        help="Comma-separated validation sequences excluded from epoch selection; the paper "
        "excludes rain_2_0, which is in the training split of both detectors",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.multiclass and args.box_weight:
        raise ValueError(
            "--multiclass emits every box under every class, so one box would receive "
            "four different corrections; box regression is single-class only"
        )
    external = torch.load(args.context_file, weights_only=False) if args.context_file else None
    columns = None
    kept_names: list[str] | None = None
    if args.names_file:
        names = json.loads(args.names_file.read_text())
        patterns = [item.strip() for item in args.drop.split(",") if item.strip()]
        keep = [
            index
            for index, name in enumerate(names)
            if not any(re.search(pattern, name) for pattern in patterns)
        ]
        columns = torch.tensor(keep, dtype=torch.long)
        kept_names = [names[index] for index in keep]
        print(f"using {len(keep)}/{len(names)} feature columns", flush=True)
    started = time.time()
    splits = {
        name: load_split(
            args.feature_dir / f"{args.feature_prefix}_{name}.pt",
            name,
            context_mode=args.context,
            external_context=external,
            columns=columns,
            multiclass=args.multiclass,
        )
        for name in ("train", "val", "test")
    }
    print(f"loaded splits in {time.time() - started:.1f}s", flush=True)

    device = torch.device(args.device)
    excluded = {item.strip() for item in args.selection_exclude.split(",") if item.strip()}
    validation = splits["val"]
    selection_frames = [
        index
        for index, sequence in enumerate(validation.sequence)
        if sequence not in excluded
        and (
            args.selection_weather == "all"
            or (args.selection_weather == "clear") == (validation.weather[index] == "clear")
        )
    ]
    if not selection_frames:
        raise ValueError("epoch selection has no validation frames left")
    print(
        f"selection uses {len(selection_frames)}/{len(validation.sequence)} validation frames"
        + (f" (excluding {sorted(excluded)})" if excluded else "")
        + (f", weather={args.selection_weather}" if args.selection_weather != "all" else ""),
        flush=True,
    )
    for path in [item.strip() for item in args.extra_train.split(",") if item.strip()]:
        extra = load_split(
            Path(path),
            "extra",
            context_mode=args.context,
            external_context=external,
            columns=columns,
            multiclass=args.multiclass,
        )
        before = len(splits["train"].features)
        extend_training_split(splits["train"], extra)
        counts = Counter(extra.weather)
        print(
            f"added {len(extra.features)} training frames from {path} "
            f"({dict(sorted(counts.items()))}); train is now "
            f"{before} -> {len(splits['train'].features)} frames",
            flush=True,
        )

    if args.adverse_weight != 1.0:
        train_split = splits["train"]
        train_split.frame_weight = torch.tensor(
            [1.0 if item == "clear" else args.adverse_weight for item in train_split.weather]
        )
        adverse = int((train_split.frame_weight > 1.0).sum())
        print(
            f"weighting {adverse}/{len(train_split.weather)} adverse training frames "
            f"by {args.adverse_weight}",
            flush=True,
        )

    baseline_scores = {name: split.detector_scores for name, split in splits.items()}
    results: dict[str, Any] = {
        "config": vars(args) | {"feature_dir": str(args.feature_dir), "output": str(args.output)},
        "features": kept_names,
        "baseline": {name: report(splits[name], baseline_scores[name]) for name in ("val", "test")},
        "seeds": [],
    }
    print(
        f"baseline val={results['baseline']['val']['overall']:.4f} "
        f"test={results['baseline']['test']['overall']:.4f}",
        flush=True,
    )

    for seed in [int(item) for item in args.seeds.split(",") if item.strip()]:
        print(f"\n=== {args.tag} seed={seed} ===", flush=True)
        model, history = train_one(
            splits["train"],
            validation,
            selection_frames,
            head=args.head,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=seed,
            dim=args.dim,
            layers=args.layers,
            dropout=args.dropout,
            residual=not args.no_residual,
            batch_norm=args.batch_norm,
            summary_token=not args.no_summary_token,
            pairwise_weight=args.pairwise,
            pairs_per_frame=args.pairs_per_frame,
            binary_weight=args.binary,
            box_weight=args.box_weight,
            box_background_weight=args.box_background_weight,
            box_hit_weight=args.box_hit_weight,
            select=args.select,
            device=device,
            on_epoch=lambda epoch, loss, selected: print(
                f"  epoch {epoch}: loss={loss:.4f} selection mAP@0.5={selected:.4f}", flush=True
            ),
        )
        entry: dict[str, Any] = {"seed": seed, "selection_history": history}
        for name in ("val", "test"):
            scores, refined = predict(model, splits[name], args.batch_size, device)
            entry[name] = report(splits[name], scores, refined)
            if refined is not None:
                # Separate the effect of rescoring from that of the box correction.
                entry[f"{name}_scores_only"] = report(splits[name], scores)
                entry[f"{name}_boxes_only"] = report(splits[name], splits[name].detector_scores, refined)
            print(f"  {name}: mAP@0.5 = {entry[name]['overall']:.4f}", flush=True)
        results["seeds"].append(entry)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.output.parent / f"{args.tag}_seed{seed}.pt")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nwrote {args.output} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
