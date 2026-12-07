"""Command-line configuration for detector training."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from dataset import MODALITIES

Modality = Literal["camera_left", "radar_bev"]
AmpDtype = Literal["auto", "float16", "bfloat16"]


@dataclass(frozen=True)
class TrainConfig:
    data_root: Path
    manifest_root: Path | None
    modality: Modality
    batch_size: int
    num_workers: int
    epochs: int
    lr: float
    weight_decay: float
    output_dir: Path
    resume: Path | None
    seed: int
    image_size: int
    pretrained: bool
    amp: bool
    amp_dtype: AmpDtype
    warmup_steps: int
    min_lr: float
    max_grad_norm: float
    early_stopping_patience: int
    clear_fraction: float
    swap_weathers: tuple[str, ...]


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def build_train_parser() -> argparse.ArgumentParser:
    """Defaults reproduce the detector training of the paper (Section III-B, IV-B)."""
    parser = argparse.ArgumentParser(description="Train a single-modality Faster R-CNN on RADIATE")
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument(
        "--manifest_root",
        type=Path,
        help="Manifest root; default DATA_ROOT/radiate_preprocessed. Camera training needs "
        "the calibrated manifests written by preprocess_calibrated.py",
    )
    parser.add_argument("--modality", choices=MODALITIES, required=True)
    parser.add_argument("--batch_size", type=_positive, default=8, help="Per-process/GPU batch size")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--epochs", type=_positive, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--output_dir", type=Path, default=Path("runs/detector"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image_size",
        type=_positive,
        default=512,
        help="Maximum image side in pixels (capped at 512; aspect ratio is preserved)",
    )
    parser.add_argument("--no_pretrained", action="store_true", help="Do not load ImageNet weights")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument(
        "--amp_dtype",
        choices=("auto", "float16", "bfloat16"),
        default="auto",
        help="AMP dtype; auto prefers bfloat16 when the CUDA device supports it",
    )
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--max_grad_norm", type=float, default=5.0)
    parser.add_argument(
        "--early_stopping_patience",
        type=_positive,
        default=5,
        help="Stop after this many validation epochs without mAP@0.5 improvement",
    )
    parser.add_argument(
        "--clear_fraction",
        type=float,
        default=0.3,
        help="Fraction of each clear-weather training sequence drawn per epoch; "
        "adverse frames are always kept. 1.0 uses every frame",
    )
    parser.add_argument(
        "--swap_weathers",
        default="rain",
        help="Comma-separated weathers whose train and validation sequences are exchanged "
        "(the detector split of the paper swaps 'rain'). Pass '' for the default split",
    )
    return parser


def parse_train_args(argv: Sequence[str] | None = None) -> TrainConfig:
    args = build_train_parser().parse_args(argv)
    if args.num_workers < 0 or args.warmup_steps < 0 or args.weight_decay < 0:
        raise ValueError("num_workers/warmup_steps/weight_decay must be non-negative")
    if args.lr <= 0 or not 0 <= args.min_lr <= args.lr or args.max_grad_norm <= 0:
        raise ValueError("Require lr > 0, 0 <= min_lr <= lr, and max_grad_norm > 0")
    if args.image_size > 512:
        raise ValueError("image_size must be <= 512")
    if not 0 < args.clear_fraction <= 1:
        raise ValueError("clear_fraction must be in (0, 1]")
    return TrainConfig(
        data_root=args.data_root,
        manifest_root=args.manifest_root,
        modality=cast(Modality, args.modality),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        output_dir=args.output_dir,
        resume=args.resume,
        seed=args.seed,
        image_size=args.image_size,
        pretrained=not args.no_pretrained,
        amp=not args.no_amp,
        amp_dtype=cast(AmpDtype, args.amp_dtype),
        warmup_steps=args.warmup_steps,
        min_lr=args.min_lr,
        max_grad_norm=args.max_grad_norm,
        early_stopping_patience=args.early_stopping_patience,
        clear_fraction=args.clear_fraction,
        swap_weathers=tuple(item.strip() for item in args.swap_weathers.split(",") if item.strip()),
    )
