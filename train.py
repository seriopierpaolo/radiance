"""Train a single-modality Faster R-CNN detector on RADIATE (single GPU or DDP)."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm

from config import TrainConfig, parse_train_args
from dataset import VEHICLE_NAMES, ClearSubsampleSampler, RadiateDataset, detection_collate, weather_split
from early_stopping import EarlyStopping
from evaluation import summarize_map_result
from model import build_detector, unwrap_model


def _seed_everything(seed: int) -> None:
    """Seed every RNG used directly by a training process."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _seed_worker(_: int) -> None:
    """Seed Python and NumPy from the per-worker PyTorch seed."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _resolve_amp_dtype(config: TrainConfig) -> torch.dtype:
    """Resolve the requested mixed-precision dtype for the current CUDA device."""
    if config.amp_dtype == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if config.amp_dtype == "bfloat16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("--amp_dtype bfloat16 requires a CUDA device with native BF16 support")
        return torch.bfloat16
    return torch.float16


def _build_scheduler(
    optimizer: Optimizer, total_steps: int, requested_warmup_steps: int, min_lr: float
) -> LRScheduler:
    """Warm up linearly, then decay to min_lr with a cosine schedule."""
    if total_steps < 1:
        raise ValueError("Training requires at least one optimizer step")
    warmup_steps = min(requested_warmup_steps, max(total_steps - 1, 0))
    base_lr = float(optimizer.param_groups[0]["lr"])
    min_factor = min_lr / base_lr

    def lr_factor(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return 0.1 + 0.9 * current_step / warmup_steps
        cosine_steps = max(total_steps - warmup_steps, 1)
        progress = min(max(current_step - warmup_steps, 0) / cosine_steps, 1.0)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine_factor

    return LambdaLR(optimizer, lr_lambda=lr_factor)


def _setup(rank: int, world_size: int) -> torch.device:
    if world_size > 1:
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = "29500"
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    return torch.device("cuda", rank)


def _to_device(targets: list[dict[str, Tensor]], device: torch.device) -> list[dict[str, Tensor]]:
    return [{key: value.to(device, non_blocking=True) for key, value in target.items()} for target in targets]


def _save(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    scaler: torch.amp.GradScaler,
    amp_mode: str,
    total_steps: int,
    epoch: int,
    best_map: float,
    early_stopping_bad_epochs: int,
    config: TrainConfig,
    data_split: dict[str, list[str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "optimizer_name": type(optimizer).__name__,
            "scheduler": scheduler.state_dict(),
            "scheduler_name": type(scheduler).__name__,
            "scaler": scaler.state_dict(),
            "amp_mode": amp_mode,
            "scheduler_total_steps": total_steps,
            "epoch": epoch,
            "best_map": best_map,
            "early_stopping_bad_epochs": early_stopping_bad_epochs,
            "data_split": data_split,
            "config": {
                **config.__dict__,
                "data_root": str(config.data_root),
                "output_dir": str(config.output_dir),
                "resume": str(config.resume) if config.resume else None,
            },
        },
        path,
    )


@torch.inference_mode()
def validate(
    model: torch.nn.Module, loader: DataLoader[Any], device: torch.device, rank: int
) -> tuple[float, dict[str, float | None]]:
    model.eval()
    metric = MeanAveragePrecision(
        iou_type="bbox", iou_thresholds=[0.5], class_metrics=True, sync_on_compute=True
    ).to(device)
    progress = tqdm(loader, desc="validation", disable=rank != 0, dynamic_ncols=True)
    for images, targets in progress:
        images = [image.to(device, non_blocking=True) for image in images]
        device_targets = _to_device(targets, device)
        predictions = model(images)
        metric.update(predictions, device_targets)
    summary = summarize_map_result(metric.compute(), VEHICLE_NAMES, len(loader.dataset))
    return summary["map_50"] or 0.0, summary["per_class"]


def worker(rank: int, world_size: int, config: TrainConfig) -> None:
    device = _setup(rank, world_size)
    process_seed = config.seed + rank
    _seed_everything(process_seed)
    train_generator = torch.Generator().manual_seed(process_seed)
    val_generator = torch.Generator().manual_seed(process_seed + world_size)
    manifest_root = config.manifest_root or config.data_root / "radiate_preprocessed"
    train_sequences, val_sequences, test_sequences = weather_split(
        manifest_root, config.seed, swap_weathers=config.swap_weathers
    )
    data_split = {
        "train": train_sequences,
        "val": val_sequences,
        "test": test_sequences,
    }
    train_set = RadiateDataset(
        config.data_root, train_sequences, config.modality, True, config.image_size, manifest_root
    )
    val_set = RadiateDataset(
        config.data_root, val_sequences, config.modality, False, config.image_size, manifest_root
    )
    train_sampler = ClearSubsampleSampler(
        train_set.samples, config.clear_fraction, world_size, rank, seed=config.seed
    )
    val_sampler: DistributedSampler[Any] = DistributedSampler(val_set, world_size, rank, shuffle=False)
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=True,
        collate_fn=detection_collate,
        persistent_workers=config.num_workers > 0,
        sampler=train_sampler,
        worker_init_fn=_seed_worker,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=True,
        collate_fn=detection_collate,
        persistent_workers=config.num_workers > 0,
        sampler=val_sampler,
        worker_init_fn=_seed_worker,
        generator=val_generator,
    )
    model: torch.nn.Module = build_detector(
        pretrained=config.pretrained, max_image_side=config.image_size
    ).to(device)
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[rank])
    optimizer = AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
        fused=True,
    )
    total_steps = config.epochs * len(train_loader)
    scheduler = _build_scheduler(optimizer, total_steps, config.warmup_steps, config.min_lr)
    amp_dtype = _resolve_amp_dtype(config) if config.amp else torch.float16
    amp_mode = str(amp_dtype).removeprefix("torch.") if config.amp else "disabled"
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and amp_dtype == torch.float16)
    start_epoch, best_map, early_stopping_bad_epochs = 0, -1.0, 0
    if config.resume:
        if not config.resume.is_file():
            raise FileNotFoundError(config.resume)
        checkpoint = torch.load(config.resume, map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(checkpoint["model"])
        if checkpoint.get("data_split") != data_split:
            raise ValueError("Checkpoint data split differs from the current split; start a new run")
        checkpoint_optimizer = checkpoint.get("optimizer_name")
        if checkpoint_optimizer != type(optimizer).__name__:
            checkpoint_label = checkpoint_optimizer or "unknown"
            raise ValueError(
                f"Checkpoint optimizer {checkpoint_label!r} is incompatible with "
                f"{type(optimizer).__name__}; start a new run instead of resuming it"
            )
        checkpoint_scheduler = checkpoint.get("scheduler_name")
        if checkpoint_scheduler != type(scheduler).__name__:
            checkpoint_label = checkpoint_scheduler or "unknown"
            raise ValueError(
                f"Checkpoint scheduler {checkpoint_label!r} is incompatible with "
                f"{type(scheduler).__name__}; start a new run instead of resuming it"
            )
        if checkpoint.get("scheduler_total_steps") != total_steps:
            raise ValueError(
                "Checkpoint training length is incompatible with the current epochs, "
                "dataset, batch size, or GPU count"
            )
        checkpoint_amp_mode = checkpoint.get("amp_mode")
        if checkpoint_amp_mode != amp_mode:
            checkpoint_label = checkpoint_amp_mode or "unknown"
            raise ValueError(f"Checkpoint AMP mode {checkpoint_label!r} is incompatible with {amp_mode!r}")
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler.is_enabled():
            scaler_state = checkpoint.get("scaler")
            if not scaler_state:
                raise ValueError("FP16 checkpoint does not contain GradScaler state")
            scaler.load_state_dict(scaler_state)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_map = float(checkpoint.get("best_map", -1.0))
        early_stopping_bad_epochs = int(checkpoint.get("early_stopping_bad_epochs", 0))
    early_stopping = EarlyStopping(
        patience=config.early_stopping_patience,
        best_score=best_map,
        bad_epochs=early_stopping_bad_epochs,
    )
    if rank == 0:
        print(
            f"train={len(train_sequences)} sequences/{len(train_set)} frames "
            f"({len(train_sampler) * world_size} per epoch), "
            f"val={len(val_sequences)} sequences/{len(val_set)} frames, test={len(test_sequences)} sequences",
            flush=True,
        )
    writer = SummaryWriter(config.output_dir / "tensorboard") if rank == 0 else None
    try:
        for epoch in range(start_epoch, config.epochs):
            train_sampler.set_epoch(epoch)
            model.train()
            running = 0.0
            progress = tqdm(
                train_loader, desc=f"epoch {epoch + 1}/{config.epochs}", disable=rank != 0, dynamic_ncols=True
            )
            for step, (images, targets) in enumerate(progress):
                images = [image.to(device, non_blocking=True) for image in images]
                targets = _to_device(targets, device)
                optimizer.zero_grad(set_to_none=True)
                current_lr = float(optimizer.param_groups[0]["lr"])
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=config.amp):
                    losses = model(images, targets)
                    loss = sum(value for value in losses.values())
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}: {loss_value}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
                scale_before_step = scaler.get_scale() if scaler.is_enabled() else None
                scaler.step(optimizer)
                scaler.update()
                optimizer_stepped = scale_before_step is None or scaler.get_scale() >= scale_before_step
                if optimizer_stepped:
                    scheduler.step()
                running += loss_value
                if rank == 0:
                    global_step = epoch * len(train_loader) + step
                    assert writer is not None
                    writer.add_scalar("train/loss", loss_value, global_step)
                    writer.add_scalar("train/lr", current_lr, global_step)
                    writer.add_scalar("train/grad_norm", grad_norm, global_step)
                    progress.set_postfix(loss=f"{loss_value:.4f}")
            map50, class_ap = validate(model, val_loader, device, rank)
            improved, should_stop = early_stopping.update(map50)
            best_map = early_stopping.best_score
            if rank == 0:
                assert writer is not None
                writer.add_scalar("validation/map_50", map50, epoch)
                writer.add_scalar("train/epoch_loss", running / max(len(train_loader), 1), epoch)
                if scaler.is_enabled():
                    writer.add_scalar("amp/scale", scaler.get_scale(), epoch)
                _save(
                    config.output_dir / "last.pth",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    amp_mode,
                    total_steps,
                    epoch,
                    best_map,
                    early_stopping.bad_epochs,
                    config,
                    data_split,
                )
                if improved:
                    _save(
                        config.output_dir / "best.pth",
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        amp_mode,
                        total_steps,
                        epoch,
                        best_map,
                        early_stopping.bad_epochs,
                        config,
                        data_split,
                    )
                print(
                    f"epoch={epoch + 1} map@0.5={map50:.4f} best={best_map:.4f} "
                    f"bad_epochs={early_stopping.bad_epochs}/{early_stopping.patience}",
                    flush=True,
                )
                if should_stop:
                    print(
                        f"Early stopping after {early_stopping.patience} validation epochs "
                        "without improvement",
                        flush=True,
                    )
            if world_size > 1:
                dist.barrier()
            if should_stop:
                break
    finally:
        if writer is not None:
            writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    config = parse_train_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this DDP training entry point")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    if env_world > 1:
        worker(int(os.environ["LOCAL_RANK"]), env_world, config)
        return
    device_count = torch.cuda.device_count()
    if device_count < 1:
        raise RuntimeError("No CUDA devices detected")
    if device_count == 1:
        worker(0, 1, config)
    else:
        mp.spawn(worker, args=(device_count, config), nprocs=device_count, join=True)  # type: ignore[attr-defined,no-untyped-call]


if __name__ == "__main__":
    main()
