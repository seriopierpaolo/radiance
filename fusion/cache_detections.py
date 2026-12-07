"""Cache the predictions of a frozen detector on one split.

The detectors are frozen, so their predictions are computed once (GPU) and every later
step (view fusion, features, fusion head) runs on CPU from these caches. Detections are
stored before the final post-processing, with a low score threshold and a loose NMS, so
that ``fusion.protocol.PostProcess`` can be applied afterwards at any stricter setting.

The split is the fusion-head split (``dataset.weather_split`` with default arguments).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MODALITIES, VEHICLE_NAMES, RadiateDataset, detection_collate, sequence_weather, weather_split
from fusion.degrade import degrade, token_seed
from fusion.tta import CAMERA_VIEWS, VIEWS, flip_image, unflip_boxes
from model import build_detector

# Loose post-processing stored in the cache; stricter settings are applied later.
CACHE_SCORE_THRESHOLD = 0.001
CACHE_NMS_IOU = 0.7
CACHE_DETECTIONS_PER_IMAGE = 300


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--manifest_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--modality", choices=MODALITIES, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument(
        "--synthetic",
        default="",
        choices=("", "night"),
        help="Apply synthetic night (fusion/degrade.py) to every frame before the frozen "
        "detector sees it; the ground truth is unchanged",
    )
    parser.add_argument(
        "--synthetic_severity",
        type=float,
        default=None,
        help="Fix the severity in [0, 1]. Omit to draw one per frame (as in the paper)",
    )
    parser.add_argument(
        "--flip",
        default="id",
        choices=VIEWS,
        help="Run the detector on a flipped input and map its boxes back: 'h', 'v' or "
        "'hv' (180-degree rotation); see fusion/tta.py",
    )
    parser.add_argument(
        "--sequences_weather",
        default="",
        help="Only cache sequences of these weathers (comma-separated), e.g. 'clear' "
        "for the synthetic-night frames",
    )
    return parser.parse_args()


def build_split_dataset(args: argparse.Namespace) -> RadiateDataset:
    train, val, test = weather_split(args.manifest_root)
    sequences = {"train": train, "val": val, "test": test}[args.split]
    if args.sequences_weather:
        wanted = {item.strip() for item in args.sequences_weather.split(",") if item.strip()}
        keep = [
            sequence
            for sequence in sequences
            if sequence_weather(args.manifest_root, sequence) in wanted
        ]
        if not keep:
            raise ValueError(f"No {args.split} sequence has weather in {sorted(wanted)}")
        print(f"restricted to {len(keep)}/{len(sequences)} sequences: {keep}", flush=True)
        sequences = keep
    return RadiateDataset(
        args.data_root,
        sequences,
        args.modality,
        training=False,
        image_size=args.image_size,
        manifest_root=args.manifest_root,
    )


def load_detector(checkpoint: Path, image_size: int) -> torch.nn.Module:
    """Rebuild the detector, overriding only post-processing, never the weights."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model", payload)
    model = build_detector(pretrained=False, max_image_side=image_size)
    model.load_state_dict(state)
    model.roi_heads.score_thresh = CACHE_SCORE_THRESHOLD
    model.roi_heads.nms_thresh = CACHE_NMS_IOU
    model.roi_heads.detections_per_img = CACHE_DETECTIONS_PER_IMAGE
    return model


def main() -> None:
    args = parse_args()
    if args.modality == "camera_left" and args.flip not in CAMERA_VIEWS:
        raise ValueError(f"the camera detector was trained with {CAMERA_VIEWS} only, not {args.flip!r}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_split_dataset(args)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=detection_collate,
        pin_memory=device.type == "cuda",
    )
    model = load_detector(args.checkpoint, args.image_size).to(device).eval()

    frames: list[dict[str, Any]] = []
    index = 0
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc=f"{args.modality}/{args.split}"):
            if args.synthetic:
                images = [
                    degrade(
                        image,
                        args.modality,
                        args.synthetic,
                        severity=args.synthetic_severity,
                        seed=token_seed(dataset.samples[index + offset].token, args.synthetic),
                    )
                    for offset, image in enumerate(images)
                ]
            batch = [flip_image(image, args.flip).to(device, non_blocking=True) for image in images]
            predictions = model(batch)
            for image, target, prediction in zip(images, targets, predictions):
                sample = dataset.samples[index]
                index += 1
                height, width = int(image.shape[1]), int(image.shape[2])
                boxes = unflip_boxes(prediction["boxes"].detach().cpu().to(torch.float32), args.flip, width, height)
                frames.append(
                    {
                        "token": sample.token,
                        "sequence": sample.sequence,
                        # Synthetic frames are labelled with the condition they now show.
                        "weather": args.synthetic or sample.weather,
                        # Boxes are in the coordinates of the resized detector input.
                        "image_size": (int(image.shape[2]), int(image.shape[1])),
                        "pred_boxes": boxes,
                        "pred_scores": prediction["scores"].detach().cpu().to(torch.float32),
                        "pred_labels": prediction["labels"].detach().cpu().to(torch.int16),
                        "gt_boxes": target["boxes"].to(torch.float32),
                        "gt_labels": target["labels"].to(torch.int16),
                    }
                )

    if index != len(dataset):
        raise RuntimeError(f"Consumed {index} samples but the dataset holds {len(dataset)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "modality": args.modality,
            "split": args.split,
            "checkpoint": str(args.checkpoint),
            "synthetic": args.synthetic or None,
            "synthetic_severity": args.synthetic_severity,
            "flip": args.flip,
            "class_names": list(VEHICLE_NAMES),
            "score_threshold": CACHE_SCORE_THRESHOLD,
            "nms_iou": CACHE_NMS_IOU,
            "detections_per_image": CACHE_DETECTIONS_PER_IMAGE,
            "frames": frames,
        },
        args.output,
    )
    summary = {
        "frames": len(frames),
        "detections": int(sum(len(frame["pred_scores"]) for frame in frames)),
        "ground_truth": int(sum(len(frame["gt_labels"]) for frame in frames)),
        "sequences": len({frame["sequence"] for frame in frames}),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
