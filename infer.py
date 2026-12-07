"""Evaluate a detector checkpoint on the official RADIATE test set and export visualizations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MODALITIES, VEHICLE_NAMES, RadiateDataset, detection_collate, weather_split
from evaluation import DetectionMetricAccumulator
from model import build_detector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a RADIATE detector on the official test set")
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--manifest_root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--modality", choices=MODALITIES, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("inference"))
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--image_size", type=int, default=512, help="Maximum image side (<=512); aspect ratio is preserved"
    )
    parser.add_argument(
        "--score_threshold", type=float, default=0.5, help="Visualization only; AP uses every detection"
    )
    parser.add_argument("--max_visualizations", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.batch_size < 1 or not 0 <= args.score_threshold <= 1:
        raise ValueError("batch_size must be positive and score_threshold must be in [0,1]")
    if not 1 <= args.image_size <= 512:
        raise ValueError("image_size must be in [1, 512]")
    if args.max_visualizations < 0:
        raise ValueError("visualization counts must be non-negative")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_root = args.manifest_root or args.data_root / "radiate_preprocessed"
    _, _, sequences = weather_split(manifest_root)

    dataset = RadiateDataset(
        args.data_root, sequences, args.modality, False, args.image_size, manifest_root=manifest_root
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=detection_collate,
        pin_memory=device.type == "cuda",
    )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_detector(pretrained=False, max_image_side=args.image_size).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    accumulator = DetectionMetricAccumulator(VEHICLE_NAMES)
    elapsed, images_seen, saved = 0.0, 0, 0

    with torch.inference_mode():
        for images, targets in tqdm(loader, desc="inference", dynamic_ncols=True):
            device_images = [image.to(device) for image in images]
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            predictions = model(device_images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            images_seen += len(images)

            device_targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
            batch_weather = [
                dataset.samples[int(target["image_id"].item())].weather for target in targets
            ]
            accumulator.update(predictions, device_targets, batch_weather)

            for image, prediction, target, condition in zip(images, predictions, targets, batch_weather):
                if saved >= args.max_visualizations:
                    break

                canvas = (image.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

                for box, label in zip(target["boxes"], target["labels"]):
                    x1, y1, x2, y2 = map(int, box.tolist())
                    class_id = int(label.item())
                    name = (
                        VEHICLE_NAMES[class_id - 1]
                        if 1 <= class_id <= len(VEHICLE_NAMES)
                        else str(class_id)
                    )
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        canvas,
                        f"GT: {name}",
                        (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )

                for box, label, score in zip(
                    prediction["boxes"], prediction["labels"], prediction["scores"]
                ):
                    if score.item() < args.score_threshold:
                        continue
                    x1, y1, x2, y2 = map(int, box.tolist())
                    class_id = int(label.item())
                    name = (
                        VEHICLE_NAMES[class_id - 1]
                        if 1 <= class_id <= len(VEHICLE_NAMES)
                        else str(class_id)
                    )
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        canvas,
                        f"{name} {score.item():.2f}",
                        (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

                output = args.output_dir / f"detection_{saved:06d}.jpg"
                if not cv2.imwrite(str(output), canvas):
                    raise OSError(f"Failed to write {output}")
                saved += 1

    report = accumulator.compute()
    latency_ms = elapsed / max(images_seen, 1) * 1000
    fps = images_seen / max(elapsed, 1e-9)
    payload = {
        "split": "official_test",
        "modality": args.modality,
        "checkpoint": str(args.checkpoint),
        "runtime": {"images": images_seen, "latency_ms": latency_ms, "fps": fps},
        "metrics": report,
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
