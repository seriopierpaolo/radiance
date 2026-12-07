"""Camera RoI posterior block: the frozen camera detector as a classifier of radar boxes.

Every post-processed radar box is lifted to a class-height cuboid, projected into the
image (Eq. 5), and the enclosing envelope is passed as a proposal to the second stage
of the frozen camera detector (Eq. 6). Its 5-way class posterior, the probability and
margin of the radar label, and the camera's class-specific box regression for that
label form the block, so the vehicle does not have to survive the camera detector's
own proposal and NMS stages.

Every column is zero when the box is not visible in the image (``cam_roi_visible``).
Only the current frame's image is read.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import Tensor
from tqdm import tqdm

from fusion.geometry import Calibration, load_calibration, project_radar_boxes_to_camera
from fusion.protocol import PostProcess, load_cache, shuffled_partners

CLASS_NAMES = ("background", "car", "van", "truck", "bus")
CAMERA_ROI_FEATURE_NAMES = (
    "cam_roi_visible",
    *(f"cam_roi_p_{name}" for name in CLASS_NAMES),
    "cam_roi_p_label",
    "cam_roi_label_margin",
    "cam_roi_dx",
    "cam_roi_dy",
    "cam_roi_dw",
    "cam_roi_dh",
)
NUM_CAMERA_ROI_FEATURES = len(CAMERA_ROI_FEATURE_NAMES)


@torch.no_grad()
def camera_roi_features(
    model: torch.nn.Module,
    images: list[Tensor],
    radar: list[tuple[Tensor, Tensor]],
    radar_image_size: tuple[int, int],
    calibration: Calibration,
    device: torch.device,
) -> list[Tensor]:
    """Posterior of the camera RoI head for each radar box, one tensor per image.

    `images` are camera tensors [3, H, W] in [0, 1] as the camera detector consumes them;
    `radar` holds (boxes, labels) in the resized radar raster the radar detector saw.
    """
    outputs: list[Tensor] = []
    proposals: list[Tensor] = []
    visibility: list[Tensor] = []
    for image, (boxes, labels) in zip(images, radar, strict=True):
        height, width = int(image.shape[1]), int(image.shape[2])
        envelopes, visible = project_radar_boxes_to_camera(
            boxes, labels, radar_image_size, (width, height), calibration
        )
        visibility.append(visible)
        proposals.append(envelopes[visible])
    batch, _ = model.transform([image.to(device) for image in images])
    features = model.backbone(batch.tensors)
    # The transform may rescale; proposals live in the original image frame.
    scaled = []
    for image, boxes, size in zip(images, proposals, batch.image_sizes, strict=True):
        factor = boxes.new_tensor([size[1] / image.shape[2], size[0] / image.shape[1]] * 2)
        scaled.append((boxes * factor).to(device))
    counts = [len(item) for item in scaled]
    if sum(counts):
        pooled = model.roi_heads.box_roi_pool(features, scaled, batch.image_sizes)
        logits, regression = model.roi_heads.box_predictor(model.roi_heads.box_head(pooled))
        probabilities = torch.softmax(logits.float(), dim=-1).cpu()
        regression = regression.float().cpu().reshape(len(regression), -1, 4)
    else:
        probabilities = torch.zeros(0, len(CLASS_NAMES))
        regression = torch.zeros(0, len(CLASS_NAMES), 4)
    start = 0
    for (boxes, labels), visible, count in zip(radar, visibility, counts, strict=True):
        rows = torch.zeros(len(boxes), NUM_CAMERA_ROI_FEATURES)
        if count:
            posterior = probabilities[start : start + count]
            deltas = regression[start : start + count]
            own = labels[visible].clamp(0, len(CLASS_NAMES) - 1).long()
            index = torch.arange(count)
            p_label = posterior[index, own]
            others = posterior.clone()
            others[index, own] = -1.0
            others[:, 0] = -1.0
            rows[visible, 0] = 1.0
            rows[visible, 1:6] = posterior
            rows[visible, 6] = p_label
            rows[visible, 7] = p_label - others.max(dim=1).values.clamp_min(0.0)
            # torchvision's R-CNN box coder weights are (10, 10, 5, 5)
            rows[visible, 8:12] = deltas[index, own] / deltas.new_tensor([10.0, 10.0, 5.0, 5.0])
        start += count
        outputs.append(rows)
    return outputs


class _TokenImages(torch.utils.data.Dataset):
    """(radar token, camera tensor) pairs, so the loader can run in worker processes.

    With a partner map the image is another frame's (shuffled-camera control).
    """

    def __init__(
        self,
        dataset,
        partner: dict[str, str] | None = None,
        synthetic: str = "",
        keep: set[str] | None = None,
    ) -> None:
        self.dataset = dataset
        self.synthetic = synthetic
        index = {sample.token: position for position, sample in enumerate(dataset.samples)}
        self.items = [
            (sample.token, index[partner[sample.token]] if partner else position)
            for position, sample in enumerate(dataset.samples)
            if (not partner or partner.get(sample.token) in index) and (keep is None or sample.token in keep)
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[str, Tensor]:
        token, image_index = self.items[index]
        image = self.dataset[image_index][0]
        if self.synthetic:
            from fusion.degrade import degrade, token_seed

            # Same per-frame seed as fusion.cache_detections: both see the same image.
            image = degrade(image, "camera_left", self.synthetic, seed=token_seed(token, self.synthetic))
        return token, image


def main() -> None:
    from dataset import RadiateDataset, weather_split
    from fusion.cache_detections import load_detector

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--manifest_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="camera detector")
    parser.add_argument("--radar_cache", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    # Must match fusion.build_features, whose post-processed detections these rows follow.
    parser.add_argument("--score_threshold", type=float, default=0.001)
    parser.add_argument("--nms_iou", type=float, default=0.3)
    parser.add_argument("--detections_per_image", type=int, default=100)
    parser.add_argument(
        "--shuffle_seed",
        type=int,
        default=None,
        help="Read each radar frame's RoI rows off another frame of the same sequence, "
        "paired as `build_features --variant shuffled --shuffle_seed` (control experiment)",
    )
    parser.add_argument(
        "--synthetic",
        default="",
        choices=("", "night"),
        help="Apply synthetic night to each camera image first, as "
        "fusion.cache_detections --synthetic does, and keep only frames recorded in "
        "--sequences_weather",
    )
    parser.add_argument("--sequences_weather", default="clear")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    post = PostProcess(args.score_threshold, args.nms_iou, args.detections_per_image)
    radar = load_cache(args.radar_cache)
    kept = {frame.token: post.apply(frame.pred_boxes, frame.pred_scores, frame.pred_labels) for frame in radar.frames}
    radar_size = radar.frames[0].image_size
    train, val, test = weather_split(args.manifest_root)
    sequences = {"train": train, "val": val, "test": test}[args.split]
    dataset = RadiateDataset(args.data_root, sequences, "camera_left", False, 512, manifest_root=args.manifest_root)
    partner = shuffled_partners(radar.frames, args.shuffle_seed) if args.shuffle_seed is not None else None
    keep = None
    if args.synthetic:
        wanted = {item.strip() for item in args.sequences_weather.split(",") if item.strip()}
        keep = {frame.token for frame in radar.frames if frame.weather in wanted}
        print(f"synthetic {args.synthetic}: {len(keep)} frames recorded in {sorted(wanted)}", flush=True)
    loader = torch.utils.data.DataLoader(
        _TokenImages(dataset, partner, args.synthetic, keep),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=list,
    )
    model = load_detector(args.checkpoint, 512).to(device).eval()
    calibration = load_calibration()
    result: dict[str, Tensor] = {}
    for batch in tqdm(loader, desc=f"camera-roi/{args.split}", mininterval=10.0):
        batch = [(token, image) for token, image in batch if token in kept]
        if not batch:
            continue
        rows = camera_roi_features(
            model,
            [image for _, image in batch],
            [(kept[token][0], kept[token][2]) for token, _ in batch],
            radar_size,
            calibration,
            device,
        )
        for (token, _), row in zip(batch, rows, strict=True):
            result[token] = row.to(torch.float16)
    missing = (len(keep) if keep is not None else len(kept)) - len(result)
    if missing:
        print(f"warning: {missing} radar frames have no camera image and get no rows", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "names": list(CAMERA_ROI_FEATURE_NAMES),
            "post": repr(post),
            "checkpoint": str(args.checkpoint),
            "shuffle_seed": args.shuffle_seed,
            "synthetic": args.synthetic or None,
            "rows": result,
        },
        args.output,
    )
    print(f"{args.split}: {len(result)} frames -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
