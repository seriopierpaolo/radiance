"""RADIATE manifests, sequence split, modality loading and training augmentations."""

from __future__ import annotations

import json
import math
import random
import warnings
import zipfile
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import functional as F

Modality = Literal["camera_left", "radar_bev"]
MODALITIES: tuple[str, ...] = ("camera_left", "radar_bev")
VEHICLE_NAMES = ("car", "van", "truck", "bus")
RAW_ID_TO_TRAIN_ID = {1: 1, 2: 2, 3: 3, 4: 4}
OFFICIAL_TRAIN_SETS = frozenset(("train_good_weather", "train_good_and_bad_weather"))
OFFICIAL_TEST_SET = "test"
CLEAR_WEATHER = "clear"
# The SDK demo sequence `tiny_foggy` is a short copy of the beginning of fog_6_0;
# it is excluded so that those frames are never counted twice.
EXCLUDED_SEQUENCES = frozenset({"tiny_foggy"})
# Native size of the RADIATE Cartesian radar raster, used when a manifest row
# does not declare the coordinate space of its annotations.
NATIVE_RADAR_SIZE = 1152


def included_sequences(sequences: Sequence[str]) -> list[str]:
    return [sequence for sequence in sequences if sequence not in EXCLUDED_SEQUENCES]


@dataclass(frozen=True)
class Sample:
    sequence: str
    weather: str
    token: str
    source_files: Mapping[str, str]
    annotations: Mapping[str, Any]
    annotation_size: tuple[int, int]


def _sequence_manifest_metadata(path: Path) -> tuple[str, str]:
    """Read and validate the official set and weather shared by a sequence manifest."""
    official_set: str | None = None
    weather: str | None = None
    with path.open() as manifest:
        for line_number, line in enumerate(manifest, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            row_set = row.get("set")
            if row_set not in OFFICIAL_TRAIN_SETS and row_set != OFFICIAL_TEST_SET:
                raise ValueError(
                    f"Invalid or missing official RADIATE set in {path}:{line_number}: {row_set!r}"
                )
            row_weather = str(row.get("weather", "unknown"))
            if official_set is None:
                official_set, weather = str(row_set), row_weather
            elif row_set != official_set or row_weather != weather:
                raise ValueError(
                    f"Inconsistent sequence metadata in {path}:{line_number}: "
                    f"expected set={official_set!r}, weather={weather!r}; "
                    f"found set={row_set!r}, weather={row_weather!r}"
                )
    if official_set is None or weather is None:
        raise ValueError(f"Empty sequence manifest: {path}")
    return official_set, weather


def sequence_weather(manifest_root: Path, sequence: str) -> str:
    """Weather label shared by every frame of one sequence."""
    return _sequence_manifest_metadata(manifest_root / sequence / "samples.jsonl")[1]


def weather_split(
    manifest_root: Path,
    seed: int = 42,
    val_fraction: float = 0.15,
    swap_weathers: Sequence[str] = (),
) -> tuple[list[str], list[str], list[str]]:
    """Split the official training sequences into train/val and keep the official test.

    Sequences are grouped by weather and about ``val_fraction`` of each group is held
    out for validation, at the sequence level. For every weather in ``swap_weathers``
    the training and validation sequences of that group are exchanged: with
    ``swap_weathers=("rain",)`` this yields the detector split of the paper (Table II),
    while the default split is the one used by the fusion head.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    groups: dict[str, list[str]] = defaultdict(list)
    test: list[str] = []
    manifests = [
        manifest_root / sequence / "samples.jsonl"
        for sequence in included_sequences(
            sorted(path.parent.name for path in manifest_root.glob("*/samples.jsonl"))
        )
    ]
    if not manifests:
        raise FileNotFoundError(f"No sequence manifests found under {manifest_root}")
    for manifest_path in manifests:
        official_set, weather = _sequence_manifest_metadata(manifest_path)
        sequence = manifest_path.parent.name
        if official_set == OFFICIAL_TEST_SET:
            test.append(sequence)
        else:
            groups[weather].append(sequence)
    if not groups:
        raise ValueError(f"No official RADIATE training sequences found under {manifest_root}")
    if not test:
        raise ValueError(f"No official RADIATE test sequences found under {manifest_root}")
    unknown = sorted(set(swap_weathers) - set(groups))
    if unknown:
        raise ValueError(f"Cannot swap weathers without training sequences: {unknown}")
    rng = random.Random(seed)
    train: list[str] = []
    val: list[str] = []
    for weather, sequences in sorted(groups.items()):
        rng.shuffle(sequences)
        count = max(1, round(len(sequences) * val_fraction))
        if len(sequences) == 1:
            warnings.warn(
                f"Weather {weather!r} has one sequence; reserving it for validation.",
                stacklevel=2,
            )
            val.extend(sequences)
            continue
        count = min(count, len(sequences) - 1)
        group_val, group_train = sequences[:count], sequences[count:]
        if weather in swap_weathers:
            group_val, group_train = group_train, group_val
        val.extend(group_val)
        train.extend(group_train)
    return sorted(train), sorted(val), sorted(test)


class JointAugment:
    """Apply geometry consistently to image and axis-aligned boxes."""

    def __init__(self, modality: Modality, training: bool) -> None:
        self.modality, self.training = modality, training

    def __call__(self, image: Tensor, target: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        if not self.training:
            return image, target
        _, height, width = image.shape
        boxes = target["boxes"]
        if random.random() < 0.5:
            image = F.hflip(image)
            boxes = boxes[:, [2, 1, 0, 3]]
            boxes[:, [0, 2]] = width - boxes[:, [0, 2]]
        if self.modality == "radar_bev" and random.random() < 0.5:
            image = F.vflip(image)
            boxes = boxes[:, [0, 3, 2, 1]]
            boxes[:, [1, 3]] = height - boxes[:, [1, 3]]
        if self.modality == "radar_bev" and random.random() < 0.5:
            image = torch.rot90(image, 2, (1, 2))
            old = boxes.clone()
            boxes[:, 0], boxes[:, 2] = width - old[:, 2], width - old[:, 0]
            boxes[:, 1], boxes[:, 3] = height - old[:, 3], height - old[:, 1]
        if self.modality == "camera_left":
            image = F.adjust_brightness(image, random.uniform(0.8, 1.2))
            image = F.adjust_contrast(image, random.uniform(0.8, 1.2))
            image = F.adjust_saturation(image, random.uniform(0.8, 1.2))
        target["boxes"] = boxes
        return image, target


class RadiateDataset(Dataset[tuple[Tensor, dict[str, Tensor]]]):
    """Read JSONL manifests and stream sensor data from sequence folders or ZIPs.

    RADIATE labels are drawn in radar Cartesian coordinates. Camera training
    therefore requires manifests with ``camera_annotations`` (2-D camera boxes,
    produced by ``preprocess_calibrated.py``); frames without them are skipped.
    """

    def __init__(
        self,
        data_root: Path,
        sequences: Sequence[str],
        modality: Modality,
        training: bool,
        image_size: int = 512,
        manifest_root: Path | None = None,
    ) -> None:
        if modality not in MODALITIES:
            raise ValueError(f"Unsupported modality {modality!r}; choose one of {MODALITIES}")
        if not 1 <= image_size <= 512:
            raise ValueError("image_size is the maximum side and must be in [1, 512]")
        self.data_root, self.modality, self.image_size = data_root, modality, image_size
        self.transform = JointAugment(modality, training)
        manifest_root = manifest_root or data_root / "radiate_preprocessed"
        self.manifest_root = manifest_root
        annotation_key = {"camera_left": "camera_annotations", "radar_bev": "radar_annotations"}[modality]
        size_key = {"camera_left": "camera", "radar_bev": "radar"}[modality]
        self.samples: list[Sample] = []
        for sequence in sequences:
            path = manifest_root / sequence / "samples.jsonl"
            if not path.is_file():
                raise FileNotFoundError(path)
            for line_number, line in enumerate(path.read_text().splitlines(), 1):
                try:
                    row = json.loads(line)
                    annotation = row.get(annotation_key)
                    if annotation is None and modality == "camera_left":
                        continue
                    if annotation is None:
                        raise KeyError(annotation_key)
                    size = row.get("annotation_space", {}).get(size_key, [NATIVE_RADAR_SIZE] * 2)
                    self.samples.append(
                        Sample(
                            sequence,
                            str(row.get("weather", "unknown")),
                            str(row["sample_token"]),
                            row["source_files"],
                            annotation,
                            (int(size[0]), int(size[1])),
                        )
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Invalid manifest {path}:{line_number}: {exc}") from exc
        if not self.samples:
            reason = " (camera_annotations are required for camera_left)" if modality == "camera_left" else ""
            raise ValueError(f"No usable samples selected{reason}")

    def __len__(self) -> int:
        return len(self.samples)

    def _read_member(self, sample: Sample, member: str) -> bytes:
        direct = Path(member)
        if direct.is_absolute():
            if not direct.is_file():
                raise FileNotFoundError(direct)
            return direct.read_bytes()
        generated = self.manifest_root / member
        if generated.is_file():
            return generated.read_bytes()
        extracted = self.data_root / "radiate" / sample.sequence / member
        if extracted.is_file():
            return extracted.read_bytes()
        archive = self.data_root / "radiate" / f"{sample.sequence}.zip"
        if not archive.is_file():
            raise FileNotFoundError(f"Neither {extracted} nor {archive} exists")
        with zipfile.ZipFile(archive) as zf:
            for candidate in (member, f"{sample.sequence}/{member}"):
                try:
                    return zf.read(candidate)
                except KeyError:
                    pass
        raise FileNotFoundError(f"{member} not found in {archive}")

    @staticmethod
    def _decode_image(payload: bytes) -> NDArray[Any]:
        array = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if array is None:
            raise ValueError("OpenCV could not decode image")
        return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)

    def _decode_modality(self, sample: Sample) -> NDArray[Any]:
        key = {"camera_left": "zed_left", "radar_bev": "radar"}[self.modality]
        return self._decode_image(self._read_member(sample, sample.source_files[key]))

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        sample = self.samples[index]
        image_np = self._decode_modality(sample)
        original_h, original_w = image_np.shape[:2]
        scale = min(self.image_size / max(original_h, original_w), 1.0)
        resized_w = max(1, round(original_w * scale))
        resized_h = max(1, round(original_h * scale))
        if (resized_w, resized_h) != (original_w, original_h):
            image_np = cv2.resize(image_np, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        boxes, labels = [], []
        raw_boxes = sample.annotations.get("boxes", [])
        raw_labels = sample.annotations.get("labels", [])
        if len(raw_boxes) != len(raw_labels):
            raise ValueError(f"Mismatched boxes and labels for {sample.token}")
        ann_w, ann_h = sample.annotation_size
        for box, raw_label in zip(raw_boxes, raw_labels):
            if isinstance(raw_label, str):
                label = (
                    VEHICLE_NAMES.index(raw_label.lower()) + 1 if raw_label.lower() in VEHICLE_NAMES else None
                )
            else:
                label = RAW_ID_TO_TRAIN_ID.get(int(raw_label))
            if label is None or len(box) != 4:
                continue
            x1, y1, x2, y2 = map(float, box)
            scaled = [
                x1 / ann_w * original_w * scale,
                y1 / ann_h * original_h * scale,
                x2 / ann_w * original_w * scale,
                y2 / ann_h * original_h * scale,
            ]
            if scaled[2] > scaled[0] and scaled[3] > scaled[1]:
                boxes.append(scaled)
                labels.append(label)
        boxes_t = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        target = {
            "boxes": boxes_t,
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor(index, dtype=torch.int64),
            "area": ((boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])),
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }
        image = torch.from_numpy(np.ascontiguousarray(image_np)).permute(2, 0, 1).float().div_(255)
        return self.transform(image, target)


class ClearSubsampleSampler(Sampler[int]):
    """Per-epoch sampler that keeps every adverse frame and a fraction of clear ones.

    Each epoch, ``clear_fraction`` of the frames of every clear-weather sequence are
    drawn without replacement, all other frames are kept, and the result is shuffled
    and sharded across ``num_replicas`` processes. The epoch length is fixed, so the
    learning-rate schedule can be computed in advance. Call ``set_epoch`` before
    every epoch, as with ``DistributedSampler``.
    """

    def __init__(
        self,
        samples: Sequence[Sample],
        clear_fraction: float,
        num_replicas: int = 1,
        rank: int = 0,
        seed: int = 0,
    ) -> None:
        if not 0 < clear_fraction <= 1:
            raise ValueError("clear_fraction must be in (0, 1]")
        if not 0 <= rank < num_replicas:
            raise ValueError("rank must be in [0, num_replicas)")
        self.clear_fraction, self.num_replicas, self.rank, self.seed = clear_fraction, num_replicas, rank, seed
        self.epoch = 0
        self.always: list[int] = []
        self.clear_by_sequence: dict[str, list[int]] = defaultdict(list)
        for index, sample in enumerate(samples):
            if sample.weather == CLEAR_WEATHER:
                self.clear_by_sequence[sample.sequence].append(index)
            else:
                self.always.append(index)
        self.clear_counts = {
            sequence: max(1, round(len(indices) * clear_fraction))
            for sequence, indices in self.clear_by_sequence.items()
        }
        total = len(self.always) + sum(self.clear_counts.values())
        self.num_samples = math.ceil(total / num_replicas)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(self.always)
        for sequence in sorted(self.clear_by_sequence):
            indices.extend(rng.sample(self.clear_by_sequence[sequence], self.clear_counts[sequence]))
        rng.shuffle(indices)
        padding = self.num_samples * self.num_replicas - len(indices)
        indices.extend(indices[:padding])
        return iter(indices[self.rank :: self.num_replicas])

    def __len__(self) -> int:
        return self.num_samples


def detection_collate(
    batch: Sequence[tuple[Tensor, dict[str, Tensor]]],
) -> tuple[list[Tensor], list[dict[str, Tensor]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)
