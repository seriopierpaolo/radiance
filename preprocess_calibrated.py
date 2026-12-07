"""Generate rectified camera images and camera-plane box targets with the RADIATE SDK.

RADIATE labels exist only in the radar plane. Each radar box is lifted to a pseudo-3-D
cuboid using the class heights of the dataset authors and re-projected into the
rectified left camera image; the enclosing rectangle is the camera training target.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import sys
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray
from tqdm import tqdm

from dataset import EXCLUDED_SEQUENCES, included_sequences

VEHICLES = {"car", "van", "truck", "bus"}
# Vehicle heights in metres used to lift radar footprints to cuboids (RADIATE SDK).
CLASS_HEIGHTS_M = {"car": 1.5, "van": 2.0, "truck": 2.5, "bus": 3.0}
ID_TO_NAME = {1: "car", 2: "van", 3: "truck", 4: "bus"}
NAME_TO_ID = {value: key for key, value in ID_TO_NAME.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create SDK-calibrated RADIATE camera manifests and assets")
    parser.add_argument("--data_root", type=Path, default=Path("data"))
    parser.add_argument("--output_root", type=Path, default=Path("data/radiate_calibrated"))
    parser.add_argument("--sdk_root", type=Path, default=Path("radiate_sdk"))
    parser.add_argument("--sequences", nargs="*", help="Sequence names; default processes every manifest")
    parser.add_argument("--max_samples", type=int, help="Per-sequence limit, for a quick check")
    parser.add_argument("--max_side", type=int, default=512)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes; 0 = CPU count (default: 1)",
    )
    return parser.parse_args()


def worker_count(wanted: int) -> int:
    return max(1, min(mp.cpu_count(), wanted or mp.cpu_count()))


def selected_sequences(manifest_source: Path, requested: list[str] | None) -> list[str]:
    available = sorted(path.parent.name for path in manifest_source.glob("*/samples.jsonl"))
    if requested:
        excluded_requested = sorted(set(requested) & EXCLUDED_SEQUENCES)
        if excluded_requested:
            raise ValueError(f"Excluded duplicate sequence aliases requested: {excluded_requested}")
        return requested
    return included_sequences(available)


def load_sdk(sdk_root: Path) -> tuple[type[Any], type[Any], dict[str, Any]]:
    """Load the vendored official SDK despite its legacy absolute imports."""
    root = sdk_root.resolve()
    if not (root / "radiate.py").is_file():
        raise FileNotFoundError(f"RADIATE SDK not found at {root}")
    sys.path.insert(0, str(root))
    from radiate import Sequence
    from utils.calibration import Calibration

    config = yaml.safe_load((root / "config/config.yaml").read_text())
    calibration = yaml.safe_load((root / "config/default-calib.yaml").read_text())
    config.update(calibration)
    return Sequence, Calibration, config


# Per-worker state: created once per process by the pool initializer and
# shared across the samples that worker handles.
_WORKER: dict[str, Any] = {}


def _build_sdk_sequence(Sequence: type[Any], Calibration: type[Any], sdk_config: dict[str, Any]) -> Any:
    sdk_sequence: Any = object.__new__(Sequence)
    sdk_sequence.config = copy.deepcopy(sdk_config)
    sdk_sequence.calib = Calibration(sdk_sequence.config)
    # OpenCV 5 requires the SDK stereo translation to be an explicit column.
    sdk_sequence.calib.stereoT = sdk_sequence.calib.stereoT.reshape(3, 1)
    sdk_sequence.heights = dict(CLASS_HEIGHTS_M)
    return sdk_sequence


def _init_worker(
    sdk_root: Path,
    data_root: Path,
    output_root: Path,
    max_side: int,
    sequence_args: tuple[type[Any], type[Any], dict[str, Any]],
) -> None:
    """Initialize a pool worker: load the SDK and an ArchiveReader per sequence."""
    Sequence, Calibration, sdk_config = sequence_args
    _WORKER.update(
        {
            "sequence": _build_sdk_sequence(Sequence, Calibration, sdk_config),
            "sdk_root": sdk_root,
            "data_root": data_root,
            "output_root": output_root,
            "max_side": max_side,
            "readers": {},
        }
    )


def _get_reader(sequence: str) -> ArchiveReader:
    reader = _WORKER["readers"].get(sequence)
    if reader is None:
        reader = ArchiveReader(_WORKER["data_root"], sequence)
        _WORKER["readers"][sequence] = reader
    return reader


def process_sample(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Process one sample row in a worker process, writing its assets."""
    sequence_name, row = args
    reader = _get_reader(sequence_name)
    objects = sdk_objects(row)
    files = dict(row["source_files"])
    output_root = _WORKER["output_root"]
    sdk_sequence = _WORKER["sequence"]
    max_side = _WORKER["max_side"]
    left = decode(reader.read(files["zed_left"]))
    right = decode(reader.read(files["zed_right"]))
    left_rect, _, _ = sdk_sequence.get_rectfied(left, right)
    left_rect = resize_max(left_rect, max_side)
    relative_path = Path("assets") / sequence_name / "camera_left" / f"{row['sample_token']}.png"
    write_image(output_root / relative_path, left_rect)
    files["zed_left"] = relative_path.as_posix()
    row["camera_annotations"] = camera_annotations(sdk_sequence, objects)
    row.setdefault("annotation_space", {})["camera"] = sdk_sequence.calib.left_cam_res
    row["source_files"] = files
    return row


class ArchiveReader:
    """Read extracted sequences or ZIP members without unpacking whole archives."""

    def __init__(self, data_root: Path, sequence: str) -> None:
        self.sequence = sequence
        self.directory = data_root / "radiate" / sequence
        archive = data_root / "radiate" / f"{sequence}.zip"
        self.archive = zipfile.ZipFile(archive) if not self.directory.is_dir() and archive.is_file() else None
        if not self.directory.is_dir() and self.archive is None:
            raise FileNotFoundError(f"Missing extracted directory and archive for {sequence}")

    def read(self, member: str) -> bytes:
        path = self.directory / member
        if path.is_file():
            return path.read_bytes()
        assert self.archive is not None
        for candidate in (member, f"{self.sequence}/{member}"):
            try:
                return self.archive.read(candidate)
            except KeyError:
                pass
        raise FileNotFoundError(f"{member} not found for {self.sequence}")

    def close(self) -> None:
        if self.archive is not None:
            self.archive.close()


def decode(payload: bytes) -> NDArray[Any]:
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("OpenCV failed to decode a sensor image")
    return image


def resize_max(image: NDArray[Any], max_side: int) -> NDArray[Any]:
    scale = min(max_side / max(image.shape[:2]), 1.0)
    if scale == 1.0:
        return image
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def sdk_objects(row: dict[str, Any]) -> list[dict[str, Any]]:
    annotations = row["radar_annotations"]
    objects = []
    for index, (box, label) in enumerate(zip(annotations.get("boxes", []), annotations.get("labels", []))):
        name = label.lower() if isinstance(label, str) else ID_TO_NAME.get(int(label))
        if name not in VEHICLES:
            continue
        rotated = annotations.get("rotated", [])
        if index < len(rotated):
            x, y, width, height, angle = map(float, rotated[index])
        else:
            x1, y1, x2, y2 = map(float, box)
            x, y, width, height, angle = x1, y1, x2 - x1, y2 - y1, 0.0
        objects.append(
            {"id": index, "class_name": name, "bbox": {"position": [x, y, width, height], "rotation": angle}}
        )
    return objects


def camera_annotations(sequence: Any, objects: list[dict[str, Any]]) -> dict[str, list[Any]]:
    projected = sequence.project_bboxes_to_camera(
        objects, sequence.calib.left_cam_mat, sequence.calib.RadarToLeft
    )
    boxes, labels = [], []
    width, height = map(int, sequence.calib.left_cam_res)
    for obj in projected:
        points = np.asarray(obj["bbox_3d"], dtype=np.float32)
        if points.size == 0 or not np.isfinite(points).all():
            continue
        x1, y1 = np.maximum(points.min(axis=0), [0, 0])
        x2, y2 = np.minimum(points.max(axis=0), [width - 1, height - 1])
        if x2 > x1 and y2 > y1:
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            labels.append(NAME_TO_ID[obj["class_name"]])
    return {"boxes": boxes, "labels": labels}


def write_image(path: Path, image: NDArray[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 6]):
        raise OSError(f"Failed to write {path}")


def process_sequence(
    sequence_name: str,
    rows: list[dict[str, Any]],
    pool: mp.Pool | None,
    workers: int,
) -> list[dict[str, Any]]:
    """Dispatch a sequence's samples to the pool; rows are written to per-sequence manifest."""
    if pool is not None:
        return list(
            pool.imap(
                process_sample,
                ((sequence_name, row) for row in rows),
                chunksize=max(1, len(rows) // (workers * 4)),
            )
        )
    return [process_sample((sequence_name, row)) for row in rows]


def main() -> None:
    args = parse_args()
    if not 1 <= args.max_side <= 512:
        raise ValueError("max_side must be in [1, 512]")
    workers = worker_count(args.workers)
    Sequence, Calibration, sdk_config = load_sdk(args.sdk_root)
    manifest_source = args.data_root / "radiate_preprocessed"
    sequences = selected_sequences(manifest_source, args.sequences)
    if not sequences:
        raise FileNotFoundError(f"No manifests found under {manifest_source}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    sequence_args = (Sequence, Calibration, sdk_config)
    init_args = (
        args.sdk_root,
        args.data_root,
        args.output_root,
        args.max_side,
        sequence_args,
    )
    sequence_bar = tqdm(sequences, desc="sequences")
    pool: mp.Pool | None = None
    try:
        if workers > 1:
            pool = mp.Pool(processes=workers, initializer=_init_worker, initargs=init_args)
        else:
            _init_worker(*init_args)
        for sequence_name in sequence_bar:
            source = manifest_source / sequence_name / "samples.jsonl"
            if not source.is_file():
                raise FileNotFoundError(source)
            rows = [json.loads(line) for line in source.read_text().splitlines()]
            if args.max_samples is not None:
                rows = rows[: args.max_samples]
            output_rows = process_sequence(sequence_name, rows, pool, workers)
            target = args.output_root / sequence_name / "samples.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in output_rows))
            summary_path = manifest_source / sequence_name / "summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
            summary["written"] = len(output_rows)
            summary["calibrated_with"] = "radiate_sdk"
            (target.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
