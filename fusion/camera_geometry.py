"""Camera geometry block: where the camera places each vehicle on the road.

Camera detections scoring at least ``MIN_CAMERA_SCORE`` are lifted onto the road plane
(paper, Eq. 7) through the left, centre and right points of their lower edge; the
footprint centre is shifted away from the sensor by half the class length. Each radar
candidate is then compared with the nearest same-class footprint within
``MATCH_GATE_M`` metres. The features do not propose boxes: they describe where the
camera puts the vehicle relative to the radar box.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torchvision.ops import box_iou

from fusion.camera_projection import CameraToRadarProjector, ProjectionConfig
from fusion.geometry import NATIVE_RADAR_SIZE, Calibration, load_calibration
from fusion.protocol import Frame

CAMERA_GEOMETRY_FEATURE_NAMES = (
    "cam_geom_available",
    "cam_geom_iou",
    "cam_geom_iou_any_class",
    "cam_geom_delta_u_px",
    "cam_geom_delta_v_px",
    "cam_geom_delta_range_m",
    "cam_geom_delta_azimuth_deg",
    "cam_geom_match_score",
    "cam_geom_width_ratio",
    "cam_geom_height_ratio",
    "cam_geom_candidates_within_gate",
)
NUM_CAMERA_GEOMETRY_FEATURES = len(CAMERA_GEOMETRY_FEATURE_NAMES)

# Minimum score of a camera detection used for the camera geometry block.
MIN_CAMERA_SCORE = 0.2
# Maximum distance (m) between a radar box and a same-class camera footprint for them
# to be matched; beyond it the block reports no camera geometry.
MATCH_GATE_M = 6.0


@dataclass(frozen=True)
class CameraFootprints:
    """Camera detections expressed as boxes in the radar raster the detector saw."""

    boxes: Tensor  # [M, 4]
    labels: Tensor  # [M]
    scores: Tensor  # [M]

    def __len__(self) -> int:
        return len(self.boxes)


def _projector(calibration: Calibration) -> CameraToRadarProjector:
    width, height = calibration.native_camera_size
    config = ProjectionConfig(
        radar_size=(NATIVE_RADAR_SIZE, NATIVE_RADAR_SIZE),
        range_cells=calibration.range_cells,
        range_resolution=calibration.range_resolution,
    )
    return CameraToRadarProjector(
        torch.as_tensor(calibration.intrinsic, dtype=torch.float32),
        torch.as_tensor(calibration.radar_to_camera, dtype=torch.float32),
        (height, width),
        config,
    )


def camera_footprints(
    camera: Frame | None,
    radar_image_size: tuple[int, int],
    calibration: Calibration | None = None,
    min_score: float = MIN_CAMERA_SCORE,
) -> CameraFootprints:
    """Lift this frame's camera detections onto the road plane, in radar raster pixels."""
    empty = CameraFootprints(torch.zeros((0, 4)), torch.zeros(0, dtype=torch.int64), torch.zeros(0))
    if camera is None or not len(camera.pred_boxes):
        return empty
    calibration = calibration or load_calibration()
    keep = (camera.pred_scores >= min_score) & (camera.pred_labels >= 1) & (camera.pred_labels <= 4)
    if not bool(keep.any()):
        return empty
    boxes = camera.pred_boxes[keep].to(torch.float32)
    labels = camera.pred_labels[keep]
    scores = camera.pred_scores[keep].to(torch.float32)

    width, height = camera.image_size
    projected = _projector(calibration)(
        boxes, labels, scores, (height, width), (max(radar_image_size), max(radar_image_size))
    )
    valid = projected.valid
    if not bool(valid.any()):
        return empty
    return CameraFootprints(projected.boxes[valid].detach(), labels[valid], scores[valid])


def camera_geometry_features(
    boxes: Tensor,
    labels: Tensor,
    radar_image_size: tuple[int, int],
    camera: Frame | None,
    calibration: Calibration | None = None,
) -> Tensor:
    """For each radar detection, where the camera thinks that vehicle actually is."""
    count = len(boxes)
    if count == 0:
        return boxes.new_zeros((0, NUM_CAMERA_GEOMETRY_FEATURES))
    calibration = calibration or load_calibration()
    footprints = camera_footprints(camera, radar_image_size, calibration)
    zeros = boxes.new_zeros(count)
    features = {name: zeros.clone() for name in CAMERA_GEOMETRY_FEATURE_NAMES}
    if not len(footprints):
        return torch.stack([features[name] for name in CAMERA_GEOMETRY_FEATURE_NAMES], dim=-1)

    metres_per_pixel = calibration.range_resolution * NATIVE_RADAR_SIZE / max(radar_image_size)
    sensor = max(radar_image_size) / 2.0

    def centres(items: Tensor) -> tuple[Tensor, Tensor]:
        return (items[:, 0] + items[:, 2]) * 0.5, (items[:, 1] + items[:, 3]) * 0.5

    radar_u, radar_v = centres(boxes)
    camera_u, camera_v = centres(footprints.boxes)
    # Ground frame: u carries the lateral coordinate, v the forward one, inverted.
    radar_x = (radar_u - sensor) * metres_per_pixel
    radar_y = (sensor - radar_v) * metres_per_pixel
    camera_x = (camera_u - sensor) * metres_per_pixel
    camera_y = (sensor - camera_v) * metres_per_pixel

    distance = torch.sqrt((radar_x[:, None] - camera_x[None, :]) ** 2 + (radar_y[:, None] - camera_y[None, :]) ** 2)
    same_class = labels[:, None] == footprints.labels[None, :]
    gated = torch.where(same_class & (distance <= MATCH_GATE_M), distance, torch.full_like(distance, 1e9))
    best_distance, match = gated.min(dim=1)
    available = best_distance < 1e8

    overlaps = box_iou(boxes, footprints.boxes)
    features["cam_geom_iou_any_class"] = overlaps.max(dim=1).values
    features["cam_geom_candidates_within_gate"] = (
        (same_class & (distance <= MATCH_GATE_M)).sum(dim=1).to(boxes.dtype)
    )
    if not bool(available.any()):
        return torch.stack([features[name] for name in CAMERA_GEOMETRY_FEATURE_NAMES], dim=-1)

    rows = torch.nonzero(available, as_tuple=False).squeeze(-1)
    picked = match[rows]
    features["cam_geom_available"][rows] = 1.0
    features["cam_geom_iou"][rows] = overlaps[rows, picked]
    features["cam_geom_match_score"][rows] = footprints.scores[picked]
    features["cam_geom_delta_u_px"][rows] = camera_u[picked] - radar_u[rows]
    features["cam_geom_delta_v_px"][rows] = camera_v[picked] - radar_v[rows]

    radar_range = torch.sqrt(radar_x[rows] ** 2 + radar_y[rows] ** 2).clamp_min(1e-3)
    camera_range = torch.sqrt(camera_x[picked] ** 2 + camera_y[picked] ** 2).clamp_min(1e-3)
    features["cam_geom_delta_range_m"][rows] = (camera_range - radar_range) * 1.0
    radar_azimuth = torch.atan2(radar_x[rows], radar_y[rows])
    camera_azimuth = torch.atan2(camera_x[picked], camera_y[picked])
    features["cam_geom_delta_azimuth_deg"][rows] = torch.rad2deg(camera_azimuth - radar_azimuth)

    radar_w = (boxes[rows, 2] - boxes[rows, 0]).clamp_min(1e-3)
    radar_h = (boxes[rows, 3] - boxes[rows, 1]).clamp_min(1e-3)
    features["cam_geom_width_ratio"][rows] = (
        footprints.boxes[picked, 2] - footprints.boxes[picked, 0]
    ) / radar_w
    features["cam_geom_height_ratio"][rows] = (
        footprints.boxes[picked, 3] - footprints.boxes[picked, 1]
    ) / radar_h
    return torch.stack([features[name] for name in CAMERA_GEOMETRY_FEATURE_NAMES], dim=-1)
