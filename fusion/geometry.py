"""Project radar BEV boxes into the left camera image (paper, Eqs. 4-5).

A radar Cartesian pixel (u, v) is the ground point

    X = (u - range_cells) * range_res    lateral, right positive
    Y = (range_cells - v) * range_res    forward
    Z = -1.7                             the road under the sensor

matching ``radiate_sdk/radiate.py::__get_projected_bbox``, the function that produced
the camera targets. Each box is lifted to a cuboid with its class height and the
enclosing rectangle of the eight projected corners is the image envelope.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml
from numpy.typing import NDArray
from torch import Tensor

SDK_ROOT = Path(__file__).resolve().parent.parent / "radiate_sdk"
NATIVE_RADAR_SIZE = 1152
GROUND_HEIGHT = -1.7
# Height above the road used to build each class's cuboid, following the
# preprocessing already in this repository.
CLASS_HEIGHTS_M = (0.0, 1.5, 2.0, 2.5, 3.0)  # background, car, van, truck, bus


@dataclass(frozen=True)
class Calibration:
    intrinsic: NDArray[np.float64]
    radar_to_camera: NDArray[np.float64]
    range_cells: float
    range_resolution: float
    native_camera_size: tuple[int, int]  # width, height


@lru_cache(maxsize=1)
def load_calibration() -> Calibration:
    """Read the official SDK intrinsics and radar->left-camera extrinsics."""
    sys.path.insert(0, str(SDK_ROOT))
    from utils.calibration import Calibration as SdkCalibration

    config = yaml.safe_load((SDK_ROOT / "config/config.yaml").read_text())
    config.update(yaml.safe_load((SDK_ROOT / "config/default-calib.yaml").read_text()))
    sdk = SdkCalibration(config)
    radar = config["radar_calib"]
    width, height = config["left_cam_calib"]["res"]
    return Calibration(
        intrinsic=np.asarray(sdk.left_cam_mat, dtype=np.float64),
        radar_to_camera=np.asarray(sdk.RadarToLeft, dtype=np.float64),
        range_cells=float(radar["range_cells"]),
        range_resolution=float(radar["range_res"]),
        native_camera_size=(int(width), int(height)),
    )


def radar_pixels_to_ground(pixels: Tensor, calibration: Calibration) -> Tensor:
    """Map radar raster pixels [..., 2] to ground points [..., 3] in the radar frame."""
    lateral = (pixels[..., 0] - calibration.range_cells) * calibration.range_resolution
    forward = (calibration.range_cells - pixels[..., 1]) * calibration.range_resolution
    height = torch.full_like(lateral, GROUND_HEIGHT)
    return torch.stack((lateral, forward, height), dim=-1)


def project_radar_boxes_to_camera(
    boxes: Tensor,
    labels: Tensor,
    radar_image_size: tuple[int, int],
    camera_image_size: tuple[int, int],
    calibration: Calibration | None = None,
) -> tuple[Tensor, Tensor]:
    """Return each radar box's camera-image envelope and whether it is visible.

    `boxes` are axis-aligned radar boxes in the resized raster the detector saw.
    The returned envelopes are in the resized camera frame the camera detector
    saw, so both sides of a later comparison live in one coordinate system.
    """
    calibration = calibration or load_calibration()
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4)), torch.zeros(0, dtype=torch.bool)

    # Undo the detector's resize to reach native radar pixels.
    radar_scale = NATIVE_RADAR_SIZE / max(radar_image_size)
    native = boxes * radar_scale
    corners_2d = torch.stack(
        (
            torch.stack((native[:, 0], native[:, 1]), -1),
            torch.stack((native[:, 2], native[:, 1]), -1),
            torch.stack((native[:, 2], native[:, 3]), -1),
            torch.stack((native[:, 0], native[:, 3]), -1),
        ),
        dim=1,
    )
    ground = radar_pixels_to_ground(corners_2d, calibration)
    heights = torch.tensor(CLASS_HEIGHTS_M, dtype=ground.dtype)[labels.clamp(0, len(CLASS_HEIGHTS_M) - 1)]
    top = ground.clone()
    top[..., 2] = top[..., 2] + heights[:, None]
    cuboid = torch.cat((ground, top), dim=1)  # [N, 8, 3]

    transform = torch.as_tensor(calibration.radar_to_camera, dtype=cuboid.dtype)
    rotated = cuboid @ transform[:3, :3].T + transform[:3, 3]
    depth = rotated[..., 2]
    # A vehicle is only visible if the whole cuboid sits in front of the camera;
    # a box straddling the image plane projects to nonsense.
    in_front = depth.min(dim=1).values > 0.5

    intrinsic = torch.as_tensor(calibration.intrinsic, dtype=cuboid.dtype)
    native_width, native_height = calibration.native_camera_size
    scale = torch.tensor(
        [camera_image_size[0] / native_width, camera_image_size[1] / native_height], dtype=cuboid.dtype
    )
    safe_depth = depth.clamp_min(1e-6).unsqueeze(-1)
    pixels = (rotated / safe_depth) @ intrinsic.T
    pixels = pixels[..., :2] * scale

    envelopes = torch.stack(
        (
            pixels[..., 0].min(dim=1).values,
            pixels[..., 1].min(dim=1).values,
            pixels[..., 0].max(dim=1).values,
            pixels[..., 1].max(dim=1).values,
        ),
        dim=-1,
    )
    width, height = camera_image_size
    overlaps_image = (
        in_front
        & (envelopes[:, 2] > 0)
        & (envelopes[:, 0] < width)
        & (envelopes[:, 3] > 0)
        & (envelopes[:, 1] < height)
    )
    clipped = torch.stack(
        (
            envelopes[:, 0].clamp(0, width),
            envelopes[:, 1].clamp(0, height),
            envelopes[:, 2].clamp(0, width),
            envelopes[:, 3].clamp(0, height),
        ),
        dim=-1,
    )
    visible = overlaps_image & (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
    return clipped, visible


def radar_box_ranges(boxes: Tensor, radar_image_size: tuple[int, int], calibration: Calibration | None = None) -> Tensor:
    """Ground range in metres from the sensor to each radar box centre."""
    calibration = calibration or load_calibration()
    if boxes.numel() == 0:
        return boxes.new_zeros((0,))
    radar_scale = NATIVE_RADAR_SIZE / max(radar_image_size)
    centres = torch.stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5), -1)
    ground = radar_pixels_to_ground(centres * radar_scale, calibration)
    return torch.linalg.vector_norm(ground[:, :2], dim=-1)
