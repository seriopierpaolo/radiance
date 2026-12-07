"""Flat-road inverse projection of camera detections into native radar BEV (Eq. 7).

The bottom edge of a 2-D camera box supplies ground-contact rays. It does not
determine object yaw or longitudinal extent, so those quantities are represented
with class-size priors and an uncertainty covariance rather than an exact box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ProjectionConfig:
    """Geometry and uncertainty assumptions for RADIATE Cartesian radar."""

    radar_size: tuple[int, int] = (1152, 1152)  # height, width
    range_cells: float = 576.0
    range_resolution: float = 0.173611
    ground_height: float = -1.7
    min_depth: float = 1.0
    max_depth: float = 100.0
    depth_uncertainty_per_meter: float = 0.04
    minimum_uncertainty_m: float = 0.5

    def __post_init__(self) -> None:
        if min(self.radar_size) < 1:
            raise ValueError("radar_size must be positive")
        if self.range_cells <= 0 or self.range_resolution <= 0:
            raise ValueError("range_cells and range_resolution must be positive")
        if not 0 <= self.min_depth < self.max_depth:
            raise ValueError("depth range is invalid")
        if self.depth_uncertainty_per_meter < 0 or self.minimum_uncertainty_m <= 0:
            raise ValueError("uncertainty parameters must be positive")


@dataclass
class ProjectedProposals:
    """Camera detections expressed in a requested radar raster coordinate frame."""

    centers: Tensor  # [N, 2], radar (u, v) of the footprint centre, not its ground contact
    corners: Tensor  # [N, 4, 2], oriented prior footprint
    boxes: Tensor  # [N, 4], axis-aligned envelope for evaluation/fusion
    covariances: Tensor  # [N, 2, 2], uncertainty in radar pixels
    scores: Tensor
    labels: Tensor
    depths: Tensor
    valid: Tensor
    # Where the box's bottom edge meets the road: the vehicle's near face, and the
    # only position the camera actually observes. `centers` is that point pushed
    # back by half a class length, which is where the vehicle centre is.
    ground_contacts: Tensor  # [N, 2], radar (u, v)

    def valid_only(self) -> ProjectedProposals:
        """Drop rays outside the calibrated forward radar field."""
        keep = self.valid
        return ProjectedProposals(
            self.centers[keep],
            self.corners[keep],
            self.boxes[keep],
            self.covariances[keep],
            self.scores[keep],
            self.labels[keep],
            self.depths[keep],
            self.valid[keep],
            self.ground_contacts[keep],
        )


class CameraToRadarProjector(nn.Module):
    """Project camera boxes to radar BEV using differentiable ray-plane geometry."""

    def __init__(
        self,
        camera_intrinsic: Tensor,
        radar_to_camera: Tensor,
        camera_size: tuple[int, int],
        config: ProjectionConfig | None = None,
        class_lengths_m: tuple[float, ...] = (0.0, 4.5, 5.2, 8.0, 10.5),
        class_widths_m: tuple[float, ...] = (0.0, 1.8, 2.0, 2.5, 2.6),
    ) -> None:
        super().__init__()
        if camera_intrinsic.shape != (3, 3) or radar_to_camera.shape != (4, 4):
            raise ValueError("Expected a 3x3 intrinsic and 4x4 radar_to_camera transform")
        if min(camera_size) < 1:
            raise ValueError("camera_size must be positive")
        if len(class_lengths_m) != len(class_widths_m) or len(class_lengths_m) < 2:
            raise ValueError("Class dimension priors must have equal lengths and include background")
        self.config = config or ProjectionConfig()
        self.camera_size = camera_size  # height, width at which K was calibrated
        self.register_buffer("camera_intrinsic", camera_intrinsic.detach().float().clone())
        self.register_buffer("camera_to_radar", torch.linalg.inv(radar_to_camera.detach().float()))
        self.register_buffer("class_lengths_m", torch.tensor(class_lengths_m, dtype=torch.float32))
        self.register_buffer("class_widths_m", torch.tensor(class_widths_m, dtype=torch.float32))

    def _scaled_intrinsic(self, image_size: tuple[int, int], reference: Tensor) -> Tensor:
        image_h, image_w = image_size
        native_h, native_w = self.camera_size
        scale = reference.new_tensor(
            [[image_w / native_w, 1.0, image_w / native_w],
             [1.0, image_h / native_h, image_h / native_h],
             [1.0, 1.0, 1.0]]
        )
        return cast(Tensor, self.camera_intrinsic.to(reference) * scale)

    def _ground_intersections(self, pixels: Tensor, intrinsic: Tensor) -> tuple[Tensor, Tensor]:
        ones = torch.ones((*pixels.shape[:-1], 1), device=pixels.device, dtype=pixels.dtype)
        rays_camera = torch.matmul(torch.cat((pixels, ones), -1), torch.linalg.inv(intrinsic).T)
        transform = self.camera_to_radar.to(pixels)
        rays_radar = torch.matmul(rays_camera, transform[:3, :3].T)
        origin = transform[:3, 3]
        denominator = rays_radar[..., 2]
        safe_denominator = torch.where(denominator.abs() > 1e-7, denominator, denominator.new_tensor(1e-7))
        distance = (self.config.ground_height - origin[2]) / safe_denominator
        points = origin + distance.unsqueeze(-1) * rays_radar
        valid = (denominator.abs() > 1e-7) & (distance > 0)
        return points, valid

    def forward(
        self,
        boxes: Tensor,
        labels: Tensor,
        scores: Tensor,
        camera_image_size: tuple[int, int],
        radar_image_size: tuple[int, int] | None = None,
    ) -> ProjectedProposals:
        """Return footprints and uncertainty for post-transform camera boxes."""
        if boxes.ndim != 2 or boxes.shape[-1] != 4:
            raise ValueError("boxes must have shape [N, 4]")
        if labels.shape != boxes.shape[:1] or scores.shape != boxes.shape[:1]:
            raise ValueError("labels and scores must have one value per box")
        if labels.numel() and (labels.min() < 1 or labels.max() >= len(self.class_lengths_m)):
            raise ValueError("labels are outside the configured class dimension priors")
        intrinsic = self._scaled_intrinsic(camera_image_size, boxes)
        left = boxes[:, [0, 3]]
        center = torch.stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, boxes[:, 3]), -1)
        right = boxes[:, [2, 3]]
        ground_points, ray_valid = self._ground_intersections(torch.stack((left, center, right), 1), intrinsic)

        resolution = self.config.range_resolution
        # RADIATE's SDK reads a Cartesian radar pixel (u, v) as the ground point
        # X = (u - range_cells) * res  (lateral, right positive) and
        # Y = (range_cells - v) * res  (forward), so u comes from X and v from Y
        # (radiate_sdk/radiate.py::__get_projected_bbox). See tests/test_projection_axes.py.
        radar_pixels = torch.stack(
            (
                self.config.range_cells + ground_points[..., 0] / resolution,
                self.config.range_cells - ground_points[..., 1] / resolution,
            ),
            -1,
        )
        ground_contact = radar_pixels[:, 1]
        lateral = radar_pixels[:, 2] - radar_pixels[:, 0]
        lateral_norm = torch.linalg.vector_norm(lateral, dim=-1, keepdim=True).clamp_min(1e-6)
        lateral_direction = lateral / lateral_norm
        longitudinal_direction = torch.stack((-lateral_direction[:, 1], lateral_direction[:, 0]), -1)
        # That perpendicular has an arbitrary sign; orient it away from the sensor,
        # which sits at the centre cell of the Cartesian raster.
        sensor = boxes.new_tensor([self.config.range_cells, self.config.range_cells])
        outward = ((ground_contact - sensor) * longitudinal_direction).sum(-1, keepdim=True)
        longitudinal_direction = torch.where(outward < 0, -longitudinal_direction, longitudinal_direction)

        lengths = self.class_lengths_m.to(boxes)[labels] / resolution
        prior_widths = self.class_widths_m.to(boxes)[labels] / resolution
        observed_widths = lateral_norm.squeeze(-1)
        widths = torch.maximum(prior_widths, observed_widths)
        half_long = longitudinal_direction * (lengths * 0.5).unsqueeze(-1)
        half_lat = lateral_direction * (widths * 0.5).unsqueeze(-1)
        # The bottom edge of a camera box is the ground contact of the vehicle's *near*
        # face, so the footprint centre is pushed away from the sensor by half the class
        # length, which removes a -2.3 m range bias. See tests/test_projection_range_bias.py.
        centers = ground_contact + half_long
        corners = torch.stack(
            (
                centers - half_long - half_lat,
                centers - half_long + half_lat,
                centers + half_long + half_lat,
                centers + half_long - half_lat,
            ),
            1,
        )
        boxes_radar = torch.cat((corners.amin(1), corners.amax(1)), -1)

        depths = torch.linalg.vector_norm(ground_points[:, 1, :2], dim=-1)
        longitudinal_sigma_m = (
            self.config.minimum_uncertainty_m + self.config.depth_uncertainty_per_meter * depths
        )
        sigma_long = longitudinal_sigma_m / resolution + lengths / 4.71
        sigma_lat = torch.maximum(widths / 2.355, widths.new_full(widths.shape, 1.0))
        long_outer = longitudinal_direction.unsqueeze(-1) * longitudinal_direction.unsqueeze(-2)
        lat_outer = lateral_direction.unsqueeze(-1) * lateral_direction.unsqueeze(-2)
        covariances = sigma_long.square()[:, None, None] * long_outer
        covariances = covariances + sigma_lat.square()[:, None, None] * lat_outer

        native_h, native_w = self.config.radar_size
        output_h, output_w = radar_image_size or self.config.radar_size
        scale = boxes.new_tensor([output_w / native_w, output_h / native_h])
        centers = centers * scale
        scaled_contacts = ground_contact * scale
        corners = corners * scale
        boxes_radar = boxes_radar * torch.cat((scale, scale))
        covariances = covariances * scale[:, None] * scale[None, :]

        native_centers = ground_contact
        valid = ray_valid.all(1)
        valid &= torch.isfinite(native_centers).all(1)
        valid &= depths.ge(self.config.min_depth) & depths.le(self.config.max_depth)
        valid &= native_centers[:, 0].ge(0) & native_centers[:, 0].lt(native_w)
        valid &= native_centers[:, 1].ge(0) & native_centers[:, 1].lt(native_h)
        return ProjectedProposals(
            centers, corners, boxes_radar, covariances, scores, labels, depths, valid,
            scaled_contacts,
        )
