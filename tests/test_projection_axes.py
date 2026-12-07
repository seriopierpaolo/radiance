"""Pin the camera-to-radar projection to the RADIATE SDK's axis convention.

The SDK defines a Cartesian radar pixel (u, v) as the ground point
X = (u - range_cells) * res (lateral) and Y = (range_cells - v) * res (forward), and
the camera pseudo-labels in the manifests were generated with it. A projector that
assigns those two axes the other way round mirrors every proposal across the
diagonal, which is easy to do and hard to notice, so it is pinned here.
"""

from __future__ import annotations

import torch

from fusion.camera_projection import CameraToRadarProjector, ProjectionConfig

RANGE_CELLS = 576.0
RESOLUTION = 0.173611


def _projector() -> CameraToRadarProjector:
    """An axis-aligned camera one metre above the ground looking along radar +Y."""
    intrinsic = torch.tensor([[400.0, 0.0, 336.0], [0.0, 400.0, 188.0], [0.0, 0.0, 1.0]])
    # Camera axes (x right, y down, z forward) expressed in the radar frame
    # (X lateral, Y forward, Z up): camera x = radar X, camera y = -radar Z, camera z = radar Y.
    radar_to_camera = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    config = ProjectionConfig(range_cells=RANGE_CELLS, range_resolution=RESOLUTION, ground_height=-1.7)
    return CameraToRadarProjector(intrinsic, radar_to_camera, (376, 672), config)


def _ground_of(centre: torch.Tensor) -> tuple[float, float]:
    """Invert the SDK's pixel convention: X from u, Y from v."""
    lateral = float((centre[0] - RANGE_CELLS) * RESOLUTION)
    forward = float((RANGE_CELLS - centre[1]) * RESOLUTION)
    return lateral, forward


def test_object_straight_ahead_lands_on_the_forward_axis() -> None:
    """A box centred horizontally must project to zero lateral offset, not zero range."""
    projector = _projector()
    boxes = torch.tensor([[316.0, 200.0, 356.0, 240.0]])  # centred on cx = 336
    result = projector(boxes, torch.tensor([1]), torch.tensor([0.9]), (376, 672))
    lateral, forward = _ground_of(result.centers[0])
    assert abs(lateral) < 0.5, f"a centred box must have no lateral offset, got {lateral:.2f} m"
    assert forward > 2.0, f"a centred box must be ahead of the sensor, got {forward:.2f} m"


def test_object_to_the_right_moves_laterally_not_in_range() -> None:
    """Shifting a box right must increase lateral offset while range stays similar."""
    projector = _projector()
    centred = torch.tensor([[316.0, 200.0, 356.0, 240.0]])
    shifted = centred + torch.tensor([120.0, 0.0, 120.0, 0.0])
    labels, scores = torch.tensor([1]), torch.tensor([0.9])
    lateral_a, forward_a = _ground_of(projector(centred, labels, scores, (376, 672)).centers[0])
    lateral_b, forward_b = _ground_of(projector(shifted, labels, scores, (376, 672)).centers[0])
    assert lateral_b > lateral_a + 1.0, "moving the box right must increase the lateral coordinate"
    assert abs(forward_b - forward_a) < abs(lateral_b - lateral_a), (
        "moving the box sideways must change lateral offset more than range; "
        "if range moves instead, the X and Y axes are transposed"
    )


def test_lower_in_the_image_is_nearer() -> None:
    """The bottom edge is the ground contact: lower in frame means closer to the sensor."""
    projector = _projector()
    labels, scores = torch.tensor([1]), torch.tensor([0.9])
    high = torch.tensor([[316.0, 180.0, 356.0, 210.0]])
    low = torch.tensor([[316.0, 260.0, 356.0, 300.0]])
    _, forward_high = _ground_of(projector(high, labels, scores, (376, 672)).centers[0])
    _, forward_low = _ground_of(projector(low, labels, scores, (376, 672)).centers[0])
    assert forward_low < forward_high, "a box lower in the image must be nearer"
