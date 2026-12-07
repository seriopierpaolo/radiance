"""Pin where a projected camera footprint sits in range.

The bottom edge of a 2-D camera box is the ground contact of the vehicle's *near
face*. Centring the class-size footprint on that point would place every footprint
half a vehicle length short in range (a -2.3 m bias on RADIATE), so the footprint
centre must be pushed away from the sensor by half the class length.
"""

from __future__ import annotations

import torch

from fusion.camera_projection import CameraToRadarProjector, ProjectionConfig

RANGE_CELLS = 576.0
RESOLUTION = 0.173611
FOCAL = 400.0
PRINCIPAL_Y = 188.0
CAMERA_HEIGHT_M = 1.7
CAR, BUS = 1, 4
CAR_LENGTH_M, BUS_LENGTH_M = 4.5, 10.5


def _projector() -> CameraToRadarProjector:
    """The ideal camera of `test_projection_axes`: 1.7 m up, looking along radar +Y."""
    intrinsic = torch.tensor([[FOCAL, 0.0, 336.0], [0.0, FOCAL, PRINCIPAL_Y], [0.0, 0.0, 1.0]])
    radar_to_camera = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    config = ProjectionConfig(
        range_cells=RANGE_CELLS, range_resolution=RESOLUTION, ground_height=-CAMERA_HEIGHT_M
    )
    return CameraToRadarProjector(intrinsic, radar_to_camera, (376, 672), config)


def _forward_m(pixel_v: torch.Tensor | float) -> float:
    """Radar-frame forward coordinate of a raster row, inverting the SDK convention."""
    return float((RANGE_CELLS - float(pixel_v)) * RESOLUTION)


def _ground_contact_m(bottom_edge_row: float) -> float:
    """Where a pinhole ray through that image row meets the ground, analytically."""
    return CAMERA_HEIGHT_M * FOCAL / (bottom_edge_row - PRINCIPAL_Y)


def _project(box_rows: tuple[float, float], label: int) -> tuple[float, float]:
    """Footprint centre and near-edge range, in metres, for one centred camera box."""
    top, bottom = box_rows
    projector = _projector()
    boxes = torch.tensor([[316.0, top, 356.0, bottom]])
    result = projector(boxes, torch.tensor([label]), torch.tensor([0.9]), (376, 672))
    centre = _forward_m(result.centers[0, 1])
    # The envelope's far row is its nearest point to the sensor, rows growing downward.
    near_edge = _forward_m(result.boxes[0, 3])
    return centre, near_edge


def test_footprint_is_centred_behind_the_ground_contact_not_on_it() -> None:
    """A car's centre sits half a car length beyond where its near face touches the road."""
    bottom = 240.0
    centre, _ = _project((200.0, bottom), CAR)
    contact = _ground_contact_m(bottom)
    assert centre > contact + 1.0, (
        f"the footprint centre ({centre:.2f} m) must lie beyond the ground contact "
        f"({contact:.2f} m); centring it on the contact point costs half a vehicle length"
    )
    assert abs(centre - (contact + CAR_LENGTH_M / 2)) < 0.5, (
        f"expected the centre at contact + {CAR_LENGTH_M / 2:.2f} m = "
        f"{contact + CAR_LENGTH_M / 2:.2f} m, got {centre:.2f} m"
    )


def test_near_edge_of_the_envelope_lands_on_the_ground_contact() -> None:
    """The observed quantity is the near face, so that is where the box should start."""
    bottom = 240.0
    _, near_edge = _project((200.0, bottom), CAR)
    contact = _ground_contact_m(bottom)
    assert abs(near_edge - contact) < 0.5, (
        f"the near edge of the footprint ({near_edge:.2f} m) should coincide with the "
        f"ground contact of the box's bottom edge ({contact:.2f} m)"
    )


def test_a_longer_class_is_pushed_further_in_range() -> None:
    """Same pixels, longer vehicle: the centre moves back by the extra half length."""
    rows = (200.0, 240.0)
    car_centre, _ = _project(rows, CAR)
    bus_centre, _ = _project(rows, BUS)
    expected = (BUS_LENGTH_M - CAR_LENGTH_M) / 2
    assert bus_centre - car_centre > 1.0, (
        "a bus seen at the same ground contact must have its centre further away than a car; "
        "if the two coincide the class length is not being applied to the centre"
    )
    assert abs((bus_centre - car_centre) - expected) < 0.5, (
        f"expected a {expected:.2f} m difference between bus and car centres, "
        f"got {bus_centre - car_centre:.2f} m"
    )
