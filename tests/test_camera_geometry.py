"""Pin what the camera-geometry block promises the head.

The block must be zero when the camera sees nothing, match the right detection when it
does, and report the disagreement in the units its names claim.
"""

from __future__ import annotations

import torch

from fusion.camera_geometry import (
    CAMERA_GEOMETRY_FEATURE_NAMES,
    MATCH_GATE_M,
    NUM_CAMERA_GEOMETRY_FEATURES,
    camera_geometry_features,
)
from fusion.geometry import load_calibration
from fusion.protocol import Frame

COLUMN = {name: index for index, name in enumerate(CAMERA_GEOMETRY_FEATURE_NAMES)}
RADAR_SIZE = (512, 512)
CAMERA_SIZE = (512, 286)


def _camera_frame(boxes: list[list[float]], labels: list[int], scores: list[float]) -> Frame:
    return Frame(
        token="t",
        sequence="s",
        weather="clear",
        image_size=CAMERA_SIZE,
        pred_boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        pred_scores=torch.tensor(scores, dtype=torch.float32).reshape(-1),
        pred_labels=torch.tensor(labels, dtype=torch.int64).reshape(-1),
        gt_boxes=torch.zeros((0, 4)),
        gt_labels=torch.zeros(0, dtype=torch.int64),
    )


def _radar_box_at(centre_u: float, centre_v: float, side: float = 12.0) -> torch.Tensor:
    half = side / 2
    return torch.tensor([[centre_u - half, centre_v - half, centre_u + half, centre_v + half]])


def test_no_camera_means_silence_not_disagreement() -> None:
    """About half of radar detections fall outside the camera's field of view."""
    boxes = _radar_box_at(300.0, 200.0)
    features = camera_geometry_features(boxes, torch.tensor([1]), RADAR_SIZE, None)
    assert features.shape == (1, NUM_CAMERA_GEOMETRY_FEATURES)
    assert not features.any(), "an absent camera must read as all-zero, never as a disagreement"
    assert features[0, COLUMN["cam_geom_available"]] == 0.0


def test_an_empty_camera_frame_is_also_silence() -> None:
    features = camera_geometry_features(
        _radar_box_at(300.0, 200.0), torch.tensor([1]), RADAR_SIZE, _camera_frame([], [], [])
    )
    assert not features.any()


def test_a_low_scoring_camera_detection_is_ignored() -> None:
    """Below the evidence threshold the camera has no geometric opinion worth reading."""
    camera = _camera_frame([[240.0, 140.0, 280.0, 180.0]], [1], [0.01])
    features = camera_geometry_features(
        _radar_box_at(256.0, 200.0), torch.tensor([1]), RADAR_SIZE, camera
    )
    assert features[0, COLUMN["cam_geom_available"]] == 0.0


def test_a_distant_camera_footprint_does_not_count_as_a_match() -> None:
    """Beyond the gate the pairing is a different vehicle, and the head must see nothing."""
    camera = _camera_frame([[240.0, 140.0, 280.0, 180.0]], [1], [0.9])
    far = _radar_box_at(60.0, 60.0)  # a corner of the raster, tens of metres away
    features = camera_geometry_features(far, torch.tensor([1]), RADAR_SIZE, camera)
    assert features[0, COLUMN["cam_geom_available"]] == 0.0
    assert features[0, COLUMN["cam_geom_candidates_within_gate"]] == 0.0


def test_a_matched_detection_reports_its_offset_and_score() -> None:
    """When the camera does see the vehicle, every field is filled consistently."""
    calibration = load_calibration()
    camera = _camera_frame([[240.0, 120.0, 285.0, 185.0]], [1], [0.77])
    # Find the radar cell the camera detection projects to, then place a radar box on it.
    from fusion.camera_geometry import camera_footprints

    footprints = camera_footprints(camera, RADAR_SIZE, calibration)
    assert len(footprints) == 1, "the fixture camera box must project inside the raster"
    centre_u = float((footprints.boxes[0, 0] + footprints.boxes[0, 2]) / 2)
    centre_v = float((footprints.boxes[0, 1] + footprints.boxes[0, 3]) / 2)

    boxes = _radar_box_at(centre_u, centre_v)
    features = camera_geometry_features(boxes, torch.tensor([1]), RADAR_SIZE, camera, calibration)
    row = features[0]
    assert row[COLUMN["cam_geom_available"]] == 1.0
    assert row[COLUMN["cam_geom_match_score"]] == torch.tensor(0.77)
    assert abs(float(row[COLUMN["cam_geom_delta_u_px"]])) < 1e-3
    assert abs(float(row[COLUMN["cam_geom_delta_v_px"]])) < 1e-3
    assert abs(float(row[COLUMN["cam_geom_delta_range_m"]])) < 0.1
    assert abs(float(row[COLUMN["cam_geom_delta_azimuth_deg"]])) < 0.5
    assert row[COLUMN["cam_geom_iou"]] > 0.0
    assert row[COLUMN["cam_geom_width_ratio"]] > 0.0


def test_a_different_class_is_not_matched() -> None:
    """A camera detection of another class is not evidence about this vehicle's position."""
    calibration = load_calibration()
    camera = _camera_frame([[240.0, 120.0, 285.0, 185.0]], [1], [0.9])
    from fusion.camera_geometry import camera_footprints

    footprints = camera_footprints(camera, RADAR_SIZE, calibration)
    centre_u = float((footprints.boxes[0, 0] + footprints.boxes[0, 2]) / 2)
    centre_v = float((footprints.boxes[0, 1] + footprints.boxes[0, 3]) / 2)
    same = camera_geometry_features(
        _radar_box_at(centre_u, centre_v), torch.tensor([1]), RADAR_SIZE, camera, calibration
    )
    other = camera_geometry_features(
        _radar_box_at(centre_u, centre_v), torch.tensor([3]), RADAR_SIZE, camera, calibration
    )
    assert same[0, COLUMN["cam_geom_available"]] == 1.0
    assert other[0, COLUMN["cam_geom_available"]] == 0.0
    # The class-agnostic overlap still reports it, which is what that column is for.
    assert other[0, COLUMN["cam_geom_iou_any_class"]] > 0.0


def test_the_gate_is_stated_in_metres() -> None:
    """The gate is expressed in metres, not pixels."""
    assert 3.0 <= MATCH_GATE_M <= 10.0
