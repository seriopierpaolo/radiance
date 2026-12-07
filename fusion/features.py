"""Radar geometry and projected-camera-detection blocks (paper, Table I).

Camera evidence is gathered in the image, by projecting each radar box forward through
the calibration. About half of the radar candidates fall outside the camera field of
view; there the camera columns are zero and a visibility flag records it, so missing
camera coverage is not confused with negative camera evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torchvision.ops import box_iou

from fusion.geometry import (
    NATIVE_RADAR_SIZE,
    Calibration,
    load_calibration,
    project_radar_boxes_to_camera,
    radar_box_ranges,
    radar_pixels_to_ground,
)
from fusion.protocol import Frame

RADAR_FEATURE_NAMES = (
    "score",
    "score_logit",
    "rank_fraction",
    "score_margin_to_top",
    "box_width_m",
    "box_height_m",
    "box_area_m2",
    "box_aspect",
    "ground_range_m",
    "abs_sin_azimuth",
    "cos_azimuth",
    "detections_in_frame",
    "neighbours_within_10m",
    "max_iou_with_other_detection",
    "class_car",
    "class_van",
    "class_truck",
    "class_bus",
)
CAMERA_FEATURE_NAMES = (
    "camera_visible",
    "envelope_area_fraction",
    "best_iou_same_class",
    "best_score_same_class",
    "best_iou_any_class",
    "best_score_any_class",
    "best_any_class_agrees",
    "iou_weighted_camera_score",
    "overlapping_camera_detections",
    "camera_detections_in_frame",
    # Whether the camera is working at all on this frame, which is not the same
    # question as whether this particular box falls inside its field of view. At
    # night and in fog the camera detector still fires, just not on anything real,
    # and the head needs a way to discount it that does not require a weather label.
    "camera_confident_detections",
    "camera_top5_mean_score",
    "camera_max_score",
)
FEATURE_NAMES = RADAR_FEATURE_NAMES + CAMERA_FEATURE_NAMES
NUM_RADAR_FEATURES = len(RADAR_FEATURE_NAMES)
NUM_FEATURES = len(FEATURE_NAMES)

# Camera detections below this score carry essentially no information and would
# otherwise dominate the overlap counts in cluttered frames.
CAMERA_EVIDENCE_MIN_SCORE = 0.05
NEIGHBOUR_RADIUS_M = 10.0
CAMERA_MATCH_MIN_IOU = 0.1


@dataclass
class FrameFeatures:
    """Per-detection features and labels for one synchronized sample."""

    features: Tensor  # [N, NUM_FEATURES]
    is_true_positive: Tensor  # [N]
    boxes: Tensor
    scores: Tensor
    labels: Tensor
    ground_truth_boxes: Tensor
    ground_truth_labels: Tensor
    weather: str
    sequence: str
    token: str


def _logit(values: Tensor, eps: float = 1e-6) -> Tensor:
    clamped = values.clamp(eps, 1.0 - eps)
    return torch.log(clamped) - torch.log1p(-clamped)


def radar_features(
    boxes: Tensor,
    scores: Tensor,
    labels: Tensor,
    image_size: tuple[int, int],
    calibration: Calibration,
) -> Tensor:
    """Describe each radar detection using only radar-side evidence."""
    count = len(boxes)
    if count == 0:
        return boxes.new_zeros((0, NUM_RADAR_FEATURES))

    native_scale = NATIVE_RADAR_SIZE / max(image_size)
    metres_per_pixel = calibration.range_resolution * native_scale
    widths = (boxes[:, 2] - boxes[:, 0]) * metres_per_pixel
    heights = (boxes[:, 3] - boxes[:, 1]) * metres_per_pixel
    ranges = radar_box_ranges(boxes, image_size, calibration)
    centres = torch.stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5), -1)
    ground = radar_pixels_to_ground(centres * native_scale, calibration)

    safe_range = ranges.clamp_min(1e-3)
    # Azimuth measured from straight ahead: the camera only ever sees small angles,
    # so this is also the feature that tells the model when camera support is possible.
    cos_azimuth = ground[:, 1] / safe_range
    abs_sin_azimuth = (ground[:, 0] / safe_range).abs()

    neighbours = ((torch.cdist(ground[:, :2], ground[:, :2]) < NEIGHBOUR_RADIUS_M).sum(dim=1) - 1).to(boxes.dtype)
    if count > 1:
        overlaps = box_iou(boxes, boxes)
        overlaps.fill_diagonal_(0.0)
        max_overlap = overlaps.max(dim=1).values
    else:
        max_overlap = boxes.new_zeros(count)

    one_hot = torch.zeros((count, 4), dtype=boxes.dtype)
    valid = (labels >= 1) & (labels <= 4)
    one_hot[valid, (labels[valid] - 1).to(torch.int64)] = 1.0

    scalars = torch.stack(
        (
            scores,
            _logit(scores),
            torch.arange(count, dtype=boxes.dtype) / max(count - 1, 1),
            scores.max() - scores,
            widths,
            heights,
            widths * heights,
            widths / heights.clamp_min(1e-3),
            ranges,
            abs_sin_azimuth,
            cos_azimuth,
            torch.full((count,), float(count), dtype=boxes.dtype),
            neighbours,
            max_overlap,
        ),
        dim=-1,
    )
    return torch.cat((scalars, one_hot), dim=-1)


def camera_features(
    boxes: Tensor,
    labels: Tensor,
    radar_image_size: tuple[int, int],
    camera: Frame | None,
    calibration: Calibration,
) -> Tensor:
    """Gather camera support for each radar detection at its projected location."""
    count = len(boxes)
    if count == 0:
        return boxes.new_zeros((0, len(CAMERA_FEATURE_NAMES)))
    if camera is None:
        return boxes.new_zeros((count, len(CAMERA_FEATURE_NAMES)))

    envelopes, visible = project_radar_boxes_to_camera(boxes, labels, radar_image_size, camera.image_size, calibration)
    width, height = camera.image_size
    envelope_area = ((envelopes[:, 2] - envelopes[:, 0]) * (envelopes[:, 3] - envelopes[:, 1])) / (width * height)

    keep = camera.pred_scores >= CAMERA_EVIDENCE_MIN_SCORE
    camera_boxes = camera.pred_boxes[keep]
    camera_scores = camera.pred_scores[keep]
    camera_labels = camera.pred_labels[keep]

    zeros = boxes.new_zeros(count)
    features = {name: zeros.clone() for name in CAMERA_FEATURE_NAMES}
    features["camera_visible"] = visible.to(boxes.dtype)
    features["envelope_area_fraction"] = envelope_area * visible
    features["camera_detections_in_frame"] = torch.full((count,), float(len(camera_boxes)), dtype=boxes.dtype)
    all_scores = camera.pred_scores
    confident = float((all_scores >= 0.5).sum())
    top5 = float(all_scores.topk(min(5, len(all_scores))).values.mean()) if len(all_scores) else 0.0
    features["camera_confident_detections"] = torch.full((count,), confident, dtype=boxes.dtype)
    features["camera_top5_mean_score"] = torch.full((count,), top5, dtype=boxes.dtype)
    features["camera_max_score"] = torch.full(
        (count,), float(all_scores.max()) if len(all_scores) else 0.0, dtype=boxes.dtype
    )

    if len(camera_boxes) and visible.any():
        ious = box_iou(envelopes, camera_boxes)
        ious = ious * visible[:, None]

        any_iou, any_index = ious.max(dim=1)
        features["best_iou_any_class"] = any_iou
        features["best_score_any_class"] = torch.where(any_iou > 0, camera_scores[any_index], zeros)
        features["best_any_class_agrees"] = torch.where(
            any_iou > 0, (camera_labels[any_index] == labels).to(boxes.dtype), zeros
        )

        same_class = (labels[:, None] == camera_labels[None, :]).to(ious.dtype)
        class_ious = ious * same_class
        same_iou, same_index = class_ious.max(dim=1)
        features["best_iou_same_class"] = same_iou
        features["best_score_same_class"] = torch.where(same_iou > 0, camera_scores[same_index], zeros)

        overlapping = ious >= CAMERA_MATCH_MIN_IOU
        features["overlapping_camera_detections"] = overlapping.sum(dim=1).to(boxes.dtype)
        features["iou_weighted_camera_score"] = (ious * camera_scores[None, :]).sum(dim=1)

    return torch.stack([features[name] for name in CAMERA_FEATURE_NAMES], dim=-1)


def build_frame_features(
    radar: Frame,
    camera: Frame | None,
    boxes: Tensor,
    scores: Tensor,
    labels: Tensor,
    is_true_positive: Tensor,
    calibration: Calibration | None = None,
) -> FrameFeatures:
    calibration = calibration or load_calibration()
    return FrameFeatures(
        features=torch.cat(
            (
                radar_features(boxes, scores, labels, radar.image_size, calibration),
                camera_features(boxes, labels, radar.image_size, camera, calibration),
            ),
            dim=-1,
        ),
        is_true_positive=is_true_positive.to(boxes.dtype),
        boxes=boxes,
        scores=scores,
        labels=labels,
        ground_truth_boxes=radar.gt_boxes,
        ground_truth_labels=radar.gt_labels,
        weather=radar.weather,
        sequence=radar.sequence,
        token=radar.token,
    )
