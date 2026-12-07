"""Detector construction: Faster R-CNN with an ImageNet-initialized ResNet-50 FPN."""

from __future__ import annotations

from typing import cast

import torch
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

NUM_CLASSES = 5  # background + car, van, truck, bus
# Backbone stages fine-tuned from the ImageNet initialization (torchvision default).
TRAINABLE_BACKBONE_LAYERS = 3


def build_detector(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    max_image_side: int = 512,
) -> FasterRCNN:
    """Build Faster R-CNN with a ResNet-50 FPN backbone and a fresh RoI head.

    Inputs are already resized so that their longer side is at most ``max_image_side``;
    the internal transform is pinned to the same size so it does not rescale them again.
    """
    if num_classes < 2:
        raise ValueError("num_classes includes background and must be >= 2")
    if not 1 <= max_image_side <= 512:
        raise ValueError("max_image_side must be in [1, 512]")
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    backbone = resnet_fpn_backbone(
        backbone_name="resnet50", weights=weights, trainable_layers=TRAINABLE_BACKBONE_LAYERS
    )
    model = FasterRCNN(backbone, num_classes=num_classes, min_size=max_image_side, max_size=max_image_side)
    if not isinstance(model.roi_heads.box_predictor, FastRCNNPredictor):
        raise TypeError("Unexpected torchvision RoI predictor")
    return model


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module for DDP and plain models."""
    return cast(torch.nn.Module, model.module) if hasattr(model, "module") else model
