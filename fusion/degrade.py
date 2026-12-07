"""Synthetic night applied to the camera input of the frozen camera detector.

The fusion-head training split is almost entirely clear weather, where the camera is
reliable, so the head learns to over-trust camera evidence. Clear training frames are
therefore darkened (gamma and gain reduction, blue tint, blooming light sources and
sensor noise; paper Section III-B, Step 5), the frozen camera detector is re-run on
them, and both camera feature blocks are recomputed. The ground truth is the clear
frame's, and the radar input is left unchanged because night does not affect an active
sensor.
"""

from __future__ import annotations

import hashlib

import torch
from torch import Tensor

CONDITIONS: tuple[str, ...] = ("night",)
# Bird's-eye modalities are active sensors and are returned unchanged.
RADAR_MODALITIES = frozenset({"radar_bev"})

# Severity is drawn uniformly from this range when it is not fixed.
SEVERITY_RANGE = (0.15, 1.0)
# Darkening: out = rgb ** (GAMMA_BASE + GAMMA_SLOPE * s) * (GAIN_BASE - GAIN_SLOPE * s) * NIGHT_TINT
GAMMA_BASE, GAMMA_SLOPE = 1.6, 1.8
GAIN_BASE, GAIN_SLOPE = 0.55, 0.35
NIGHT_TINT = (0.80, 0.90, 1.15)
# Light sources: pixels brighter than BLOOM_THRESHOLD bloom with this colour and radius;
# BLOOM_SPAN normalizes the excess brightness to [0, 1].
BLOOM_THRESHOLD, BLOOM_SPAN = 0.72, 0.28
BLOOM_COLOR = (1.0, 0.92, 0.70)
BLOOM_RADIUS = 3
# Additive Gaussian sensor noise: sigma = NOISE_BASE + NOISE_SLOPE * s.
NOISE_BASE, NOISE_SLOPE = 0.012, 0.030


def _blur(image: Tensor, radius: int) -> Tensor:
    """Separable box blur with replicate padding."""
    if radius < 1:
        return image
    padded = torch.nn.functional.pad(image.unsqueeze(0), (radius,) * 4, mode="replicate")
    return torch.nn.functional.avg_pool2d(padded, 2 * radius + 1, stride=1).squeeze(0)


def night_rgb(rgb: Tensor, severity: float) -> Tensor:
    """Darken a [3, H, W] image in [0, 1] towards night at the given severity."""
    gamma = GAMMA_BASE + GAMMA_SLOPE * severity
    gain = GAIN_BASE - GAIN_SLOPE * severity
    tint = torch.tensor(NIGHT_TINT, dtype=rgb.dtype, device=rgb.device).view(3, 1, 1)
    out = torch.clamp(rgb, min=0.0) ** gamma * gain * tint
    highlights = torch.clamp(rgb.mean(dim=0, keepdim=True) - BLOOM_THRESHOLD, min=0.0) / BLOOM_SPAN
    out = out + (0.5 + 0.5 * severity) * _blur(highlights, BLOOM_RADIUS) * torch.tensor(
        BLOOM_COLOR, dtype=rgb.dtype, device=rgb.device
    ).view(3, 1, 1)
    out = out + torch.randn_like(out) * (NOISE_BASE + NOISE_SLOPE * severity)
    return torch.clamp(out, 0.0, 1.0)


def degrade(
    image: Tensor,
    modality: str,
    condition: str,
    *,
    severity: float | None = None,
    seed: int | None = None,
) -> Tensor:
    """Perturb one detector input ([3, H, W] in [0, 1]) towards ``condition``.

    With ``seed`` the result is reproducible and independent of the global RNG state,
    which is restored afterwards.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; choose from {list(CONDITIONS)}")
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"Expected a [3, H, W] detector input, got {tuple(image.shape)}")
    if modality in RADAR_MODALITIES:
        return image.clone()
    state = torch.random.get_rng_state()
    try:
        if seed is not None:
            torch.manual_seed(seed)
        low, high = SEVERITY_RANGE
        level = float(torch.empty(()).uniform_(low, high)) if severity is None else float(severity)
        return night_rgb(image, level)
    finally:
        torch.random.set_rng_state(state)


def token_seed(token: str, condition: str) -> int:
    """Stable per-frame seed, identical across processes.

    The camera detections and the camera RoI rows of the same synthetic frame are
    computed in separate runs and must see the same image, so Python's salted
    ``hash`` cannot be used.
    """
    digest = hashlib.blake2b(f"{token}\0{condition}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**31)
