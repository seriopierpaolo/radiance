"""Synthetic night must degrade the camera, spare the radar and be reproducible."""

from __future__ import annotations

import subprocess
import sys

import torch

from fusion.degrade import degrade, token_seed

SIZE = 64


def _camera_frame() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(3, 48, SIZE)


def _radar_frame() -> torch.Tensor:
    torch.manual_seed(1)
    plane = torch.rand(SIZE, SIZE) * 0.4
    return plane.unsqueeze(0).repeat(3, 1, 1)


def _change(before: torch.Tensor, after: torch.Tensor) -> float:
    return float((after - before).abs().mean())


def test_night_hits_the_camera_and_spares_the_radar() -> None:
    camera, radar = _camera_frame(), _radar_frame()
    assert _change(camera, degrade(camera, "camera_left", "night", severity=0.9, seed=0)) > 0.02
    torch.testing.assert_close(degrade(radar, "radar_bev", "night", severity=0.9, seed=0), radar)


def test_output_stays_in_range() -> None:
    out = degrade(_camera_frame(), "camera_left", "night", severity=0.5, seed=3)
    assert out.shape == (3, 48, SIZE)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_the_same_frame_degrades_the_same_way_twice() -> None:
    """A re-cache must reproduce the previous one and must not disturb the global RNG."""
    camera = _camera_frame()
    seed = token_seed("city_1_0_000123", "night")
    torch.manual_seed(99)
    expected_next = torch.rand(3)
    torch.manual_seed(99)
    first = degrade(camera, "camera_left", "night", seed=seed)
    torch.testing.assert_close(torch.rand(3), expected_next)
    second = degrade(camera, "camera_left", "night", seed=seed)
    torch.testing.assert_close(first, second)


def test_token_seed_is_stable_across_processes() -> None:
    code = "from fusion.degrade import token_seed; print(token_seed('city_1_0_000001', 'night'))"
    other = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert int(other.stdout) == token_seed("city_1_0_000001", "night")
    assert token_seed("city_1_0_000001", "night") != token_seed("city_1_0_000001", "fog")
