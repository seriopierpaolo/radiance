"""Pin the box-correction parameterization and its gate.

The head's box branch is worth +0.0015 as geometry and +0.005 as an auxiliary task, so
almost all of its value comes from the *targets* being right rather than from the boxes it
emits. A silent error in the encoding would therefore not show up as a worse number — it
would show up as the auxiliary task teaching the trunk something false — which is exactly
the kind of defect that needs a test rather than a metric.
"""

from __future__ import annotations

import torch

from fusion.relational import (
    BOX_DELTA_WEIGHTS,
    decode_box_deltas,
    encode_box_deltas,
    gate_loss,
    gated_box_deltas,
    split_box_output,
)

BOXES = torch.tensor(
    [
        [10.0, 20.0, 22.0, 30.0],
        [100.0, 100.0, 112.0, 118.0],
        [4.0, 4.0, 9.0, 9.0],
    ]
)
TARGETS = torch.tensor(
    [
        [12.0, 19.0, 25.0, 32.0],
        [98.0, 103.0, 109.0, 120.0],
        [5.0, 3.0, 11.0, 10.0],
    ]
)


def test_encoding_then_decoding_recovers_the_target() -> None:
    """The round trip is the whole contract: the target must be reachable."""
    recovered = decode_box_deltas(BOXES, encode_box_deltas(BOXES, TARGETS))
    torch.testing.assert_close(recovered, TARGETS, atol=1e-4, rtol=1e-4)


def test_a_box_already_on_target_encodes_to_zero() -> None:
    """The population that should stay put must have nothing to learn."""
    deltas = encode_box_deltas(BOXES, BOXES)
    torch.testing.assert_close(deltas, torch.zeros_like(deltas), atol=1e-5, rtol=0)
    torch.testing.assert_close(decode_box_deltas(BOXES, deltas), BOXES, atol=1e-5, rtol=0)


def test_centre_offsets_are_measured_in_box_widths() -> None:
    """Otherwise a correction learned on large vehicles would not transfer to small ones."""
    small = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    large = torch.tensor([[0.0, 0.0, 100.0, 100.0]])
    # Each target is shifted by a tenth of its own box's width.
    small_delta = encode_box_deltas(small, small + torch.tensor([1.0, 0.0, 1.0, 0.0]))
    large_delta = encode_box_deltas(large, large + torch.tensor([10.0, 0.0, 10.0, 0.0]))
    torch.testing.assert_close(small_delta, large_delta, atol=1e-5, rtol=0)


def test_the_weights_keep_the_size_terms_visible() -> None:
    """An unweighted L1 would let the log-size terms vanish beside the centre terms."""
    assert len(BOX_DELTA_WEIGHTS) == 4
    assert all(w > 0 for w in BOX_DELTA_WEIGHTS)
    deltas = encode_box_deltas(BOXES, TARGETS)
    unweighted = deltas / torch.tensor(BOX_DELTA_WEIGHTS)
    assert float(deltas.abs().mean()) > float(unweighted.abs().mean())


def test_decoding_clamps_an_implausible_scale() -> None:
    """A runaway prediction must not turn a candidate into a box the size of the scene."""
    wild = torch.tensor([[0.0, 0.0, 50.0, 50.0]])
    out = decode_box_deltas(BOXES[:1], wild, max_log_scale=0.8)
    width = float(out[0, 2] - out[0, 0])
    original = float(BOXES[0, 2] - BOXES[0, 0])
    assert width <= original * 2.3, f"width grew from {original:.1f} to {width:.1f}"


def test_a_closed_gate_leaves_the_box_where_it_is() -> None:
    """The gate is what keeps the correction off the boxes that are already right."""
    deltas = encode_box_deltas(BOXES, TARGETS)
    shut = torch.cat((deltas, torch.full((len(BOXES), 1), -30.0)), dim=-1)
    open_ = torch.cat((deltas, torch.full((len(BOXES), 1), 30.0)), dim=-1)
    torch.testing.assert_close(gated_box_deltas(BOXES, shut), BOXES, atol=1e-3, rtol=0)
    torch.testing.assert_close(gated_box_deltas(BOXES, open_), TARGETS, atol=1e-2, rtol=0)


def test_split_box_output_separates_the_gate_from_the_offsets() -> None:
    output = torch.arange(10.0).reshape(2, 5)
    offsets, gate = split_box_output(output)
    assert offsets.shape == (2, 4)
    assert gate.shape == (2,)
    torch.testing.assert_close(gate, torch.tensor([4.0, 9.0]))


def test_the_gate_loss_prefers_calling_a_near_miss_a_near_miss() -> None:
    near = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    valid = torch.ones_like(near)
    right = gate_loss(torch.tensor([[6.0, -6.0, -6.0, -6.0]]), near, valid)
    wrong = gate_loss(torch.tensor([[-6.0, 6.0, 6.0, 6.0]]), near, valid)
    assert float(right) < float(wrong)
