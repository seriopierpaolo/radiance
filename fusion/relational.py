"""Fusion heads that rescore the radar candidates of a frame (paper, Step 4).

* ``set``  the paper model: features are standardized, batch-normalized and embedded
           by a two-layer perceptron into tokens; together with a learned summary
           token they pass through pre-norm transformer blocks with attention
           restricted to the candidates of one frame. The confidence is a residual
           update of the detector logit (Eq. 8).
* ``mlp``  a per-detection baseline sharing the same interface.

With ``box_outputs`` the head also predicts a gated box correction in the standard
R-CNN parameterization, and ``forward`` returns ``(logits, deltas)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


def masked_standardizer(features: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Per-feature mean and standard deviation over every real detection."""
    flat = torch.cat([item for item in features if len(item)])
    mean = flat.mean(dim=0)
    std = flat.std(dim=0).clamp_min(1e-3)
    return mean, std


class _InputNorm(nn.Module):
    """Standardize features, optionally with batch statistics over real detections.

    Padding is excluded from the statistics; padded rows stay at zero so they can
    never move a running mean. Which of the two normalizations is used changes the
    result by about 0.015 mAP, so both heads are given the same one.
    """

    def __init__(self, num_features: int, mean: Tensor, std: Tensor, batch_norm: bool) -> None:
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.norm = nn.BatchNorm1d(num_features) if batch_norm else None

    def forward(self, features: Tensor, pad_mask: Tensor) -> Tensor:
        normed = (features - self.mean) / self.std
        if self.norm is None:
            return normed
        shape = normed.shape
        flat = normed.reshape(-1, shape[-1])
        keep = ~pad_mask.reshape(-1)
        if self.training and int(keep.sum()) < 2:
            # A batch of nearly empty frames cannot supply batch statistics; the
            # running estimate is the right thing to use for those few rows.
            self.norm.eval()
            normalized = torch.zeros_like(flat)
            normalized[keep] = self.norm(flat[keep])
            self.norm.train()
            return normalized.reshape(shape)
        normalized = torch.zeros_like(flat)
        normalized[keep] = self.norm(flat[keep])
        return normalized.reshape(shape)


class _Block(nn.Module):
    """Pre-norm self-attention over the detections of one frame."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_feedforward = nn.LayerNorm(dim)
        self.feedforward = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor, pad_mask: Tensor) -> Tensor:
        normed = self.norm_attention(tokens)
        attended, _ = self.attention(normed, normed, normed, key_padding_mask=pad_mask, need_weights=False)
        tokens = tokens + self.dropout(attended)
        return tokens + self.dropout(self.feedforward(self.norm_feedforward(tokens)))


# The usual R-CNN box parameterization, and the usual weights: centre offsets are
# measured in box widths and are small, log size ratios are smaller still, so an
# unweighted L1 would let the size terms disappear next to the centre ones.
BOX_DELTA_WEIGHTS = (10.0, 10.0, 5.0, 5.0)


def encode_box_deltas(boxes: Tensor, targets: Tensor) -> Tensor:
    """Regression target taking each detection box to its matched ground truth."""
    width = (boxes[..., 2] - boxes[..., 0]).clamp_min(1e-3)
    height = (boxes[..., 3] - boxes[..., 1]).clamp_min(1e-3)
    centre_x = (boxes[..., 0] + boxes[..., 2]) * 0.5
    centre_y = (boxes[..., 1] + boxes[..., 3]) * 0.5
    target_width = (targets[..., 2] - targets[..., 0]).clamp_min(1e-3)
    target_height = (targets[..., 3] - targets[..., 1]).clamp_min(1e-3)
    weights = boxes.new_tensor(BOX_DELTA_WEIGHTS)
    return torch.stack(
        (
            ((targets[..., 0] + targets[..., 2]) * 0.5 - centre_x) / width,
            ((targets[..., 1] + targets[..., 3]) * 0.5 - centre_y) / height,
            torch.log(target_width / width),
            torch.log(target_height / height),
        ),
        dim=-1,
    ) * weights


def decode_box_deltas(boxes: Tensor, deltas: Tensor, max_log_scale: float = 0.8) -> Tensor:
    """Apply predicted deltas to detection boxes, clamped to a plausible correction."""
    weights = boxes.new_tensor(BOX_DELTA_WEIGHTS)
    deltas = deltas / weights
    width = (boxes[..., 2] - boxes[..., 0]).clamp_min(1e-3)
    height = (boxes[..., 3] - boxes[..., 1]).clamp_min(1e-3)
    centre_x = (boxes[..., 0] + boxes[..., 2]) * 0.5 + deltas[..., 0] * width
    centre_y = (boxes[..., 1] + boxes[..., 3]) * 0.5 + deltas[..., 1] * height
    new_width = width * torch.exp(deltas[..., 2].clamp(-max_log_scale, max_log_scale))
    new_height = height * torch.exp(deltas[..., 3].clamp(-max_log_scale, max_log_scale))
    return torch.stack(
        (
            centre_x - new_width * 0.5,
            centre_y - new_height * 0.5,
            centre_x + new_width * 0.5,
            centre_y + new_height * 0.5,
        ),
        dim=-1,
    )


def split_box_output(output: Tensor) -> tuple[Tensor, Tensor]:
    """Separate the four deltas from the gate logit."""
    return output[..., :4], output[..., 4]


def gated_box_deltas(boxes: Tensor, output: Tensor) -> Tensor:
    """Apply the correction in proportion to the head's own belief that it is needed."""
    deltas, gate = split_box_output(output)
    return decode_box_deltas(boxes, deltas * torch.sigmoid(gate).unsqueeze(-1))


def box_loss(deltas: Tensor, targets: Tensor, weights: Tensor) -> Tensor:
    """Smooth L1 over the detections that have a ground-truth box to move towards."""
    total = weights.sum().clamp_min(1.0)
    losses = nn.functional.smooth_l1_loss(deltas, targets, reduction="none", beta=1.0 / 9.0)
    return (losses.sum(dim=-1) * weights).sum() / total


def gate_loss(gate: Tensor, is_near_miss: Tensor, valid: Tensor) -> Tensor:
    """Binary cross-entropy on "this box is a near miss and wants moving"."""
    positive = is_near_miss.sum().clamp_min(1.0)
    weight = ((valid.sum() - positive) / positive).clamp(1.0, 50.0)
    losses = nn.functional.binary_cross_entropy_with_logits(
        gate, is_near_miss, reduction="none", pos_weight=weight
    )
    return (losses * valid).sum() / valid.sum().clamp_min(1.0)


class ConfidenceHead(nn.Module):
    """Per-detection MLP baseline, with the same interface as the set head."""

    def __init__(
        self,
        num_features: int,
        mean: Tensor,
        std: Tensor,
        *,
        hidden: int = 96,
        dropout: float = 0.1,
        context_features: int = 0,
        residual: bool = False,
        score_logit_column: int = 1,
        batch_norm: bool = False,
        outputs: int = 1,
        box_outputs: bool = False,
    ) -> None:
        super().__init__()
        self.input_norm = _InputNorm(num_features, mean, std, batch_norm)
        self.context_features = context_features
        self.residual = residual
        self.score_logit_column = score_logit_column
        self.outputs = outputs
        self.body = nn.Sequential(
            nn.Linear(num_features + context_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, outputs),
        )
        self.base_weight = nn.Parameter(torch.ones(outputs))
        # A separate branch rather than a second head on a shared trunk: this head is
        # the control the set head has to beat, and splitting its existing stack would
        # change the confidence path as well as add the box one.
        self.box_body = (
            nn.Sequential(
                nn.Linear(num_features + context_features, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 5),
            )
            if box_outputs
            else None
        )

    def forward(
        self, features: Tensor, pad_mask: Tensor, context: Tensor | None = None
    ) -> Tensor | tuple[Tensor, Tensor]:
        normed = self.input_norm(features, pad_mask)
        if self.context_features and context is not None:
            normed = torch.cat((normed, context[:, None, :].expand(-1, normed.shape[1], -1)), dim=-1)
        logits = self.body(normed)
        if self.residual:
            logits = logits + self.base_weight * features[..., self.score_logit_column, None]
        logits = logits.squeeze(-1) if self.outputs == 1 else logits
        if self.box_body is None:
            return logits
        return logits, self.box_body(normed)


class SetConfidenceHead(nn.Module):
    """Transformer over the detections of one frame; one confidence per detection.

    Attention is masked to the frame, so a detection can only be compared against
    the other claims on the same radar sweep --- which is exactly the comparison
    average precision makes and the per-detection head cannot see.
    """

    def __init__(
        self,
        num_features: int,
        mean: Tensor,
        std: Tensor,
        *,
        dim: int = 96,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        context_features: int = 0,
        residual: bool = True,
        score_logit_column: int = 1,
        batch_norm: bool = False,
        summary_token: bool = True,
        outputs: int = 1,
        box_outputs: bool = False,
    ) -> None:
        super().__init__()
        self.input_norm = _InputNorm(num_features, mean, std, batch_norm)
        self.context_features = context_features
        self.residual = residual
        self.score_logit_column = score_logit_column
        self.embed = nn.Sequential(nn.Linear(num_features, dim), nn.GELU(), nn.Linear(dim, dim))
        self.film = nn.Linear(context_features, dim * 2) if context_features else None
        # Learned summary token attending over the whole frame.
        self.summary = nn.Parameter(torch.zeros(1, 1, dim)) if summary_token else None
        self.blocks = nn.ModuleList([_Block(dim, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.mix = nn.Linear(dim * 2, dim) if summary_token else None
        self.outputs = outputs
        self.out = nn.Linear(dim, outputs)
        # Gated box correction (Eq. 8): four R-CNN deltas and one gate logit.
        self.box_out = nn.Linear(dim, 5) if box_outputs else None
        self.base_weight = nn.Parameter(torch.ones(outputs))

    def encode(self, features: Tensor, pad_mask: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        tokens = self.embed(self.input_norm(features, pad_mask))
        if self.film is not None and context is not None:
            scale, shift = self.film(context).chunk(2, dim=-1)
            tokens = tokens * (1.0 + torch.tanh(scale))[:, None, :] + shift[:, None, :]
        if self.summary is not None:
            tokens = torch.cat((self.summary.expand(len(tokens), -1, -1), tokens), dim=1)
            pad_mask = torch.cat((torch.zeros_like(pad_mask[:, :1]), pad_mask), dim=1)
        for block in self.blocks:
            tokens = block(tokens, pad_mask)
        tokens = self.norm(tokens)
        if self.summary is None:
            return tokens, None
        return tokens[:, 1:], tokens[:, 0]

    def forward(
        self, features: Tensor, pad_mask: Tensor, context: Tensor | None = None
    ) -> Tensor | tuple[Tensor, Tensor]:
        tokens, summary = self.encode(features, pad_mask, context)
        if summary is not None and self.mix is not None:
            tokens = self.mix(torch.cat((tokens, summary[:, None, :].expand_as(tokens)), dim=-1))
        logits = self.out(tokens)
        if self.residual:
            logits = logits + self.base_weight * features[..., self.score_logit_column, None]
        logits = logits.squeeze(-1) if self.outputs == 1 else logits
        if self.box_out is None:
            return logits
        return logits, self.box_out(tokens)

    @torch.no_grad()
    def frame_embedding(self, features: Tensor, pad_mask: Tensor, context: Tensor | None = None) -> Tensor:
        """The summary token, for probing what frame-level state the head learned."""
        _, summary = self.encode(features, pad_mask, context)
        if summary is None:
            raise RuntimeError("this head was built without a summary token")
        return summary


@dataclass
class LossWeights:
    """How much of the objective is calibration and how much is ordering."""

    binary: float = 1.0
    pairwise: float = 0.0
    pairs_per_frame: int = 32


def binary_loss(logits: Tensor, labels: Tensor, valid: Tensor, pos_weight: Tensor) -> Tensor:
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits, labels, reduction="none", pos_weight=pos_weight
    )
    return (losses * valid).sum() / valid.sum().clamp_min(1.0)


def pairwise_loss(
    logits: Tensor, labels: Tensor, valid: Tensor, pairs: int, generator: torch.Generator
) -> Tensor:
    """RankNet term on random (true positive, false positive) pairs inside a frame.

    Average precision only reads the order of the scores, and binary cross-entropy
    optimizes their absolute value. Sampling pairs inside a frame targets exactly
    the intra-frame ordering the diagnostic identifies as most of the headroom.
    """
    positive = (labels > 0.5) & (valid > 0.5)
    negative = (labels <= 0.5) & (valid > 0.5)
    usable = positive.any(dim=1) & negative.any(dim=1)
    if not bool(usable.any()):
        return logits.sum() * 0.0
    rows = torch.nonzero(usable, as_tuple=False).squeeze(-1)
    # Sampling proportional to the mask draws only from the class it belongs to.
    # It runs on the CPU so one seeded generator reproduces a run on any device.
    positive_index = torch.multinomial(
        positive[rows].float().cpu(), pairs, replacement=True, generator=generator
    ).to(logits.device)
    negative_index = torch.multinomial(
        negative[rows].float().cpu(), pairs, replacement=True, generator=generator
    ).to(logits.device)
    gathered = logits[rows]
    margin = gathered.gather(1, positive_index) - gathered.gather(1, negative_index)
    return nn.functional.softplus(-margin).mean()


def build_head(
    name: str,
    num_features: int,
    mean: Tensor,
    std: Tensor,
    *,
    context_features: int = 0,
    dim: int = 96,
    layers: int = 2,
    heads: int = 4,
    dropout: float = 0.1,
    residual: bool = True,
    batch_norm: bool = False,
    summary_token: bool = True,
    outputs: int = 1,
    box_outputs: bool = False,
) -> nn.Module:
    if name == "mlp":
        return ConfidenceHead(
            num_features,
            mean,
            std,
            hidden=dim,
            dropout=dropout,
            context_features=context_features,
            residual=residual,
            batch_norm=batch_norm,
            outputs=outputs,
            box_outputs=box_outputs,
        )
    if name == "set":
        return SetConfidenceHead(
            num_features,
            mean,
            std,
            dim=dim,
            layers=layers,
            heads=heads,
            dropout=dropout,
            context_features=context_features,
            residual=residual,
            batch_norm=batch_norm,
            summary_token=summary_token,
            outputs=outputs,
            box_outputs=box_outputs,
        )
    raise ValueError(f"unknown head {name!r}")
