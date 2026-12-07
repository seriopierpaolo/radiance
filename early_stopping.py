"""Validation-based early stopping state for detector training."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyStopping:
    """Stop after a fixed number of validation epochs without improvement."""

    patience: int = 5
    best_score: float = -1.0
    bad_epochs: int = 0
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        if self.patience < 1:
            raise ValueError("Early-stopping patience must be at least 1")
        if self.bad_epochs < 0:
            raise ValueError("Early-stopping bad_epochs must be non-negative")
        if self.min_delta < 0:
            raise ValueError("Early-stopping min_delta must be non-negative")

    def update(self, score: float) -> tuple[bool, bool]:
        """Return ``(improved, should_stop)`` for the latest validation score.

        ``min_delta`` is the gain that counts as progress. It matters when a
        metric saturates near its ceiling: without it, repeated fourth-decimal
        wiggles keep resetting the patience counter and the run never stops.
        """
        improved = score > self.best_score + self.min_delta
        if improved:
            self.best_score = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience
