from __future__ import annotations

import pytest

from config import parse_train_args
from early_stopping import EarlyStopping


def test_early_stopping_stops_after_five_bad_epochs() -> None:
    state = EarlyStopping(patience=5)

    assert state.update(0.4) == (True, False)
    for _ in range(4):
        assert state.update(0.4) == (False, False)
    assert state.update(0.39) == (False, True)
    assert state.best_score == pytest.approx(0.4)
    assert state.bad_epochs == 5


def test_early_stopping_resets_patience_on_strict_improvement() -> None:
    state = EarlyStopping(patience=2, best_score=0.4, bad_epochs=1)

    assert state.update(0.5) == (True, False)
    assert state.bad_epochs == 0
    assert state.update(0.49) == (False, False)


def test_train_config_defaults_to_patience_five() -> None:
    config = parse_train_args(["--modality", "radar_bev"])

    assert config.early_stopping_patience == 5


def test_train_config_rejects_zero_patience() -> None:
    with pytest.raises(SystemExit):
        parse_train_args(["--modality", "radar_bev", "--early_stopping_patience", "0"])
