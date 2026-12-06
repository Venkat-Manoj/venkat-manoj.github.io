from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ML_DIR = Path(__file__).resolve().parents[2] / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from evaluate_multiseed import moving_block_indices, run_multiseed_study, temporal_seed_bootstrap


def test_moving_block_bootstrap_indices_are_bounded_and_reproducible():
    first = moving_block_indices(25, 7, np.random.default_rng(81))
    repeated = moving_block_indices(25, 7, np.random.default_rng(81))

    assert len(first) == 25
    assert np.array_equal(first, repeated)
    assert np.all((first >= 0) & (first < 25))
    assert len(set(first)) > 1


def test_nested_temporal_seed_bootstrap_returns_reproducible_bounded_intervals():
    truth = np.array([0, 1] * 20)
    predictions = [
        {"y_true": truth, "y_prob": np.linspace(0.1, 0.9, len(truth)), "threshold": 0.5},
        {"y_true": truth, "y_prob": np.linspace(0.2, 0.8, len(truth)), "threshold": 0.5},
        {"y_true": truth, "y_prob": np.linspace(0.05, 0.95, len(truth)), "threshold": 0.5},
    ]
    first = temporal_seed_bootstrap(predictions, block_size=8, iterations=40, seed=7)
    repeated = temporal_seed_bootstrap(predictions, block_size=8, iterations=40, seed=7)

    assert first == repeated
    for interval in first.values():
        assert 0 <= interval["lower_95"] <= interval["upper_95"] <= 1


def test_multiseed_study_rejects_duplicate_seeds_before_reading_data(tmp_path):
    with pytest.raises(ValueError, match="unique seeds"):
        run_multiseed_study(tmp_path / "missing.csv", seeds=(42, 42, 42))
