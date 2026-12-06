from __future__ import annotations

import sys
from pathlib import Path

import pytest

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from evaluate_selected_config_once import evaluate_once
from search_lstm_hyperparameters import select_candidate


def test_selection_uses_validation_metrics_and_deterministic_complexity_tie_break():
    rows = [
        {"config": {"hidden_size": 64}, "parameter_count": 500, "validation_f1": 0.8, "validation_pr_auc": 0.7},
        {"config": {"hidden_size": 32}, "parameter_count": 250, "validation_f1": 0.8, "validation_pr_auc": 0.7},
        {"config": {"hidden_size": 16}, "parameter_count": 100, "validation_f1": 0.79, "validation_pr_auc": 0.99},
    ]
    assert select_candidate(rows)["config"] == {"hidden_size": 32}


def test_selection_rejects_empty_candidate_results():
    with pytest.raises(ValueError, match="At least one validation result"):
        select_candidate([])


def test_one_time_evaluation_rejects_existing_lock_before_any_model_work(tmp_path):
    data = tmp_path / "data.csv"
    selection = tmp_path / "selection.json"
    output = tmp_path / "heldout.json"
    data.write_text("synthetic data", encoding="utf-8")
    selection.write_text("{}", encoding="utf-8")
    output.with_suffix(".json.lock").write_text("locked", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already locked or complete"):
        evaluate_once(data, selection_path=selection, output_path=output)
