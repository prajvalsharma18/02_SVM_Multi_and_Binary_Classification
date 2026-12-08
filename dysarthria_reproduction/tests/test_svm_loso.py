from pathlib import Path

import pytest

from src.classification.svm_loso import run_experiment, majority_vote, validate_fold_inputs

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_binary_single_fold_smoke():
    result = run_experiment(PROJECT_ROOT, "binary_detection", "M5", 1, "binary_01")
    assert result["fold_count"] == 1
    assert len(result["recording_predictions"]) == 765
    assert len(result["speaker_predictions"]) == 1


def test_severity_single_fold_smoke():
    result = run_experiment(PROJECT_ROOT, "severity_classification", "M5", 1, "severity_01")
    assert result["fold_count"] == 1
    assert len(result["recording_predictions"]) == 765
    assert len(result["speaker_predictions"]) == 1


def test_majority_vote_and_tie_order():
    assert majority_vote(["Healthy", "Healthy", "Dysarthric"], ("Healthy", "Dysarthric")) == "Healthy"
    assert majority_vote(["Medium", "Medium", "Low"], ("Very Low", "Low", "Medium", "High")) == "Medium"


def test_fold_validator_rejects_speaker_leakage():
    metadata = [{"speaker_id": "S01", "recording_id": "S01_B1_UW1_M3",
                 "class_label": "Dysarthric", "severity_label": "Low"}]
    with pytest.raises(RuntimeError, match="Leakage"):
        validate_fold_inputs("binary_detection", "S01", {"S01"}, metadata)
