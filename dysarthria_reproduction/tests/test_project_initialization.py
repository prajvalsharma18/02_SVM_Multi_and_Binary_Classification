from pathlib import Path
import csv
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import load_config


def test_config():
    config = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    assert config["model"]["model_id"] == "facebook/wav2vec2-base-960h"
    assert config["model"]["sampling_rate"] == 16000
    assert config["model"]["hidden_dimension"] == 768
    assert config["model"]["selected_layers"] == [1, 4, 7, 12]
    assert config["evaluation"]["protocol"] == "LOSO"
    assert config["evaluation"]["binary_expected_folds"] == 28
    assert config["evaluation"]["severity_expected_folds"] == 15


def test_metadata_template_header():
    path = PROJECT_ROOT / "data" / "metadata" / "speaker_metadata_template.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
    assert "speaker_id" in header
    assert "class_label" in header
    assert "severity_label" in header
