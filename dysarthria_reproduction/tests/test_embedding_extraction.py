from pathlib import Path
import csv

import torch

from src.feature_extraction.wav2vec2_extractor import MODEL_ID, MODEL_REVISION, SAMPLING_RATE, HIDDEN_SIZE, SELECTED_LAYERS, mean_pool_hidden

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_exact_model_configuration():
    assert MODEL_ID == "facebook/wav2vec2-base-960h"
    assert MODEL_REVISION
    assert SAMPLING_RATE == 16000
    assert HIDDEN_SIZE == 768
    assert SELECTED_LAYERS == (1, 4, 7, 12)


def test_mean_pool_ignores_padded_frames():
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]],
                           [[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]])
    lengths = torch.tensor([2, 3])
    pooled = mean_pool_hidden(hidden, lengths)
    assert torch.allclose(pooled[0], torch.tensor([2.0, 3.0]))
    assert torch.allclose(pooled[1], torch.tensor([7.0, 8.0]))


def test_microphone_manifests_expected_counts():
    expected = {"M3": 21165, "M5": 21420, "M6": 21420, "M7": 21420}
    for mic, count in expected.items():
        path = PROJECT_ROOT / "data" / "metadata" / f"recording_manifest_{mic}.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == count
        assert all(row["microphone_id"] == mic for row in rows)
        assert all(not Path(row["relative_file_path"]).name.startswith("._") for row in rows)
