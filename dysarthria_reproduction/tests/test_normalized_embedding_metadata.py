from pathlib import Path
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_normalized_embedding_metadata():
    expected = {"M3": 21165, "M5": 21420, "M6": 21420, "M7": 21420}
    for mic, count in expected.items():
        rows = read_csv(PROJECT_ROOT / "features" / "wav2vec2_base_960h" / mic / "metadata.csv")
        assert len(rows) == count
        assert all(row["class_label"] in {"Healthy", "Dysarthric"} for row in rows)
        assert all(row["severity_label"] == "" for row in rows if row["class_label"] == "Healthy")
        assert all(row["severity_label"] in {"Very Low", "Low", "Medium", "High"}
                   for row in rows if row["class_label"] == "Dysarthric")
        assert len({row["recording_id"] for row in rows}) == count
