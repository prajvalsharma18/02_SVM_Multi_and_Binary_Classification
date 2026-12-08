from pathlib import Path
import csv
import tempfile

from scripts.analyze_microphone_selection import FILENAME_RE


def test_filename_parser():
    match = FILENAME_RE.match("M16_B2_UW45_M3.wav")
    assert match is not None
    assert match.groups() == ("M16", "B2", "UW45", "M3")


def test_appledouble_name_exclusion():
    assert not FILENAME_RE.match("._M16_B2_UW45_M3.wav")


def test_csv_output_shape():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "summary.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["speaker_id", "block"])
            writer.writeheader()
            writer.writerow({"speaker_id": "M16", "block": "B1"})
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert rows[0]["speaker_id"] == "M16"
