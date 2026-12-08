from pathlib import Path
import tempfile
import wave

from src.data.dataset_structure_review import (
    FILENAME_RE,
    recording_category_counts,
    severity_normalize,
)


def make_wav(path: Path, payload: bytes = b"\0\0" * 160):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(payload)


def test_filename_parsing():
    match = FILENAME_RE.match("M16_B2_UW45_M3.wav")
    assert match and match.groups() == ("M16", "B2", "UW45", "M3")


def test_severity_normalization():
    assert severity_normalize("Very low (15%)") == "Very Low"
    assert severity_normalize("Low (39%)") == "Low"
    assert severity_normalize("Mid (58%)") == "Medium"
    assert severity_normalize("high (93%)") == "High"
    assert severity_normalize("not obtained yet") == "UNKNOWN"


def test_category_counts_and_appledouble():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data" / "raw"
        speaker = root / "DYS" / "UASpeech" / "audio" / "original" / "M16"
        make_wav(speaker / "M16_B2_UW45_M3.wav")
        make_wav(speaker / "M16_B3_UW45_M3.wav")
        artifact = speaker / "._M16_B2_UW45_M3.wav"
        artifact.write_bytes(b"\x00\x05\x16\x07" + b"Mac OS X")

        rows, summary = recording_category_counts(root)
        counts = {(row["category_type"], row["category_value"]): row["recording_count"] for row in rows}
        assert counts[("group", "DYS")] == 2
        assert counts[("variant", "original")] == 2
        assert counts[("block", "B2")] == 1
        assert counts[("block", "B3")] == 1
        assert counts[("microphone", "M3")] == 2
        assert counts[("artifact", "AppleDouble")] == 1
