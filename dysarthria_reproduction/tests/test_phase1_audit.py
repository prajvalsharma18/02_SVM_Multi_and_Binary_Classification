from pathlib import Path
import csv
import tempfile
import wave

from src.data.metadata_validator import normalize_severity, validate_metadata_rows
from src.data.phase1_audit import audit_phase1


def make_wav(path: Path, rate: int = 16000, channels: int = 1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\0\0" * 160)


def test_speaker_identification_and_duplicate_detection():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        project = root
        raw = project / "data" / "raw"
        ctl = raw / "CTL" / "UASpeech" / "audio" / "original" / "CF01"
        dys = raw / "DYS" / "UASpeech" / "audio" / "original" / "M01"
        a = ctl / "CF01_B1_C1_M2.wav"
        b = dys / "M01_B1_C1_M2.wav"
        make_wav(a)
        make_wav(b)

        # Minimal synthetic copy test: exact equal-size files are detected by hash.
        duplicate = ctl / "CF01_duplicate.wav"
        duplicate.write_bytes(a.read_bytes())
        report = audit_phase1(project, raw)
        assert report["total_speaker_directories"] == 2
        assert report["verified_control_speakers"] == 1
        assert report["verified_dysarthric_speakers"] == 0
        assert any(row["duplicate_status"] == "DUPLICATE" for row in report["recording_metadata"])


def test_unknown_severity_and_validation():
    assert normalize_severity("not obtained yet") == "UNKNOWN"
    assert normalize_severity("Mid (58%)") == "Medium"
    rows = [{
        "speaker_id": "M01", "diagnosis": "DYSARTHRIC", "speaker_group": "DYS",
        "severity": "Very Low", "number_of_audio_files": 1,
        "metadata_source": "test", "verification_status": "VERIFIED",
    }]
    assert validate_metadata_rows(rows) == []


def test_corrupted_file_detection():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / "data" / "raw"
        speaker = raw / "CTL" / "UASpeech" / "audio" / "original" / "CF01"
        speaker.mkdir(parents=True)
        (speaker / "bad.wav").write_bytes(b"not a wav")
        report = audit_phase1(root, raw)
        assert report["corrupted_or_unreadable"]
