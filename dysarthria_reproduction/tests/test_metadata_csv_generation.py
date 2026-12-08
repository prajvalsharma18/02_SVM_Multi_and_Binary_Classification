from pathlib import Path
import tempfile

from src.data.metadata_validator import write_speaker_metadata


def test_speaker_metadata_csv_generation():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "speaker_metadata.csv"
        write_speaker_metadata(path, [{
            "speaker_id": "CF01", "diagnosis": "CONTROL", "speaker_group": "CTL",
            "severity": "UNKNOWN", "number_of_audio_files": 10,
            "metadata_source": "readme", "verification_status": "VERIFIED",
        }])
        text = path.read_text(encoding="utf-8")
        assert "speaker_id,diagnosis,speaker_group,severity,number_of_audio_files,metadata_source,verification_status" in text
        assert "CF01,CONTROL,CTL,UNKNOWN,10,readme,VERIFIED" in text
