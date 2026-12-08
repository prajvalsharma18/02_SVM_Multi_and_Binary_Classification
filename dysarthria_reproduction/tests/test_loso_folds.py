from pathlib import Path
import csv

from src.evaluation.loso_splitter import read_csv, validate_speaker_metadata, generate_canonical_loso
from src.evaluation.loso_validator import validate_canonical_folds, validate_microphone_application

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_metadata():
    rows = read_csv(PROJECT_ROOT / "data" / "metadata" / "speaker_metadata.csv")
    return validate_speaker_metadata(rows)


def test_binary_fold_count_and_coverage():
    metadata = load_metadata()
    binary, severity, summary = generate_canonical_loso(metadata)
    fold_ids = sorted(set(row["fold_id"] for row in binary))
    test_speakers = [row["speaker_id"] for row in binary if row["role"] == "test"]
    assert len(fold_ids) == 28
    assert len(set(test_speakers)) == 28


def test_severity_fold_count_and_healthy_exclusion():
    metadata = load_metadata()
    binary, severity, summary = generate_canonical_loso(metadata)
    fold_ids = sorted(set(row["fold_id"] for row in severity))
    test_speakers = {row["speaker_id"] for row in severity if row["role"] == "test"}
    assert len(fold_ids) == 15
    assert len(test_speakers) == 15
    assert all(metadata[s]["diagnosis"] == "DYSARTHRIC" for s in test_speakers)


def test_one_test_and_no_overlap():
    metadata = load_metadata()
    binary, severity, summary = generate_canonical_loso(metadata)
    for rows, fold_count, train_count in ((binary, 28, 27), (severity, 15, 14)):
        for fold_id in sorted(set(row["fold_id"] for row in rows)):
            fold = [row for row in rows if row["fold_id"] == fold_id]
            test = {row["speaker_id"] for row in fold if row["role"] == "test"}
            train = {row["speaker_id"] for row in fold if row["role"] == "train"}
            assert len(test) == 1
            assert len(train) == train_count
            assert not test & train


def test_four_severity_classes_in_every_training_fold():
    metadata = load_metadata()
    binary, severity, summary = generate_canonical_loso(metadata)
    for fold_id in sorted(set(row["fold_id"] for row in severity)):
        train = [row for row in severity if row["fold_id"] == fold_id and row["role"] == "train"]
        assert {row["severity_label"] for row in train} == {"Very Low", "Low", "Medium", "High"}


def test_identical_assignments_across_microphones():
    metadata = load_metadata()
    binary, severity, summary = generate_canonical_loso(metadata)

    def test_map(rows):
        result = {}
        for fold_id in sorted(set(row["fold_id"] for row in rows)):
            result[fold_id] = next(row["speaker_id"] for row in rows if row["fold_id"] == fold_id and row["role"] == "test")
        return result

    binary_map = test_map(binary)
    severity_map = test_map(severity)
    assert len(set(binary_map.values())) == 28
    assert len(set(severity_map.values())) == 15


def test_microphone_application_complete_test_coverage():
    metadata = load_metadata()
    binary, severity, summary = generate_canonical_loso(metadata)
    report = validate_microphone_application(PROJECT_ROOT, binary, severity)
    assert report["issues"] == []


def test_m3_incomplete_m01_is_reported():
    metadata = load_metadata()
    binary, severity, summary = generate_canonical_loso(metadata)
    report = validate_microphone_application(PROJECT_ROOT, binary, severity)
    m3 = report["microphone_reports"]["M3"]
    assert m3["M3_limitations"] == {
        "M01_recording_count": 510,
        "M01_B3_recording_count": 0,
        "status": "reported_not_repaired",
    }


def test_missing_metadata_raises_clear_error():
    metadata = {
        "M01": {"speaker_id": "M01", "diagnosis": "DYSARTHRIC", "class_label": "Dysarthric",
                 "severity": "", "verification_status": "VERIFIED"},
    }
    try:
        generate_canonical_loso(metadata)
    except ValueError as exc:
        assert "Binary LOSO requires 28" in str(exc)
    else:
        raise AssertionError("Missing metadata should raise an error")
