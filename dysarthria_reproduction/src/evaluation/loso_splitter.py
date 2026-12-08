from __future__ import annotations

import csv
import json
from pathlib import Path


SEVERITY_ORDER = ("Very Low", "Low", "Medium", "High")
MICROPHONES = ("M3", "M5", "M6", "M7")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_speaker_metadata(speaker_rows: list[dict]) -> dict[str, dict]:
    metadata: dict[str, dict] = {}
    seen: set[str] = set()
    for row in speaker_rows:
        speaker = str(row.get("speaker_id", "")).strip()
        if not speaker:
            raise ValueError("Missing required speaker_id in speaker metadata")
        if speaker in seen:
            raise ValueError(f"Duplicate speaker_id in metadata: {speaker}")
        seen.add(speaker)

        diagnosis = str(row.get("diagnosis", "")).strip().upper()
        severity = str(row.get("severity", "UNKNOWN")).strip()
        status = str(row.get("verification_status", "")).strip()

        if diagnosis not in {"CONTROL", "DYSARTHRIC"}:
            raise ValueError(f"Invalid or missing diagnosis for speaker {speaker}")
        if diagnosis == "CONTROL":
            if severity not in {"", "UNKNOWN"}:
                raise ValueError(f"Healthy speaker {speaker} must not have severity {severity}")
            severity = ""
        else:
            if status != "VERIFIED":
                raise ValueError(f"Severity for dysarthric speaker {speaker} is not verified")
            if severity not in SEVERITY_ORDER:
                raise ValueError(f"Missing or invalid severity for dysarthric speaker {speaker}: {severity}")

        metadata[speaker] = {
            "speaker_id": speaker,
            "diagnosis": diagnosis,
            "class_label": "Healthy" if diagnosis == "CONTROL" else "Dysarthric",
            "severity": severity,
            "verification_status": status,
        }
    return metadata


def generate_canonical_loso(metadata: dict[str, dict]) -> tuple[list[dict], list[dict], dict]:
    binary_speakers = sorted(metadata)
    if len(binary_speakers) != 28:
        raise ValueError(f"Binary LOSO requires 28 eligible speakers; found {len(binary_speakers)}")

    healthy = sorted(s for s, m in metadata.items() if m["diagnosis"] == "CONTROL")
    dysarthric = sorted(s for s, m in metadata.items() if m["diagnosis"] == "DYSARTHRIC")
    if len(healthy) != 13 or len(dysarthric) != 15:
        raise ValueError(
            f"Binary population mismatch: healthy={len(healthy)}, dysarthric={len(dysarthric)}"
        )

    severity_counts = {severity: sum(1 for s in dysarthric if metadata[s]["severity"] == severity)
                       for severity in SEVERITY_ORDER}
    expected = {"Very Low": 4, "Low": 3, "Medium": 3, "High": 5}
    if severity_counts != expected:
        raise ValueError(f"Severity speaker distribution mismatch: {severity_counts}")

    binary_rows: list[dict] = []
    for fold_number, test_speaker in enumerate(binary_speakers, start=1):
        fold_id = f"binary_{fold_number:02d}"
        for speaker in binary_speakers:
            role = "test" if speaker == test_speaker else "train"
            binary_rows.append({
                "experiment": "binary_detection",
                "fold_id": fold_id,
                "speaker_id": speaker,
                "role": role,
                "class_label": metadata[speaker]["class_label"],
                "severity_label": "",
            })

    severity_rows: list[dict] = []
    for fold_number, test_speaker in enumerate(dysarthric, start=1):
        fold_id = f"severity_{fold_number:02d}"
        for speaker in dysarthric:
            role = "test" if speaker == test_speaker else "train"
            severity_rows.append({
                "experiment": "severity_classification",
                "fold_id": fold_id,
                "speaker_id": speaker,
                "role": role,
                "class_label": "Dysarthric",
                "severity_label": metadata[speaker]["severity"],
            })

    summary = {
        "binary_fold_count": len(set(row["fold_id"] for row in binary_rows)),
        "severity_fold_count": len(set(row["fold_id"] for row in severity_rows)),
        "binary_eligible_speakers": len(binary_speakers),
        "severity_eligible_speakers": len(dysarthric),
        "microphone_conditions": list(MICROPHONES),
        "planned_binary_condition_folds": 28 * 4,
        "planned_severity_condition_folds": 15 * 4,
        "planned_total_condition_folds": 43 * 4,
        "held_out_speakers_are_canonical": True,
    }
    return binary_rows, severity_rows, summary


def write_fold_files(project_root: Path, binary_rows: list[dict], severity_rows: list[dict], summary: dict) -> dict:
    data_splits = project_root / "data" / "splits"
    data_splits.mkdir(parents=True, exist_ok=True)

    fields = ["experiment", "fold_id", "speaker_id", "role", "class_label", "severity_label"]
    for filename, rows in (
        ("binary_loso_folds.csv", binary_rows),
        ("severity_loso_folds.csv", severity_rows),
    ):
        with (data_splits / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    summary_rows: list[dict] = []
    for rows, experiment in (
        (binary_rows, "binary_detection"),
        (severity_rows, "severity_classification"),
    ):
        for fold_id in sorted(set(row["fold_id"] for row in rows)):
            fold = [row for row in rows if row["fold_id"] == fold_id]
            test_speaker = next(row["speaker_id"] for row in fold if row["role"] == "test")
            train = [row for row in fold if row["role"] == "train"]
            class_counts = {}
            severity_counts = {}
            for row in train:
                class_counts[row["class_label"]] = class_counts.get(row["class_label"], 0) + 1
                if row["severity_label"]:
                    severity_counts[row["severity_label"]] = severity_counts.get(row["severity_label"], 0) + 1
            summary_rows.append({
                "experiment": experiment,
                "fold_id": fold_id,
                "test_speaker_id": test_speaker,
                "train_speaker_count": len(train),
                "test_speaker_count": 1,
                "train_class_counts": json.dumps(class_counts, sort_keys=True),
                "train_severity_counts": json.dumps(severity_counts, sort_keys=True),
            })

    summary_fields = [
        "experiment", "fold_id", "test_speaker_id", "train_speaker_count", "test_speaker_count",
        "train_class_counts", "train_severity_counts",
    ]
    with (data_splits / "loso_fold_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    with (data_splits / "loso_configuration.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "evaluation_protocol": "LOSO",
            "speaker_level_splitting": True,
            "utterance_level_random_splitting": False,
            "canonical_binary_folds": 28,
            "canonical_severity_folds": 15,
            "canonical_total_folds": 43,
            "microphone_conditions": list(MICROPHONES),
            "binary_condition_fold_evaluations": 112,
            "severity_condition_fold_evaluations": 60,
            "total_condition_fold_evaluations": 172,
            "model_loading": False,
            "embedding_extraction": False,
            "training": False,
            "evaluation_metrics": False,
            "leakage_rules": {
                "normalization_fitted_on_training_only": True,
                "feature_selection_fitted_on_training_only": True,
                "held_out_test_speaker_unseen_during_model_fitting": True,
                "hyperparameter_selection_excludes_test_speaker": True,
            },
        }, handle, indent=2, sort_keys=True)

    return {"summary_rows": summary_rows, "summary": summary}
