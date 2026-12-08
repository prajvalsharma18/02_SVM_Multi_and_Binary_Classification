from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path


SEVERITY_CLASSES = ("Very Low", "Low", "Medium", "High")
MICROPHONES = ("M3", "M5", "M6", "M7")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_canonical_folds(binary_rows: list[dict], severity_rows: list[dict], metadata: dict[str, dict]) -> dict:
    issues: list[str] = []

    def validate_experiment(rows: list[dict], experiment: str, eligible: set[str], expected_folds: int,
                            expected_train: int, require_severity: bool) -> dict:
        fold_ids = sorted(set(row["fold_id"] for row in rows))
        if len(fold_ids) != expected_folds:
            issues.append(f"{experiment}: expected {expected_folds} folds, found {len(fold_ids)}")

        test_speakers: list[str] = []
        fold_details = []
        for fold_id in fold_ids:
            fold = [row for row in rows if row["fold_id"] == fold_id]
            test = [row for row in fold if row["role"] == "test"]
            train = [row for row in fold if row["role"] == "train"]
            if len(test) != 1:
                issues.append(f"{experiment}/{fold_id}: expected one test speaker, found {len(test)}")
            test_speaker = test[0]["speaker_id"] if test else ""
            test_speakers.append(test_speaker)

            train_speakers = {row["speaker_id"] for row in train}
            test_speakers_set = {row["speaker_id"] for row in test}
            if len(train) != expected_train:
                issues.append(f"{experiment}/{fold_id}: expected {expected_train} training speakers, found {len(train)}")
            if train_speakers & test_speakers_set:
                issues.append(f"{experiment}/{fold_id}: speaker overlap between train and test")

            if experiment == "binary_detection":
                class_counts = Counter(row["class_label"] for row in train)
                if set(class_counts) != {"Healthy", "Dysarthric"}:
                    issues.append(f"{experiment}/{fold_id}: training classes not both represented")
            else:
                severity_counts = Counter(row["severity_label"] for row in train)
                if set(severity_counts) != set(SEVERITY_CLASSES):
                    issues.append(f"{experiment}/{fold_id}: missing severity class in training")
                if any(row["class_label"] != "Dysarthric" for row in train + test):
                    issues.append(f"{experiment}/{fold_id}: healthy speaker entered severity fold")

            fold_details.append({
                "fold_id": fold_id,
                "test_speaker": test_speaker,
                "train_speakers": sorted(train_speakers),
            })

        if set(test_speakers) != eligible:
            issues.append(f"{experiment}: test-speaker set differs from eligible set")
        if len(test_speakers) != len(set(test_speakers)):
            issues.append(f"{experiment}: some eligible speaker is held out more than once")

        return {"fold_ids": fold_ids, "test_speakers": test_speakers, "details": fold_details}

    binary_eligible = {s for s, m in metadata.items() if m["diagnosis"] == "CONTROL" or m["diagnosis"] == "DYSARTHRIC"}
    dysarthric_eligible = {s for s, m in metadata.items() if m["diagnosis"] == "DYSARTHRIC"}

    binary = validate_experiment(binary_rows, "binary_detection", binary_eligible, 28, 27, False)
    severity = validate_experiment(severity_rows, "severity_classification", dysarthric_eligible, 15, 14, True)

    for speaker in dysarthric_eligible:
        if metadata[speaker]["verification_status"] != "VERIFIED":
            issues.append(f"Severity metadata for {speaker} is not verified")

    return {"issues": issues, "binary": binary, "severity": severity}


def validate_microphone_application(project_root: Path, binary_rows: list[dict], severity_rows: list[dict]) -> dict:
    issues: list[str] = []
    microphone_reports = {}

    for microphone in MICROPHONES:
        manifest = project_root / "data" / "metadata" / f"recording_manifest_{microphone}.csv"
        if not manifest.exists():
            issues.append(f"Missing {microphone} manifest: {manifest}")
            continue
        recordings = read_csv(manifest)
        if not recordings:
            issues.append(f"{microphone} manifest is empty")
            continue

        for row in recordings:
            if row["microphone_id"] != microphone:
                issues.append(f"{microphone}: wrong microphone_id in row {row.get('relative_file_path')}")

        paths = [row["relative_file_path"] for row in recordings]
        if len(paths) != len(set(paths)):
            issues.append(f"{microphone}: duplicate recording paths in manifest")

        speaker_paths = defaultdict(list)
        manifest_speaker_set = set()
        for row in recordings:
            speaker_paths[row["speaker_id"]].append(row["relative_file_path"])
            manifest_speaker_set.add(row["speaker_id"])

        condition_report = {"microphone": microphone, "recording_count": len(recordings), "experiments": {}}
        for experiment_name, fold_rows in (("binary", binary_rows), ("severity", severity_rows)):
            test_coverage = Counter()
            held_out_speakers = set()
            for fold_id in sorted(set(row["fold_id"] for row in fold_rows)):
                fold = [row for row in fold_rows if row["fold_id"] == fold_id]
                test_speaker = next(row["speaker_id"] for row in fold if row["role"] == "test")
                train_speakers = {row["speaker_id"] for row in fold if row["role"] == "train"}
                held_out_speakers.add(test_speaker)
                if test_speaker not in manifest_speaker_set:
                    issues.append(f"{microphone}/{experiment_name}/{fold_id}: held-out speaker absent from manifest")
                if test_speaker in train_speakers:
                    issues.append(f"{microphone}/{experiment_name}/{fold_id}: train/test speaker overlap")
                test_coverage.update(speaker_paths.get(test_speaker, []))

            experiment_paths = {
                path
                for speaker in held_out_speakers
                for path in speaker_paths.get(speaker, [])
            }
            missing = [path for path in experiment_paths if test_coverage[path] == 0]
            duplicated = [path for path, count in test_coverage.items() if count > 1]
            if missing:
                issues.append(f"{microphone}/{experiment_name}: {len(missing)} manifest recordings missing from test coverage")
            if duplicated:
                issues.append(f"{microphone}/{experiment_name}: {len(duplicated)} recording paths tested more than once")

            condition_report["experiments"][experiment_name] = {
                "missing_test_recordings": len(missing),
                "duplicate_test_recordings": len(duplicated),
            }

        if microphone == "M3":
            m01 = [row for row in recordings if row["speaker_id"] == "M01"]
            b3 = [row for row in m01 if row["block_id"] == "B3"]
            condition_report["M3_limitations"] = {
                "M01_recording_count": len(m01),
                "M01_B3_recording_count": len(b3),
                "status": "reported_not_repaired" if len(m01) == 510 and len(b3) == 0 else "unexpected coverage; verify",
            }

        microphone_reports[microphone] = condition_report

    return {"issues": issues, "microphone_reports": microphone_reports}
