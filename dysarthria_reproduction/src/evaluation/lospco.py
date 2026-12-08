from __future__ import annotations

import csv
from collections import Counter
from itertools import product
from pathlib import Path

from src.evaluation.loso_splitter import validate_speaker_metadata


DATASET = "UA-Speech"
SEVERITY_ORDER = ("Very Low", "Low", "Medium", "High")
EXPECTED_COUNTS = {"Very Low": 4, "Low": 3, "Medium": 3, "High": 5}
EXCLUSION_REASONS = {
    "M01": "User-specified exclusion to create three eligible speakers per severity class; not an author-confirmed 2026 paper speaker exclusion.",
    "M09": "User-specified exclusion to create three eligible speakers per severity class; not an author-confirmed 2026 paper speaker exclusion.",
    "M14": "User-specified exclusion to create three eligible speakers per severity class; not an author-confirmed 2026 paper speaker exclusion.",
}
EXPECTED_EXCLUSIONS = {"M01": "Very Low", "M09": "High", "M14": "High"}

FOLD_FIELDS = [
    "dataset", "experiment", "fold_id", "speaker_id", "severity_class", "split",
    "is_excluded", "exclusion_reason",
]
ROSTER_FIELDS = [
    "dataset", "speaker_id", "diagnosis", "severity_class", "eligibility",
    "is_excluded", "exclusion_reason", "exclusion_source",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_speaker_population(speaker_rows: list[dict[str, str]]) -> tuple[dict[str, dict], dict[str, str]]:
    """Validate the source labels and the explicitly user-specified exclusions."""
    metadata = validate_speaker_metadata(speaker_rows)
    dysarthric = {s: row for s, row in metadata.items() if row["diagnosis"] == "DYSARTHRIC"}
    if len(dysarthric) != 15:
        raise ValueError(f"Expected 15 dysarthric speakers; found {len(dysarthric)}")

    for speaker, expected_severity in EXPECTED_EXCLUSIONS.items():
        row = metadata.get(speaker)
        if row is None:
            raise ValueError(f"Requested exclusion speaker is absent from metadata: {speaker}")
        if row["diagnosis"] != "DYSARTHRIC":
            raise ValueError(f"Requested exclusion {speaker} is not dysarthric: {row['diagnosis']}")
        if row["severity"] != expected_severity:
            raise ValueError(
                f"Requested exclusion {speaker} has severity {row['severity']!r}; "
                f"expected {expected_severity!r}. No replacement was made."
            )
        if row["verification_status"] != "VERIFIED":
            raise ValueError(f"Requested exclusion {speaker} is not marked VERIFIED")

    counts = Counter(row["severity"] for row in dysarthric.values())
    if dict(counts) != EXPECTED_COUNTS:
        raise ValueError(f"Original severity distribution mismatch: {dict(counts)}")

    eligible = {s: row["severity"] for s, row in dysarthric.items() if s not in EXPECTED_EXCLUSIONS}
    eligible_counts = Counter(eligible.values())
    if dict(eligible_counts) != {level: 3 for level in SEVERITY_ORDER}:
        raise ValueError(f"Expected three eligible speakers per class after exclusions; got {dict(eligible_counts)}")
    return metadata, eligible


def build_lospco_manifests(
    speaker_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict]:
    """Build deterministic 81-fold speaker assignments and an auditable roster."""
    metadata, eligible = verify_speaker_population(speaker_rows)
    by_class = {
        level: sorted(s for s, label in eligible.items() if label == level)
        for level in SEVERITY_ORDER
    }
    combinations = list(product(*(by_class[level] for level in SEVERITY_ORDER)))
    if len(combinations) != 81:
        raise ValueError(f"Expected 81 Cartesian combinations, generated {len(combinations)}")

    fold_rows: list[dict[str, str]] = []
    for number, held_out in enumerate(combinations, start=1):
        fold_id = f"lospco_{number:03d}"
        held_by_class = dict(zip(SEVERITY_ORDER, held_out))
        for level in SEVERITY_ORDER:
            test_speaker = held_by_class[level]
            for speaker in by_class[level]:
                fold_rows.append({
                    "dataset": DATASET,
                    "experiment": "severity_classification_lospco",
                    "fold_id": fold_id,
                    "speaker_id": speaker,
                    "severity_class": metadata[speaker]["severity"],
                    "split": "test" if speaker == test_speaker else "train",
                    "is_excluded": "false",
                    "exclusion_reason": "",
                })

    roster_rows = []
    for speaker in sorted(s for s, row in metadata.items() if row["diagnosis"] == "DYSARTHRIC"):
        excluded = speaker in EXPECTED_EXCLUSIONS
        roster_rows.append({
            "dataset": DATASET,
            "speaker_id": speaker,
            "diagnosis": "DYSARTHRIC",
            "severity_class": metadata[speaker]["severity"],
            "eligibility": "excluded" if excluded else "eligible",
            "is_excluded": "true" if excluded else "false",
            "exclusion_reason": EXCLUSION_REASONS.get(speaker, ""),
            "exclusion_source": "user-supplied task; paper does not identify these speaker IDs" if excluded else "",
        })

    summary = validate_lospco_manifests(fold_rows, roster_rows)
    return fold_rows, roster_rows, summary


def validate_lospco_manifests(
    fold_rows: list[dict[str, str]], roster_rows: list[dict[str, str]],
) -> dict:
    """Reject malformed, incomplete, or nondeterministic LOSPCO assignments."""
    issues: list[str] = []
    roster = {row["speaker_id"]: row for row in roster_rows}
    if len(roster) != len(roster_rows):
        issues.append("speaker roster contains duplicate speaker IDs")
    excluded = {s for s, row in roster.items() if row["is_excluded"].lower() == "true"}
    eligible = {s for s, row in roster.items() if row["eligibility"] == "eligible"}
    if excluded != set(EXPECTED_EXCLUSIONS):
        issues.append(f"exclusion roster differs from requested set: {sorted(excluded)}")
    if len(eligible) != 12:
        issues.append(f"expected 12 eligible speakers; found {len(eligible)}")
    for level in SEVERITY_ORDER:
        count = sum(roster[s]["severity_class"] == level for s in eligible if s in roster)
        if count != 3:
            issues.append(f"eligible {level} roster count should be 3; found {count}")

    fold_ids = sorted({row["fold_id"] for row in fold_rows})
    if len(fold_ids) != 81:
        issues.append(f"expected 81 unique folds; found {len(fold_ids)}")
    pair_counts = Counter((row["fold_id"], row["speaker_id"]) for row in fold_rows)
    if any(count != 1 for count in pair_counts.values()):
        issues.append("a speaker occurs more than once within a fold")
    test_frequency: Counter[str] = Counter()
    observed_combinations: list[tuple[str, ...]] = []
    for fold_id in fold_ids:
        fold = [row for row in fold_rows if row["fold_id"] == fold_id]
        train = [row for row in fold if row["split"] == "train"]
        test = [row for row in fold if row["split"] == "test"]
        if len(train) != 8 or len({r["speaker_id"] for r in train}) != 8:
            issues.append(f"{fold_id}: expected 8 unique training speakers")
        if len(test) != 4 or len({r["speaker_id"] for r in test}) != 4:
            issues.append(f"{fold_id}: expected 4 unique test speakers")
        train_ids = {r["speaker_id"] for r in train}
        test_ids = {r["speaker_id"] for r in test}
        if train_ids & test_ids:
            issues.append(f"{fold_id}: training and test speakers overlap")
        if train_ids | test_ids != eligible:
            issues.append(f"{fold_id}: eligible roster does not equal train/test speaker union")
        if (train_ids | test_ids) & excluded:
            issues.append(f"{fold_id}: excluded speaker occurs in a fold")
        test_by_class: dict[str, list[str]] = {level: [] for level in SEVERITY_ORDER}
        train_by_class: Counter[str] = Counter()
        for row in train:
            train_by_class[row["severity_class"]] += 1
        for row in test:
            test_by_class.setdefault(row["severity_class"], []).append(row["speaker_id"])
            test_frequency[row["speaker_id"]] += 1
        if any(len(test_by_class.get(level, [])) != 1 for level in SEVERITY_ORDER):
            issues.append(f"{fold_id}: must hold out exactly one speaker from each severity class")
        if any(train_by_class[level] != 2 for level in SEVERITY_ORDER):
            issues.append(f"{fold_id}: must train on exactly two speakers from each severity class")
        observed_combinations.append(tuple(test_by_class[level][0] for level in SEVERITY_ORDER
                                           if len(test_by_class.get(level, [])) == 1))

    if set(test_frequency) != eligible:
        issues.append("not all eligible speakers occur in test assignments")
    if any(test_frequency[s] != 27 for s in eligible):
        issues.append("each eligible speaker must appear in test exactly 27 times")
    if len(set(observed_combinations)) != len(observed_combinations):
        issues.append("duplicate held-out speaker combinations found")
    expected_combinations = {
        combo for combo in product(*(
            sorted(s for s in eligible if roster[s]["severity_class"] == level)
            for level in SEVERITY_ORDER
        ))
    }
    if set(observed_combinations) != expected_combinations:
        issues.append("fold combinations do not equal the full Cartesian product")
    if any(row["speaker_id"] not in eligible for row in fold_rows):
        issues.append("fold manifest contains a non-eligible speaker")
    if any(row["is_excluded"].lower() != "false" for row in fold_rows):
        issues.append("excluded or malformed row appears in train/test manifest")
    if any(row["dataset"] != DATASET for row in fold_rows + roster_rows):
        issues.append("unexpected dataset value in manifest")
    if issues:
        raise ValueError("LOSPCO fold validation failed:\n- " + "\n- ".join(sorted(set(issues))))

    return {
        "dataset": DATASET,
        "fold_count": len(fold_ids),
        "eligible_speaker_count": len(eligible),
        "excluded_speaker_count": len(excluded),
        "train_speakers_per_fold": 8,
        "test_speakers_per_fold": 4,
        "train_speakers_per_class_per_fold": 2,
        "test_speakers_per_class_per_fold": 1,
        "test_assignments_per_eligible_speaker": 27,
        "unique_cartesian_combinations": len(set(observed_combinations)),
        "exclusions_are_user_supplied_not_paper_confirmed": True,
    }


def write_new_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    """Create a file without replacing an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
