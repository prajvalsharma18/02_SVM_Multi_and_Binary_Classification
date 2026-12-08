from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.evaluation.lospco import DATASET, SEVERITY_ORDER, read_csv, validate_lospco_manifests


MICROPHONES = tuple(f"M{i}" for i in range(2, 9))
FEATURE_ROOT = Path("features/wav2vec2_base_960h")


def inspect_lospco_feature_coverage(
    project_root: Path,
    fold_rows: list[dict[str, str]],
    roster_rows: list[dict[str, str]],
    microphones: tuple[str, ...] = MICROPHONES,
) -> dict:
    """Compare eligible-speaker recording inventories to existing feature metadata.

    This function only reads manifests and feature metadata. It never extracts features.
    Incomplete microphones are reported as blocked rather than silently dropped.
    """
    validate_lospco_manifests(fold_rows, roster_rows)
    roster = {row["speaker_id"]: row for row in roster_rows}
    eligible = {s for s, row in roster.items() if row["eligibility"] == "eligible"}
    excluded = {s for s, row in roster.items() if row["is_excluded"].lower() == "true"}
    manifest_path = project_root / "data/metadata/recording_manifest.csv"
    master_rows = read_csv(manifest_path)
    output: dict[str, dict] = {}

    for microphone in microphones:
        expected_rows = [
            row for row in master_rows
            if row.get("microphone_id") == microphone
            and row.get("speaker_id") in eligible
            and str(row.get("audio_readable", "")).lower() == "true"
        ]
        expected_by_id = {row["recording_id"]: row for row in expected_rows}
        if len(expected_by_id) != len(expected_rows):
            raise ValueError(f"{microphone}: duplicate recording IDs in master manifest")

        feature_metadata_path = project_root / FEATURE_ROOT / microphone / "metadata.csv"
        if not feature_metadata_path.is_file():
            output[microphone] = {
                "status": "blocked_missing_features",
                "reason": f"Missing feature metadata: {feature_metadata_path}",
                "master_manifest_recording_count_for_present_eligible_speakers": len(expected_rows),
                "feature_recording_count_for_present_eligible_speakers": 0,
                "expected_eligible_speaker_count": len(eligible),
                "eligible_speaker_count_present": 0,
                "missing_recording_count": len(expected_rows),
                "missing_speakers": sorted(eligible),
            }
            continue

        feature_rows = read_csv(feature_metadata_path)
        ids = [row.get("recording_id", "") for row in feature_rows]
        if not all(ids) or len(ids) != len(set(ids)):
            raise ValueError(f"{microphone}: missing or duplicate recording IDs in feature metadata")
        feature_by_id = {row["recording_id"]: row for row in feature_rows}
        actual_ids = {
            recording_id for recording_id, row in feature_by_id.items()
            if row.get("speaker_id") in eligible
        }
        expected_ids = set(expected_by_id)
        missing_ids = expected_ids - actual_ids
        unexpected_ids = actual_ids - expected_ids

        for recording_id in sorted(expected_ids & actual_ids):
            source = expected_by_id[recording_id]
            feature = feature_by_id[recording_id]
            if feature.get("speaker_id") != source.get("speaker_id"):
                raise ValueError(f"{microphone}: speaker mismatch for {recording_id}")
            if feature.get("severity_label") != source.get("severity"):
                raise ValueError(f"{microphone}: severity mismatch for {recording_id}")
            if feature.get("class_label") != "Dysarthric":
                raise ValueError(f"{microphone}: non-dysarthric label for eligible recording {recording_id}")
            if feature.get("microphone_id") != microphone:
                raise ValueError(f"{microphone}: feature microphone mismatch for {recording_id}")

        missing_by_speaker = Counter(expected_by_id[rid]["speaker_id"] for rid in missing_ids)
        present_speakers = {feature_by_id[rid]["speaker_id"] for rid in expected_ids & actual_ids}
        expected_class_presence = {
            level: sorted(s for s in eligible if roster[s]["severity_class"] == level and s in present_speakers)
            for level in SEVERITY_ORDER
        }
        missing_speakers = sorted(eligible - present_speakers)
        complete = not missing_ids and not unexpected_ids and not missing_speakers
        output[microphone] = {
            "status": "complete" if complete else "blocked_incomplete_feature_coverage",
            "master_manifest_recording_count_for_present_eligible_speakers": len(expected_ids),
            "feature_recording_count_for_present_eligible_speakers": len(actual_ids),
            "expected_eligible_speaker_count": len(eligible),
            "eligible_speaker_count_present": len(present_speakers),
            "matched_recording_count": len(expected_ids & actual_ids),
            "missing_recording_count": len(missing_ids),
            "unexpected_recording_count": len(unexpected_ids),
            "missing_speakers": missing_speakers,
            "missing_recordings_by_speaker": dict(sorted(missing_by_speaker.items())),
            "present_speakers_by_severity": expected_class_presence,
            "excluded_speakers_are_not_part_of_the_eligible_roster": excluded.isdisjoint(eligible),
        }

    return {
        "dataset": DATASET,
        "model_feature_directory": str(FEATURE_ROOT),
        "features_extracted_during_audit": False,
        "microphones": output,
        "complete_microphones": [mic for mic, row in output.items() if row["status"] == "complete"],
        "blocked_microphones": [mic for mic, row in output.items() if row["status"] != "complete"],
    }


def require_complete_microphone(coverage: dict, microphone: str) -> None:
    result = coverage["microphones"].get(microphone)
    if result is None:
        raise ValueError(f"Microphone not present in coverage report: {microphone}")
    if result["status"] != "complete":
        raise ValueError(
            f"{microphone} LOSPCO blocked: existing features do not cover the entire eligible roster; "
            f"missing speakers={result.get('missing_speakers', [])}. No folds were skipped or redefined."
        )
