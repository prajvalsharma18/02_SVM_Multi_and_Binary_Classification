from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.phase1_audit import audit_phase1
from src.data.metadata_validator import write_speaker_metadata
from src.utils.config_loader import load_config, resolve_project_path
from src.utils.logging_config import configure_logging
from src.utils.reproducibility import set_random_seed


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_markdown(path: Path, report: dict) -> None:
    lines = [
        "# UA-Speech Dataset Audit Report",
        "",
        "## Scope and integrity",
        "This audit recursively inspects the copied CTL/DYS UA-Speech structure. Original audio files are not modified.",
        "No LOSO folds, preprocessing, embeddings, SVM training, or evaluation were generated.",
        "",
        "## Dataset structure",
        f"- Raw directory: `{report['raw_directory']}`",
        f"- Total speaker directories: {report['total_speaker_directories']}",
        f"- Verified control speakers: {report['verified_control_speakers']}",
        f"- Verified dysarthric speakers: {report['verified_dysarthric_speakers']}",
        f"- Unknown speakers: {report['unknown_speakers']}",
        f"- Expected 28-control confirmation: {'CONFIRMED' if report['expected_control_count_confirmed'] else 'NOT CONFIRMED'}",
        f"- Total audio recordings: {report['total_audio_recordings']}",
        "",
        "## Audio properties",
        f"- Extensions: `{json.dumps(report['audio_extensions'], sort_keys=True)}`",
        f"- Sample-rate distribution: `{json.dumps(report['sample_rate_distribution'], sort_keys=True)}`",
        f"- Channel distribution: `{json.dumps(report['channel_distribution'], sort_keys=True)}`",
        f"- Duration statistics: `{json.dumps(report['duration_statistics'], sort_keys=True)}`",
        "",
        "## Verified severity distribution",
        f"`{json.dumps(report['severity_distribution_verified'], sort_keys=True)}`",
        "",
        "## Speaker-wise recording counts",
        "",
        "| Speaker | Diagnosis | Severity | Recordings | Verification |",
        "|---|---|---|---:|---|",
    ]
    for speaker in report["speaker_metadata"]:
        lines.append(f"| {speaker['speaker_id']} | {speaker['diagnosis']} | {speaker['severity']} | {speaker['number_of_audio_files']} | {speaker['verification_status']} |")

    lines += ["", "## Corrupted or unreadable recordings", ""]
    if report["corrupted_or_unreadable"]:
        lines.extend(f"- `{row['relative_file_path']}`: {row['duplicate_status']}" for row in report["corrupted_or_unreadable"])
    else:
        lines.append("- None detected.")

    lines += ["", "## Duplicate recordings", ""]
    if report["duplicate_recordings"]:
        lines.extend(f"- `{row['relative_file_path']}`" for row in report["duplicate_recordings"][:500])
        if len(report["duplicate_recordings"]) > 500:
            lines.append(f"- Additional duplicates omitted from display: {len(report['duplicate_recordings']) - 500}")
    else:
        lines.append("- None detected by exact SHA-256 hash among equal-size candidates.")

    lines += ["", "## Empty directories", ""]
    if report["empty_directories"]:
        lines.extend(f"- `{item}`" for item in report["empty_directories"])
    else:
        lines.append("- None detected.")

    lines += ["", "## Missing or inconsistent metadata", ""]
    if report["missing_or_inconsistent_metadata"]:
        lines.extend(f"- {issue}" for issue in report["missing_or_inconsistent_metadata"])
    else:
        lines.append("- None detected.")

    lines += [
        "", "## LOSO support status", "",
        "Verified speakers will be checked for LOSO compatibility only. LOSO folds are intentionally not generated.",
        f"- Binary verified speaker count: {report['loso_support']['binary_verified_speaker_count']}",
        f"- Severity verified speaker count: {report['loso_support']['severity_verified_speaker_count']}",
        f"- Fold generation status: {report['loso_support']['fold_generation_status']}",
        "",
        "## Manual decisions requiring approval", "",
        "- Approve whether the 28 observed speaker identities are complete and correct.",
        "- Approve the verified severity mappings before any severity LOSO implementation.",
        "- Approve whether all copied audio variants should remain in the final recording population.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 UA-Speech dataset audit; no splitting or model work.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    parser.add_argument("--raw-directory", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    log = configure_logging(config["reproducibility"]["logging"]["level"], config["reproducibility"]["logging"]["log_directory"])
    set_random_seed(int(config["reproducibility"]["random_seed"]))

    raw_config = args.raw_directory if args.raw_directory else config["dataset"]["raw_data_directory"]
    raw_directory = resolve_project_path(PROJECT_ROOT, raw_config)
    if raw_directory is None or not raw_directory.exists():
        raise FileNotFoundError(f"Configured UA-Speech raw directory does not exist: {raw_directory}")

    report = audit_phase1(PROJECT_ROOT, raw_directory)

    metadata_dir = PROJECT_ROOT / "data" / "metadata"
    speaker_metadata_path = metadata_dir / "speaker_metadata.csv"
    recording_metadata_path = metadata_dir / "recording_metadata.csv"
    write_speaker_metadata(speaker_metadata_path, report["speaker_metadata"])

    write_csv(recording_metadata_path, report["recording_metadata"], [
        "recording_id", "speaker_id", "relative_file_path", "file_extension", "sample_rate", "channels",
        "duration_seconds", "audio_readable", "file_size_bytes", "duplicate_status",
    ])

    tables = PROJECT_ROOT / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    json_path = tables / "dataset_audit.json"
    audit_csv_path = tables / "dataset_audit.csv"
    speaker_counts_path = tables / "speaker_recording_counts.csv"
    quality_path = tables / "audio_quality_report.csv"

    json_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    write_csv(audit_csv_path, report["speaker_metadata"], [
        "speaker_id", "diagnosis", "speaker_group", "severity", "number_of_audio_files",
        "metadata_source", "verification_status",
    ])
    write_csv(speaker_counts_path, [
        {"speaker_id": speaker_id, "recording_count": count}
        for speaker_id, count in report["speaker_recording_counts"].items()
    ], ["speaker_id", "recording_count"])
    write_csv(quality_path, report["recording_metadata"], [
        "recording_id", "speaker_id", "relative_file_path", "file_extension", "sample_rate", "channels",
        "duration_seconds", "audio_readable", "file_size_bytes", "duplicate_status",
    ])

    markdown_path = PROJECT_ROOT / "results" / "dataset_audit.md"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# UA-Speech Dataset Audit Report",
        "",
        "## Scope and integrity",
        "This audit recursively inspects the copied CTL/DYS UA-Speech structure. Original audio files are not modified.",
        "No LOSO folds, preprocessing, embeddings, SVM training, or evaluation were generated.",
        "",
        "## Dataset structure",
        f"- Raw directory: `{raw_directory}`",
        f"- Total speaker directories: {report['total_speaker_directories']}",
        f"- Verified control speakers: {report['verified_control_speakers']}",
        f"- Verified dysarthric speakers: {report['verified_dysarthric_speakers']}",
        f"- Unknown speakers: {report['unknown_speakers']}",
        f"- Expected 28-control confirmation: {'CONFIRMED' if report['expected_control_count_confirmed'] else 'NOT CONFIRMED'}",
        f"- Total audio recordings: {report['total_audio_recordings']}",
        "",
        "## Audio properties",
        f"- Extensions: `{json.dumps(report['audio_extensions'], sort_keys=True)}`",
        f"- Sample-rate distribution: `{json.dumps(report['sample_rate_distribution'], sort_keys=True)}`",
        f"- Channel distribution: `{json.dumps(report['channel_distribution'], sort_keys=True)}`",
        f"- Duration statistics: `{json.dumps(report['duration_statistics'], sort_keys=True)}`",
        "",
        "## Verified severity distribution",
        f"`{json.dumps(report['severity_distribution_verified'], sort_keys=True)}`",
        "",
        "## Speaker-wise recording counts",
        "",
        "| Speaker | Diagnosis | Severity | Recordings | Verification |",
        "|---|---|---|---:|---|",
    ]
    for speaker in report["speaker_metadata"]:
        lines.append(f"| {speaker['speaker_id']} | {speaker['diagnosis']} | {speaker['severity']} | {speaker['number_of_audio_files']} | {speaker['verification_status']} |")

    lines += ["", "## Corrupted or unreadable recordings", ""]
    if report["corrupted_or_unreadable"]:
        lines.extend(f"- `{row['relative_file_path']}`: {row['duplicate_status']}" for row in report["corrupted_or_unreadable"])
    else:
        lines.append("- None detected.")

    lines += ["", "## Duplicate recordings", ""]
    if report["duplicate_recordings"]:
        lines.extend(f"- `{row['relative_file_path']}`" for row in report["duplicate_recordings"][:500])
        if len(report["duplicate_recordings"]) > 500:
            lines.append(f"- Additional duplicates omitted from display: {len(report['duplicate_recordings']) - 500}")
    else:
        lines.append("- None detected by exact SHA-256 hash among equal-size candidates.")

    lines += ["", "## Empty directories", ""]
    if report["empty_directories"]:
        lines.extend(f"- `{item}`" for item in report["empty_directories"])
    else:
        lines.append("- None detected.")

    lines += ["", "## Missing or inconsistent metadata", ""]
    if report["missing_or_inconsistent_metadata"]:
        lines.extend(f"- {issue}" for issue in report["missing_or_inconsistent_metadata"])
    else:
        lines.append("- None detected.")

    lines += [
        "", "## LOSO support status", "",
        "Verified speakers will be checked for LOSO compatibility only. LOSO folds are intentionally not generated.",
        f"- Binary verified speaker count: {report['loso_support']['binary_verified_speaker_count']}",
        f"- Severity verified speaker count: {report['loso_support']['severity_verified_speaker_count']}",
        f"- Fold generation status: {report['loso_support']['fold_generation_status']}",
        "",
        "## Manual decisions requiring approval", "",
        "- Approve whether the 28 observed speaker identities are complete and correct.",
        "- Approve the verified severity mappings before any severity LOSO implementation.",
        "- Approve whether all copied audio variants should remain in the final recording population.",
    ]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    log.info("Phase 1 audit complete: speakers=%d controls=%d dysarthric=%d unknown=%d recordings=%d",
             report["total_speaker_directories"], report["verified_control_speakers"],
             report["verified_dysarthric_speakers"], report["unknown_speakers"], report["total_audio_recordings"])
    log.info("Speaker metadata: %s", speaker_metadata_path)
    log.info("Recording metadata: %s", recording_metadata_path)
    log.info("Audit report: %s", markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
