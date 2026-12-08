from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.loso_splitter import read_csv, validate_speaker_metadata
from src.evaluation.loso_validator import validate_canonical_folds, validate_microphone_application


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate canonical LOSO folds and microphone applications.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    speaker_metadata = read_csv(PROJECT_ROOT / "data" / "metadata" / "speaker_metadata.csv")
    metadata = validate_speaker_metadata(speaker_metadata)
    binary_rows = read_csv(PROJECT_ROOT / "data" / "splits" / "binary_loso_folds.csv")
    severity_rows = read_csv(PROJECT_ROOT / "data" / "splits" / "severity_loso_folds.csv")

    canonical = validate_canonical_folds(binary_rows, severity_rows, metadata)
    microphone = validate_microphone_application(PROJECT_ROOT, binary_rows, severity_rows)

    summary_rows = read_csv(PROJECT_ROOT / "data" / "splits" / "loso_fold_summary.csv")
    binary_summary = [row for row in summary_rows if row["experiment"] == "binary_detection"]
    severity_summary = [row for row in summary_rows if row["experiment"] == "severity_classification"]

    if canonical["issues"] or microphone["issues"]:
        raise RuntimeError("LOSO validation failed:\n- " + "\n- ".join(sorted(set(canonical["issues"] + microphone["issues"]))))

    md = PROJECT_ROOT / "results" / "loso_fold_validation.md"
    healthy = sorted(s for s, m in metadata.items() if m["diagnosis"] == "CONTROL")
    dysarthric = sorted(s for s, m in metadata.items() if m["diagnosis"] == "DYSARTHRIC")

    lines = [
        "# LOSO Fold Validation Report",
        "",
        "## Project root",
        f"- Project: `{PROJECT_ROOT}`",
        f"- Configuration: `{(PROJECT_ROOT / 'configs' / 'config.yaml').resolve()}`",
        "",
        "## Eligible speakers",
        f"- Binary healthy: {', '.join(healthy)}",
        f"- Binary dysarthric: {', '.join(dysarthric)}",
        f"- Binary total: {len(metadata)}",
        f"- Severity dysarthric only: {', '.join(dysarthric)}",
        f"- Severity total: {len(dysarthric)}",
        "",
        "## Canonical fold counts",
        f"- Binary folds: {len(canonical['binary']['fold_ids'])}",
        f"- Severity folds: {len(canonical['severity']['fold_ids'])}",
        f"- Total canonical folds: {len(canonical['binary']['fold_ids']) + len(canonical['severity']['fold_ids'])}",
        "- Planned binary condition-fold evaluations: 112",
        "- Planned severity condition-fold evaluations: 60",
        "- Planned total condition-fold evaluations: 172",
        "",
        "## Binary fold composition",
        "",
        "| Fold | Test speaker | Training speakers | Training class distribution |",
        "|---|---|---:|---|",
    ]
    for row in binary_summary:
        lines.append(f"| {row['fold_id']} | {row['test_speaker_id']} | {row['train_speaker_count']} | `{row['train_class_counts']}` |")

    lines += ["", "## Severity fold composition", "",
              "| Fold | Test speaker | Training speakers | Training severity distribution |",
              "|---|---|---:|---|"]
    for row in severity_summary:
        lines.append(f"| {row['fold_id']} | {row['test_speaker_id']} | {row['train_speaker_count']} | `{row['train_severity_counts']}` |")

    lines += ["", "## Microphone application", "",
              "Canonical held-out speaker identities are identical across M3, M5, M6, and M7.", ""]
    for mic, report in sorted(microphone["microphone_reports"].items()):
        lines.append(f"- {mic}: {report['recording_count']} recordings")
        if "M3_limitations" in report:
            limitation = report["M3_limitations"]
            lines.append(f"  - M01: {limitation['M01_recording_count']} recordings; M01/B3: {limitation['M01_B3_recording_count']} recordings ({limitation['status']})")

    lines += [
        "", "## Leakage and fitting rules",
        "- Normalize features using training fold data only.",
        "- Fit feature selection using training fold data only.",
        "- Perform hyperparameter selection without using the held-out test speaker.",
        "- Keep the held-out test speaker unseen during every model-fitting operation.",
        "",
        "## Validation status",
        "- Binary canonical validation: PASSED",
        "- Severity canonical validation: PASSED",
        "- Microphone application validation: PASSED",
        "- No train/test speaker overlap detected.",
        "- No healthy speaker entered severity folds.",
        "",
        "## Test suite",
        "Run with: `../.venv/bin/python -m pytest -q`",
        "",
        "## Unresolved issues",
        "- M3 is exploratory and M01/B3 remains missing.",
        "- No preprocessing, embedding extraction, model loading, training, or metrics were performed.",
        "",
    ]
    md.write_text("\n".join(lines), encoding="utf-8")

    print("LOSO validation: PASSED")
    print("Binary folds:", len(canonical["binary"]["fold_ids"]))
    print("Severity folds:", len(canonical["severity"]["fold_ids"]))
    print("Report:", md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
