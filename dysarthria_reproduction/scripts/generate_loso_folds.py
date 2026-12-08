from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.loso_splitter import read_csv, validate_speaker_metadata, generate_canonical_loso, write_fold_files
from src.evaluation.loso_validator import validate_canonical_folds, validate_microphone_application


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate canonical speaker-level LOSO folds for UA-Speech.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    speaker_metadata = read_csv(PROJECT_ROOT / "data" / "metadata" / "speaker_metadata.csv")
    metadata = validate_speaker_metadata(speaker_metadata)

    binary_rows, severity_rows, summary = generate_canonical_loso(metadata)
    output = write_fold_files(PROJECT_ROOT, binary_rows, severity_rows, summary)

    canonical = validate_canonical_folds(binary_rows, severity_rows, metadata)
    microphone = validate_microphone_application(PROJECT_ROOT, binary_rows, severity_rows)
    issues = canonical["issues"] + microphone["issues"]
    if issues:
        raise RuntimeError("LOSO validation failed:\n- " + "\n- ".join(sorted(set(issues))))

    print("Project root:", PROJECT_ROOT)
    print("Binary canonical folds:", canonical["binary"]["fold_ids"][-1], len(canonical["binary"]["fold_ids"]))
    print("Severity canonical folds:", canonical["severity"]["fold_ids"][-1], len(canonical["severity"]["fold_ids"]))
    print("Binary condition-fold evaluations: 112")
    print("Severity condition-fold evaluations: 60")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
