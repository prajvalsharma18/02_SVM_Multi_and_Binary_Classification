#!/usr/bin/env python3
"""Create and validate user-specified 81-fold UA-Speech LOSPCO assignments."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.lospco import (  # noqa: E402
    FOLD_FIELDS,
    ROSTER_FIELDS,
    build_lospco_manifests,
    read_csv,
    write_new_csv,
)
from src.evaluation.lospco_data import inspect_lospco_feature_coverage  # noqa: E402


def write_new_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--fold-path", type=Path)
    parser.add_argument("--roster-path", type=Path)
    parser.add_argument("--coverage-path", type=Path)
    args = parser.parse_args()

    split_dir = args.project_root / "data/splits"
    fold_path = args.fold_path or split_dir / "severity_lospco_folds.csv"
    roster_path = args.roster_path or split_dir / "severity_lospco_speaker_roster.csv"
    coverage_path = args.coverage_path or split_dir / "severity_lospco_feature_coverage.json"
    targets = (fold_path, roster_path, coverage_path)
    project_root = args.project_root.resolve()
    outside = [str(path) for path in targets if not path.resolve().is_relative_to(project_root)]
    if outside:
        parser.error("All generated files must remain inside the project: " + ", ".join(outside))
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        parser.error("Refusing to overwrite existing artifacts: " + ", ".join(existing))

    source_speakers = read_csv(args.project_root / "data/metadata/speaker_metadata.csv")
    fold_rows, roster_rows, fold_summary = build_lospco_manifests(source_speakers)
    coverage = inspect_lospco_feature_coverage(args.project_root, fold_rows, roster_rows)
    write_new_csv(fold_path, fold_rows, FOLD_FIELDS)
    write_new_csv(roster_path, roster_rows, ROSTER_FIELDS)
    write_new_json(coverage_path, coverage)

    print(json.dumps({"fold_validation": fold_summary, "coverage": coverage,
                      "fold_manifest": str(fold_path), "speaker_roster": str(roster_path),
                      "feature_coverage": str(coverage_path)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
