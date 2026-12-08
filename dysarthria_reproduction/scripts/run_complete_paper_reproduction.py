#!/usr/bin/env python3
"""Resume-safe coordinator for the runnable, locally specified reproduction stages.

DistilALHuBERT/CNN/LOSPCO stages are recorded as blocked in the methodology audit;
the coordinator never chooses an unspecified checkpoint, CNN shape, or LOSPCO rule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "results/paper_reproduction/stage_manifest.json"
STAGES = ("audit", "features", "binary_80_20", "standard_loso", "report", "tests")
COMMANDS = {
    "audit": ["scripts/audit_complete_dataset.py"],
    "features": ["scripts/extract_full_wav2vec2_features.py", "--batch-size", "8"],
    "binary_80_20": ["scripts/run_wav2vec2_binary_80_20.py", "--resume"],
    "standard_loso": ["scripts/run_additional_wav2vec2_loso.py", "--resume"],
    "report": ["scripts/build_reproduction_report.py"],
    "tests": ["-m", "pytest", "-q"],
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def load_manifest() -> dict:
    if MANIFEST.is_file():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {"schema_version": 1, "stages": {}, "blocked_stages": {
        "distilalhubert_features": "No exact target-paper checkpoint ID/revision/variant is specified or cached.",
        "cnn": "Required convolution/dense dimensions and input shape are unspecified in the paper.",
        "lospco": "Paper claims 81 folds, while stated per-severity counts imply 180 exhaustive combinations.",
        "vad_binary": "VAD settings are not sufficiently specified for an exact reproduction.",
    }}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--force", action="store_true", help="rerun selected coordinator stages; stage scripts preserve completed outputs")
    parser.add_argument("--stage", nargs="+", choices=STAGES)
    parser.add_argument("--config", type=Path, help="configuration file to fingerprint in the stage manifest")
    args = parser.parse_args()
    if args.config and not args.config.is_file():
        parser.error(f"config file does not exist: {args.config}")
    config_hash = hashlib.sha256(args.config.read_bytes()).hexdigest() if args.config else None
    selected = ["audit"] if args.audit_only else (args.stage or list(STAGES))
    manifest = load_manifest()
    manifest["updated_at"] = utc_now()
    manifest["configuration_file"] = str(args.config.resolve()) if args.config else None
    manifest["configuration_sha256"] = config_hash
    atomic_json(MANIFEST, manifest)
    for stage in selected:
        command = [sys.executable, *COMMANDS[stage]]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(PROJECT)
        if stage == "features":
            command[1] = str(PROJECT / COMMANDS[stage][0])
        elif stage in {"audit", "binary_80_20", "standard_loso", "report"}:
            command[1] = str(PROJECT / COMMANDS[stage][0])
        if stage == "tests":
            command = [sys.executable, "-m", "pytest", "-q"]
        record = manifest["stages"].setdefault(stage, {})
        if record.get("status") == "complete" and not args.force:
            print(f"Skipping completed stage {stage}; use --force to recheck/rerun it")
            continue
        record.update({"status": "running", "started_at": utc_now(), "command": command,
                       "configuration_sha256": config_hash, "force_requested": args.force})
        atomic_json(MANIFEST, manifest)
        if args.dry_run:
            print("DRY RUN:", " ".join(command))
            record.update({"status": "dry_run", "ended_at": utc_now()})
            atomic_json(MANIFEST, manifest)
            continue
        print(f"Starting stage: {stage}", flush=True)
        try:
            subprocess.run(command, cwd=PROJECT, env=env, check=True)
        except subprocess.CalledProcessError as exc:
            record.update({"status": "failed", "ended_at": utc_now(),
                           "failure_reason": f"subprocess exit code {exc.returncode}"})
            atomic_json(MANIFEST, manifest)
            return exc.returncode
        record.update({"status": "complete", "ended_at": utc_now(),
                       "outputs": [str(p.relative_to(PROJECT)) for p in {
                           "audit": [PROJECT / "results/paper_reproduction/dataset_audit/summary.json"],
                           "features": [PROJECT / "results/paper_reproduction/wav2vec2_features/feature_extraction_summary.json"],
                           "binary_80_20": [PROJECT / "results/paper_reproduction/wav2vec2_binary_80_20/experiment_summary.csv"],
                           "standard_loso": [PROJECT / "results/paper_reproduction/wav2vec2_standard_loso/experiment_summary.csv"],
                           "report": [PROJECT / "results/paper_reproduction/FINAL_REPRODUCTION_REPORT.md"],
                           "tests": [],
                       }[stage] if p.exists()]})
        atomic_json(MANIFEST, manifest)
    manifest["updated_at"] = utc_now()
    atomic_json(MANIFEST, manifest)
    print(f"Stage manifest: {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
