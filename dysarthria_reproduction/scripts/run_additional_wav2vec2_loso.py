#!/usr/bin/env python3
"""Run missing-microphone Wav2Vec2 standard LOSO conditions without touching results/svm."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from scripts.run_svm_loso import save_experiment  # noqa: E402
from src.classification.svm_loso import read_csv, run_experiment, write_csv  # noqa: E402

OUT = PROJECT / "results/paper_reproduction/wav2vec2_standard_loso"


def make_available_speaker_folds(mic: str, task: str) -> tuple[Path, int]:
    metadata = read_csv(PROJECT / "features/wav2vec2_base_960h" / mic / "metadata.csv")
    by_speaker = {}
    for row in metadata:
        by_speaker.setdefault(row["speaker_id"], row)
    if task == "severity_classification":
        by_speaker = {s: r for s, r in by_speaker.items() if r["class_label"] == "Dysarthric"}
    speakers = sorted(by_speaker)
    if len(speakers) < 2:
        raise RuntimeError(f"{mic}/{task}: fewer than two available speakers")
    path = OUT / "fold_assignments" / f"{mic}_{task}.csv"
    rows = []
    for i, held in enumerate(speakers, start=1):
        train = [s for s in speakers if s != held]
        train_labels = {by_speaker[s]["severity_label"] if task == "severity_classification"
                        else by_speaker[s]["class_label"] for s in train}
        expected = {"Very Low", "Low", "Medium", "High"} if task == "severity_classification" else {"Healthy", "Dysarthric"}
        if train_labels != expected:
            raise RuntimeError(f"{mic}/{task}/held={held}: training labels {train_labels} != {expected}")
        for speaker, role in [(held, "test"), *((s, "train") for s in train)]:
            meta = by_speaker[speaker]
            rows.append({"experiment": task, "fold_id": f"{mic}_{task}_{i:02d}", "speaker_id": speaker,
                         "role": role, "class_label": meta["class_label"], "severity_label": meta["severity_label"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, rows, ["experiment", "fold_id", "speaker_id", "role", "class_label", "severity_label"])
    return path, len(speakers)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--microphones", nargs="+", default=["M2", "M4", "M8"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    valid = {f"M{i}" for i in range(2, 9)}
    if not set(args.microphones) <= valid:
        parser.error(f"microphones must be selected from {sorted(valid)}")
    OUT.mkdir(parents=True, exist_ok=True)
    aggregate_path = OUT / "experiment_summary.csv"
    summaries = []
    if args.resume and aggregate_path.is_file():
        import csv
        with aggregate_path.open(encoding="utf-8", newline="") as f:
            summaries = list(csv.DictReader(f))
    complete = {(r["task"], r["microphone"], str(r["layer"])) for r in summaries}
    started = time.time()
    skipped = []
    for task in ("binary_detection", "severity_classification"):
        for mic in args.microphones:
            if task == "severity_classification":
                rows = read_csv(PROJECT / "features/wav2vec2_base_960h" / mic / "metadata.csv")
                class_speakers = {}
                for row in rows:
                    if row["class_label"] == "Dysarthric":
                        class_speakers.setdefault(row["severity_label"], set()).add(row["speaker_id"])
                required = {"Very Low", "Low", "Medium", "High"}
                rare = {label: len(class_speakers.get(label, set())) for label in required
                        if len(class_speakers.get(label, set())) < 2}
                if rare:
                    skipped.append({"task": task, "microphone": mic,
                                    "reason": f"LOSO training would lack a severity class for a held-out speaker: {rare}"})
                    continue
            for layer in (1, 4, 7, 12):
                key = (task, mic, str(layer))
                target = OUT / task / mic / f"layer_{layer}"
                if args.resume and key in complete and (target / "aggregated_metrics.json").is_file():
                    print(f"Already complete: {task} {mic} layer {layer}", flush=True)
                    continue
                print(f"Running {task} {mic} layer {layer}", flush=True)
                fold_file, expected_folds = make_available_speaker_folds(mic, task)
                result = run_experiment(PROJECT, task, mic, layer, fold_path=fold_file)
                if result["fold_count"] != expected_folds:
                    raise RuntimeError(f"{task}/{mic}/L{layer}: {result['fold_count']} folds != {expected_folds}")
                aggregate = save_experiment(PROJECT, result, output_root=OUT)
                summaries = [r for r in summaries if (r["task"], r["microphone"], str(r["layer"])) != key]
                summaries.append(aggregate)
                write_csv(aggregate_path, summaries, list(aggregate.keys()))
    (OUT / "configuration.json").write_text(json.dumps({
        "protocol": "standard speaker-independent LOSO over speakers with recordings on each microphone; separate from paper 80:20 and LOSPCO",
        "model_id": "facebook/wav2vec2-base-960h",
        "model_revision": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
        "microphones": args.microphones, "layers": [1, 4, 7, 12],
        "classifier": "RBF SVC, C=1, gamma=1/(768*population_variance(X_train))",
        "variance_scope": "training recordings in each fold only",
        "new_run_elapsed_seconds": time.time() - started,
        "completed_conditions": len(summaries),
        "skipped_conditions": skipped,
    }, indent=2, sort_keys=True), encoding="utf-8")
    (OUT / "skipped_conditions.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")
    print(f"Completed; summary: {aggregate_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
