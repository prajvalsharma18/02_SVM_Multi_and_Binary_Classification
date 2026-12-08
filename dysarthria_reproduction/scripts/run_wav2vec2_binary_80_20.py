#!/usr/bin/env python3
"""Run a reproducible speaker-stratified 80:20 Wav2Vec2 binary SVM split."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.classification.svm_loso import (  # noqa: E402
    BINARY_LABELS, C_VALUE, RANDOM_SEED, classification_metrics, cm_rows,
    majority_vote, read_csv, train_variance_gamma, write_csv,
)

OUT = PROJECT / "results/paper_reproduction/wav2vec2_binary_80_20"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    speakers = read_csv(PROJECT / "data/metadata/speaker_metadata.csv")
    speakers = [r for r in speakers if r["diagnosis"] in {"CONTROL", "DYSARTHRIC"}]
    speaker_ids = [r["speaker_id"] for r in speakers]
    labels = ["Healthy" if r["diagnosis"] == "CONTROL" else "Dysarthric" for r in speakers]
    train_speakers, test_speakers = train_test_split(
        speaker_ids, test_size=0.2, random_state=RANDOM_SEED, stratify=labels
    )
    if set(train_speakers) & set(test_speakers):
        raise RuntimeError("Speaker leakage in 80:20 split")
    label_by_speaker = dict(zip(speaker_ids, labels))
    split_rows = [{"speaker_id": s, "class_label": label_by_speaker[s],
                   "role": "train" if s in set(train_speakers) else "test"}
                  for s in sorted(speaker_ids)]
    write_csv(OUT / "speaker_split.csv", split_rows, ["speaker_id", "class_label", "role"])
    assignments = {r["speaker_id"]: r["role"] for r in split_rows}
    summaries = []
    started = time.time()
    for mic in (f"M{i}" for i in range(2, 9)):
        metadata = read_csv(PROJECT / "features/wav2vec2_base_960h" / mic / "metadata.csv")
        present = {r["speaker_id"] for r in metadata}
        train_rows = [r for r in metadata if assignments[r["speaker_id"]] == "train"]
        test_rows = [r for r in metadata if assignments[r["speaker_id"]] == "test"]
        if {r["speaker_id"] for r in train_rows} & {r["speaker_id"] for r in test_rows}:
            raise RuntimeError(f"{mic}: speaker leakage between train and test recordings")
        if not train_rows or not test_rows:
            raise RuntimeError(f"{mic}: empty train/test recordings under fixed speaker assignment")
        if {r["class_label"] for r in train_rows} != set(BINARY_LABELS):
            raise RuntimeError(f"{mic}: training set lacks a binary class")
        train_idx = [int(r["feature_row_index"]) for r in train_rows]
        test_idx = [int(r["feature_row_index"]) for r in test_rows]
        for layer in (1, 4, 7, 12):
            output = OUT / mic / f"layer_{layer}"
            aggregate_path = output / "aggregated_metrics.json"
            if args.resume and aggregate_path.is_file():
                summaries.append(json.loads(aggregate_path.read_text(encoding="utf-8")))
                continue
            print(f"Running {mic} layer {layer}", flush=True)
            features = np.load(PROJECT / "features/wav2vec2_base_960h" / mic / f"layer_{layer}.npy",
                               mmap_mode="r", allow_pickle=False)
            if features.shape != (len(metadata), 768) or not np.isfinite(features).all():
                raise RuntimeError(f"{mic}/L{layer}: invalid features")
            X_train, X_test = np.asarray(features[train_idx], np.float32), np.asarray(features[test_idx], np.float32)
            y_train = [r["class_label"] for r in train_rows]
            y_test = [r["class_label"] for r in test_rows]
            variance, gamma = train_variance_gamma(X_train)
            model = SVC(kernel="rbf", C=C_VALUE, gamma=gamma, random_state=RANDOM_SEED)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test).tolist()
            recording_metrics = classification_metrics(y_test, y_pred, BINARY_LABELS, "binary_detection")
            speaker_preds = []
            for spk in sorted({r["speaker_id"] for r in test_rows}):
                indices = [i for i, r in enumerate(test_rows) if r["speaker_id"] == spk]
                speaker_preds.append({"speaker_id": spk, "role": "test",
                                     "true_label": test_rows[indices[0]]["class_label"],
                                     "predicted_label": majority_vote([y_pred[i] for i in indices], BINARY_LABELS),
                                     "recording_count": len(indices)})
            speaker_metrics = classification_metrics([r["true_label"] for r in speaker_preds],
                                                      [r["predicted_label"] for r in speaker_preds],
                                                      BINARY_LABELS, "binary_detection")
            output.mkdir(parents=True, exist_ok=True)
            write_csv(output / "recording_predictions.csv", [
                {"recording_id": r["recording_id"], "speaker_id": r["speaker_id"],
                 "true_label": y, "predicted_label": p}
                for r, y, p in zip(test_rows, y_test, y_pred)
            ], ["recording_id", "speaker_id", "true_label", "predicted_label"])
            write_csv(output / "speaker_predictions.csv", speaker_preds,
                      ["speaker_id", "role", "true_label", "predicted_label", "recording_count"])
            write_csv(output / "confusion_matrices.csv",
                      cm_rows(mic, "binary_detection", layer, "recording", recording_metrics["confusion_matrix"], BINARY_LABELS)
                      + cm_rows(mic, "binary_detection", layer, "speaker", speaker_metrics["confusion_matrix"], BINARY_LABELS),
                      ["microphone", "task", "layer", "split", "true_label", "predicted_label", "count"])
            result = {"microphone": mic, "layer": layer, "protocol": "speaker_stratified_80_20",
                      "seed": RANDOM_SEED, "train_speaker_count": len(set(train_speakers) & present),
                      "test_speaker_count": len({r["speaker_id"] for r in test_rows}),
                      "train_recording_count": len(train_rows), "test_recording_count": len(test_rows),
                      "training_variance": variance, "gamma": gamma, "C": C_VALUE,
                      "recording_accuracy": recording_metrics["accuracy"],
                      "recording_macro_precision": recording_metrics["macro_precision"],
                      "recording_macro_recall": recording_metrics["macro_recall"],
                      "recording_macro_f1": recording_metrics["macro_f1"],
                      "recording_sensitivity": recording_metrics["recall"],
                      "recording_specificity": float(recording_metrics["confusion_matrix"][0, 0] /
                          max(1, recording_metrics["confusion_matrix"][0].sum())),
                      "speaker_accuracy": speaker_metrics["accuracy"],
                      "speaker_macro_precision": speaker_metrics["macro_precision"],
                      "speaker_macro_recall": speaker_metrics["macro_recall"],
                      "speaker_macro_f1": speaker_metrics["macro_f1"],
                      "speaker_sensitivity": speaker_metrics["recall"],
                      "speaker_specificity": float(speaker_metrics["confusion_matrix"][0, 0] /
                          max(1, speaker_metrics["confusion_matrix"][0].sum()))}
            aggregate_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
            summaries.append(result)
            write_csv(OUT / "experiment_summary.csv", summaries, list(result.keys()))
    (OUT / "configuration.json").write_text(json.dumps({
        "protocol": "single stratified speaker-level 80:20 split; seed 42 is a local reproducibility choice",
        "paper_does_not_specify_seed_or_repeat_count": True,
        "model_id": "facebook/wav2vec2-base-960h", "model_revision": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
        "classifier": "RBF SVC, C=1, gamma=1/(768*variance(X_train))",
        "elapsed_seconds": time.time() - started, "microphones": [f"M{i}" for i in range(2, 9)],
        "layers": [1, 4, 7, 12], "completed_conditions": len(summaries),
    }, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
