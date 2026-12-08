from __future__ import annotations

import csv
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC


MICROPHONES = ("M3", "M5", "M6", "M7")
LAYERS = (1, 4, 7, 12)
BINARY_LABELS = ("Healthy", "Dysarthric")
SEVERITY_LABELS = ("Very Low", "Low", "Medium", "High")
C_VALUE = 1.0
D_VALUE = 768
RANDOM_SEED = 42


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_variance_gamma(training_features: np.ndarray) -> tuple[float, float]:
    variance = float(np.var(training_features, axis=None, ddof=0, dtype=np.float64))
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError(f"Training variance must be positive and finite; got {variance}")
    gamma = 1.0 / (D_VALUE * variance)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"Computed gamma is invalid: {gamma}")
    return variance, gamma


def majority_vote(predictions: list[str], label_order: tuple[str, ...]) -> str:
    counts = Counter(predictions)
    highest = max(counts.values())
    for label in label_order:
        if counts[label] == highest:
            return label
    raise RuntimeError("Majority vote could not select a label")


def classification_metrics(y_true: list[str], y_pred: list[str], labels: tuple[str, ...], task: str) -> dict:
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))
    recall = float(recall_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(labels)).astype(int)
    result = {
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "confusion_matrix": cm,
    }
    if task == "binary_detection":
        binary_precision = float(precision_score(y_true, y_pred, labels=list(labels), average="binary", pos_label="Dysarthric", zero_division=0))
        binary_recall = float(recall_score(y_true, y_pred, labels=list(labels), average="binary", pos_label="Dysarthric", zero_division=0))
        binary_f1 = float(f1_score(y_true, y_pred, labels=list(labels), average="binary", pos_label="Dysarthric", zero_division=0))
        result.update({
            "precision": binary_precision,
            "recall": binary_recall,
            "f1": binary_f1,
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        })
    return result


def cm_rows(microphone: str, task: str, layer: int, split_name: str, cm: np.ndarray, labels: tuple[str, ...]) -> list[dict]:
    rows = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            rows.append({
                "microphone": microphone,
                "task": task,
                "layer": layer,
                "split": split_name,
                "true_label": true_label,
                "predicted_label": pred_label,
                "count": int(cm[i, j]),
            })
    return rows


def validate_fold_inputs(task: str, held_speaker: str, train_speakers: set[str], metadata: list[dict]) -> None:
    if held_speaker in train_speakers:
        raise RuntimeError(f"Leakage: held-out speaker {held_speaker} is in training speakers")

    held_rows = [row for row in metadata if row["speaker_id"] == held_speaker]
    train_rows = [row for row in metadata if row["speaker_id"] in train_speakers]

    if not held_rows:
        raise RuntimeError(f"No test recordings found for held-out speaker {held_speaker}")
    if not train_rows:
        raise RuntimeError(f"No training recordings found for training speakers")

    held_paths = {row["recording_id"] for row in held_rows}
    train_paths = {row["recording_id"] for row in train_rows}
    if held_paths & train_paths:
        raise RuntimeError(f"Recording overlap found between train and test: {held_speaker}")

    held_speakers = {row["speaker_id"] for row in held_rows}
    train_speaker_set = {row["speaker_id"] for row in train_rows}
    if held_speakers != {held_speaker}:
        raise RuntimeError(f"Test population contains unexpected speakers: {held_speakers}")
    if train_speaker_set != train_speakers:
        raise RuntimeError("Training recording metadata speaker set does not match canonical train speakers")

    if task == "severity_classification":
        all_severity_rows = held_rows + train_rows
        if any(not row["severity_label"] for row in all_severity_rows):
            raise RuntimeError("Severity experiment encountered missing severity label")
        if any(row["class_label"] != "Dysarthric" for row in all_severity_rows):
            raise RuntimeError("Healthy speaker or row entered severity experiment")


def run_experiment(project_root: Path, task: str, microphone: str, layer: int, fold_id: str | None = None,
                   fold_path: Path | None = None) -> dict:
    if task == "binary_detection":
        default_fold_path = project_root / "data" / "splits" / "binary_loso_folds.csv"
        labels = BINARY_LABELS
    elif task == "severity_classification":
        default_fold_path = project_root / "data" / "splits" / "severity_loso_folds.csv"
        labels = SEVERITY_LABELS
    else:
        raise ValueError(f"Unknown task: {task}")

    fold_rows = read_csv(fold_path or default_fold_path)
    metadata = read_csv(project_root / "features" / "wav2vec2_base_960h" / microphone / "metadata.csv")
    features = np.load(project_root / "features" / "wav2vec2_base_960h" / microphone / f"layer_{layer}.npy",
                       mmap_mode="r", allow_pickle=False)

    if features.shape[0] != len(metadata):
        raise RuntimeError(f"Feature/metadata row mismatch: {features.shape[0]} != {len(metadata)}")
    if features.shape[1] != D_VALUE:
        raise RuntimeError(f"Unexpected feature dimension: {features.shape}")
    if not np.isfinite(features).all():
        raise RuntimeError(f"Non-finite feature values found: {microphone}/layer {layer}")

    row_by_recording_id = {row["recording_id"]: (index, row) for index, row in enumerate(metadata)}
    if len(row_by_recording_id) != len(metadata):
        raise RuntimeError("Duplicate recording IDs in embedding metadata")

    fold_ids = sorted(set(row["fold_id"] for row in fold_rows if row["experiment"] == task))
    recording_prediction_rows = []
    speaker_prediction_rows = []
    per_fold_rows = []

    started = time.time()
    for current_fold_id in fold_ids:
        if fold_id is not None and current_fold_id != fold_id:
            continue  # Skip this fold, only run the specified fold_id

        fold = [row for row in fold_rows if row["experiment"] == task and row["fold_id"] == current_fold_id]
        test_rows = [row for row in fold if row["role"] == "test"]
        train_rows = [row for row in fold if row["role"] == "train"]
        if len(test_rows) != 1:
            raise RuntimeError(f"{task}/{current_fold_id}: expected one test speaker")

        held_speaker = test_rows[0]["speaker_id"]
        train_speakers = {row["speaker_id"] for row in train_rows}

        validate_fold_inputs(task, held_speaker, train_speakers, metadata)

        train_recording_rows = [row for row in metadata if row["speaker_id"] in train_speakers]
        test_recording_rows = [row for row in metadata if row["speaker_id"] == held_speaker]

        train_indices = [row_by_recording_id[row["recording_id"]][0] for row in train_recording_rows]
        test_indices = [row_by_recording_id[row["recording_id"]][0] for row in test_recording_rows]
        X_train = np.asarray(features[train_indices], dtype=np.float32)
        X_test = np.asarray(features[test_indices], dtype=np.float32)

        if task == "binary_detection":
            y_train = [row["class_label"] for row in train_recording_rows]
            y_test = [row["class_label"] for row in test_recording_rows]
        else:
            y_train = [row["severity_label"] for row in train_recording_rows]
            y_test = [row["severity_label"] for row in test_recording_rows]

        if set(y_train) != set(labels):
            raise RuntimeError(f"{task}/{current_fold_id}: training labels {set(y_train)} do not match required labels {set(labels)}")

        variance, gamma = train_variance_gamma(X_train)
        svm = SVC(kernel="rbf", C=C_VALUE, gamma=gamma, random_state=RANDOM_SEED)
        svm.fit(X_train, y_train)
        y_pred = svm.predict(X_test).tolist()

        for meta_row, true_label, pred_label in zip(test_recording_rows, y_test, y_pred):
            recording_prediction_rows.append({
                "microphone": microphone,
                "layer": layer,
                "task": task,
                "fold_id": current_fold_id,
                "held_out_speaker": held_speaker,
                "recording_id": meta_row["recording_id"],
                "speaker_id": meta_row["speaker_id"],
                "true_label": true_label,
                "predicted_label": pred_label,
            })

        if y_pred:
            speaker_pred = majority_vote(y_pred, labels)
        else:
            raise RuntimeError(f"No predictions produced for {task}/{current_fold_id}")
        speaker_true = y_test[0]
        speaker_prediction_rows.append({
            "microphone": microphone,
            "layer": layer,
            "task": task,
            "fold_id": current_fold_id,
            "held_out_speaker": held_speaker,
            "true_label": speaker_true,
            "predicted_label": speaker_pred,
            "recording_count": len(y_test),
        })

        recording_metrics = classification_metrics(y_test, y_pred, labels, task)
        cm_recording = recording_metrics["confusion_matrix"]

        per_fold_rows.append({
            "microphone": microphone,
            "layer": layer,
            "task": task,
            "fold_id": current_fold_id,
            "held_out_speaker": held_speaker,
            "train_speaker_count": len(train_speakers),
            "test_speaker_count": 1,
            "train_recording_count": len(X_train),
            "test_recording_count": len(X_test),
            "training_variance": variance,
            "gamma": gamma,
            "C": C_VALUE,
            "evaluation_level": "recording",
            "accuracy": recording_metrics["accuracy"],
            "macro_precision": recording_metrics["macro_precision"],
            "macro_recall": recording_metrics["macro_recall"],
            "macro_f1": recording_metrics["macro_f1"],
            "balanced_accuracy": recording_metrics.get("balanced_accuracy", ""),
            "binary_precision": recording_metrics.get("precision", ""),
            "binary_recall": recording_metrics.get("recall", ""),
            "binary_f1": recording_metrics.get("f1", ""),
        })

    elapsed = time.time() - started

    true_recordings = [row["true_label"] for row in recording_prediction_rows]
    pred_recordings = [row["predicted_label"] for row in recording_prediction_rows]
    recording_metrics = classification_metrics(true_recordings, pred_recordings, labels, task)

    true_speakers = [row["true_label"] for row in speaker_prediction_rows]
    pred_speakers = [row["predicted_label"] for row in speaker_prediction_rows]
    speaker_metrics = classification_metrics(true_speakers, pred_speakers, labels, task)

    return {
        "microphone": microphone,
        "layer": layer,
        "task": task,
        "elapsed_seconds": elapsed,
        "fold_count": len(per_fold_rows),
        "recording_predictions": recording_prediction_rows,
        "speaker_predictions": speaker_prediction_rows,
        "per_fold_metrics": per_fold_rows,
        "recording_metrics": recording_metrics,
        "speaker_metrics": speaker_metrics,
    }
