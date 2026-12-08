#!/usr/bin/env python3
"""Run Wav2Vec2 SVM severity LOSPCO using prevalidated existing features."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.svm_loso import (  # noqa: E402
    C_VALUE,
    D_VALUE,
    SEVERITY_LABELS,
    classification_metrics,
    majority_vote,
    train_variance_gamma,
)
from src.evaluation.lospco import read_csv, validate_lospco_manifests  # noqa: E402
from src.evaluation.lospco_data import (  # noqa: E402
    FEATURE_ROOT,
    MICROPHONES,
    inspect_lospco_feature_coverage,
    require_complete_microphone,
)

MODEL_ID = "facebook/wav2vec2-base-960h"
MODEL_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
LAYERS = (1, 4, 7, 12)
OUT = PROJECT_ROOT / "results/paper_reproduction/wav2vec2_severity_lospco_user_exclusions"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def per_class_accuracy(y_true: list[str], cm: np.ndarray) -> dict[str, float]:
    return {
        label: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else 0.0
        for i, label in enumerate(SEVERITY_LABELS)
    }


def per_class_report(cm: np.ndarray) -> list[dict]:
    """Derive precision, recall, F1 and support from a fixed-label confusion matrix."""
    rows = []
    for i, label in enumerate(SEVERITY_LABELS):
        support = int(cm[i, :].sum())
        predicted = int(cm[:, i].sum())
        tp = int(cm[i, i])
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"class": label, "precision": precision, "recall": recall,
                     "f1": f1, "support": support})
    return rows


def preflight_condition(project_root: Path, microphone: str, layer: int,
                        eligible_speakers: set[str]) -> tuple[list[dict], np.ndarray]:
    metadata_path = project_root / FEATURE_ROOT / microphone / "metadata.csv"
    features_path = project_root / FEATURE_ROOT / microphone / f"layer_{layer}.npy"
    if not metadata_path.is_file() or not features_path.is_file():
        raise FileNotFoundError(f"Missing existing feature artifacts for {microphone}/layer {layer}")
    metadata = read_csv(metadata_path)
    if len({row["recording_id"] for row in metadata}) != len(metadata):
        raise ValueError(f"{microphone}: duplicate recording IDs in feature metadata")
    feature = np.load(features_path, mmap_mode="r", allow_pickle=False)
    if feature.shape != (len(metadata), D_VALUE):
        raise ValueError(f"{microphone}/L{layer}: expected {(len(metadata), D_VALUE)}, got {feature.shape}")
    for row in metadata:
        if row.get("model_id") != MODEL_ID or row.get("model_revision") != MODEL_REVISION:
            raise ValueError(f"{microphone}: model metadata mismatch for {row['recording_id']}")
        if row.get("microphone_id") != microphone:
            raise ValueError(f"{microphone}: microphone metadata mismatch for {row['recording_id']}")
        if row.get("layer_number") != "1;4;7;12":
            raise ValueError(f"{microphone}: layer metadata mismatch for {row['recording_id']}")
    selected = [row for row in metadata if row.get("speaker_id") in eligible_speakers]
    if any(row.get("class_label") != "Dysarthric" or row.get("severity_label") not in SEVERITY_LABELS
           for row in selected):
        raise ValueError(f"{microphone}: selected feature rows have invalid severity labels")
    return metadata, feature


def run_condition(project_root: Path, microphone: str, layer: int, fold_rows: list[dict],
                  roster_rows: list[dict]) -> dict:
    roster = {row["speaker_id"]: row for row in roster_rows}
    eligible = {speaker for speaker, row in roster.items() if row["eligibility"] == "eligible"}
    metadata, features = preflight_condition(project_root, microphone, layer, eligible)
    row_by_id = {row["recording_id"]: i for i, row in enumerate(metadata)}
    condition_folds = sorted({row["fold_id"] for row in fold_rows})
    predictions: list[dict] = []
    speaker_predictions: list[dict] = []
    per_fold: list[dict] = []
    fold_confusions: list[dict] = []
    fold_class_reports: list[dict] = []
    started = time.time()

    for fold_id in condition_folds:
        rows = [row for row in fold_rows if row["fold_id"] == fold_id]
        train_speakers = {row["speaker_id"] for row in rows if row["split"] == "train"}
        test_speakers = {row["speaker_id"] for row in rows if row["split"] == "test"}
        if len(train_speakers) != 8 or len(test_speakers) != 4 or train_speakers & test_speakers:
            raise RuntimeError(f"Invalid speaker assignment in {fold_id}; training was not started for this fold")

        train_rows = [row for row in metadata if row["speaker_id"] in train_speakers]
        test_rows = [row for row in metadata if row["speaker_id"] in test_speakers]
        if {row["speaker_id"] for row in train_rows} != train_speakers:
            raise RuntimeError(f"{microphone}/{fold_id}: training recording coverage is incomplete")
        if {row["speaker_id"] for row in test_rows} != test_speakers:
            raise RuntimeError(f"{microphone}/{fold_id}: test recording coverage is incomplete")
        train_indices = [row_by_id[row["recording_id"]] for row in train_rows]
        test_indices = [row_by_id[row["recording_id"]] for row in test_rows]
        X_train = np.asarray(features[train_indices], dtype=np.float32)
        X_test = np.asarray(features[test_indices], dtype=np.float32)
        y_train = [row["severity_label"] for row in train_rows]
        y_true = [row["severity_label"] for row in test_rows]
        if set(y_train) != set(SEVERITY_LABELS):
            raise RuntimeError(f"{fold_id}: training data does not contain all severity classes")
        if len(X_test) == 0:
            raise RuntimeError(f"{microphone}/{fold_id}: no test recordings")

        variance, gamma = train_variance_gamma(X_train)
        classifier = SVC(kernel="rbf", C=C_VALUE, gamma=gamma, random_state=42)
        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_test).tolist()

        fold_recordings: list[dict] = []
        for meta, truth, predicted in zip(test_rows, y_true, y_pred):
            item = {
                "dataset": "UA-Speech", "fold_id": fold_id, "model": "Wav2Vec2-Base",
                "layer": layer, "classifier": "SVM", "microphone": microphone,
                "recording_id": meta["recording_id"], "speaker_id": meta["speaker_id"],
                "block_id": meta["block_id"],
                "true_severity": truth, "predicted_severity": predicted,
            }
            predictions.append(item)
            fold_recordings.append(item)

        fold_metrics = classification_metrics(y_true, y_pred, SEVERITY_LABELS, "severity_classification")
        cm = fold_metrics["confusion_matrix"]
        for speaker in sorted(test_speakers):
            speaker_items = [row for row in fold_recordings if row["speaker_id"] == speaker]
            truths = {row["true_severity"] for row in speaker_items}
            if truths != {roster[speaker]["severity_class"]}:
                raise RuntimeError(f"{fold_id}: inconsistent true label for {speaker}")
            speaker_predictions.append({
                "dataset": "UA-Speech", "fold_id": fold_id, "model": "Wav2Vec2-Base",
                "layer": layer, "classifier": "SVM", "microphone": microphone,
                "speaker_id": speaker, "true_severity": roster[speaker]["severity_class"],
                "predicted_severity": majority_vote(
                    [row["predicted_severity"] for row in speaker_items], SEVERITY_LABELS),
                "recording_count": len(speaker_items),
            })

        per_fold.append({
            "dataset": "UA-Speech", "fold_id": fold_id, "model": "Wav2Vec2-Base",
            "layer": layer, "classifier": "SVM", "microphone": microphone,
            "training_speakers": ";".join(sorted(train_speakers)),
            "testing_speakers": ";".join(sorted(test_speakers)),
            "train_speaker_count": len(train_speakers), "test_speaker_count": len(test_speakers),
            "train_recording_count": len(train_rows), "test_recording_count": len(test_rows),
            "variance_scope": "population variance over all scalar values in this fold's training matrix",
            "training_variance": variance, "gamma": gamma, "C": C_VALUE,
            "recording_accuracy": fold_metrics["accuracy"],
            "recording_macro_f1": fold_metrics["macro_f1"],
            **{f"recording_accuracy_{label.lower().replace(' ', '_')}": val
               for label, val in per_class_accuracy(y_true, cm).items()},
        })
        for i, truth in enumerate(SEVERITY_LABELS):
            for j, predicted in enumerate(SEVERITY_LABELS):
                fold_confusions.append({"fold_id": fold_id, "microphone": microphone, "layer": layer,
                                        "true_severity": truth, "predicted_severity": predicted,
                                        "count": int(cm[i, j])})
        for stats in per_class_report(cm):
            fold_class_reports.append({"fold_id": fold_id, "microphone": microphone,
                                       "layer": layer, **stats})

    pooled = classification_metrics(
        [row["true_severity"] for row in predictions],
        [row["predicted_severity"] for row in predictions],
        SEVERITY_LABELS, "severity_classification",
    )
    speaker_metrics = classification_metrics(
        [row["true_severity"] for row in speaker_predictions],
        [row["predicted_severity"] for row in speaker_predictions],
        SEVERITY_LABELS, "severity_classification",
    )
    fold_accuracies = [row["recording_accuracy"] for row in per_fold]
    mean_fold_accuracy = float(np.mean(fold_accuracies))
    std_fold_accuracy = float(np.std(fold_accuracies, ddof=1)) if len(fold_accuracies) > 1 else 0.0
    return {
        "microphone": microphone, "layer": layer, "fold_count": len(condition_folds),
        "elapsed_seconds": time.time() - started,
        "recording_predictions": predictions, "speaker_predictions": speaker_predictions,
        "per_fold_metrics": per_fold, "fold_confusions": fold_confusions,
        "fold_class_reports": fold_class_reports,
        "recording_metrics": pooled, "speaker_metrics": speaker_metrics,
        "mean_fold_recording_accuracy": mean_fold_accuracy,
        "std_fold_recording_accuracy": std_fold_accuracy,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--microphones", nargs="+", choices=MICROPHONES,
                        default=["M3", "M5", "M6", "M7", "M8"])
    parser.add_argument("--layers", nargs="+", type=int, choices=LAYERS, default=list(LAYERS))
    parser.add_argument("--fold-manifest", type=Path,
                        default=PROJECT_ROOT / "data/splits/severity_lospco_folds.csv")
    parser.add_argument("--roster", type=Path,
                        default=PROJECT_ROOT / "data/splits/severity_lospco_speaker_roster.csv")
    parser.add_argument("--output-root", type=Path, default=OUT)
    args = parser.parse_args()

    if not args.output_root.resolve().is_relative_to(PROJECT_ROOT.resolve()):
        parser.error("LOSPCO outputs must remain inside the existing project")
    if args.output_root.exists():
        parser.error(f"Refusing to overwrite existing LOSPCO output directory: {args.output_root}")
    fold_rows = read_csv(args.fold_manifest)
    roster_rows = read_csv(args.roster)
    fold_summary = validate_lospco_manifests(fold_rows, roster_rows)
    coverage = inspect_lospco_feature_coverage(PROJECT_ROOT, fold_rows, roster_rows)
    for microphone in args.microphones:
        require_complete_microphone(coverage, microphone)

    # Validate every requested feature condition before any classifier is fit.
    eligible = {row["speaker_id"] for row in roster_rows if row["eligibility"] == "eligible"}
    for microphone in args.microphones:
        for layer in args.layers:
            preflight_condition(PROJECT_ROOT, microphone, layer, eligible)

    args.output_root.mkdir(parents=True, exist_ok=False)
    summary_rows = []
    for microphone in args.microphones:
        for layer in args.layers:
            print(f"Running user-exclusion LOSPCO: {microphone} L{layer} ({len(fold_rows) // 12} folds)", flush=True)
            result = run_condition(PROJECT_ROOT, microphone, layer, fold_rows, roster_rows)
            condition_dir = args.output_root / microphone / f"layer_{layer}"
            condition_dir.mkdir(parents=True, exist_ok=False)
            write_csv(condition_dir / "recording_predictions.csv", result["recording_predictions"], [
                "dataset", "fold_id", "model", "layer", "classifier", "microphone", "recording_id",
                "speaker_id", "block_id", "true_severity", "predicted_severity",
            ])
            write_csv(condition_dir / "speaker_predictions.csv", result["speaker_predictions"], [
                "dataset", "fold_id", "model", "layer", "classifier", "microphone", "speaker_id",
                "true_severity", "predicted_severity", "recording_count",
            ])
            write_csv(condition_dir / "per_fold_metrics.csv", result["per_fold_metrics"], list(result["per_fold_metrics"][0]))
            write_csv(condition_dir / "confusion_matrices.csv", result["fold_confusions"], [
                "fold_id", "microphone", "layer", "true_severity", "predicted_severity", "count",
            ])
            write_csv(condition_dir / "per_fold_classification_report.csv", result["fold_class_reports"], [
                "fold_id", "microphone", "layer", "class", "precision", "recall", "f1", "support",
            ])
            cm = result["recording_metrics"]["confusion_matrix"]
            pooled_per_class = per_class_accuracy(
                [row["true_severity"] for row in result["recording_predictions"]], cm)
            speaker_cm = result["speaker_metrics"]["confusion_matrix"]
            aggregate_confusions = []
            for unit, matrix in (("recording", cm), ("speaker_majority", speaker_cm)):
                for i, truth in enumerate(SEVERITY_LABELS):
                    for j, predicted in enumerate(SEVERITY_LABELS):
                        aggregate_confusions.append({"evaluation_unit": unit, "true_severity": truth,
                                                     "predicted_severity": predicted,
                                                     "count": int(matrix[i, j])})
            write_csv(condition_dir / "aggregate_confusion_matrix.csv", aggregate_confusions,
                      ["evaluation_unit", "true_severity", "predicted_severity", "count"])
            aggregate_report = []
            for unit, matrix in (("recording", cm), ("speaker_majority", speaker_cm)):
                aggregate_report.extend({"evaluation_unit": unit, **stats}
                                        for stats in per_class_report(matrix))
            write_csv(condition_dir / "aggregate_classification_report.csv", aggregate_report,
                      ["evaluation_unit", "class", "precision", "recall", "f1", "support"])
            summary = {
                "dataset": "UA-Speech", "model": "Wav2Vec2-Base", "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION, "layer": layer, "classifier": "SVM",
                "microphone": microphone, "fold_count": result["fold_count"],
                "eligible_speaker_count": fold_summary["eligible_speaker_count"],
                "unique_recording_count": len({r["recording_id"] for r in result["recording_predictions"]}),
                "recording_prediction_count_repeated_across_folds": len(result["recording_predictions"]),
                "speaker_prediction_count_repeated_across_folds": len(result["speaker_predictions"]),
                "mean_fold_recording_accuracy": result["mean_fold_recording_accuracy"],
                "std_fold_recording_accuracy_sample": result["std_fold_recording_accuracy"],
                "pooled_recording_accuracy": result["recording_metrics"]["accuracy"],
                "pooled_recording_macro_f1": result["recording_metrics"]["macro_f1"],
                "pooled_recording_per_class_accuracy": json.dumps(pooled_per_class, sort_keys=True),
                "pooled_speaker_accuracy": result["speaker_metrics"]["accuracy"],
                "pooled_speaker_macro_f1": result["speaker_metrics"]["macro_f1"],
                "aggregation_note": "No cross-microphone averaging; both mean-fold and pooled repeated-recording metrics are reported. Paper aggregation unit is unspecified.",
                "gamma_formula": "1 / (D * Var(X_train))",
                "gamma_variance_scope": "population variance over all scalar values in each fold's training matrix",
                "scaling": "none", "C": C_VALUE, "elapsed_seconds": result["elapsed_seconds"],
            }
            with (condition_dir / "summary.json").open("x", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, sort_keys=True)
                handle.write("\n")
            summary_rows.append(summary)

    write_csv(args.output_root / "experiment_summary.csv", summary_rows, list(summary_rows[0]))
    config = {
        "evaluation_protocol": "81-fold Cartesian LOSPCO with four severity classes",
        "exclusion_source": "user-supplied task request; not author-confirmed IDs",
        "excluded_speakers": {"M01": "Very Low", "M09": "High", "M14": "High"},
        "paper_confirms_exact_exclusion_ids": False,
        "fold_manifest": str(args.fold_manifest), "speaker_roster": str(args.roster),
        "fold_count": fold_summary["fold_count"], "microphones": args.microphones,
        "layers": args.layers, "classifier": "RBF SVC; C=1; gamma=1/(D*population_variance(X_train))",
        "variance_scope": "all scalar feature values in the training recording matrix for each fold",
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "aggregation": "per microphone; do not average microphones; report mean-fold and pooled repeated-recording metrics",
        "paper_metric_aggregation_exactly_reproduced": False,
        "cnn_status": "blocked: exact architecture is not specified by the paper and no existing CNN implementation was found",
        "distilalhubert_status": "blocked: no DistilALHuBERT feature set/checkpoint configuration is available in this project",
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__, "elapsed_seconds": sum(r["elapsed_seconds"] for r in summary_rows),
    }
    with (args.output_root / "configuration.json").open("x", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"LOSPCO conditions complete: {len(summary_rows)}; outputs: {args.output_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
