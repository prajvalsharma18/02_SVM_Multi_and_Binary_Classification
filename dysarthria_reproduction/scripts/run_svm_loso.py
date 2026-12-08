from __future__ import annotations

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification.svm_loso import (
    MICROPHONES,
    LAYERS,
    BINARY_LABELS,
    SEVERITY_LABELS,
    C_VALUE,
    D_VALUE,
    RANDOM_SEED,
    read_csv,
    write_csv,
    cm_rows,
    run_experiment,
)


def save_experiment(project_root: Path, result: dict, output_root: Path | None = None) -> dict:
    task = result["task"]
    microphone = result["microphone"]
    layer = result["layer"]
    output_root = output_root or (project_root / "results" / "svm")
    output_dir = output_root / task / microphone / f"layer_{layer}"
    output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(output_dir / "recording_predictions.csv", result["recording_predictions"], [
        "microphone", "layer", "task", "fold_id", "held_out_speaker", "recording_id", "speaker_id",
        "true_label", "predicted_label",
    ])
    write_csv(output_dir / "speaker_predictions.csv", result["speaker_predictions"], [
        "microphone", "layer", "task", "fold_id", "held_out_speaker", "true_label", "predicted_label", "recording_count",
    ])
    write_csv(output_dir / "per_fold_metrics.csv", result["per_fold_metrics"], [
        "microphone", "layer", "task", "fold_id", "held_out_speaker", "train_speaker_count", "test_speaker_count",
        "train_recording_count", "test_recording_count", "training_variance", "gamma", "C", "evaluation_level",
        "accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy", "binary_precision", "binary_recall", "binary_f1",
    ])

    labels = BINARY_LABELS if task == "binary_detection" else SEVERITY_LABELS
    cm_rows_list = []
    cm_rows_list.extend(cm_rows(microphone, task, layer, "recording_aggregated", result["recording_metrics"]["confusion_matrix"], labels))
    cm_rows_list.extend(cm_rows(microphone, task, layer, "speaker_aggregated", result["speaker_metrics"]["confusion_matrix"], labels))
    write_csv(output_dir / "confusion_matrices.csv", cm_rows_list, [
        "microphone", "task", "layer", "split", "true_label", "predicted_label", "count",
    ])

    aggregated = {
        "microphone": microphone,
        "layer": layer,
        "task": task,
        "fold_count": result["fold_count"],
        "recording_count": sum(row["test_recording_count"] for row in result["per_fold_metrics"]),
        "speaker_count": len(result["speaker_predictions"]),
        "elapsed_seconds": result["elapsed_seconds"],
        "recording_accuracy": result["recording_metrics"]["accuracy"],
        "recording_macro_precision": result["recording_metrics"]["macro_precision"],
        "recording_macro_recall": result["recording_metrics"]["macro_recall"],
        "recording_macro_f1": result["recording_metrics"]["macro_f1"],
        "recording_balanced_accuracy": result["recording_metrics"].get("balanced_accuracy", ""),
        "recording_binary_precision": result["recording_metrics"].get("precision", ""),
        "recording_binary_recall": result["recording_metrics"].get("recall", ""),
        "recording_binary_f1": result["recording_metrics"].get("f1", ""),
        "speaker_accuracy": result["speaker_metrics"]["accuracy"],
        "speaker_macro_precision": result["speaker_metrics"]["macro_precision"],
        "speaker_macro_recall": result["speaker_metrics"]["macro_recall"],
        "speaker_macro_f1": result["speaker_metrics"]["macro_f1"],
        "speaker_balanced_accuracy": result["speaker_metrics"].get("balanced_accuracy", ""),
    }

    (output_dir / "aggregated_metrics.json").write_text(json.dumps(aggregated, indent=2, sort_keys=True), encoding="utf-8")
    return aggregated


def main() -> int:
    results_root = PROJECT_ROOT / "results" / "svm"
    results_root.mkdir(parents=True, exist_ok=True)

    started = time.time()
    all_aggregates = []

    for task in ("binary_detection", "severity_classification"):
        for microphone in MICROPHONES:
            for layer in LAYERS:
                print(f"Running {task} {microphone} layer {layer}", flush=True)
                result = run_experiment(PROJECT_ROOT, task, microphone, layer)
                all_aggregates.append(save_experiment(PROJECT_ROOT, result))

    elapsed = time.time() - started
    write_csv(results_root / "experiment_summary.csv", all_aggregates, [
        "microphone", "layer", "task", "fold_count", "recording_count", "speaker_count", "elapsed_seconds",
        "recording_accuracy", "recording_macro_precision", "recording_macro_recall", "recording_macro_f1",
        "recording_balanced_accuracy", "recording_binary_precision", "recording_binary_recall", "recording_binary_f1",
        "speaker_accuracy", "speaker_macro_precision", "speaker_macro_recall", "speaker_macro_f1", "speaker_balanced_accuracy",
    ])

    config = {
        "evaluation_protocol": "LOSO",
        "algorithm": "SVM",
        "kernel": "rbf",
        "C": C_VALUE,
        "gamma_formula": "1 / (D * Var(X))",
        "gamma_variance_scope": "all training recording feature values in current fold",
        "D": D_VALUE,
        "random_seed": RANDOM_SEED,
        "scaling": "none",
        "speaker_majority_vote": "most frequent predicted label; ties broken by project label order",
        "undefined_metrics": "zero_division=0",
        "microphones": list(MICROPHONES),
        "layers": list(LAYERS),
        "binary_fold_count_per_condition": 28,
        "severity_fold_count_per_condition": 15,
        "binary_experiment_count": 16,
        "severity_experiment_count": 16,
        "total_experiment_count": 32,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "extraction_embeddings_reused": True,
        "elapsed_seconds": elapsed,
    }
    (results_root / "experiment_configuration.json").write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")

    print("SVM LOSO run complete")
    print("Experiment configurations:", len(all_aggregates))
    print("Elapsed seconds:", elapsed)
    print("Results:", results_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
