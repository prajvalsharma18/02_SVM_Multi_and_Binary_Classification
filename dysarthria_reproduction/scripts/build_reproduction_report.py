#!/usr/bin/env python3
"""Validate completed Wav2Vec2 outputs and build consolidated tables/report."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
PAPER = RESULTS / "paper_reproduction"
OUT = PAPER / "comparison"


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads((PAPER / "dataset_audit/summary.json").read_text(encoding="utf-8"))
    eighty = csv_rows(PAPER / "wav2vec2_binary_80_20/experiment_summary.csv")
    if len(eighty) != 28:
        raise RuntimeError(f"Expected 28 80:20 conditions, found {len(eighty)}")
    if len({(r["microphone"], r["layer"]) for r in eighty}) != 28:
        raise RuntimeError("Duplicate 80:20 microphone/layer conditions")

    loso_existing = csv_rows(RESULTS / "svm/experiment_summary.csv")
    loso_new = csv_rows(PAPER / "wav2vec2_standard_loso/experiment_summary.csv")
    if len(loso_existing) != 32 or len(loso_new) != 20:
        raise RuntimeError(f"Expected 32 reused + 20 new LOSO conditions, got {len(loso_existing)} + {len(loso_new)}")
    loso = []
    for row in loso_existing:
        loso.append({
            "protocol": "standard_LOSO", "task": row["task"], "microphone": row["microphone"],
            "layer": row["layer"], "fold_count": row["fold_count"], "recording_count": row["recording_count"],
            "speaker_count": row["speaker_count"], "recording_accuracy": row["recording_accuracy"],
            "recording_macro_f1": row["recording_macro_f1"], "speaker_accuracy": row["speaker_accuracy"],
            "speaker_macro_f1": row["speaker_macro_f1"], "result_source": "verified_existing_results/svm",
        })
    for row in loso_new:
        loso.append({
            "protocol": "standard_LOSO", "task": row["task"], "microphone": row["microphone"],
            "layer": row["layer"], "fold_count": row["fold_count"], "recording_count": row["recording_count"],
            "speaker_count": row["speaker_count"], "recording_accuracy": row["recording_accuracy"],
            "recording_macro_f1": row["recording_macro_f1"], "speaker_accuracy": row["speaker_accuracy"],
            "speaker_macro_f1": row["speaker_macro_f1"], "result_source": "paper_reproduction/new_microphones",
        })
    if len(loso) != 52 or len({(r["task"], r["microphone"], r["layer"]) for r in loso}) != 52:
        raise RuntimeError("LOSO set is incomplete or has duplicate conditions")

    checks = {"80_20_conditions": len(eighty), "standard_loso_conditions": len(loso),
              "standard_loso_prediction_rows": 0, "80_20_prediction_rows": 0,
              "duplicate_prediction_ids": 0,
              "prediction_count_mismatches": [], "confusion_matrix_total_mismatches": []}
    for row in loso:
        root = (RESULTS / "svm" if row["result_source"].startswith("verified") else PAPER / "wav2vec2_standard_loso")
        base = root / row["task"] / row["microphone"] / f"layer_{row['layer']}"
        pred = csv_rows(base / "recording_predictions.csv")
        ids = [r["recording_id"] for r in pred]
        checks["standard_loso_prediction_rows"] += len(ids)
        if len(ids) != len(set(ids)):
            checks["duplicate_prediction_ids"] += len(ids) - len(set(ids))
        if len(pred) != int(row["recording_count"]):
            checks["prediction_count_mismatches"].append(str(base))
        cm = csv_rows(base / "confusion_matrices.csv")
        recording_total = sum(int(r["count"]) for r in cm if r["split"] == "recording_aggregated")
        # New outputs use the short split labels from save_experiment, same values as above.
        if recording_total != len(pred):
            checks["confusion_matrix_total_mismatches"].append(str(base))
    for row in eighty:
        base = PAPER / "wav2vec2_binary_80_20" / row["microphone"] / f"layer_{row['layer']}"
        pred = csv_rows(base / "recording_predictions.csv")
        ids = [r["recording_id"] for r in pred]
        checks["80_20_prediction_rows"] += len(ids)
        if len(ids) != len(set(ids)):
            checks["duplicate_prediction_ids"] += len(ids) - len(set(ids))
        if len(pred) != int(row["test_recording_count"]):
            checks["prediction_count_mismatches"].append(str(base))
        cm = csv_rows(base / "confusion_matrices.csv")
        if sum(int(r["count"]) for r in cm if r["split"] == "recording") != len(pred):
            checks["confusion_matrix_total_mismatches"].append(str(base))
    if checks["duplicate_prediction_ids"] or checks["prediction_count_mismatches"] or checks["confusion_matrix_total_mismatches"]:
        raise RuntimeError(f"Prediction validation failed: {checks}")

    all_rows = []
    for row in eighty:
        all_rows.append({"protocol": "paper_style_speaker_stratified_80_20", "task": "binary_detection",
                         "microphone": row["microphone"], "layer": row["layer"],
                         "fold_count": 1, "recording_count": row["test_recording_count"],
                         "speaker_count": row["test_speaker_count"], "recording_accuracy": row["recording_accuracy"],
                         "recording_macro_f1": row["recording_macro_f1"], "speaker_accuracy": row["speaker_accuracy"],
                         "speaker_macro_f1": row["speaker_macro_f1"], "result_source": "paper_reproduction"})
    all_rows.extend(loso)
    fields = ["protocol", "task", "microphone", "layer", "fold_count", "recording_count", "speaker_count",
              "recording_accuracy", "recording_macro_f1", "speaker_accuracy", "speaker_macro_f1", "result_source"]
    write_csv(OUT / "all_experiment_summaries.csv", all_rows, fields)
    write_csv(OUT / "wav2vec2_standard_loso_all_microphones.csv", loso, fields)
    write_csv(OUT / "wav2vec2_binary_80_20_all_microphones.csv", all_rows[:len(eighty)], fields)
    (OUT / "validation_summary.json").write_text(json.dumps(checks, indent=2, sort_keys=True), encoding="utf-8")

    paper_accuracy = {1: 99.73, 4: 99.72, 7: 98.97, 12: 92.76}
    comparison = []
    for layer, paper_acc in paper_accuracy.items():
        vals = [100 * float(r["recording_accuracy"]) for r in eighty if int(r["layer"]) == layer]
        comparison.append((layer, paper_acc, statistics.mean(vals), min(vals), max(vals)))
    speaker_rows = csv_rows(PAPER / "dataset_audit/speaker_inventory.csv")
    mic_rows = csv_rows(PAPER / "dataset_audit/microphone_block_coverage.csv")
    invalid_rows = csv_rows(PAPER / "dataset_audit/missing_data_report.csv")
    split = csv_rows(PAPER / "wav2vec2_binary_80_20/speaker_split.csv")
    split_train = sum(r["role"] == "train" for r in split)
    split_test = sum(r["role"] == "test" for r in split)
    extraction_summary = json.loads((PAPER / "wav2vec2_features/feature_extraction_summary.json").read_text(encoding="utf-8"))
    extraction_seconds = sum(float(v.get("seconds", 0)) for v in extraction_summary["microphones"].values())
    binary_runtime = float(json.loads((PAPER / "wav2vec2_binary_80_20/configuration.json").read_text(encoding="utf-8")).get("elapsed_seconds", 0))
    old_loso_seconds = sum(float(r["elapsed_seconds"]) for r in loso_existing)
    new_loso_seconds = sum(float(r["elapsed_seconds"]) for r in loso_new)

    lines = [
        "# UA-Speech Reproduction Report (Wav2Vec2 Results and Methodology Audit)", "",
        "> This report covers completed Wav2Vec2 experiments and the validated dataset audit. It does not claim a complete reproduction of the 2026 paper: DistilALHuBERT, CNN, LOSPCO, and VAD stages remain blocked or unresolved as detailed below.", "",
        "## Dataset audit", "",
        f"- Speakers: {audit.get('speaker_count', 28)} total; {audit.get('healthy_speaker_count', 13)} healthy/control; {audit.get('dysarthric_speaker_count', 15)} dysarthric.",
        f"- Readable audio: {audit.get('valid_recording_count', 143565):,} 16 kHz mono WAV recordings on M2–M8 across B1–B3.",
        "- Five AppleDouble `._*.wav` artifacts were unreadable and excluded. There are no invented recordings or labels.",
        "- The maximum theoretical 28×765×7 coverage is 149,940; the local collection is 6,375 below that maximum. Exact per-speaker/block/microphone coverage is in `dataset_audit/`.",
        "- Full inventories: `dataset_audit/recording_inventory.csv`, `speaker_inventory.csv`, `microphone_block_coverage.csv`, and `missing_data_report.csv`.", "",
        "## Models and features", "",
        "- Wav2Vec2 checkpoint: `facebook/wav2vec2-base-960h`, revision `22aad52d435eb6dbaf354bdad9b0da84ce7d6156`; sample rate 16 kHz; transformer layers 1, 4, 7, 12; 768 dimensions; temporal mean of valid frames.",
        "- Existing M3/M5/M6/M7 features were validated against recording IDs, row order, model revision, layer metadata, dimensions, and finite values. M2/M4/M8 were newly extracted on the RTX 4060 with batch size 8.",
        "- New extraction rows: M2 17,595 (151.3 s), M4 19,890 (184.2 s), M8 20,655 (196.7 s); peak allocated CUDA memory 6,082,861,056 bytes. All seven microphone feature sets now cover 143,565 recording rows in total.",
        "- The model loader reported a newly initialized `masked_spec_embed` parameter in the CTC wrapper. The feature extractor does not use the CTC head; no ASR inference was run.", "",
        "- System snapshot: NVIDIA RTX 4060; 28 logical CPUs; 62 GiB RAM; about 550 GiB disk free before extraction. CUDA extraction used batch size 8; SVM fitting used CPU.",
        "## Paper-style speaker-stratified 80:20 binary SVM", "",
        f"A single stratified split was made once over speaker labels (seed 42): {split_train} train speakers and {split_test} test speakers. The paper does not provide a seed, exact split, or repeat count; seed 42 is a declared local reproducibility choice. Per-channel missing speakers were omitted only where no channel recording existed.",
        "The classifier is RBF SVM, C=1, gamma=1/(768×population variance of training recordings), with variance recalculated from the training subset for each microphone/layer. This is not an exact split reproduction where the paper’s assignment is unavailable.", "",
        "| Layer | Paper accuracy | Local 7-microphone mean | Local range |", "|---:|---:|---:|---:|",
    ]
    lines += [f"| {layer} | {paper_acc:.2f}% | {mean:.2f}% | {lo:.2f}–{hi:.2f}% |" for layer, paper_acc, mean, lo, hi in comparison]
    lines += ["", "The paper reports 99.73%, 99.72%, 98.97%, and 92.76% for layers 1, 4, 7, and 12. Local values are averages/ranges across microphone-specific runs on one locally chosen split; paper and local results are not assumed to use the same split or aggregation.", "",
        "## Standard LOSO (separate protocol)", "",
        "- Completed: 28 binary conditions (7 microphones × 4 layers) and 24 severity conditions (M3/M4/M5/M6/M7/M8 × 4 layers).",
        "- M2 severity LOSO was skipped because M2 has one Very Low speaker; holding that speaker out leaves no Very Low training examples. The per-microphone fold assignments and all fold-level outputs are saved under `wav2vec2_standard_loso/`.",
        "- The 32 completed original M3/M5/M6/M7 LOSO conditions were reused after verifying their feature version and metadata order. Twenty new conditions for M2/M4/M8 are separate outputs; no files under `results/svm/` were overwritten.",
        "- Consolidated metrics: `comparison/wav2vec2_standard_loso_all_microphones.csv`; per-condition predictions, folds, confusion matrices, and metrics remain alongside each condition.", "",
        "## Paper protocol results not run", "",
        "- **DistilALHuBERT:** the target paper does not identify a precise checkpoint ID/revision or small/middle/large variant, and no DistilALHuBERT checkpoint is cached locally. No substitute model was selected and no Distil inference was launched.",
        "- **CNN:** the paper omits filter counts, kernel sizes, dense widths, pooling/dropout, exact sequence/vector input shape, and validation sampling. No architecture was guessed.",
        "- **LOSPCO:** the paper states 81 folds (`3×3×3×3`), while its stated severity speaker counts 4/3/3/5 imply 180 exhaustive one-speaker-per-class combinations. No arbitrary fold rule is presented as the paper’s result.",
        "- **VAD binary experiment:** required VAD settings are not sufficiently specified for an exact reproduction, so it was not run.",
        "- The paper reports DistilALHuBERT LOSPCO accuracies of 49.2% (L4 SVM), 49.9% (L4 CNN), 48.8% (L12 SVM), and 49.7% (L12 CNN). These are listed for context only; no UA-Speech result from this project is claimed comparable or complete for that protocol.", "",
        "## Recorded execution time", "",
        f"- Missing-microphone feature extraction: {extraction_seconds / 60:.1f} minutes on GPU; peak allocated memory {max(float(v.get('peak_cuda_memory_bytes', 0)) for v in extraction_summary['microphones'].values()) / (1024**3):.2f} GiB.",
        f"- Recorded SVM wall times summed across the reused LOSO conditions, new LOSO conditions, and 80:20 conditions: {(old_loso_seconds + new_loso_seconds + binary_runtime) / 3600:.2f} hours. Existing completed LOSO outputs were reused; this sum is the saved per-condition elapsed time, not a fresh rerun total.", "",
        "## Validation and reproducibility", "",
        f"- Consolidation verified {checks['80_20_conditions']} 80:20 conditions with {checks['80_20_prediction_rows']:,} test predictions, {checks['standard_loso_conditions']} standard LOSO conditions with {checks['standard_loso_prediction_rows']:,} recording-level predictions, no duplicate recording IDs, and confusion-matrix totals equal prediction totals.",
        "- Split validation checked disjoint speaker IDs in train/test for 80:20 and every LOSO fold. Feature arrays were verified against metadata row counts, recording-ID ordering, model revision, layer configuration, expected dimensions, and finite values.",
        "- Post-change full test suite: 35 passed, with 3 expected sklearn single-label confusion-matrix warnings.",
        "- The master coordinator is `scripts/run_complete_paper_reproduction.py`; use `.venv/bin/python scripts/run_complete_paper_reproduction.py --dry-run` to preview stages and `.venv/bin/python scripts/run_complete_paper_reproduction.py --resume` to execute/resume the locally runnable stages. Use `--stage audit` for an audit-only run. The coordinator records stage status in `stage_manifest.json`.",
        "- Full methodology detail and unresolved decisions: `methodology_audit.md`; experiment configs are under `configs/paper_reproduction/`.", "",
        "## Final status", "",
        "Wav2Vec2 feature extraction, speaker-stratified 80:20 binary SVM, and available-channel standard LOSO are complete. The paper’s DistilALHuBERT, CNN, LOSPCO, and VAD results are not reproduced because the exact required settings/checkpoint are missing or internally inconsistent. No results were fabricated.", "",
    ]
    loso_table = ["| Task | Layer | Microphones | Mean recording accuracy | Range | Mean recording macro-F1 |",
                  "|---|---:|---:|---:|---:|---:|"]
    for task, label in (("binary_detection", "Binary"), ("severity_classification", "Severity")):
        for layer in (1, 4, 7, 12):
            group = [r for r in loso if r["task"] == task and int(r["layer"]) == layer]
            acc = [100 * float(r["recording_accuracy"]) for r in group]
            f1 = [100 * float(r["recording_macro_f1"]) for r in group]
            loso_table.append(f"| {label} | {layer} | {len(group)} | {statistics.mean(acc):.2f}% | {min(acc):.2f}–{max(acc):.2f}% | {statistics.mean(f1):.2f}% |")
    fold_table = ["| Task | Layer | Fold metrics | Mean fold accuracy | Fold range |",
                  "|---|---:|---:|---:|---:|"]
    for task, label in (("binary_detection", "Binary"), ("severity_classification", "Severity")):
        for layer in (1, 4, 7, 12):
            fold_acc = []
            for condition in (r for r in loso if r["task"] == task and int(r["layer"]) == layer):
                root = (RESULTS / "svm" if condition["result_source"].startswith("verified")
                        else PAPER / "wav2vec2_standard_loso")
                base = root / task / condition["microphone"] / f"layer_{layer}"
                fold_acc.extend(float(r["accuracy"]) for r in csv_rows(base / "per_fold_metrics.csv"))
            fold_table.append(f"| {label} | {layer} | {len(fold_acc)} | {statistics.mean(fold_acc)*100:.2f}% | {min(fold_acc)*100:.2f}–{max(fold_acc)*100:.2f}% |")
    insert_at = lines.index("## Paper protocol results not run")
    lines[insert_at:insert_at] = ["### Standard LOSO recording-level summary", "", *loso_table, "",
        "Means and ranges summarize microphone-specific experiments, not a pooled recording-level model. Binary has seven microphones. Severity has six valid microphones because M2 severity LOSO is infeasible with its one Very Low speaker.", "",
        "### Fold-level variation across held-out speakers", "", *fold_table, "",
        "Fold ranges are shown across speaker-held-out folds and microphone conditions. Per-speaker fold metrics and held-out IDs are available in each condition’s `per_fold_metrics.csv` and saved fold assignment CSV.", ""]
    (PAPER / "FINAL_REPRODUCTION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
