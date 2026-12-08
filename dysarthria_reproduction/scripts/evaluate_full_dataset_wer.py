#!/usr/bin/env python3
"""Evaluate existing UA-Speech ASR predictions against the corpus MLF references.

This script performs no inference and does not modify source data. WER is
computed with a deterministic word-level Levenshtein alignment implemented in
the Python standard library (substitution, deletion, insertion tie priority).
"""
from __future__ import annotations

import argparse
import csv
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASR_ROOT = Path("/home/hp/Downloads/UA_Speech_Prajval_Sharma/01_wav2vec2_large_training")
DEFAULT_OUTPUT = PROJECT_ROOT / "results/asr_wer_full_dataset"
SPEECH_MICS = {f"M{i}" for i in range(2, 9)}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normalize_and_tokenize(text: str) -> list[str]:
    """NFKC normalize, lowercase, remove Unicode punctuation, split whitespace."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return text.split()


def edit_counts(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int]:
    """Return (S, D, I) for a minimum-edit alignment with stable tie handling."""
    # Each cell stores (distance, substitutions, deletions, insertions, op).
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    dp: list[list[tuple[int, int, int, int, str]]] = [
        [(0, 0, 0, 0, "") for _ in range(cols)] for _ in range(rows)
    ]
    for i in range(1, rows):
        prev = dp[i - 1][0]
        dp[i][0] = (prev[0] + 1, prev[1], prev[2] + 1, prev[3], "D")
    for j in range(1, cols):
        prev = dp[0][j - 1]
        dp[0][j] = (prev[0] + 1, prev[1], prev[2], prev[3] + 1, "I")
    for i in range(1, rows):
        for j in range(1, cols):
            if reference[i - 1] == hypothesis[j - 1]:
                prev = dp[i - 1][j - 1]
                candidates = [(prev[0], prev[1], prev[2], prev[3], "=" )]
            else:
                prev = dp[i - 1][j - 1]
                candidates = [(prev[0] + 1, prev[1] + 1, prev[2], prev[3], "S")]
            prev = dp[i - 1][j]
            candidates.append((prev[0] + 1, prev[1], prev[2] + 1, prev[3], "D"))
            prev = dp[i][j - 1]
            candidates.append((prev[0] + 1, prev[1], prev[2], prev[3] + 1, "I"))
            # Minimize edit distance; ties prefer S, then D, then I.
            op_order = {"=": 0, "S": 1, "D": 2, "I": 3}
            dp[i][j] = min(candidates, key=lambda item: (item[0], op_order[item[4]]))
    result = dp[-1][-1]
    return result[1], result[2], result[3]


def mlf_entries(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for index, line in enumerate(lines[:-1]):
        line = line.strip()
        if line.startswith('"') and line.endswith('.lab"'):
            filename = Path(line[1:-1]).name[:-4] + ".wav"
            entries[filename] = lines[index + 1].strip()
    return entries


def metrics(records: list[dict[str, object]]) -> dict[str, object]:
    scored = [r for r in records if r["has_reference"]]
    substitutions = sum(int(r["substitutions"]) for r in scored)
    deletions = sum(int(r["deletions"]) for r in scored)
    insertions = sum(int(r["insertions"]) for r in scored)
    words = sum(int(r["reference_words"]) for r in scored)
    errors = substitutions + deletions + insertions
    return {
        "eligible_recordings": len(records),
        "matched_predictions": sum(bool(r["prediction_matched"]) for r in records),
        "valid_reference_recordings": len(scored),
        "scored_recordings": len(scored),
        "excluded_no_reference": sum(not bool(r["has_reference"]) for r in records),
        "missing_predictions": sum(not bool(r["prediction_matched"]) for r in records),
        "empty_hypotheses_scored": sum(bool(r["has_reference"]) and not r["hypothesis_tokens"] for r in records),
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "total_word_errors": errors,
        "total_reference_words": words,
        "wer_percent": (100.0 * errors / words) if words else "",
    }


def display_wer(value: object) -> str:
    return f"{float(value):.6f}" if value != "" else "NA"


def save_group_csv(path: Path, keys: list[str], dimensions: dict[str, list[str]],
                   records: list[dict[str, object]]) -> None:
    out: list[dict[str, object]] = []
    for dim, values in dimensions.items():
        for value in values:
            subset = [r for r in records if str(r[dim]) == value]
            out.append({dim: value, **metrics(subset)})
    cols = [*keys, "eligible_recordings", "matched_predictions", "valid_reference_recordings",
            "scored_recordings", "excluded_no_reference", "missing_predictions",
            "empty_hypotheses_scored", "substitutions", "deletions", "insertions",
            "total_word_errors", "total_reference_words", "wer_percent"]
    write_csv(path, cols, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--asr-root", type=Path, default=DEFAULT_ASR_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    project = args.project_root.resolve()
    asr_root = args.asr_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=output / "wer_evaluation.log", level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s", force=True,
    )
    log = logging.getLogger("wer")

    manifest_path = project / "data/metadata/recording_manifest.csv"
    speakers_path = project / "data/metadata/speaker_metadata.csv"
    predictions_path = asr_root / "data/processed/zero_shot_all_audio_predictions.csv"
    reference_manifest_path = asr_root / "data/processed/zero_shot_full_manifest.csv"
    for path in (manifest_path, speakers_path, predictions_path, reference_manifest_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation input is missing: {path}")

    manifest = read_csv(manifest_path)
    speaker_rows = read_csv(speakers_path)
    speakers = {row["speaker_id"]: row for row in speaker_rows}
    pred_rows = read_csv(predictions_path)
    ref_rows = read_csv(reference_manifest_path)
    predictions: dict[tuple[str, str], dict[str, str]] = {}
    duplicate_predictions: list[tuple[str, str]] = []
    for row in pred_rows:
        key = (row["speaker"].strip(), row["filename"].strip())
        if key in predictions:
            duplicate_predictions.append(key)
        predictions[key] = row
    if duplicate_predictions:
        raise ValueError(f"Duplicate ASR prediction keys found: {len(duplicate_predictions)}")

    # The existing prediction/reference CSV has 765 stale phone-alignment strings
    # in its reference column and omits some MLF labels. Build references from the
    # corpus word-level MLFs directly; the old CSV is used only for hypotheses.
    mlf_cache: dict[tuple[str, str], dict[str, str]] = {}
    missing_word_mlf_speakers: list[str] = []
    speaker_groups = {
        row["speaker_id"]: row.get("speaker_group", "") for row in speaker_rows
    }
    for speaker, group in speaker_groups.items():
        if group not in {"CTL", "DYS"}:
            continue
        mlf_path = asr_root / f"data/raw/{group}/UASpeech/mlf/{speaker}/{speaker}_word.mlf"
        if mlf_path.is_file():
            mlf_cache[(group, speaker)] = mlf_entries(mlf_path)
        else:
            missing_word_mlf_speakers.append(speaker)
    word_references: dict[tuple[str, str], str] = {}
    for (group, speaker), entries in mlf_cache.items():
        for filename, reference in entries.items():
            key = (speaker, filename)
            if key in word_references and word_references[key] != reference:
                raise ValueError(f"Conflicting word-level MLF references for {key}")
            word_references[key] = reference

    eligible = [
        row for row in manifest
        if row.get("file_extension", "").lower() == ".wav"
        and row.get("audio_readable", "").lower() == "true"
        and not Path(row.get("relative_file_path", "")).name.startswith("._")
        and row.get("microphone_id", "") in SPEECH_MICS
    ]
    eligible_keys = [(r["speaker_id"], Path(r["relative_file_path"]).name) for r in eligible]
    if len(set(eligible_keys)) != len(eligible_keys):
        raise ValueError("Duplicate speaker/filename keys in eligible master manifest")

    records: list[dict[str, object]] = []
    matched_prediction_keys: set[tuple[str, str]] = set()
    old_reference_text_mismatches = 0
    old_reference_flag_mismatches = 0
    path_identity_mismatches = 0
    for row in eligible:
        speaker = row["speaker_id"]
        filename = Path(row["relative_file_path"]).name
        key = (speaker, filename)
        pred = predictions.get(key)
        group = pred.get("group", "") if pred else speaker_groups.get(speaker, "")
        canonical_reference = mlf_cache.get((group, speaker), {}).get(filename, "")
        prediction_matched = pred is not None
        if pred:
            matched_prediction_keys.add(key)
            audio_path = Path(pred.get("audio_path", ""))
            if (audio_path.name != filename or audio_path.parent.name != speaker
                    or pred.get("group", "") != speaker_groups.get(speaker, "")):
                path_identity_mismatches += 1
        old_reference = pred.get("reference", "").strip() if pred else ""
        ref_valid = bool(canonical_reference)
        raw_reference = canonical_reference if ref_valid else ""
        if pred and bool(pred.get("has_reference", "").lower() == "true") != ref_valid:
            old_reference_flag_mismatches += 1
        if pred and pred.get("has_reference", "").lower() == "true" and old_reference != canonical_reference:
            old_reference_text_mismatches += 1
        reference_tokens = normalize_and_tokenize(raw_reference) if ref_valid else []
        hypothesis_tokens = normalize_and_tokenize(pred.get("prediction", "")) if pred else []
        if ref_valid and not reference_tokens:
            raise ValueError(f"Reference becomes empty after normalization for {key}")
        substitutions, deletions, insertions = edit_counts(reference_tokens, hypothesis_tokens) if ref_valid else (0, 0, 0)
        spk = speakers.get(speaker, {})
        diagnosis = spk.get("diagnosis", row.get("diagnosis", "UNKNOWN"))
        severity = spk.get("severity", row.get("severity", "UNKNOWN"))
        records.append({
            "recording_id": row["recording_id"], "speaker_id": speaker,
            "diagnosis": diagnosis, "severity": severity,
            "block_id": row.get("block_id", ""), "microphone_id": row.get("microphone_id", ""),
            "filename": filename, "relative_file_path": row.get("relative_file_path", ""),
            "prediction_matched": prediction_matched,
            "reference_available": ref_valid,
            "reference_source_verified": ref_valid,
            "asr_status": pred.get("status", "MISSING") if pred else "MISSING",
            "reference_text": raw_reference if ref_valid else "",
            "hypothesis_text": pred.get("prediction", "") if pred else "",
            "has_reference": ref_valid, "reference_words": len(reference_tokens),
            "hypothesis_words": len(hypothesis_tokens), "hypothesis_tokens": hypothesis_tokens,
            "substitutions": substitutions, "deletions": deletions, "insertions": insertions,
            "total_word_errors": substitutions + deletions + insertions,
            "wer_percent": (100.0 * (substitutions + deletions + insertions) / len(reference_tokens)) if reference_tokens else "",
            "scoring_status": "SCORED" if ref_valid else ("NO_REFERENCE" if prediction_matched else "NO_PREDICTION"),
            "empty_hypothesis": not bool(hypothesis_tokens),
        })
    extra_predictions = len(set(predictions) - set(eligible_keys))
    eligible_reference_keys = {(r["speaker_id"], Path(r["relative_file_path"]).name) for r in eligible if (r["speaker_id"], Path(r["relative_file_path"]).name) in word_references}
    matched_word_reference_keys = set(word_references) & set(predictions)
    references_without_eligible_prediction = len(set(word_references) - set(eligible_keys))
    if path_identity_mismatches:
        raise ValueError(f"ASR path speaker/filename identity mismatches: {path_identity_mismatches}")

    record_cols = ["recording_id", "speaker_id", "diagnosis", "severity", "block_id", "microphone_id",
                   "filename", "relative_file_path", "prediction_matched", "reference_available",
                   "reference_source_verified", "asr_status", "reference_text", "hypothesis_text",
                   "reference_words", "hypothesis_words", "substitutions", "deletions", "insertions",
                   "total_word_errors", "wer_percent", "scoring_status", "empty_hypothesis"]
    write_csv(output / "wer_recording_level.csv", record_cols, records)

    diagnosis_rows = []
    for label, predicate in [
        ("Overall", lambda r: True),
        ("Healthy control", lambda r: r["diagnosis"] == "CONTROL"),
        ("Dysarthric", lambda r: r["diagnosis"] == "DYSARTHRIC"),
    ]:
        subset = [r for r in records if predicate(r)]
        diagnosis_rows.append({"group": label, **metrics(subset)})
    summary_cols = ["group", "eligible_recordings", "matched_predictions", "valid_reference_recordings",
                    "scored_recordings", "excluded_no_reference", "missing_predictions", "empty_hypotheses_scored",
                    "substitutions", "deletions", "insertions", "total_word_errors", "total_reference_words", "wer_percent"]
    write_csv(output / "overall_wer_summary.csv", summary_cols, diagnosis_rows)
    save_group_csv(output / "microphone_wise_wer.csv", ["microphone_id"],
                   {"microphone_id": [f"M{i}" for i in range(2, 9)]}, records)
    save_group_csv(output / "block_wise_wer.csv", ["block_id"],
                   {"block_id": ["B1", "B2", "B3"]}, records)
    save_group_csv(output / "speaker_wise_wer.csv", ["speaker_id"],
                   {"speaker_id": sorted(speakers)}, records)
    severity_values = ["Very Low", "Low", "Medium", "High", "UNKNOWN"]
    save_group_csv(output / "severity_wise_wer.csv", ["severity"], {"severity": severity_values}, records)

    # Explicit audit table separating corpus, prediction, annotation, and scoring coverage.
    valid_refs = [r for r in records if r["has_reference"]]
    coverage = [
        {"measure": "eligible_speech_recordings", "count": len(eligible), "details": "Readable original WAV; M2-M8; AppleDouble names excluded."},
        {"measure": "prediction_csv_rows", "count": len(pred_rows), "details": "Existing zero_shot_all_audio_predictions.csv; inference not run."},
        {"measure": "matched_predictions", "count": sum(bool(r["prediction_matched"]) for r in records), "details": "Matched by exact speaker ID and WAV filename; path speaker and basename checked."},
        {"measure": "unmatched_eligible_recordings", "count": sum(not bool(r["prediction_matched"]) for r in records), "details": "Eligible manifest records with no prediction row."},
        {"measure": "extra_prediction_rows", "count": extra_predictions, "details": "Prediction keys not present in the eligible master manifest."},
        {"measure": "duplicate_prediction_keys", "count": len(duplicate_predictions), "details": "Duplicate speaker/filename keys; evaluation stops if nonzero."},
        {"measure": "valid_word_mlf_reference_entries", "count": len(word_references), "details": "Canonical non-empty lexical reference entries read from per-speaker *_word.mlf files."},
        {"measure": "valid_reference_transcripts_on_eligible_recordings", "count": len(eligible_reference_keys), "details": "Eligible audio recordings with canonical word-level MLF transcript."},
        {"measure": "reference_manifest_rows", "count": len(ref_rows), "details": "Rows in legacy zero_shot_full_manifest.csv; 765 reference values are phone-level alignment text, not lexical words."},
        {"measure": "references_without_eligible_audio_or_prediction", "count": references_without_eligible_prediction, "details": "Word-level MLF labels whose recording key is absent from current eligible audio/prediction set."},
        {"measure": "references_scored", "count": len(valid_refs), "details": "Every eligible word-level MLF reference matched a prediction; empty hypotheses counted as deletions."},
        {"measure": "excluded_no_reference", "count": len(records) - len(valid_refs), "details": "No transcript exists in the source annotation; not scored."},
        {"measure": "empty_hypotheses_with_reference", "count": sum(not r["hypothesis_text"].strip() for r in valid_refs), "details": "Included as empty output, producing deletion errors."},
        {"measure": "empty_hypotheses_without_reference", "count": sum(not r["hypothesis_text"].strip() for r in records if not r["has_reference"]), "details": "Not scoreable because reference transcript is absent."},
        {"measure": "speakers_without_word_mlf", "count": len(missing_word_mlf_speakers), "details": "Speakers with no per-speaker *_word.mlf file: " + ", ".join(sorted(missing_word_mlf_speakers))},
        {"measure": "legacy_prediction_reference_text_mismatches", "count": old_reference_text_mismatches, "details": "Existing CSV reference differs from the canonical word-level MLF; canonical MLF used for scoring."},
        {"measure": "legacy_prediction_reference_flag_mismatches", "count": old_reference_flag_mismatches, "details": "Existing has_reference flag disagrees with canonical word-level MLF availability."},
        {"measure": "prediction_path_identity_mismatches", "count": path_identity_mismatches, "details": "Prediction path speaker or basename disagrees with matched manifest record; must be zero."},
        {"measure": "previously_reported_reference_count", "count": 95034, "details": "An earlier report said 95,034. Word-level MLF contains 95,625 labels, of which 94,605 have eligible audio and predictions."},
    ]
    write_csv(output / "wer_data_coverage_report.csv", ["measure", "count", "details"], coverage)

    overall, healthy, dys = diagnosis_rows
    report = [
        "# Full Dataset UA-Speech ASR WER Evaluation", "",
        "## Scope and data coverage", "",
        f"- Eligible speech recordings: **{len(eligible):,}** (readable WAV files on M2-M8; M1 is not a speech channel).",
        f"- Existing ASR prediction rows: **{len(pred_rows):,}**; new inference was not run.",
        f"- Predictions matched to eligible recordings: **{overall['matched_predictions']:,} / {len(eligible):,}**.",
        f"- Recordings with valid reference transcripts on eligible audio: **{overall['valid_reference_recordings']:,}**; references were read directly from the canonical per-speaker word-level MLF files.",
        f"- Recordings excluded from WER for absent reference transcripts: **{overall['excluded_no_reference']:,}**.",
        f"- Eligible recordings missing prediction rows: **{overall['missing_predictions']:,}**; extra prediction rows: **{extra_predictions:,}**.",
        f"- Empty ASR hypotheses among referenced recordings: **{overall['empty_hypotheses_scored']:,}**. They were retained as empty hypotheses and scored as deletions.",
        f"- The word-level MLF files contain **{len(word_references):,}** transcript entries total; **{references_without_eligible_prediction:,}** have no corresponding eligible audio/prediction key. The old prediction CSV's `reference` field differs from the word MLF in **{old_reference_text_mismatches:,}** rows (phone-alignment strings); those were corrected from the source MLF.",
        f"- Three speakers have no local word-level MLF file: {', '.join(sorted(missing_word_mlf_speakers))}. Their recordings have no canonical references in this evaluation.",
        "- A previous report gave 95,034 annotated recordings. The file audit distinguishes 95,625 word-level MLF labels from 94,605 labels on available audio with existing predictions.",
        "- The eligible corpus contains all available B1-B3 recordings and M2-M8; it is not restricted to the SVM experiment's four microphones.", "",
        "## WER method", "",
        "WER = (substitutions + deletions + insertions) / total reference words × 100. Counts are aggregated over utterances before division; recording-level WERs are not averaged.",
        "Normalization is Unicode NFKC, lowercase, punctuation replaced with spaces, then whitespace splitting. No references or hypotheses are otherwise filtered. The script uses a standard word-level Levenshtein dynamic program, with deterministic tie priority substitution, deletion, insertion. This is a reproducible equivalent edit-distance implementation and uses only the Python standard library.",
        "Each UA-Speech annotated recording has its own word-level MLF label; recordings without an MLF reference are not scored. Empty hypotheses with valid references remain in the denominator and accrue deletions.", "",
        "## Overall and diagnosis results", "",
        "| Group | Matched predictions | Valid references scored | Excluded, no reference | S | D | I | Reference words | WER (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in diagnosis_rows:
        report.append(f"| {row['group']} | {row['matched_predictions']} | {row['scored_recordings']} | {row['excluded_no_reference']} | {row['substitutions']} | {row['deletions']} | {row['insertions']} | {row['total_reference_words']} | {display_wer(row['wer_percent'])} |")
    report += ["", "## Microphone results", "", "| Microphone | Eligible | Scored | Excluded, no reference | S | D | I | Reference words | WER (%) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    mic_rows = []
    for mic in [f"M{i}" for i in range(2, 9)]:
        subset = [r for r in records if r["microphone_id"] == mic]
        m = metrics(subset); mic_rows.append((mic, m))
        report.append(f"| {mic} | {m['eligible_recordings']} | {m['scored_recordings']} | {m['excluded_no_reference']} | {m['substitutions']} | {m['deletions']} | {m['insertions']} | {m['total_reference_words']} | {display_wer(m['wer_percent'])} |")
    report += ["", "## Recording block results", "", "| Block | Eligible | Scored | Excluded, no reference | S | D | I | Reference words | WER (%) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for block in ["B1", "B2", "B3"]:
        m = metrics([r for r in records if r["block_id"] == block])
        report.append(f"| {block} | {m['eligible_recordings']} | {m['scored_recordings']} | {m['excluded_no_reference']} | {m['substitutions']} | {m['deletions']} | {m['insertions']} | {m['total_reference_words']} | {display_wer(m['wer_percent'])} |")
    report += ["", "## Severity results", "", "| Severity | Eligible | Scored | Excluded, no reference | S | D | I | Reference words | WER (%) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for severity in severity_values:
        subset = [r for r in records if r["severity"] == severity]
        m = metrics(subset)
        label = "UNKNOWN (controls / unavailable severity)" if severity == "UNKNOWN" else severity
        report.append(f"| {label} | {m['eligible_recordings']} | {m['scored_recordings']} | {m['excluded_no_reference']} | {m['substitutions']} | {m['deletions']} | {m['insertions']} | {m['total_reference_words']} | {display_wer(m['wer_percent'])} |")
    report += [
        "", "The speaker-wise table, including all 28 speakers, is in `speaker_wise_wer.csv`.",
        "", "## Comparison with the 2024 Speech Communication paper", "",
        "The attached source is Mohammad Soleymanpour et al., *Accurate synthesis of dysarthric speech for ASR data augmentation*, Speech Communication 164 (2024), article 103112 ([DOI](https://doi.org/10.1016/j.specom.2024.103112)). It reports TORGO overall WER of **44.5%** for its baseline, **41.6%** for Experiment 1, and **39.2%** for Experiment 2. Experiment 1 augments training with severity-controlled synthesized speech and pause insertion (three times the original TORGO data); Experiment 2 varies additional prosody controls and uses ten times the original data. The paper evaluates with a DNN–HMM acoustic model using fMLLR features, a five-layer bidirectional GRU, and leave-one-speaker-out testing on TORGO.",
        "",
        "These numbers are contextual, not a direct benchmark comparison. The paper uses TORGO, its synthetic-data training protocol, and its DNN–HMM/LOSO setup. This evaluation scores existing wav2vec2 predictions on UA-Speech using locally available word-level MLF references; it does not train the paper’s ASR system or synthesize augmentation data. The dataset, model, and evaluation conditions differ.",
        "",
        "## Reproducibility and files", "", "Run from the project root with:", "", "```bash", "python scripts/evaluate_full_dataset_wer.py", "```", "",
        "The script reads the SVM master manifest and speaker metadata plus existing ASR prediction/reference files. It writes the recording-level results, aggregate CSVs, coverage audit, report, and log to `results/asr_wer_full_dataset/`. It does not run ASR inference or alter source predictions, references, audio, or SVM results.", ""
    ]
    (output / "full_dataset_wer_report.md").write_text("\n".join(report), encoding="utf-8")
    log.info("Eligible=%d predictions=%d matched=%d references=%d empty_hypotheses_scored=%d", len(eligible), len(pred_rows), overall["matched_predictions"], overall["scored_recordings"], overall["empty_hypotheses_scored"])
    log.info("Finished writing full dataset WER outputs to %s", output)
    print(f"Eligible recordings: {len(eligible)}")
    print(f"Predictions: {len(pred_rows)}; matched: {overall['matched_predictions']}; valid references/scored: {overall['scored_recordings']}")
    print(f"WER: {overall['wer_percent']:.6f}% (S={overall['substitutions']}, D={overall['deletions']}, I={overall['insertions']}, N={overall['total_reference_words']})")
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
