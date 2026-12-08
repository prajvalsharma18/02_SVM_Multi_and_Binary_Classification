from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers
import soundfile as sf
from huggingface_hub import scan_cache_dir
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction.wav2vec2_extractor import (
    MODEL_ID, MODEL_REVISION, SAMPLING_RATE, HIDDEN_SIZE,
    SELECTED_LAYERS, MICROPHONES, mean_pool_hidden,
    preflight, read_csv, load_waveform,
)


def configure_logger() -> logging.Logger:
    log_path = PROJECT_ROOT / "logs" / "embedding_extraction.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("wav2vec2_embedding_extraction")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        logger.addHandler(console)
    return logger


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_or_create_state(project_root: Path) -> dict:
    state_path = project_root / "features" / "wav2vec2_base_960h" / "resume_state.json"
    if state_path.exists():
        with state_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return {"version": 1, "batch_size_changes": [], "completed": {mic: {} for mic in MICROPHONES}, "failures": []}


def save_state(project_root: Path, state: dict) -> None:
    state_path = project_root / "features" / "wav2vec2_base_960h" / "resume_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = state_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(state_path)


def load_model(device: torch.device) -> tuple[Wav2Vec2Processor, Wav2Vec2ForCTC]:
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, revision=MODEL_REVISION, output_hidden_states=True)
    model.to(device)
    model.eval()
    return processor, model


def process_batch(processor, model, device, batch_rows: list[tuple[int, dict]], project_root: Path, log: logging.Logger):
    waveforms = []
    details = []
    failures = []
    for manifest_index, row in batch_rows:
        try:
            waveform, sample_rate, duration = load_waveform(project_root, row["relative_file_path"])
            waveforms.append(waveform)
            details.append((manifest_index, row, sample_rate, duration))
        except Exception as exc:
            failures.append({
                "recording_id": row["recording_id"],
                "relative_file_path": row["relative_file_path"],
                "speaker_id": row["speaker_id"],
                "microphone_id": row["microphone_id"],
                "failure_type": type(exc).__name__,
                "error": str(exc),
            })

    if not waveforms:
        return details, {}, failures

    inputs = processor(waveforms, sampling_rate=SAMPLING_RATE, return_tensors="pt", padding=True,
                       return_attention_mask=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)

    hidden_states = outputs.hidden_states
    if not isinstance(hidden_states, (tuple, list)):
        raise RuntimeError("Model output did not contain a hidden-state tuple")
    if len(hidden_states) != 13:
        raise RuntimeError(f"Expected 13 hidden-state tensors, got {len(hidden_states)}")

    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        raise RuntimeError("Processor did not return attention_mask")
    input_lengths = attention_mask.sum(dim=-1)
    feature_lengths = model._get_feat_extract_output_lengths(input_lengths)

    embeddings = {}
    for layer in SELECTED_LAYERS:
        hidden = hidden_states[layer]
        valid_lengths = torch.clamp(feature_lengths, max=hidden.shape[1])
        pooled = mean_pool_hidden(hidden, valid_lengths)
        pooled = pooled.detach().float().cpu().numpy()
        if pooled.shape[1] != HIDDEN_SIZE:
            raise RuntimeError(f"Layer {layer} embedding width {pooled.shape[1]} != {HIDDEN_SIZE}")
        if not np.isfinite(pooled).all():
            raise RuntimeError(f"Layer {layer} produced non-finite values")
        embeddings[layer] = pooled

    return details, embeddings, failures


def process_with_oom_retry(processor, model, device, batch_rows, project_root, batch_size, state, mic, log):
    try:
        return process_batch(processor, model, device, batch_rows, project_root, log), batch_size
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower() or batch_size <= 1:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        new_size = max(1, batch_size // 2)
        state["batch_size_changes"].append({
            "microphone_id": mic,
            "from_batch_size": batch_size,
            "to_batch_size": new_size,
            "reason": "CUDA out of memory",
        })
        log.warning("CUDA OOM for %s batch size %d; reducing to %d", mic, batch_size, new_size)
        pieces = []
        for start in range(0, len(batch_rows), new_size):
            result = process_batch(processor, model, device, batch_rows[start:start + new_size], project_root, log)
            pieces.append(result)
        combined_details = []
        combined_embeddings = {layer: [] for layer in SELECTED_LAYERS}
        combined_failures = []
        for details, embeddings, failures in pieces:
            combined_details.extend(details)
            combined_failures.extend(failures)
            for layer in SELECTED_LAYERS:
                if layer in embeddings:
                    combined_embeddings[layer].append(embeddings[layer])
        for layer in SELECTED_LAYERS:
            if combined_embeddings[layer]:
                combined_embeddings[layer] = np.vstack(combined_embeddings[layer])
            else:
                combined_embeddings[layer] = np.empty((0, HIDDEN_SIZE), dtype=np.float32)
        return (combined_details, combined_embeddings, combined_failures), new_size


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-dataset Wav2Vec2 layer-wise embedding extraction")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    log = configure_logger()
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    started = time.time()
    log.info("Starting extraction: model=%s revision=%s device=%s batch_size=%d", MODEL_ID, MODEL_REVISION, device, args.batch_size)

    pre = preflight(PROJECT_ROOT, log)
    manifests = pre["manifests"]
    speaker_metadata = pre["metadata"]

    expected = sum(len(rows) for rows in manifests.values())
    if expected != 85425:
        raise RuntimeError(f"Expected 85425 manifest recordings, found {expected}")

    expected_per_mic = {"M3": 21165, "M5": 21420, "M6": 21420, "M7": 21420}
    for mic in MICROPHONES:
        if len(manifests[mic]) != expected_per_mic[mic]:
            raise RuntimeError(f"{mic} manifest count mismatch: {len(manifests[mic])} != {expected_per_mic[mic]}")

    output_root = PROJECT_ROOT / "features" / "wav2vec2_base_960h"
    output_root.mkdir(parents=True, exist_ok=True)
    state = load_or_create_state(PROJECT_ROOT)

    processor, model = load_model(device)
    if len(model.config.hidden_states if hasattr(model.config, "hidden_states") else ()) != 0:
        pass
    if getattr(model.config, "hidden_size", HIDDEN_SIZE) != HIDDEN_SIZE:
        raise RuntimeError("Unexpected model hidden size")
    if getattr(processor.feature_extractor, "sampling_rate", SAMPLING_RATE) != SAMPLING_RATE:
        raise RuntimeError("Unexpected processor sampling rate")

    log.info("Model loaded: hidden_size=%d transformer_layers=%d hidden_states=%s", HIDDEN_SIZE,
             getattr(model.config, "num_hidden_layers", -1), "13-tensor contract")

    current_batch_size = args.batch_size
    peak_memory = 0

    for mic in MICROPHONES:
        mic_dir = output_root / mic
        mic_dir.mkdir(parents=True, exist_ok=True)
        manifest = manifests[mic]

        completed_ids = set(state["completed"][mic])
        metadata_path = mic_dir / "metadata.csv"
        success_rows = []
        if metadata_path.exists():
            success_rows = read_csv(metadata_path)

        full_arrays = {}
        for layer in SELECTED_LAYERS:
            array_path = mic_dir / f"layer_{layer}.npy"
            if array_path.exists():
                full_arrays[layer] = np.load(array_path, mmap_mode="r+", allow_pickle=False)
                if full_arrays[layer].shape != (len(manifest), HIDDEN_SIZE):
                    raise RuntimeError(f"Unexpected existing array shape for {mic}/layer {layer}")
            else:
                full_arrays[layer] = np.lib.format.open_memmap(array_path, mode="w+", dtype=np.float32,
                                                               shape=(len(manifest), HIDDEN_SIZE))

        remaining = [(index, row) for index, row in enumerate(manifest)
                     if row["recording_id"] not in completed_ids]

        for start in range(0, len(remaining), current_batch_size):
            batch = remaining[start:start + current_batch_size]
            try:
                outcome, used_batch = process_with_oom_retry(processor, model, device, batch,
                                                               PROJECT_ROOT, current_batch_size, state, mic, log)
                if used_batch != current_batch_size:
                    current_batch_size = used_batch
                details, embeddings, failures = outcome
            except Exception as exc:
                details = []
                embeddings = {}
                failures = []
                for manifest_index, row in batch:
                    failures.append({
                        "recording_id": row["recording_id"],
                        "relative_file_path": row["relative_file_path"],
                        "speaker_id": row["speaker_id"],
                        "microphone_id": mic,
                        "failure_type": type(exc).__name__,
                        "error": str(exc),
                    })

            detail_by_index = {manifest_index: (row, sample_rate, duration)
                               for manifest_index, row, sample_rate, duration in details}

            for manifest_index, row in batch:
                if manifest_index not in detail_by_index:
                    state_entry = next((failure for failure in failures if failure["recording_id"] == row["recording_id"]), None)
                    if state_entry:
                        state["failures"].append(state_entry)
                    continue

                row_data, sample_rate, duration = detail_by_index[manifest_index]
                meta = speaker_metadata[row["speaker_id"]]
                for layer in SELECTED_LAYERS:
                    vector = embeddings[layer][len([d for d in details if d[0] <= manifest_index]) - 1] if False else None

                # Map successful batch details back to original batch positions.
                successful_details = [d for d in details]
                local_position = next(i for i, d in enumerate(successful_details) if d[0] == manifest_index)
                for layer in SELECTED_LAYERS:
                    full_arrays[layer][manifest_index] = embeddings[layer][local_position]

                success_rows.append({
                    "recording_id": row["recording_id"],
                    "speaker_id": row["speaker_id"],
                    "class_label": meta["diagnosis"],  # Changed to map to class_label
                    "severity_label": meta["severity"] or "",
                    "microphone_id": mic,
                    "block_id": row["block_id"],
                    "utterance_id": row["utterance_id"],
                    "audio_path": row["relative_file_path"],
                    "original_sample_rate": sample_rate,
                    "duration_seconds": round(duration, 6),
                    "feature_row_index": len(success_rows),
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "layer_number": "1;4;7;12",
                    "pooling_method": "temporal_mean_valid_frames",
                })
                state["completed"][mic][row["recording_id"]] = manifest_index

            for failure in failures:
                if failure["recording_id"] not in {f["recording_id"] for f in state["failures"]}:
                    state["failures"].append(failure)

            save_state(PROJECT_ROOT, state)
            if torch.cuda.is_available():
                peak_memory = max(peak_memory, torch.cuda.max_memory_allocated())

            for full_array in full_arrays.values():
                full_array.flush()

            if (start // current_batch_size) % 10 == 0:
                log.info("%s progress: %d/%d rows checked", mic, min(start + len(batch), len(remaining)), len(remaining))

        # Compact arrays and replace metadata with aligned rows.
        compact_metadata = []
        row_index_map = {}
        for row_index, row in enumerate(success_rows):
            old_index = int(state["completed"][mic][row["recording_id"]])
            row_index_map[old_index] = row_index
            compact_row = dict(row)
            compact_row["feature_row_index"] = row_index
            compact_metadata.append(compact_row)

        for layer in SELECTED_LAYERS:
            compact = np.empty((len(compact_metadata), HIDDEN_SIZE), dtype=np.float32)
            for new_index, row in enumerate(compact_metadata):
                old_index = int(state["completed"][mic][row["recording_id"]])
                compact[new_index] = full_arrays[layer][old_index]
            np.save(mic_dir / f"layer_{layer}.npy", compact, allow_pickle=False)

        write_csv(metadata_path, compact_metadata, [
            "recording_id", "speaker_id", "class_label", "severity_label", "microphone_id",
            "block_id", "utterance_id", "audio_path", "original_sample_rate", "duration_seconds",
            "feature_row_index", "model_id", "model_revision", "layer_number", "pooling_method",
        ])

        log.info("%s extraction complete: success=%d failures=%d", mic, len(compact_metadata),
                 sum(1 for failure in state["failures"] if failure["microphone_id"] == mic))

    elapsed = time.time() - started
    failures = state["failures"]
    failures_path = PROJECT_ROOT / "results" / "tables" / "embedding_failures.csv"
    write_csv(failures_path, failures, [
        "recording_id", "relative_file_path", "speaker_id", "microphone_id", "failure_type", "error",
    ])

    integrity_rows = []
    summary_rows = []
    total_success = 0
    for mic in MICROPHONES:
        mic_dir = output_root / mic
        metadata_rows = read_csv(mic_dir / "metadata.csv")
        success_count = len(metadata_rows)
        total_success += success_count
        for layer in SELECTED_LAYERS:
            array = np.load(mic_dir / f"layer_{layer}.npy", mmap_mode="r", allow_pickle=False)
            finite = bool(np.isfinite(array).all())
            alignment = array.shape[0] == len(metadata_rows)
            integrity_rows.append({
                "microphone_id": mic,
                "layer_number": layer,
                "feature_count": int(array.shape[0]),
                "feature_dimension": int(array.shape[1]),
                "finite_values": finite,
                "metadata_alignment": alignment,
                "status": "PASSED" if finite and alignment and array.shape[1] == HIDDEN_SIZE else "FAILED",
            })
        summary_rows.append({
            "microphone_id": mic,
            "expected_recordings": expected_per_mic[mic],
            "successful_recordings": success_count,
            "failed_recordings": sum(1 for failure in failures if failure["microphone_id"] == mic),
            "recording_count_after_integrity": success_count,
        })

    write_csv(PROJECT_ROOT / "results" / "tables" / "embedding_integrity_report.csv", integrity_rows,
              ["microphone_id", "layer_number", "feature_count", "feature_dimension", "finite_values", "metadata_alignment", "status"])
    write_csv(PROJECT_ROOT / "results" / "tables" / "embedding_extraction_summary.csv", summary_rows,
              ["microphone_id", "expected_recordings", "successful_recordings", "failed_recordings", "recording_count_after_integrity"])

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    cuda_version = torch.version.cuda or "N/A"
    lines = [
        "# Wav2Vec2 Full-Dataset Embedding Extraction Report",
        "",
        "## Scope and model",
        f"- Project root: `{PROJECT_ROOT}`",
        f"- Model ID: `{MODEL_ID}`",
        f"- Model revision/commit: `{MODEL_REVISION}`",
        f"- Transformers version: `{transformers.__version__}`",
        f"- PyTorch version: `{torch.__version__}`",
        f"- CUDA runtime: `{cuda_version}`",
        f"- GPU: `{gpu_name}`",
        f"- Device: `{device}`",
        f"- Extraction date/time: `{datetime.now(timezone.utc).isoformat()}`",
        f"- Selected layers: {list(SELECTED_LAYERS)}",
        "- Pooling: temporal mean across valid, non-padded output frames",
        "- CTC logits and transcription were not used.",
        "",
        "## Execution",
        f"- Expected recordings: {expected}",
        f"- Successful recordings: {total_success}",
        f"- Failed recordings: {len(failures)}",
        f"- Duration seconds: {elapsed:.2f}",
        f"- Average recordings/second: {(total_success / elapsed) if elapsed else 0:.3f}",
        f"- Peak GPU memory bytes: {peak_memory}",
        f"- Batch-size changes: `{json.dumps(state['batch_size_changes'])}`",
        "",
        "## Per-microphone summary",
        "",
        "| Microphone | Expected | Successful | Failed |",
        "|---|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(f"| {row['microphone_id']} | {row['expected_recordings']} | {row['successful_recordings']} | {row['failed_recordings']} |")

    lines += [
        "", "## Layer and integrity validation", "",
        "| Microphone | Layer | Count | Dimension | Finite | Metadata aligned | Status |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for row in integrity_rows:
        lines.append(f"| {row['microphone_id']} | {row['layer_number']} | {row['feature_count']} | {row['feature_dimension']} | {row['finite_values']} | {row['metadata_alignment']} | {row['status']} |")

    complete = total_success == expected and not [row for row in integrity_rows if row["status"] != "PASSED"]
    lines += [
        "", "## Completion status",
        f"- Full extraction complete: {'YES' if complete else 'NO'}",
        "- M3 M01 coverage limitation remains as recorded; no audio was fabricated.",
        "",
        "## Output paths",
        f"- Features: `{output_root}`",
        f"- Summary: `{PROJECT_ROOT / 'results/tables/embedding_extraction_summary.csv'}`",
        f"- Failures: `{failures_path}`",
        f"- Integrity: `{PROJECT_ROOT / 'results/tables/embedding_integrity_report.csv'}`",
        f"- Log: `{PROJECT_ROOT / 'logs/embedding_extraction.log'}`",
    ]
    (PROJECT_ROOT / "results" / "embedding_extraction_report.md").write_text("\n".join(lines), encoding="utf-8")

    if not complete:
        log.error("Integrity checks incomplete: successful=%d expected=%d", total_success, expected)
        return 2

    log.info("Extraction completed successfully: successful=%d expected=%d elapsed=%.2fs", total_success, expected, elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
