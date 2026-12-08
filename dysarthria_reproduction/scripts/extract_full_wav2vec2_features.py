#!/usr/bin/env python3
"""Resume-safe Wav2Vec2-base extraction for all available UA-Speech speech mics.

Existing M3/M5/M6/M7 arrays are validated and reused in place. Only missing
microphone feature sets are created. No source audio or prior feature arrays are
modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.feature_extraction.wav2vec2_extractor import (  # noqa: E402
    HIDDEN_SIZE, MODEL_ID, MODEL_REVISION, SAMPLING_RATE, SELECTED_LAYERS, mean_pool_hidden,
)
MICROPHONES = tuple(f"M{i}" for i in range(2, 9))
FEATURE_ROOT = PROJECT / "features/wav2vec2_base_960h"
OUT = PROJECT / "results/paper_reproduction/wav2vec2_features"
LOG_PATH = PROJECT / "results/paper_reproduction/logs/wav2vec2_full_extraction.log"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def write_metadata(path: Path, rows: list[dict]) -> None:
    fields = ["recording_id", "speaker_id", "class_label", "severity_label", "microphone_id",
              "block_id", "utterance_id", "audio_path", "original_sample_rate", "duration_seconds",
              "feature_row_index", "model_id", "model_revision", "layer_number", "pooling_method"]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def configure_logging() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=LOG_PATH, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", force=True)
    logger = logging.getLogger("full_w2v_features")
    logger.addHandler(logging.StreamHandler())
    return logger


def manifest_fingerprint(rows: list[dict[str, str]]) -> str:
    blob = "\n".join(f"{r['recording_id']}\t{r['relative_file_path']}" for r in rows)
    return hashlib.sha256(blob.encode()).hexdigest()


def validate_existing(mic: str, rows: list[dict[str, str]]) -> dict:
    directory = FEATURE_ROOT / mic
    metadata_path = directory / "metadata.csv"
    if not metadata_path.is_file():
        raise RuntimeError(f"Existing feature directory lacks metadata: {metadata_path}")
    metadata = read_csv(metadata_path)
    if len(metadata) != len(rows):
        raise RuntimeError(f"{mic} feature metadata count {len(metadata)} != manifest count {len(rows)}")
    for index, (m, r) in enumerate(zip(metadata, rows)):
        checks = {
            "recording_id": r["recording_id"], "speaker_id": r["speaker_id"],
            "microphone_id": mic, "block_id": r["block_id"],
            "utterance_id": r["utterance_id"], "audio_path": r["relative_file_path"],
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "layer_number": "1;4;7;12", "pooling_method": "temporal_mean_valid_frames",
            "feature_row_index": str(index),
        }
        bad = [k for k, v in checks.items() if m.get(k, "") != v]
        if bad:
            raise RuntimeError(f"{mic} metadata row {index} mismatch: {bad}")
    for layer in SELECTED_LAYERS:
        path = directory / f"layer_{layer}.npy"
        if not path.is_file():
            raise RuntimeError(f"Missing reusable feature array: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (len(rows), HIDDEN_SIZE) or not np.isfinite(array).all():
            raise RuntimeError(f"Invalid reusable array: {path} shape={array.shape}")
    return {"status": "reused_verified", "rows": len(rows)}


def waveform_and_metadata(row: dict[str, str]) -> tuple[np.ndarray, dict]:
    path = PROJECT / row["relative_file_path"]
    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if sample_rate != SAMPLING_RATE or waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError(f"Invalid waveform at {path}: shape={waveform.shape} sr={sample_rate}")
    meta = {"sample_rate": int(sample_rate), "duration": len(waveform) / float(sample_rate)}
    return waveform, meta


def infer_batch(processor, model, device, rows: list[dict[str, str]]) -> tuple[dict[int, np.ndarray], list[dict]]:
    waveforms, meta = [], []
    for i, row in enumerate(rows):
        wav, info = waveform_and_metadata(row)
        waveforms.append(wav)
        meta.append(info)
    inputs = processor(waveforms, sampling_rate=SAMPLING_RATE, return_tensors="pt", padding=True,
                       return_attention_mask=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        output = model(**inputs)
    if len(output.hidden_states or ()) != 13:
        raise RuntimeError(f"Expected 13 hidden states, got {len(output.hidden_states or ())}")
    input_lengths = inputs["attention_mask"].sum(dim=-1)
    output_lengths = model._get_feat_extract_output_lengths(input_lengths)
    vectors = {}
    for layer in SELECTED_LAYERS:
        hidden = output.hidden_states[layer]
        pooled = mean_pool_hidden(hidden, torch.clamp(output_lengths, max=hidden.shape[1]))
        arr = pooled.float().cpu().numpy()
        if arr.shape != (len(rows), HIDDEN_SIZE) or not np.isfinite(arr).all():
            raise RuntimeError(f"Bad layer {layer} output shape or non-finite values: {arr.shape}")
        vectors[layer] = arr
    return vectors, meta


def process_batch(processor, model, device, rows, requested_batch: int):
    batch = requested_batch
    while True:
        try:
            return infer_batch(processor, model, device, rows), batch
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or not torch.cuda.is_available() or batch <= 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            # Caller resubmits the original set in smaller pieces.
            vectors, infos = {layer: [] for layer in SELECTED_LAYERS}, []
            for start in range(0, len(rows), batch):
                v, m = infer_batch(processor, model, device, rows[start:start + batch])
                infos.extend(m)
                for layer in SELECTED_LAYERS:
                    vectors[layer].append(v[layer])
            return ({layer: np.vstack(vectors[layer]) for layer in SELECTED_LAYERS}, infos), batch


def prepare_mic(mic: str, rows: list[dict[str, str]], speaker_meta: dict[str, dict[str, str]],
                processor, model, device, start_batch: int, logger: logging.Logger) -> dict:
    directory = FEATURE_ROOT / mic
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / ".full_extract_state.json"
    fingerprint = manifest_fingerprint(rows)
    config = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "layers": list(SELECTED_LAYERS),
              "sample_rate": SAMPLING_RATE, "hidden_size": HIDDEN_SIZE, "pooling": "temporal_mean_valid_frames",
              "manifest_sha256": fingerprint, "recording_count": len(rows)}
    partial_paths = {layer: directory / f".layer_{layer}.partial.npy" for layer in SELECTED_LAYERS}
    final_paths = {layer: directory / f"layer_{layer}.npy" for layer in SELECTED_LAYERS}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("config") != config:
            raise RuntimeError(f"Resume fingerprint/config changed for {mic}; refusing to overwrite outputs")
        completed = set(state["completed_indices"])
        batch_size = int(state.get("batch_size", start_batch))
    else:
        if any(p.exists() for p in (*partial_paths.values(), *final_paths.values())) or (directory / "metadata.csv").exists():
            raise RuntimeError(f"Untracked partial/final outputs exist for {mic}; inspect manually before resuming")
        for path in partial_paths.values():
            np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                      shape=(len(rows), HIDDEN_SIZE)).flush()
        completed = set()
        batch_size = start_batch
        state = {"config": config, "completed_indices": [], "batch_size": batch_size,
                 "started_at_unix": time.time(), "oom_batch_reductions": []}
        atomic_json(state_path, state)
    arrays = {}
    for layer in SELECTED_LAYERS:
        if final_paths[layer].exists():
            arr = np.load(final_paths[layer], mmap_mode="r", allow_pickle=False)
            if arr.shape != (len(rows), HIDDEN_SIZE):
                raise RuntimeError(f"Finalized partial array has bad shape: {final_paths[layer]}")
            arrays[layer] = arr
        else:
            if not partial_paths[layer].exists():
                raise RuntimeError(f"Missing partial array while resuming: {partial_paths[layer]}")
            arrays[layer] = np.load(partial_paths[layer], mmap_mode="r+", allow_pickle=False)
    logger.info("%s: total=%d complete=%d pending=%d", mic, len(rows), len(completed), len(rows)-len(completed))
    start_time = time.time()
    pending_indices = [i for i in range(len(rows)) if i not in completed]
    start = 0
    while start < len(pending_indices):
        inds = pending_indices[start:start + batch_size]
        batch_rows = [rows[i] for i in inds]
        (vectors, infos), used_batch = process_batch(processor, model, device, batch_rows, batch_size)
        if used_batch != batch_size:
            state["oom_batch_reductions"].append({"from": batch_size, "to": used_batch})
            batch_size = used_batch
        for offset, index in enumerate(inds):
            for layer in SELECTED_LAYERS:
                if hasattr(arrays[layer], "flush"):
                    arrays[layer][index] = vectors[layer][offset]
        for arr in arrays.values():
            if hasattr(arr, "flush"):
                arr.flush()
        completed.update(inds)
        state["completed_indices"] = sorted(completed)
        state["batch_size"] = batch_size
        state["last_updated_unix"] = time.time()
        atomic_json(state_path, state)
        if len(completed) % 1000 < len(inds) or len(completed) == len(rows):
            elapsed = max(time.time() - start_time, 1e-6)
            processed = len(rows) - (len(pending_indices) - start - len(inds))
            logger.info("%s: %d/%d rows; %.1f recordings/s", mic, len(completed), len(rows), processed / elapsed)
        if torch.cuda.is_available():
            state["peak_cuda_memory_bytes"] = max(state.get("peak_cuda_memory_bytes", 0), torch.cuda.max_memory_allocated())
        start += len(inds)

    if len(completed) != len(rows):
        raise RuntimeError(f"{mic} incomplete: {len(completed)} of {len(rows)} rows")
    metadata = []
    for i, row in enumerate(rows):
        spk = speaker_meta[row["speaker_id"]]
        path = PROJECT / row["relative_file_path"]
        info = sf.info(path)
        metadata.append({"recording_id": row["recording_id"], "speaker_id": row["speaker_id"],
                         "class_label": "Healthy" if spk["diagnosis"] == "CONTROL" else "Dysarthric",
                         "severity_label": "" if spk["diagnosis"] == "CONTROL" else spk["severity"],
                         "microphone_id": mic, "block_id": row["block_id"], "utterance_id": row["utterance_id"],
                         "audio_path": row["relative_file_path"], "original_sample_rate": info.samplerate,
                         "duration_seconds": round(info.duration, 6), "feature_row_index": i,
                         "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                         "layer_number": ";".join(map(str, SELECTED_LAYERS)),
                         "pooling_method": "temporal_mean_valid_frames"})
    for layer in SELECTED_LAYERS:
        if not final_paths[layer].exists():
            arrays[layer].flush()
            os.replace(partial_paths[layer], final_paths[layer])
    write_metadata(directory / "metadata.csv", metadata)
    state.update({"status": "complete", "completed_at_unix": time.time(), "metadata_rows": len(metadata)})
    atomic_json(state_path, state)
    return {"status": "extracted", "rows": len(rows), "seconds": round(time.time()-start_time, 3),
            "batch_size_final": batch_size, "peak_cuda_memory_bytes": state.get("peak_cuda_memory_bytes", 0)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    logger = configure_logging()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process; Wav2Vec2 full extraction requires the configured GPU run.")
    device = torch.device("cuda")
    manifest = read_csv(PROJECT / "data/metadata/recording_manifest.csv")
    speaker_meta = {r["speaker_id"]: r for r in read_csv(PROJECT / "data/metadata/speaker_metadata.csv")}
    eligible = [r for r in manifest if r["audio_readable"].lower() == "true"
                and r["file_extension"].lower() == ".wav" and r["microphone_id"] in MICROPHONES
                and not Path(r["relative_file_path"]).name.startswith("._")]
    if len(eligible) != 143565:
        raise RuntimeError(f"Master manifest eligible count changed: {len(eligible)} != 143565")
    grouped = {mic: [r for r in eligible if r["microphone_id"] == mic] for mic in MICROPHONES}
    # Verify the four existing sets before loading any new output buffers.
    reuse = {mic: validate_existing(mic, grouped[mic]) for mic in ("M3", "M5", "M6", "M7")}
    logger.info("Verified and reusing existing feature sets: %s", reuse)
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID, revision=MODEL_REVISION, output_hidden_states=True,
                                           local_files_only=True).eval().to(device)
    if model.config.hidden_size != HIDDEN_SIZE or model.config.num_hidden_layers != 12:
        raise RuntimeError("Cached model architecture does not match the verified base checkpoint")
    summary = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "device": torch.cuda.get_device_name(0),
               "cuda_runtime": torch.version.cuda, "torch_version": torch.__version__,
               "microphones": {}, "selected_layers": list(SELECTED_LAYERS), "sample_rate_hz": SAMPLING_RATE}
    summary["microphones"].update(reuse)
    OUT.mkdir(parents=True, exist_ok=True)
    for mic in ("M2", "M4", "M8"):
        summary["microphones"][mic] = prepare_mic(mic, grouped[mic], speaker_meta, processor, model, device,
                                                   args.batch_size, logger)
        atomic_json(OUT / "feature_extraction_summary.json", summary)
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "feature_extraction_summary.json", summary)
    logger.info("Full Wav2Vec2 features now verified/available for all 143565 recordings")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
