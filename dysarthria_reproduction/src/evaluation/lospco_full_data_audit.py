from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from src.evaluation.lospco import (
    EXPECTED_EXCLUSIONS,
    SEVERITY_ORDER,
    verify_speaker_population,
)
from src.evaluation.lospco_data import FEATURE_ROOT, MICROPHONES, read_csv


BLOCKS = ("B1", "B2", "B3")
ALL_CHANNELS = tuple(f"M{i}" for i in range(1, 9))
EXPECTED_PER_BLOCK_CHANNEL = 255
MODEL_ID = "facebook/wav2vec2-base-960h"
MODEL_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
LAYERS = (1, 4, 7, 12)
NAME_PATTERN = re.compile(
    r"(?P<speaker>[^_]+)_(?P<block>B[123])_(?P<utterance>.+)_(?P<mic>M\d+)\.wav$",
    re.IGNORECASE,
)


def audit_lospco_coverage(project_root: Path) -> tuple[list[dict], dict]:
    speaker_rows = read_csv(project_root / "data/metadata/speaker_metadata.csv")
    metadata, eligible = verify_speaker_population(speaker_rows)
    eligible_speakers = set(eligible)
    master_rows = read_csv(project_root / "data/metadata/recording_manifest.csv")
    master_by_path = {row["relative_file_path"]: row for row in master_rows}
    if len(master_by_path) != len(master_rows):
        raise ValueError("Duplicate paths in recording_manifest.csv")

    raw_root = project_root / "data/raw"
    raw_by_cell: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    all_channel_raw = Counter()
    unparsed_target_files = []
    raw_files = sorted(path for path in raw_root.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")
    for path in raw_files:
        name = path.name[2:] if path.name.startswith("._") else path.name
        match = NAME_PATTERN.fullmatch(name)
        if not match:
            continue
        details = match.groupdict()
        speaker = details["speaker"].upper()
        block = details["block"].upper()
        microphone = details["mic"].upper()
        if speaker in eligible_speakers:
            key = (speaker, block, microphone)
            raw_by_cell[key].append({
                "path": path,
                "relative_path": path.relative_to(project_root).as_posix(),
                "is_appledouble": path.name.startswith("._"),
            })
        if microphone == "M1":
            all_channel_raw[microphone] += 1

    # Inspect the seven speech channels' existing feature rows and arrays without inference.
    feature_by_cell: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    feature_ids_by_mic: dict[str, set[str]] = {}
    invalid_by_mic: dict[str, set[str]] = {}
    mic_shape_status: dict[str, dict] = {}
    all_raw_recording_ids = {
        row["recording_id"] for row in master_rows
        if row.get("speaker_id") in eligible_speakers and row.get("recording_id")
    }

    for microphone in MICROPHONES:
        metadata_path = project_root / FEATURE_ROOT / microphone / "metadata.csv"
        if not metadata_path.is_file():
            mic_shape_status[microphone] = {"metadata_exists": False, "all_layer_shapes_valid": False,
                                            "invalid_recording_count": 0}
            feature_ids_by_mic[microphone] = set()
            invalid_by_mic[microphone] = set()
            continue
        rows = read_csv(metadata_path)
        recording_ids = [row.get("recording_id", "") for row in rows]
        if any(not item for item in recording_ids) or len(recording_ids) != len(set(recording_ids)):
            raise ValueError(f"{microphone}: missing or duplicate recording IDs in feature metadata")
        if len(rows) != len(master_rows) and microphone in {"M3", "M5", "M6", "M7"}:
            # Existing per-microphone manifests may predate the full seven-channel inventory;
            # the row count is reported through the actual ID reconciliation below.
            pass
        arrays = {}
        shape_ok = True
        for layer in LAYERS:
            array_path = project_root / FEATURE_ROOT / microphone / f"layer_{layer}.npy"
            if not array_path.is_file():
                shape_ok = False
                continue
            array = np.load(array_path, mmap_mode="r", allow_pickle=False)
            arrays[layer] = array
            if array.shape != (len(rows), 768):
                shape_ok = False

        mic_ids: set[str] = set()
        invalid_ids: set[str] = set()
        for index, row in enumerate(rows):
            speaker = row.get("speaker_id", "")
            if speaker not in eligible_speakers:
                continue
            rid = row["recording_id"]
            mic_ids.add(rid)
            reasons = []
            if row.get("microphone_id") != microphone:
                reasons.append("microphone_id_mismatch")
            if row.get("model_id") != MODEL_ID or row.get("model_revision") != MODEL_REVISION:
                reasons.append("model_checkpoint_mismatch")
            if row.get("layer_number") != "1;4;7;12":
                reasons.append("layer_metadata_mismatch")
            if row.get("pooling_method") != "temporal_mean_valid_frames":
                reasons.append("pooling_metadata_mismatch")
            if row.get("class_label") != "Dysarthric" or row.get("severity_label") != metadata[speaker]["severity"]:
                reasons.append("label_metadata_mismatch")
            if not shape_ok:
                reasons.append("invalid_or_missing_layer_shape")
            else:
                for layer, array in arrays.items():
                    if not np.isfinite(array[index]).all():
                        reasons.append(f"nonfinite_layer_{layer}")
            if reasons:
                invalid_ids.add(rid)
            key = (speaker, row.get("block_id", ""), microphone)
            feature_by_cell[key].append({"recording_id": rid, "row": row, "invalid": bool(reasons),
                                         "invalid_reasons": ";".join(sorted(set(reasons)))})
        feature_ids_by_mic[microphone] = mic_ids
        invalid_by_mic[microphone] = invalid_ids
        mic_shape_status[microphone] = {
            "metadata_exists": True,
            "metadata_row_count": len(rows),
            "all_layer_shapes_valid": shape_ok,
            "layer_shapes": {str(layer): list(arrays[layer].shape) for layer in arrays},
            "eligible_recording_ids": len(mic_ids),
            "invalid_embedding_count": len(invalid_ids),
        }

    matrix: list[dict] = []
    missing_rows: list[dict] = []
    for speaker in sorted(eligible_speakers):
        severity = metadata[speaker]["severity"]
        for block in BLOCKS:
            for microphone in MICROPHONES:
                key = (speaker, block, microphone)
                cell_raw = raw_by_cell.get(key, [])
                ordinary = [row for row in cell_raw if not row["is_appledouble"]]
                artifacts = [row for row in cell_raw if row["is_appledouble"]]
                readable_ids: set[str] = set()
                unreadable_count = 0
                unmanifested_count = 0
                wrong_sr = 0
                nonmono = 0
                for raw in ordinary:
                    manifest = master_by_path.get(raw["relative_path"])
                    try:
                        info = sf.info(str(raw["path"]))
                        readable = True
                        wrong_sr += int(int(info.samplerate) != 16000)
                        nonmono += int(int(info.channels) != 1)
                    except Exception:
                        readable = False
                    if not readable:
                        unreadable_count += 1
                    elif manifest is None:
                        unmanifested_count += 1
                    elif str(manifest.get("audio_readable", "")).lower() == "true":
                        readable_ids.add(manifest["recording_id"])
                    else:
                        unreadable_count += 1

                features = feature_by_cell.get(key, [])
                cell_feature_ids = {item["recording_id"] for item in features}
                valid_feature_ids = {item["recording_id"] for item in features if not item["invalid"]}
                missing_feature_ids = readable_ids - valid_feature_ids
                extra_feature_ids = cell_feature_ids - readable_ids
                raw_count = len(ordinary)
                missing_raw_count = max(EXPECTED_PER_BLOCK_CHANNEL - raw_count, 0)
                row = {
                    "dataset": "UA-Speech",
                    "speaker_id": speaker,
                    "severity_class": severity,
                    "block_id": block,
                    "microphone_id": microphone,
                    "expected_recording_count": EXPECTED_PER_BLOCK_CHANNEL,
                    "actual_raw_wav_count": raw_count,
                    "appledouble_artifact_count": len(artifacts),
                    "readable_wav_count": len(readable_ids),
                    "unreadable_wav_count": unreadable_count,
                    "unmanifested_raw_wav_count": unmanifested_count,
                    "wrong_sample_rate_count": wrong_sr,
                    "nonmono_count": nonmono,
                    "missing_raw_recording_count": missing_raw_count,
                    "existing_embedding_count": len(cell_feature_ids),
                    "valid_embedding_count": len(valid_feature_ids),
                    "missing_embedding_count": len(missing_feature_ids),
                    "invalid_embedding_count": sum(item["invalid"] for item in features),
                    "unexpected_embedding_count": len(extra_feature_ids),
                    "status": (
                        "MISSING_RAW" if missing_raw_count else
                        "UNREADABLE_RAW" if unreadable_count else
                        "INVALID_AUDIO_FORMAT" if wrong_sr or nonmono else
                        "MISSING_EMBEDDING" if missing_feature_ids else
                        "INVALID_EMBEDDING" if any(item["invalid"] for item in features) else
                        "COMPLETE"
                    ),
                }
                matrix.append(row)
                if row["status"] != "COMPLETE":
                    missing_rows.append(row.copy())

    mic_totals = {}
    for microphone in MICROPHONES:
        cells = [row for row in matrix if row["microphone_id"] == microphone]
        mic_totals[microphone] = {
            "eligible_speakers_complete": sum(
                all(row["status"] == "COMPLETE" for row in cells if row["speaker_id"] == speaker)
                for speaker in eligible_speakers
            ),
            "expected_readable_recordings": sum(row["readable_wav_count"] for row in cells),
            "raw_wav_count": sum(row["actual_raw_wav_count"] for row in cells),
            "readable_wav_count": sum(row["readable_wav_count"] for row in cells),
            "existing_embeddings": sum(row["existing_embedding_count"] for row in cells),
            "valid_embeddings": sum(row["valid_embedding_count"] for row in cells),
            "missing_raw_recordings_vs_255_per_cell": sum(row["missing_raw_recording_count"] for row in cells),
            "missing_embeddings_for_readable_raw": sum(row["missing_embedding_count"] for row in cells),
            "invalid_embeddings": sum(row["invalid_embedding_count"] for row in cells),
            "status": "COMPLETE" if all(row["status"] == "COMPLETE" for row in cells) else "BLOCKED",
        }

    exclusions = [
        {"speaker_id": speaker, "severity_class": severity, "is_excluded": True,
         "provenance": "user-specified; not author-confirmed 2026 paper IDs"}
        for speaker, severity in EXPECTED_EXCLUSIONS.items()
    ]
    summary = {
        "dataset": "UA-Speech",
        "eligible_speakers": len(eligible_speakers),
        "eligible_speaker_ids": sorted(eligible_speakers),
        "exclusions": exclusions,
        "blocks": list(BLOCKS),
        "paper_expected_per_speaker_block_speech_channel": EXPECTED_PER_BLOCK_CHANNEL,
        "array_channels": list(ALL_CHANNELS),
        "applicable_speech_channels": list(MICROPHONES),
        "M1_raw_wav_count": all_channel_raw["M1"],
        "M1_mapping": "Dataset README says M1 was generally used for synchronization tones; speech files are provided as M2-M8.",
        "microphone_totals": mic_totals,
        "feature_checkpoint": {"model_id": MODEL_ID, "revision": MODEL_REVISION,
                               "layers": list(LAYERS), "dimension": 768,
                               "pooling": "temporal_mean_valid_frames"},
        "feature_array_validation": mic_shape_status,
        "raw_audio_files_scanned": len(raw_files),
        "coverage_cell_count": len(matrix),
        "complete_cell_count": sum(row["status"] == "COMPLETE" for row in matrix),
        "blocked_cell_count": len(missing_rows),
        "features_extracted": False,
    }
    return matrix, {"summary": summary, "exceptions": missing_rows}


def write_csv_exclusive(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
