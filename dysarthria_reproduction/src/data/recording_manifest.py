from __future__ import annotations

import csv
import hashlib
import re
import wave
from collections import Counter, defaultdict
from pathlib import Path


FILENAME_RE = re.compile(r"^([^_]+)_([B][123])_([^_]+)_((?:M[2345678]))\.wav$", re.I)
COMMON_MICROPHONES = ("M3", "M5", "M6", "M7")
BLOCKS = ("B1", "B2", "B3")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def inspect_wav(path: Path) -> dict:
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sample_rate = wav.getframerate()
            frames = wav.getnframes()
            duration = frames / float(sample_rate) if sample_rate else 0.0
        return {
            "readable": True,
            "sample_rate": sample_rate,
            "channels": channels,
            "duration_seconds": duration,
            "read_error": "",
        }
    except Exception as exc:
        return {
            "readable": False,
            "sample_rate": None,
            "channels": None,
            "duration_seconds": None,
            "read_error": f"{type(exc).__name__}: {exc}",
        }


def build_manifest(project_root: Path) -> dict:
    raw_root = project_root / "data" / "raw"
    speaker_rows = read_csv(project_root / "data" / "metadata" / "speaker_metadata.csv")
    speaker_meta = {row["speaker_id"]: row for row in speaker_rows}

    valid_speakers = set(speaker_meta)
    master_rows: list[dict] = []
    artifacts: list[dict] = []
    unreadable: list[dict] = []

    for path in sorted(raw_root.rglob("*.wav")):
        relative = str(path.relative_to(project_root))
        if path.name.startswith("._"):
            artifacts.append({
                "artifact_type": "AppleDouble",
                "relative_file_path": relative,
                "filename": path.name,
                "corresponding_original_filename": path.name[2:],
                "file_size_bytes": path.stat().st_size,
                "reason": "Filename begins with ._",
            })
            continue

        info = inspect_wav(path)
        if not info["readable"]:
            unreadable.append({
                "artifact_type": "UnreadableWAV",
                "relative_file_path": relative,
                "filename": path.name,
                "corresponding_original_filename": path.name,
                "file_size_bytes": path.stat().st_size,
                "reason": info["read_error"],
            })
            continue

        match = FILENAME_RE.match(path.name)
        if not match:
            unreadable.append({
                "artifact_type": "InvalidFilename",
                "relative_file_path": relative,
                "filename": path.name,
                "corresponding_original_filename": path.name,
                "file_size_bytes": path.stat().st_size,
                "reason": "Filename does not match speaker_block_utterance_microphone.wav",
            })
            continue

        speaker_id, block_id, utterance_id, microphone_id = match.groups()
        if speaker_id not in valid_speakers:
            unreadable.append({
                "artifact_type": "InvalidSpeaker",
                "relative_file_path": relative,
                "filename": path.name,
                "corresponding_original_filename": path.name,
                "file_size_bytes": path.stat().st_size,
                "reason": f"Speaker {speaker_id} is not in verified speaker_metadata.csv",
            })
            continue

        meta = speaker_meta[speaker_id]
        recording_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:16]
        master_rows.append({
            "recording_id": recording_id,
            "speaker_id": speaker_id,
            "diagnosis": meta["diagnosis"],
            "severity": meta["severity"],
            "block_id": block_id,
            "utterance_id": utterance_id,
            "microphone_id": microphone_id.upper(),
            "sample_rate": info["sample_rate"],
            "channels": info["channels"],
            "duration_seconds": round(info["duration_seconds"], 6),
            "audio_readable": "True",
            "relative_file_path": relative,
            "file_extension": path.suffix.lower(),
            "file_size_bytes": path.stat().st_size,
            "duplicate_status": "UNIQUE",
        })

    path_counts = Counter(row["relative_file_path"] for row in master_rows)
    for row in master_rows:
        if path_counts[row["relative_file_path"]] > 1:
            row["duplicate_status"] = "DUPLICATE"

    master_fields = [
        "recording_id", "speaker_id", "diagnosis", "severity", "block_id", "utterance_id",
        "microphone_id", "sample_rate", "channels", "duration_seconds", "audio_readable",
        "relative_file_path", "file_extension", "file_size_bytes", "duplicate_status",
    ]
    metadata_dir = project_root / "data" / "metadata"
    write_csv(metadata_dir / "recording_manifest.csv", master_rows, master_fields)

    common_subset_rows = {}
    for microphone in COMMON_MICROPHONES:
        subset = [row for row in master_rows if row["microphone_id"] == microphone]
        common_subset_rows[microphone] = subset
        write_csv(metadata_dir / f"recording_manifest_{microphone}.csv", subset, master_fields)

    coverage_rows: list[dict] = []
    block_coverage_rows: list[dict] = []
    population_rows: list[dict] = []

    for microphone in ("M2", "M3", "M4", "M5", "M6", "M7", "M8"):
        rows = [row for row in master_rows if row["microphone_id"] == microphone]
        population_rows.append({
            "microphone_id": microphone,
            "recording_count": len(rows),
            "speaker_count": len(set(row["speaker_id"] for row in rows)),
            "block_count": len(set(row["block_id"] for row in rows)),
            "distinct_utterance_count": len(set(row["utterance_id"] for row in rows)),
        })

        for speaker in sorted(valid_speakers):
            speaker_rows = [row for row in rows if row["speaker_id"] == speaker]
            utterances = set(row["utterance_id"] for row in speaker_rows)
            speaker_meta_row = speaker_meta[speaker]

            missing_blocks = [block for block in BLOCKS if not any(row["block_id"] == block for row in speaker_rows)]
            block_counts = Counter(row["block_id"] for row in speaker_rows)
            missing_combo = [f"{block}/{microphone}" for block in BLOCKS for microphone_id in (microphone,) if block_counts[block] == 0]

            coverage_rows.append({
                "microphone_id": microphone,
                "speaker_id": speaker,
                "diagnosis": speaker_meta_row["diagnosis"],
                "severity": speaker_meta_row["severity"],
                "recording_count": len(speaker_rows),
                "distinct_utterance_ids": len(utterances),
                "missing_blocks": ";".join(missing_blocks),
                "missing_block_microphone_combinations": ";".join(missing_combo),
                "block_B1_count": block_counts["B1"],
                "block_B2_count": block_counts["B2"],
                "block_B3_count": block_counts["B3"],
                "deviation_from_765": len(speaker_rows) - 765,
            })

            for block in BLOCKS:
                block_rows = [row for row in speaker_rows if row["block_id"] == block]
                block_utterances = set(row["utterance_id"] for row in block_rows)
                block_coverage_rows.append({
                    "microphone_id": microphone,
                    "speaker_id": speaker,
                    "block_id": block,
                    "recording_count": len(block_rows),
                    "distinct_utterance_ids": len(block_utterances),
                    "deviation_from_255": len(block_rows) - 255,
                })

    write_csv(project_root / "results" / "tables" / "microphone_speaker_coverage.csv", coverage_rows, [
        "microphone_id", "speaker_id", "diagnosis", "severity", "recording_count", "distinct_utterance_ids",
        "missing_blocks", "missing_block_microphone_combinations", "block_B1_count", "block_B2_count",
        "block_B3_count", "deviation_from_765",
    ])
    write_csv(project_root / "results" / "tables" / "microphone_block_coverage.csv", block_coverage_rows, [
        "microphone_id", "speaker_id", "block_id", "recording_count", "distinct_utterance_ids", "deviation_from_255",
    ])
    write_csv(project_root / "results" / "tables" / "recording_population_summary.csv", population_rows, [
        "microphone_id", "recording_count", "speaker_count", "block_count", "distinct_utterance_count",
    ])
    write_csv(project_root / "results" / "tables" / "dataset_artifacts.csv", artifacts + unreadable, [
        "artifact_type", "relative_file_path", "filename", "corresponding_original_filename",
        "file_size_bytes", "reason",
    ])

    return {
        "master_rows": master_rows,
        "artifacts": artifacts,
        "unreadable": unreadable,
        "common_subset_rows": common_subset_rows,
        "coverage_rows": coverage_rows,
        "block_coverage_rows": block_coverage_rows,
        "population_rows": population_rows,
        "speaker_meta": speaker_meta,
    }
