from __future__ import annotations

import csv
import json
import statistics
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
EXPECTED_BINARY = {"Healthy": 13, "Dysarthric": 15}
EXPECTED_SEVERITY = {"Very Low": 4, "Low": 3, "Medium": 3, "High": 5}


def _wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        rate = wav.getframerate()
        frames = wav.getnframes()
        duration = frames / float(rate) if rate else 0.0
    return {"sample_rate": rate, "number_of_channels": channels, "duration_seconds": duration, "readable": True, "error": ""}


def _soundfile_info(path: Path) -> dict:
    try:
        import soundfile as sf
        info = sf.info(str(path))
        return {
            "sample_rate": int(info.samplerate),
            "number_of_channels": int(info.channels),
            "duration_seconds": float(info.duration),
            "readable": True,
            "error": "",
        }
    except Exception as exc:
        return {"sample_rate": None, "number_of_channels": None, "duration_seconds": None,
                "readable": False, "error": f"{type(exc).__name__}: {exc}"}


def read_audio_info(path: Path) -> dict:
    if path.suffix.lower() == ".wav":
        try:
            return _wav_info(path)
        except Exception as exc:
            return {"sample_rate": None, "number_of_channels": None, "duration_seconds": None,
                    "readable": False, "error": f"{type(exc).__name__}: {exc}"}
    return _soundfile_info(path)


def read_metadata(metadata_path: Path) -> tuple[list[dict], list[str]]:
    if not metadata_path.exists():
        return [], [f"Metadata file not found: {metadata_path}"]

    issues: list[str] = []
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"speaker_id", "dataset_name", "class_label", "severity_label", "audio_path",
                    "audio_filename", "sample_rate", "number_of_channels", "duration_seconds",
                    "file_format", "metadata_source"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            issues.append("Metadata header missing fields: " + ", ".join(sorted(missing)))
        rows = [dict(row) for row in reader]
    if not rows:
        issues.append("Metadata file contains no confirmed or provisional speaker records.")
    return rows, issues


def infer_directory_speaker(raw_root: Path, audio_path: Path) -> tuple[str | None, str]:
    try:
        relative = audio_path.resolve().relative_to(raw_root.resolve())
    except ValueError:
        return None, "path_not_below_configured_raw_directory"
    if len(relative.parts) < 2:
        return None, "speaker_directory_not_identifiable"
    return relative.parts[0], "inferred_from_first_directory_below_raw_root"


def audit(raw_directory: Path | None, metadata_path: Path, supported_formats: Iterable[str]) -> dict:
    formats = {item.lower() if item.startswith(".") else f".{item.lower()}" for item in supported_formats}
    rows, metadata_issues = read_metadata(metadata_path)

    audio_files: list[dict] = []
    unresolved: list[str] = []
    unresolved.extend(metadata_issues)

    if raw_directory is None:
        unresolved.append("No local dataset directory is configured. Set dataset.raw_data_directory in config.yaml to the UA-Speech root.")
        scan_status = "not_configured"
    elif not raw_directory.exists():
        unresolved.append(f"Configured dataset directory does not exist: {raw_directory}")
        scan_status = "missing_directory"
    else:
        scan_status = "scanned"
        metadata_by_filename = {
            str(row.get("audio_filename", "")).strip(): row
            for row in rows
            if str(row.get("audio_filename", "")).strip()
        }
        metadata_by_basename = defaultdict(list)
        for row in rows:
            filename = str(row.get("audio_filename", "")).strip()
            if filename:
                metadata_by_basename[filename].append(row)

        for path in sorted(raw_directory.rglob("*")):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix not in formats:
                if suffix in AUDIO_EXTENSIONS:
                    unresolved.append(f"Audio format outside configured supported formats: {path}")
                continue

            info = read_audio_info(path)
            if not info["readable"]:
                unresolved.append(f"Unreadable supported audio file: {path} ({info['error']})")

            matches = metadata_by_basename.get(path.name, [])
            if len(matches) == 1:
                meta = matches[0]
                speaker_id = str(meta.get("speaker_id", "")).strip() or None
                class_label = str(meta.get("class_label", "")).strip() or None
                severity_label = str(meta.get("severity_label", "")).strip() or None
                metadata_source = str(meta.get("metadata_source", "")).strip() or "metadata_csv"
                confirmation = "confirmed_metadata" if metadata_source else "unresolved"
            elif len(matches) > 1:
                speaker_id = class_label = severity_label = None
                metadata_source = "ambiguous_metadata_rows"
                confirmation = "ambiguous"
                unresolved.append(f"Ambiguous metadata: multiple CSV rows for {path.name}")
            else:
                speaker_id, metadata_source = infer_directory_speaker(raw_directory, path)
                class_label = severity_label = None
                confirmation = "unresolved_inferred_directory" if speaker_id else "unresolved"

            audio_files.append({
                "audio_path": str(path),
                "audio_filename": path.name,
                "file_format": suffix,
                "speaker_id": speaker_id,
                "class_label": class_label,
                "severity_label": severity_label,
                "sample_rate": info["sample_rate"],
                "number_of_channels": info["number_of_channels"],
                "duration_seconds": info["duration_seconds"],
                "metadata_source": metadata_source,
                "confirmation_status": confirmation,
                "readable": info["readable"],
                "read_error": info["error"],
            })

    speakers: dict[str, dict] = {}
    for item in audio_files:
        sid = item["speaker_id"]
        if not sid:
            continue
        speakers.setdefault(sid, {"speaker_id": sid, "class_labels": set(), "severity_labels": set(),
                                  "metadata_sources": set(), "utterance_count": 0})
        record = speakers[sid]
        record["utterance_count"] += 1
        if item["class_label"]:
            record["class_labels"].add(item["class_label"])
        if item["severity_label"]:
            record["severity_labels"].add(item["severity_label"])
        record["metadata_sources"].add(item["metadata_source"])

    speaker_report = []
    for sid in sorted(speakers):
        record = speakers[sid]
        classes = sorted(record["class_labels"])
        severities = sorted(record["severity_labels"])
        if len(classes) != 1:
            unresolved.append(f"Speaker {sid}: class label missing or ambiguous ({classes or 'none'})")
        if "Dysarthric" in classes and len(severities) != 1:
            unresolved.append(f"Speaker {sid}: dysarthric severity label missing or ambiguous ({severities or 'none'})")
        if "Healthy" in classes and severities:
            unresolved.append(f"Speaker {sid}: healthy speaker has a severity label; verify metadata")
        speaker_report.append({
            "speaker_id": sid,
            "utterance_count": record["utterance_count"],
            "class_labels": classes,
            "severity_labels": severities,
            "metadata_sources": sorted(record["metadata_sources"]),
            "confirmation_status": "confirmed" if len(classes) == 1 and
                ("Healthy" in classes or len(severities) == 1) else "unresolved_or_ambiguous",
        })

    for item in audio_files:
        if item["confirmation_status"].startswith("unresolved"):
            unresolved.append(f"Speaker/class/severity cannot be confirmed for {item['audio_path']}")

    readable_durations = [item["duration_seconds"] for item in audio_files
                          if item["readable"] and item["duration_seconds"] is not None]
    durations = sorted(readable_durations)
    if durations:
        duration_stats = {
            "count": len(durations),
            "min_seconds": durations[0],
            "max_seconds": durations[-1],
            "mean_seconds": statistics.fmean(durations),
            "median_seconds": statistics.median(durations),
        }
    else:
        duration_stats = {"count": 0, "min_seconds": None, "max_seconds": None,
                          "mean_seconds": None, "median_seconds": None}

    binary_counts = Counter()
    severity_counts = Counter()
    for record in speaker_report:
        if len(record["class_labels"]) == 1:
            binary_counts[record["class_labels"][0]] += 1
        if "Dysarthric" in record["class_labels"] and len(record["severity_labels"]) == 1:
            severity_counts[record["severity_labels"][0]] += 1

    return {
        "dataset_name": "UA-Speech",
        "raw_directory": str(raw_directory) if raw_directory else None,
        "metadata_file": str(metadata_path),
        "scan_status": scan_status,
        "audio_file_count": len(audio_files),
        "readable_audio_file_count": sum(1 for item in audio_files if item["readable"]),
        "supported_formats": sorted(formats),
        "sample_rate_distribution": dict(sorted(Counter(str(item["sample_rate"]) if item["sample_rate"] is not None else "unreadable"
                                                      for item in audio_files).items())),
        "channel_distribution": dict(sorted(Counter(str(item["number_of_channels"]) if item["number_of_channels"] is not None else "unreadable"
                                                     for item in audio_files).items())),
        "duration_statistics": duration_stats,
        "unique_inferred_or_confirmed_speakers": len(speakers),
        "observed_binary_speaker_counts": dict(binary_counts),
        "observed_severity_speaker_counts": dict(severity_counts),
        "expected_binary_speaker_counts": EXPECTED_BINARY,
        "expected_severity_speaker_counts": EXPECTED_SEVERITY,
        "binary_count_matches_expectation": dict(binary_counts) == EXPECTED_BINARY,
        "severity_count_matches_expectation": dict(severity_counts) == EXPECTED_SEVERITY,
        "speaker_report": speaker_report,
        "audio_files": audio_files,
        "unresolved_assumptions": sorted(set(unresolved)),
    }
