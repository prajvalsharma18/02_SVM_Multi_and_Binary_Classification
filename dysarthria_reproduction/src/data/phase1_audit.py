from __future__ import annotations

import hashlib
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

from .metadata_validator import read_authoritative_dysarthric_metadata, validate_metadata_rows


SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}


def relative_project_path(path: Path, project_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return str(path.resolve())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_speaker_dirs(group_root: Path) -> list[Path]:
    speakers: set[Path] = set()
    for audio_root in group_root.rglob("audio"):
        for path in audio_root.rglob("*"):
            if path.is_dir() and path.name and (path.name.startswith("C") or path.name.startswith("M") or path.name.startswith("F")):
                # Require the directory to contain direct audio files or be a known final speaker folder.
                has_audio = any(child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS for child in path.iterdir())
                if has_audio:
                    speakers.add(path)
    return sorted(speakers)


def audio_info(path: Path) -> dict:
    try:
        info = sf.info(str(path))
        return {
            "readable": True,
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "duration_seconds": float(info.duration),
            "error": "",
        }
    except Exception as exc:
        return {"readable": False, "sample_rate": None, "channels": None,
                "duration_seconds": None, "error": f"{type(exc).__name__}: {exc}"}


def audit_phase1(project_root: Path, raw_directory: Path) -> dict:
    issues: list[str] = []
    ctl_root = raw_directory / "CTL"
    dys_root = raw_directory / "DYS"

    if not ctl_root.exists():
        issues.append(f"Control dataset directory not found: {ctl_root}")
    if not dys_root.exists():
        issues.append(f"Dysarthric dataset directory not found: {dys_root}")

    speaker_dirs: dict[str, tuple[str, Path]] = {}
    if ctl_root.exists():
        for path in find_speaker_dirs(ctl_root):
            speaker_dirs.setdefault(path.name, ("CONTROL", path))
    if dys_root.exists():
        for path in find_speaker_dirs(dys_root):
            speaker_dirs.setdefault(path.name, ("DYSARTHRIC", path))

    dys_metadata, metadata_issues = read_authoritative_dysarthric_metadata(dys_root)
    issues.extend(metadata_issues)

    speaker_rows: list[dict] = []
    for speaker_id in sorted(speaker_dirs):
        diagnosis, _ = speaker_dirs[speaker_id]
        if diagnosis == "CONTROL":
            row = {
                "speaker_id": speaker_id,
                "diagnosis": "CONTROL",
                "speaker_group": "CTL",
                "severity": "UNKNOWN",
                "number_of_audio_files": 0,
                "metadata_source": "CTL dataset grouping and copied readme_UASpeech.txt naming convention: C = control",
                "verification_status": "VERIFIED",
            }
        else:
            row = dict(dys_metadata.get(speaker_id, {
                "speaker_id": speaker_id,
                "diagnosis": "DYSARTHRIC",
                "speaker_group": "DYS",
                "severity": "UNKNOWN",
                "number_of_audio_files": 0,
                "metadata_source": "DYS dataset grouping and copied readme_UASpeech.txt naming convention",
                "verification_status": "REQUIRES_REVIEW",
            }))
        speaker_rows.append(row)

    for metadata_speaker in dys_metadata:
        if metadata_speaker not in speaker_dirs:
            issues.append(f"Spreadsheet speaker {metadata_speaker} has no discovered audio speaker directory.")

    recording_rows: list[dict] = []
    size_groups: dict[int, list[dict]] = defaultdict(list)
    for path in sorted(raw_directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        speaker_id = None
        for candidate in sorted(speaker_dirs, key=len, reverse=True):
            if candidate in path.parts:
                speaker_id = candidate
                break
        if speaker_id is None:
            speaker_id = "UNKNOWN"
            issues.append(f"Could not identify speaker directory for recording: {relative_project_path(path, project_root)}")

        info = audio_info(path)
        if not info["readable"]:
            issues.append(f"Unreadable audio file: {relative_project_path(path, project_root)} ({info['error']})")

        row = {
            "recording_id": hashlib.sha256(relative_project_path(path, project_root).encode("utf-8")).hexdigest()[:16],
            "speaker_id": speaker_id,
            "relative_file_path": relative_project_path(path, project_root),
            "file_extension": path.suffix.lower(),
            "sample_rate": info["sample_rate"],
            "channels": info["channels"],
            "duration_seconds": info["duration_seconds"],
            "audio_readable": info["readable"],
            "file_size_bytes": path.stat().st_size,
            "duplicate_status": "UNIQUE",
        }
        recording_rows.append(row)
        size_groups[path.stat().st_size].append(row)

    for rows in size_groups.values():
        if len(rows) < 2:
            continue
        hash_groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            path = project_root / row["relative_file_path"]
            try:
                hash_groups[sha256(path)].append(row)
            except Exception as exc:
                issues.append(f"Could not hash duplicate candidate {row['relative_file_path']}: {exc}")
        for duplicate_rows in hash_groups.values():
            if len(duplicate_rows) > 1:
                for row in duplicate_rows:
                    row["duplicate_status"] = "DUPLICATE"

    counts = Counter(row["speaker_id"] for row in recording_rows)
    for row in speaker_rows:
        row["number_of_audio_files"] = counts[row["speaker_id"]]
    issues.extend(validate_metadata_rows(speaker_rows))

    speaker_report = []
    for row in speaker_rows:
        speaker_report.append(dict(row))

    readable = [row["duration_seconds"] for row in recording_rows if row["audio_readable"] and row["duration_seconds"] is not None]
    durations = sorted(readable)
    duration_stats = {
        "count": len(durations),
        "minimum_seconds": durations[0] if durations else None,
        "maximum_seconds": durations[-1] if durations else None,
        "average_seconds": statistics.fmean(durations) if durations else None,
        "median_seconds": statistics.median(durations) if durations else None,
    }

    control_count = sum(row["diagnosis"] == "CONTROL" and row["verification_status"] == "VERIFIED" for row in speaker_rows)
    dys_count = sum(row["diagnosis"] == "DYSARTHRIC" and row["verification_status"] == "VERIFIED" for row in speaker_rows)
    unknown_count = sum(row["diagnosis"] == "UNKNOWN" or row["verification_status"] == "REQUIRES_REVIEW" for row in speaker_rows)

    empty_directories = []
    for diagnosis, speaker_dir in speaker_dirs.values():
        if not any(child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS for child in speaker_dir.rglob("*")):
            empty_directories.append(relative_project_path(speaker_dir, project_root))

    severity_counts = Counter(row["severity"] for row in speaker_rows if row["diagnosis"] == "DYSARTHRIC")
    corrupted = [row for row in recording_rows if not row["audio_readable"]]
    duplicates = [row for row in recording_rows if row["duplicate_status"] == "DUPLICATE"]

    return {
        "dataset_name": "UA-Speech",
        "raw_directory": str(raw_directory),
        "scan_scope": "all copied CTL/DYS audio variants under data/raw",
        "total_speaker_directories": len(speaker_dirs),
        "verified_control_speakers": control_count,
        "verified_dysarthric_speakers": dys_count,
        "unknown_speakers": unknown_count,
        "expected_control_speakers": 13,
        "expected_control_count_confirmed": control_count == 13,
        "expected_total_speakers": 28,
        "total_speakers_expected_confirmed": len(speaker_rows) == 28,
        "total_audio_recordings": len(recording_rows),
        "speaker_recording_counts": dict(sorted(counts.items())),
        "speaker_metadata": speaker_report,
        "recording_metadata": recording_rows,
        "audio_extensions": dict(sorted(Counter(row["file_extension"] for row in recording_rows).items())),
        "sample_rate_distribution": dict(sorted(Counter(str(row["sample_rate"] or "unreadable") for row in recording_rows).items())),
        "channel_distribution": dict(sorted(Counter(str(row["channels"] or "unreadable") for row in recording_rows).items())),
        "duration_statistics": duration_stats,
        "corrupted_or_unreadable": corrupted,
        "duplicate_recordings": duplicates,
        "empty_directories": empty_directories,
        "severity_distribution_verified": dict(severity_counts),
        "missing_or_inconsistent_metadata": sorted(set(issues)),
        "issues_requiring_manual_intervention": sorted(set(issues)),
        "loso_support": {
            "binary_verified_speaker_count": control_count + dys_count,
            "binary_fold_count_if_approved": 28 if control_count + dys_count == 28 and unknown_count == 0 else None,
            "severity_verified_speaker_count": dys_count,
            "severity_fold_count_if_approved": 15 if dys_count == 15 and unknown_count == 0 else None,
            "fold_generation_status": "NOT_GENERATED",
        },
    }
