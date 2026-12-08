from __future__ import annotations

import csv
from pathlib import Path

import xlrd


SEVERITY_MAP = {
    "very low": "Very Low",
    "low": "Low",
    "mid": "Medium",
    "medium": "Medium",
    "high": "High",
}


def normalize_severity(value: str) -> str:
    text = str(value).strip()
    lowered = text.lower()
    for key, normalized in SEVERITY_MAP.items():
        if lowered.startswith(key):
            return normalized
    return "UNKNOWN"


def read_authoritative_dysarthric_metadata(dys_root: Path) -> tuple[dict[str, dict], list[str]]:
    issues: list[str] = []
    xls_candidates = list(dys_root.rglob("speaker_wordlist.xls"))
    if not xls_candidates:
        issues.append("Authoritative dysarthric speaker spreadsheet not found under DYS/UASpeech/doc.")
        return {}, issues

    xls_path = xls_candidates[0]
    try:
        book = xlrd.open_workbook(str(xls_path))
        sheet = book.sheet_by_name("Speaker")
    except Exception as exc:
        issues.append(f"Could not read authoritative XLS metadata {xls_path}: {type(exc).__name__}: {exc}")
        return {}, issues

    metadata: dict[str, dict] = {}
    for row_index in range(sheet.nrows):
        speaker_id = str(sheet.cell_value(row_index, 0)).strip()
        if not speaker_id or speaker_id.endswith(":") or " " in speaker_id:
            continue
        if not (speaker_id.startswith("M") or speaker_id.startswith("F")):
            continue
        if speaker_id in {"M02", "M03", "F01"}:
            continue
        severity = normalize_severity(str(sheet.cell_value(row_index, 2)))
        metadata[speaker_id] = {
            "speaker_id": speaker_id,
            "diagnosis": "DYSARTHRIC",
            "speaker_group": "DYS",
            "severity": severity,
            "number_of_audio_files": 0,
            "metadata_source": str(xls_path.relative_to(dys_root.parents[2])),
            "verification_status": "VERIFIED" if severity != "UNKNOWN" else "REQUIRES_REVIEW",
        }

    if not metadata:
        issues.append("No dysarthric speaker rows could be parsed from the authoritative spreadsheet.")
    return metadata, issues


def validate_metadata_rows(rows: list[dict]) -> list[str]:
    issues: list[str] = []
    required = {"speaker_id", "diagnosis", "speaker_group", "severity", "number_of_audio_files", "metadata_source", "verification_status"}
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        missing = required - set(row)
        if missing:
            issues.append(f"Speaker metadata row {index} missing fields: {', '.join(sorted(missing))}")
            continue
        speaker_id = str(row.get("speaker_id", "")).strip()
        if not speaker_id:
            issues.append(f"Speaker metadata row {index} has no speaker_id.")
        elif speaker_id in seen:
            issues.append(f"Duplicate speaker metadata row for speaker_id={speaker_id}")
        seen.add(speaker_id)

        if row.get("diagnosis") not in {"CONTROL", "DYSARTHRIC", "UNKNOWN"}:
            issues.append(f"Invalid diagnosis for speaker {speaker_id}: {row.get('diagnosis')}")
        if row.get("severity") not in {"Very Low", "Low", "Medium", "High", "UNKNOWN"}:
            issues.append(f"Invalid severity for speaker {speaker_id}: {row.get('severity')}")
        if row.get("verification_status") not in {"VERIFIED", "REQUIRES_REVIEW"}:
            issues.append(f"Invalid verification_status for speaker {speaker_id}: {row.get('verification_status')}")
    return issues


def write_speaker_metadata(path: Path, rows: list[dict]) -> None:
    fieldnames = ["speaker_id", "diagnosis", "speaker_group", "severity", "number_of_audio_files", "metadata_source", "verification_status"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: item["speaker_id"]):
            writer.writerow({field: row.get(field) for field in fieldnames})
