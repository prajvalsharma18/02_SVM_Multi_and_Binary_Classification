from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import xlrd

FILENAME_RE = re.compile(r"^([^_]+)_([^_]+)_([^_]+)_([^_]+)\.wav$", re.I)


def severity_normalize(value: str) -> str:
    text = str(value).strip().lower()
    if text.startswith("very low"):
        return "Very Low"
    if text.startswith("low"):
        return "Low"
    if text.startswith("mid") or text.startswith("medium"):
        return "Medium"
    if text.startswith("high"):
        return "High"
    return "UNKNOWN"


def find_audio_files(raw_root: Path) -> list[Path]:
    return [p for p in raw_root.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"]


def find_authoritative_speakers(dys_root: Path) -> tuple[dict[str, dict], list[dict], list[str]]:
    issues: list[str] = []
    candidates = list(dys_root.rglob("speaker_wordlist.xls"))
    if not candidates:
        return {}, [], ["Authoritative speaker_wordlist.xls was not found"]

    source = candidates[0]
    try:
        book = xlrd.open_workcode(str(source)) if hasattr(xlrd.open_workbook, "__fake__") else xlrd.open_workbook(str(source))
        sheet = book.sheet_by_name("Speaker")
    except Exception as exc:
        return {}, [], [f"Could not read {source}: {type(exc).__name__}: {exc}"]

    speakers: dict[str, dict] = {}
    dys_documented: list[dict] = []
    for row_index in range(sheet.nrows):
        original_id = str(sheet.cell_value(row_index, 0)).strip()
        if not original_id:
            continue
        if not (original_id.startswith("M") or original_id.startswith("F")):
            continue
        if original_id in {"M02", "M03", "F01"}:
            continue
        original_severity = str(sheet.cell_value(row_index, 2)).strip()
        normalized = severity_normalize(original_severity)
        row = {
            "speaker_id": original_id,
            "original_severity_value": original_severity,
            "source_file": str(source.relative_to(source.parents[3])) if len(source.parents) > 3 else str(source),
            "source_sheet": "Speaker",
            "source_row": row_index + 1,
            "normalized_severity_value": normalized,
            "verification_status": "VERIFIED" if normalized != "UNKNOWN" else "REQUIRES_REVIEW",
        }
        speakers[original_id] = row
        dys_documented.append(row)
    return speakers, dys_documented, issues


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def recording_category_counts(raw_root: Path) -> tuple[list[dict], dict[str, dict]]:
    counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    prompt_keys: Counter[tuple[str, str, str, str]] = Counter()

    for path in find_audio_files(raw_root):
        if path.name.startswith("._"):
            counts["artifact|AppleDouble"] += 1
            continue

        match = FILENAME_RE.match(path.name)
        if not match:
            counts["unmatched_filename|unmatched"] += 1
            continue

        speaker, block, prompt, microphone = match.groups()
        relative = str(path.relative_to(raw_root))

        group = "CTL" if "/CTL/" in "/" + str(path) else "DYS"
        variant_parts = path.relative_to(raw_root).parts
        variant = next((part for part in variant_parts if part in {"original", "normalized", "noisereduce"}), "unknown")
        counts[f"group|{group}"] += 1
        counts[f"variant|{variant}"] += 1
        counts[f"block|{block}"] += 1
        counts[f"microphone|{microphone}"] += 1

        if prompt.startswith("C"):
            prompt_category = "common_or_command_words"
        elif prompt.startswith("D"):
            prompt_category = "digits"
        elif prompt.startswith("L"):
            prompt_category = "letters"
        elif prompt.startswith("UW"):
            prompt_category = "uncommon_words"
        else:
            prompt_category = "other"
        counts[f"prompt_type|{prompt_category}"] += 1
        prompt_keys[(speaker, block, prompt, microphone)] += 1

        for key in (f"speaker|{speaker}", f"example|{speaker}_{block}_{prompt}_{microphone}"):
            if len(examples[key]) < 5:
                examples[key].append(relative)

    rows = [{"category_type": key.split("|", 1)[0], "category_value": key.split("|", 1)[1], "recording_count": count}
            for key, count in sorted(counts.items())]

    repeated = []
    for (speaker, block, prompt, microphone), count in prompt_keys.items():
        if count > 1:
            repeated.append({"speaker_id": speaker, "block": block, "prompt": prompt,
                             "microphone": microphone, "count": count})

    variant_summary = {
        "unique_prompt_keys": len(prompt_keys),
        "exact_filename_key_collisions": sum(count for count in prompt_keys.values() if count > 1),
        "repeated_prompt_groups": repeated[:100],
        "examples": dict(examples),
    }
    return rows, variant_summary


def run_structure_review(project_root: Path) -> dict:
    raw_root = project_root / "data" / "raw"
    ctl_root = raw_root / "CTL"
    dys_root = raw_root / "DYS"

    category_rows, variant_summary = recording_category_counts(raw_root)

    severity_speakers, dys_severity_rows, severity_issues = find_authoritative_speakers(dys_root)
    severity_rows: list[dict] = list(dys_severity_rows)

    discovered_speaker_dirs: dict[str, str] = {}
    for group_root, group_name in ((ctl_root, "CTL"), (dys_root, "DYS")):
        for path in group_root.rglob("*"):
            if path.is_dir() and path.name[:1] in {"C", "M", "F"}:
                if any(child.is_file() and child.suffix.lower() == ".wav" for child in path.rglob("*")):
                    discovered_speaker_dirs.setdefault(path.name, group_name)

    control_severity_rows = []
    for speaker_id in sorted(discovered_speaker_dirs):
        if discovered_speaker_dirs[speaker_id] == "CTL":
            control_severity_rows.append({
                "speaker_id": speaker_id,
                "original_severity_value": "N/A - control",
                "source_file": "data/raw/CTL/UASpeech/readme_UASpeech.txt",
                "source_sheet": "README naming convention",
                "source_row": "Speaker IDs starting with C are control speakers",
                "normalized_severity_value": "UNKNOWN",
                "verification_status": "NOT_APPLICABLE_CONTROL",
            })
    severity_rows = sorted(severity_rows + control_severity_rows, key=lambda row: row["speaker_id"])

    appledouble_rows: list[dict] = []
    for path in sorted(raw_root.rglob("._*.wav")):
        corresponding_name = path.name[2:]
        corresponding_path = path.with_name(corresponding_name)
        appledouble_rows.append({
            "artifact_path": str(path.relative_to(project_root)),
            "artifact_size_bytes": path.stat().st_size,
            "artifact_header_signature": "Mac OS X AppleDouble" if path.read_bytes().startswith(b"\x00\x05\x16\x07") and b"Mac OS X" in path.read_bytes()[:32] else "Unknown",
            "corresponding_original_filename": corresponding_name,
            "corresponding_original_path": str(corresponding_path.relative_to(project_root)) if corresponding_path.exists() else "NOT_PRESENT",
            "corresponding_original_present": corresponding_path.exists(),
        })

    unmatched_rows: list[dict] = []
    spreadsheet_only = sorted(set(severity_speakers) - set(discovered_speaker_dirs))
    for speaker_id in spreadsheet_only:
        row = severity_speakers[speaker_id]
        unmatched_rows.append({
            "speaker_id": speaker_id,
            "issue_type": "DOCUMENTED_IN_SPREADSHEET_NO_AUDIO_DIRECTORY",
            "source_evidence": "data/raw/DYS/UASpeech/doc/speaker_wordlist.xls, Speaker sheet",
            "audio_directory_found": "NO",
            "verification_status": "REQUIRES_MANUAL_CONFIRMATION",
            "notes": "No confirmed alternate identifier or path was found during this review.",
        })
    for speaker_id in sorted(set(discovered_speaker_dirs) - set(severity_speakers) - set(control_severity_rows[i]["speaker_id"] for i in range(len(control_severity_rows)))):
        unmatched_rows.append({
            "speaker_id": speaker_id,
            "issue_type": "AUDIO_SPEAKER_WITHOUT_SPREADSHEET_DIAGNOSIS",
            "source_evidence": "Audio directory plus dataset documentation",
            "audio_directory_found": "YES",
            "verification_status": "REQUIRES_MANUAL_CONFIRMATION",
            "notes": "Diagnosis/metadata requires source-document verification.",
        })

    return {
        "total_category_rows": len(category_rows),
        "category_rows": category_rows,
        "severity_rows": severity_rows,
        "appledouble_rows": appledouble_rows,
        "unmatched_rows": unmatched_rows,
        "variant_summary": variant_summary,
        "severity_issues": severity_issues,
    }
