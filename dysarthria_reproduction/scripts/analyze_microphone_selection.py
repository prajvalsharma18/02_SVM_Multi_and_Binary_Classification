from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import load_config
from src.utils.logging_config import configure_logging

FILENAME_RE = re.compile(r"^([^_]+)_([^_]+)_([^_]+)_([^_]+)\.wav$", re.I)
BLOCKS = ["B1", "B2", "B3"]
MICROPHONES = ["M2", "M3", "M4", "M5", "M6", "M7", "M8"]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_speaker_metadata(path: Path) -> dict[str, dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["speaker_id"]: row for row in csv.DictReader(handle)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2B microphone and recording manifest analysis; LOSO-only review.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    log = configure_logging(config["reproducibility"]["logging"]["level"], config["reproducibility"]["logging"]["log_directory"])

    speaker_meta = read_speaker_metadata(PROJECT_ROOT / "data" / "metadata" / "speaker_metadata.csv")
    manifest_path = PROJECT_ROOT / "data" / "metadata" / "recording_metadata.csv"

    block_counts: dict[str, Counter[str]] = defaultdict(Counter)
    mic_counts: dict[str, Counter[str]] = defaultdict(Counter)
    combo_counts: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    utterance_mics: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    manifest_rows = 0
    duplicate_paths: list[str] = []
    seen_paths: set[str] = set()
    apple_artifacts: list[str] = []
    invalid_parsing: list[str] = []
    invalid_speakers: list[str] = []
    missing_manifest_fields: Counter[str] = Counter()

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"recording_id", "speaker_id", "relative_file_path", "file_extension", "sample_rate", "channels", "duration_seconds", "audio_readable", "file_size_bytes", "duplicate_status"}
        missing_headers = required - set(reader.fieldnames or [])
        for field in missing_headers:
            missing_manifest_fields[field] += 1

        for row in reader:
            manifest_rows += 1
            rel_path = row.get("relative_file_path", "")
            if rel_path in seen_paths:
                duplicate_paths.append(rel_path)
            seen_paths.add(rel_path)

            filename = Path(rel_path).name
            if filename.startswith("._"):
                apple_artifacts.append(rel_path)
                continue

            match = FILENAME_RE.match(filename)
            if not match:
                invalid_parsing.append(rel_path)
                continue

            speaker, block, utterance, microphone = match.groups()
            if speaker not in speaker_meta:
                invalid_speakers.append(speaker)

            if row.get("audio_readable", "").lower() != "true":
                continue

            block_counts[speaker][block] += 1
            mic_counts[speaker][microphone] += 1
            combo_counts[speaker][(block, microphone)] += 1
            utterance_mics[speaker][utterance].add(microphone)

    summary_rows: list[dict] = []
    for speaker in sorted(speaker_meta):
        distinct = set(utterance_mics[speaker])
        repeated_across_mics = sum(1 for microphones in utterance_mics[speaker].values() if len(microphones) > 1)
        missing = []
        for block in BLOCKS:
            for mic in MICROPHONES:
                if combo_counts[speaker][(block, mic)] == 0:
                    missing.append(f"{block}/{mic}")

        row = {
            "speaker_id": speaker,
            "diagnosis": speaker_meta[speaker]["diagnosis"],
            "severity": speaker_meta[speaker]["severity"],
            "total_valid_recordings": sum(block_counts[speaker].values()),
            "distinct_utterance_ids": len(distinct),
            "utterance_ids_repeated_across_microphones": repeated_across_mics,
            "missing_block_microphone_combinations": ";".join(missing),
        }
        for block in BLOCKS:
            row[f"block_{block}_valid_recordings"] = block_counts[speaker][block]
        for mic in MICROPHONES:
            row[f"microphone_{mic}_valid_recordings"] = mic_counts[speaker][mic]
        for block in BLOCKS:
            for mic in MICROPHONES:
                row[f"{block}_{mic}_valid_recordings"] = combo_counts[speaker][(block, mic)]
        summary_rows.append(row)

    summary_fields = [
        "speaker_id", "diagnosis", "severity", "total_valid_recordings", "distinct_utterance_ids",
        "utterance_ids_repeated_across_microphones", "missing_block_microphone_combinations",
    ] + [f"block_{block}_valid_recordings" for block in BLOCKS]
    summary_fields += [f"microphone_{mic}_valid_recordings" for mic in MICROPHONES]
    summary_fields += [f"{block}_{mic}_valid_recordings" for block in BLOCKS for mic in MICROPHONES]

    tables = PROJECT_ROOT / "results" / "tables"
    write_csv(tables / "speaker_block_microphone_summary.csv", summary_rows, summary_fields)

    mic_comparison_rows = []
    for mic in MICROPHONES:
        per_speaker = [mic_counts[speaker][mic] for speaker in sorted(speaker_meta)]
        mic_comparison_rows.append({
            "microphone_id": mic,
            "recordings": sum(per_speaker),
            "speakers_with_recordings": sum(count > 0 for count in per_speaker),
            "minimum_recordings_per_speaker": min(per_speaker),
            "maximum_recordings_per_speaker": max(per_speaker),
            "average_recordings_per_speaker": round(sum(per_speaker) / len(per_speaker), 2),
            "speaker_coverage": "28/28" if len(per_speaker) == 28 and all(count > 0 for count in per_speaker) else "incomplete",
        })
    write_csv(tables / "microphone_comparison.csv", mic_comparison_rows, [
        "microphone_id", "recordings", "speakers_with_recordings", "minimum_recordings_per_speaker",
        "maximum_recordings_per_speaker", "average_recordings_per_speaker", "speaker_coverage",
    ])

    all_mic_total = sum(row["total_valid_recordings"] for row in summary_rows)
    common_block_total = all_mic_total
    strategy_rows = [
        {
            "strategy": "A: All microphones and all recording blocks",
            "speakers_retained": 28,
            "recordings": all_mic_total,
            "all_28_eligible": "YES",
            "comparable_coverage": "NO; counts vary by speaker and microphone availability",
            "advantages": "Uses every valid copied recording and does not exclude observations",
            "limitations": "Microphones are multiple observations of prompts; potential temporal/array-channel dependence",
            "loso_suitable": "Not decided; requires approval of recording-condition policy",
        },
        {
            "strategy": "C: All microphones, only blocks common to all speakers",
            "speakers_retained": 28,
            "recordings": common_block_total,
            "all_28_eligible": "YES",
            "comparable_coverage": "YES by block presence, but counts differ by microphone",
            "advantages": "All speakers have B1-B3; retains all seven microphones",
            "limitations": "Does not resolve prompt-overlap or microphone dependence",
            "loso_suitable": "Potentially suitable if all common blocks are explicitly approved",
        },
    ]
    for mic_row in mic_comparison_rows:
        strategy_rows.append({
            "strategy": f"B: Common microphone {mic_row['microphone_id']}",
            "speakers_retained": mic_row["speakers_with_recordings"],
            "recordings": mic_row["recordings"],
            "all_28_eligible": "YES" if mic_row["speakers_with_recordings"] == 28 else "NO",
            "comparable_coverage": "NO; per-speaker counts differ" if mic_row["minimum_recordings_per_speaker"] != mic_row["maximum_recordings_per_speaker"] else "YES",
            "advantages": "Reduces recording-condition heterogeneity and microphone dependence",
            "limitations": "Single channel may discard data and no paper-selected channel is specified",
            "loso_suitable": "Candidate only; LOSO-safe but requires evidence for channel choice",
        })
    for mic_row in mic_comparison_rows:
        strategy_rows.append({
            "strategy": f"D: Separate experiment for microphone {mic_row['microphone_id']}",
            "speakers_retained": mic_row["speakers_with_recordings"],
            "recordings": mic_row["recordings"],
            "all_28_eligible": "YES" if mic_row["speakers_with_recordings"] == 28 else "NO",
            "comparable_coverage": "NO; per-speaker counts differ" if mic_row["minimum_recordings_per_speaker"] != mic_row["maximum_recordings_per_speaker"] else "YES",
            "advantages": "Controls microphone condition and permits channel-by-channel sensitivity analysis",
            "limitations": "Seven separate experiments; no paper mandate that channels are independent samples",
            "loso_suitable": "Potentially suitable only as planned separate experiments",
        })
    write_csv(tables / "recording_strategy_comparison.csv", strategy_rows, [
        "strategy", "speakers_retained", "recordings", "all_28_eligible", "comparable_coverage",
        "advantages", "limitations", "loso_suitable",
    ])

    special_rows = [
        {
            "speaker_id": "M02", "status": "NO LOCAL AUDIO DIRECTORY", "source_evidence": "README and speaker_wordlist.xls",
            "protocol_statement": "Listed in preliminary-study table; XLS explicitly excludes M02/F01/M03 because they were recorded under a different protocol",
            "difference_from_copy": "No M02 audio directory or files found in this copy",
            "verification_status": "REQUIRES_APPROVAL",
        },
        {
            "speaker_id": "M03", "status": "NO LOCAL AUDIO DIRECTORY", "source_evidence": "README and speaker_wordlist.xls",
            "protocol_statement": "Preliminary-study speaker with alternate 541-word recording procedure",
            "difference_from_copy": "No M03 audio directory or files found in this copy",
            "verification_status": "REQUIRES_APPROVAL",
        },
        {
            "speaker_id": "F01", "status": "NO LOCAL AUDIO DIRECTORY", "source_evidence": "speaker_wordlist.xls and paper Table 1",
            "protocol_statement": "Documented as preliminary-study subject; spreadsheet note excludes it from the 19-speaker speaker sheet",
            "difference_from_copy": "No F01 audio directory or files found in this copy",
            "verification_status": "REQUIRES_APPROVAL",
        },
        {
            "speaker_id": "M06", "status": "DOCUMENTED; NO LOCAL AUDIO DIRECTORY", "source_evidence": "speaker_wordlist.xls and MLF path",
            "protocol_statement": "Main 765-word protocol; M06 appears in spreadsheet and MLF documentation",
            "difference_from_copy": "Only MLF metadata exists; no WAV speaker directory",
            "verification_status": "REQUIRES_APPROVAL",
        },
        {
            "speaker_id": "M13", "status": "DOCUMENTED; NO LOCAL AUDIO DIRECTORY", "source_evidence": "speaker_wordlist.xls and MLF path",
            "protocol_statement": "Main protocol but severity is not obtained",
            "difference_from_copy": "Only MLF metadata exists; no WAV speaker directory",
            "verification_status": "REQUIRES_APPROVAL",
        },
    ]
    write_csv(tables / "special_speaker_protocols.csv", special_rows, [
        "speaker_id", "status", "source_evidence", "protocol_statement", "difference_from_copy", "verification_status",
    ])

    unresolved = []
    if duplicate_paths:
        unresolved.append(f"Duplicate manifest paths: {len(set(duplicate_paths))}")
    if apple_artifacts:
        unresolved.append(f"AppleDouble artifact paths in manifest: {len(apple_artifacts)}")
    if invalid_parsing:
        unresolved.append(f"Invalid filename parsing: {len(invalid_parsing)}")
    if invalid_speakers:
        unresolved.append(f"Invalid/unknown speaker IDs: {len(set(invalid_speakers))}")

    md = PROJECT_ROOT / "results" / "microphone_selection_analysis.md"
    lines = [
        "# UA-Speech Microphone Selection and Manifest Analysis",
        "",
        "## Scope",
        "This report provides methodology and recording-population analysis only. It does not change configuration, extract embeddings, generate LOSO folds, train models, or calculate metrics.",
        "",
        "## Paper evidence",
        "",
        "### 2.1 Equipment",
        "- PDF page 2 states: `An eight-microphone array previously designed by our lab [16] was used for recording.`",
        "- PDF page 2 states that one of eight channels was reserved for DTMF tones and `the 7 channels of speech for each block were saved as 7 separate wav files.`",
        "- PDF page 2 states: `Data recorded at the eighth microphone and DTMF tones were transferred to the video camera.`",
        "- Therefore the available M2-M8 channels are the seven speech channels; M1 is reserved for synchronization tones.",
        "",
        "### 2.2 Recording materials and procedures",
        "- PDF page 2 states: `Subjects read three blocks of words.`",
        "- Each block contained 255 words: 155 repeated across blocks and 100 uncommon words differing across blocks.",
        "- The paper provides no separate experiment selection for M2-M8.",
        "- The paper does not state that channels were evaluated separately or that a specific channel was selected for ASR experiments.",
        "- The bundled README's B1/B3 training and B2 testing statement is general corpus guidance, not this LOSO protocol.",
        "",
        "### Methodology limitation",
        "No exact microphone-selection rule or per-block exclusion rule is specified in the bundled paper for this reproduction. This is an unresolved methodology decision, not a value to infer from filenames.",
        "",
        "## Complete population summary",
        f"- Readable real recordings in manifest population: {all_mic_total}",
        f"- Manifest rows: {manifest_rows}",
        f"- AppleDouble rows: {len(apple_artifacts)}",
        f"- Speakers represented in metadata: {len(summary_rows)}",
        f"- Duplicate manifest paths: {len(set(duplicate_paths))}",
        f"- Invalid filename parsing: {len(invalid_parsing)}",
        f"- Unknown speaker IDs: {len(set(invalid_speakers))}",
        "",
        "See `speaker_block_microphone_summary.csv` for every speaker/block/microphone combination and missing combinations.",
        "",
        "## Strategy comparison",
        "The bundled paper does not support an automatic selection among Strategies A-D.",
        "A is maximally inclusive; B and D reduce microphone heterogeneity; C preserves all speakers and all three blocks but still includes every array channel.",
        "",
        "## Manifest findings",
        "The existing manifest records the requested path, speaker, extension, sample rate, channel count, duration, readability, size, and duplicate status.",
        "It does not yet contain separate diagnosis, severity, block, utterance, or microphone columns.",
        "Those values are derivable from speaker metadata and filenames, but the existing manifest should be extended only after approval.",
        f"- Missing required manifest-header fields: {dict(missing_manifest_fields) or 'none'}",
        f"- AppleDouble artifact paths: {len(apple_artifacts)}",
        f"- Duplicate paths: {len(set(duplicate_paths))}",
        f"- Invalid filename parsing: {len(invalid_parsing)}",
        f"- Unknown speakers: {sorted(set(invalid_speakers))}",
        "",
        "## Unresolved decisions requiring approval",
        "- Select one common microphone, use all microphones, or run channel-separated experiments.",
        "- Decide whether all B1-B3 recordings are eligible for LOSO utterances.",
        "- Decide how repeated utterance recordings across microphones should be counted as utterance examples.",
        "- Approve the handling of M02, M03, F01, M06, and M13 absent from local audio.",
        "- Approve an enhanced manifest with diagnosis, severity, block, utterance, and microphone fields.",
        "",
        "## Evidence paths",
        "- Paper: `data/raw/DYS/UASpeech/doc/is2008_kim.pdf`, pages 1-2; Sections 2.1 and 2.2",
        "- README: `data/raw/DYS/UASpeech/readme_UASpeech.txt`, lines 49-73",
        "- Speaker spreadsheet: `data/raw/DYS/UASpeech/doc/speaker_wordlist.xls`, sheet `Speaker`",
        "",
        "No LOSO folds were generated.",
    ]
    md.write_text("\n".join(lines), encoding="utf-8")

    log.info("Microphone selection analysis complete: manifest_rows=%d readable=%d apple=%d", manifest_rows, all_mic_total, len(apple_artifacts))
    log.info("Report: %s", md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
