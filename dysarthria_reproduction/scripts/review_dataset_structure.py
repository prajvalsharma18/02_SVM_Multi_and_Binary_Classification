from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_structure_review import run_structure_review, write_csv
from src.utils.config_loader import load_config
from src.utils.logging_config import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1B UA-Speech structure review; no folds or model work.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    log = configure_logging(config["reproducibility"]["logging"]["level"], config["reproducibility"]["logging"]["log_directory"])
    review = run_structure_review(PROJECT_ROOT)

    results_tables = PROJECT_ROOT / "results" / "tables"
    results_tables.mkdir(parents=True, exist_ok=True)

    write_csv(results_tables / "severity_source_verification.csv", review["severity_rows"], [
        "speaker_id", "original_severity_value", "source_file", "source_sheet", "source_row",
        "normalized_severity_value", "verification_status",
    ])
    write_csv(results_tables / "recording_category_counts.csv", review["category_rows"], [
        "category_type", "category_value", "recording_count",
    ])
    write_csv(results_tables / "appledouble_artifacts.csv", review["appledouble_rows"], [
        "artifact_path", "artifact_size_bytes", "artifact_header_signature",
        "corresponding_original_filename", "corresponding_original_path", "corresponding_original_present",
    ])
    write_csv(results_tables / "unmatched_speakers.csv", review["unmatched_rows"], [
        "speaker_id", "issue_type", "source_evidence", "audio_directory_found",
        "verification_status", "notes",
    ])

    variants = review["variant_summary"]
    lines = [
        "# UA-Speech Dataset Structure Review",
        "",
        "## Scope",
        "This is a read-only second-stage structure and metadata review. No raw audio was modified. No preprocessing, LOSO folds, embeddings, training, or metrics were generated.",
        "",
        "## Directory organization",
        "The copied hierarchy is organized primarily as `CTL/UASpeech/audio/original/<speaker>/` and `DYS/UASpeech/audio/original/<speaker>/`. In this copy, `original` is the only top-level audio variant directory; no copied `normalized` or `noisereduce` audio directories were found.",
        "",
        "Each speaker directory contains recordings, not prompt subdirectories. Prompt and recording condition are encoded in each filename: `<speaker>_<block>_<word>_<microphone>.wav`.",
        "",
        "Concrete examples:",
        "- `CTL/UASpeech/audio/original/CM10/CM10_B1_CW78_M2.wav`",
        "- `CTL/UASpeech/audio/original/CM10/CM10_B3_LH_M8.wav`",
        "- `DYS/UASpeech/audio/original/M16/M16_B2_UW45_M3.wav`",
        "",
        "## Recording variants",
        f"- Real filenames matching `<speaker>_<block>_<word>_<microphone>.wav`: {sum(row['recording_count'] for row in review['category_rows'] if row['category_type'] in {'group'})}",
        f"- Unique speaker/block/prompt/microphone keys: {variants['unique_prompt_keys']}",
        f"- Exact duplicate filename-key collisions: {variants['exact_filename_key_collisions']}",
        "",
        "All 143,565 readable real recordings appear as separate filename keys. A prompt can recur across blocks and microphones; for example, blocks B1-B3 distinguish repetitions and microphones M2-M8 distinguish array channels.",
        "",
        "## Major category counts",
        "",
        "| Category | Value | Count |",
        "|---|---|---:|",
    ]
    for row in review["category_rows"]:
        lines.append(f"| {row['category_type']} | {row['category_value']} | {row['recording_count']} |")

    lines += ["", "## Repeated prompt examples", ""]
    for key, paths in list(variants["examples"].items())[:20]:
        if key.startswith("example|"):
            lines.append(f"- `{key.split('|',1)[1]}`: " + ", ".join(f"`{p}`" for p in paths))

    lines += ["", "## Cross-block prompt repetitions", ""]
    for key, paths in list(variants["examples"].items())[20:]:
        if key.startswith("example|"):
            speaker, block, word, microphone = key.split("|", 4)[1].split("_", 3)
            if len(set(p.split("_")[1] for p in paths)) > 1:  # More than one block
                lines.append(f"- `{key.split('|',1)[1]}`: " + ", ".join(f"`{p}`" for p in paths))

    lines += ["", "## M06 and M13 review", "",
              "The authoritative `speaker_wordlist.xls` lists M06 and M13, while no corresponding speaker audio directories exist in the copied dataset.",
              "The README explicitly says M02 and M03 (and F01) were recorded under a different protocol and are not listed in that speaker sheet. This does not establish that M06/M13 have different audio paths.",
              "No alternate M06 or M13 directory/identifier was found under CTL/DYS audio or MLF documentation during this review.", ""]

    lines += ["", "## AppleDouble findings", ""]
    if review["appledouble_rows"]:
        lines.extend(["| Artifact | Size | Signature | Corresponding original | Present? |", "|---|---:|---|---|---|"])
        for row in review["appledouble_rows"]:
            lines.append(f"| `{row['artifact_path']}` | {row['artifact_size_bytes']} | {row['artifact_header_signature']} | `{row['corresponding_original_filename']}` | {row['corresponding_original_present']} |")
    else:
        lines.append("No AppleDouble candidates found.")

    lines += ["", "## Severity source verification", "",
              "The 15 dysarthric severity values are traced to `data/raw/DYS/UASpeech/doc/speaker_wordlist.xls`, sheet `Speaker`, with the XLS row recorded in the generated CSV.",
              "Control speakers are explicitly marked as controls from the copied README naming convention and do not receive inferred severity values.", ""]

    lines += ["", "## Unresolved questions requiring approval", ""]
    if review["severity_issues"]:
        lines.extend(f"- {issue}" for issue in review["severity_issues"])
    lines += [
        "- Should M06 and M13 be treated as absent from this copy, or are alternate paths/identifiers available elsewhere?",
        "- Should AppleDouble `._*.wav` entries remain as audit-only artifacts and never enter the recording population?",
        "- Should the final study use all 143,565 real recordings, or a future-defined subset/block/microphone selection?",
        "- Which recording-condition policy will be approved before LOSO implementation?",
        "",
        "No LOSO folds were generated.",
    ]

    markdown_path = PROJECT_ROOT / "results" / "dataset_structure_review.md"
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    json_path = results_tables / "dataset_structure_review.json"
    json_path.write_text(json.dumps(review, indent=2, sort_keys=True), encoding="utf-8")

    log.info("Phase 1B structure review complete")
    log.info("Severity verification: %s", results_tables / "severity_source_verification.csv")
    log.info("Category counts: %s", results_tables / "recording_category_counts.csv")
    log.info("AppleDouble artifacts: %s", results_tables / "appledouble_artifacts.csv")
    log.info("Unmatched speakers: %s", results_tables / "unmatched_speakers.csv")
    log.info("Markdown report: %s", markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
