#!/usr/bin/env python3
"""Audit raw WAV and existing feature coverage for the 12-speaker LOSPCO roster."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.lospco_full_data_audit import audit_lospco_coverage, write_csv_exclusive  # noqa: E402


def build_markdown(summary: dict, exceptions: list[dict]) -> str:
    lines = [
        "# UA-Speech LOSPCO Raw Data and Feature Coverage Audit", "",
        "## Scope", "",
        "Read-only inventory of the 12 user-roster-eligible dysarthric speakers across B1-B3 and the seven speech channels M2-M8. No feature extraction or model fitting was performed.", "",
        "## Microphone mapping", "",
        "The locally distributed dataset README describes an eight-microphone array, says M1 was generally used for synchronization tones, and identifies M2-M8 as the speech recordings. A raw filesystem scan found "
        + str(summary["M1_raw_wav_count"]) + " M1 WAV files. The applicable speech-channel coverage in this local package is therefore M2-M8; no physical spatial ordering of M2-M8 is inferred.", "",
        "## Coverage by speech channel", "",
        "| Channel | Eligible speakers complete | Raw WAVs | Readable WAVs | Existing embeddings | Valid embeddings | Missing raw vs 255/cell | Missing embeddings for readable WAVs | Invalid embeddings | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for mic, result in summary["microphone_totals"].items():
        lines.append(
            f"| {mic} | {result['eligible_speakers_complete']}/12 | {result['raw_wav_count']} | {result['readable_wav_count']} | "
            f"{result['existing_embeddings']} | {result['valid_embeddings']} | {result['missing_raw_recordings_vs_255_per_cell']} | "
            f"{result['missing_embeddings_for_readable_raw']} | {result['invalid_embeddings']} | {result['status']} |"
        )
    lines.extend(["", "## Incomplete speaker/block/channel cells", "",
                  "`coverage_exceptions.csv` lists every incomplete cell and its counts. The following is the condensed raw coverage pattern:", ""])
    grouped = {}
    for row in exceptions:
        if row["status"] in {"MISSING_RAW", "UNREADABLE_RAW", "MISSING_EMBEDDING", "INVALID_EMBEDDING"}:
            grouped.setdefault((row["speaker_id"], row["microphone_id"], row["status"]), []).append(row["block_id"])
    lines.append("| Speaker | Severity | Channel | Affected blocks | Reason |")
    lines.append("|---|---|---|---|---|")
    for (speaker, mic, status), blocks in sorted(grouped.items()):
        sev = next(row["severity_class"] for row in exceptions if row["speaker_id"] == speaker)
        reason = status.replace("_", " ").title()
        lines.append(f"| {speaker} | {sev} | {mic} | {', '.join(sorted(blocks))} | {reason} |")
    lines.extend([
        "", "## Feature validation", "",
        f"Validated the existing pinned Wav2Vec2-Base feature metadata and all four layer arrays (L1/L4/L7/L12, 768 dimensions). Invalid array rows, wrong checkpoint/pooling metadata, and missing feature IDs are counted in the matrix. Feature extraction performed: **No**.", "",
        "## Missing source data and experiment impact", "",
        "M2 and M4 do not have the complete 12-speaker LOSPCO roster in the local raw dataset. The matrix distinguishes those missing source WAVs from missing embeddings. There are no missing embeddings for the readable raw recordings in the existing feature inventory. Because the missing speaker/channel files do not exist anywhere under the local UA-Speech raw tree, they cannot be reconstructed by feature extraction. Do not run those microphones with a reduced roster or different folds.", "",
        "The five complete channels (M3, M5, M6, M7, M8) can use all 12 speakers and the fixed 81 folds. M2 and M4 remain blocked for this strict full-roster experiment.", "",
        "## Files", "",
        "- `coverage_matrix.csv`: all 12 × 3 blocks × 7 speech-channel cells.",
        "- `coverage_exceptions.csv`: incomplete cells only.",
        "- `audit_summary.json`: roster, microphone mapping, totals, and per-array shape checks.",
        "- This Markdown report.", "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "results/paper_reproduction/lospco_full_data_audit")
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output_dir.resolve()
    if not output.is_relative_to(project):
        parser.error("Audit outputs must remain inside the project")
    if output.exists():
        parser.error(f"Refusing to overwrite existing audit output: {output}")

    matrix, details = audit_lospco_coverage(project)
    summary = details["summary"]
    exceptions = details["exceptions"]
    output.mkdir(parents=True, exist_ok=False)
    fields = list(matrix[0])
    write_csv_exclusive(output / "coverage_matrix.csv", matrix, fields)
    write_csv_exclusive(output / "coverage_exceptions.csv", exceptions, fields)
    with (output / "audit_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (output / "UA_SPEECH_LOSPCO_DATA_COVERAGE.md").open("x", encoding="utf-8") as handle:
        handle.write(build_markdown(summary, exceptions))
    print(json.dumps({"output_dir": str(output), "coverage_cells": len(matrix),
                      "complete_cells": summary["complete_cell_count"],
                      "blocked_cells": summary["blocked_cell_count"],
                      "microphone_totals": summary["microphone_totals"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
