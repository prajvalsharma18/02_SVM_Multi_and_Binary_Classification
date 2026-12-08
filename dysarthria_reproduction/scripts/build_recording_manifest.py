from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.recording_manifest import build_manifest, COMMON_MICROPHONES
from src.utils.config_loader import load_config
from src.utils.logging_config import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Fresh Task 03 UA-Speech recording manifest and microphone coverage validation.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    log = configure_logging(config["reproducibility"]["logging"]["level"], config["reproducibility"]["logging"]["log_directory"])

    print("Current working directory:", Path.cwd().resolve())
    print("Absolute project root:", PROJECT_ROOT)
    print("Configuration:", (PROJECT_ROOT / "configs" / "config.yaml").resolve())
    print("Raw dataset:", (PROJECT_ROOT / "data" / "raw").resolve())
    print("Metadata:", (PROJECT_ROOT / "data" / "metadata").resolve())
    print("Results:", (PROJECT_ROOT / "results").resolve())

    report = build_manifest(PROJECT_ROOT)
    master = report["master_rows"]
    apple_count = sum(row["artifact_type"] == "AppleDouble" for row in report["artifacts"])
    unreadable_count = sum(row["artifact_type"] in {"UnreadableWAV", "InvalidFilename", "InvalidSpeaker"} for row in report["unreadable"])

    if any(row["relative_file_path"].endswith(".wav") and row["relative_file_path"].split("/")[-1].startswith("._") for row in master):
        raise AssertionError("AppleDouble filename found in master manifest")

    duplicate_paths = len(master) - len(set(row["relative_file_path"] for row in master))
    if duplicate_paths:
        raise AssertionError(f"Master manifest contains {duplicate_paths} duplicate paths")

    readable_count = sum(row["audio_readable"] == "True" for row in master)
    if len(master) != readable_count:
        raise AssertionError("master_manifest_rows != readable_non_AppleDouble_audio_files")

    md_path = PROJECT_ROOT / "results" / "recording_manifest_validation.md"
    lines = [
        "# Recording Manifest and Common-Microphone Validation",
        "",
        "## Project root",
        f"- Current working directory: `{Path.cwd().resolve()}`",
        f"- Project root: `{PROJECT_ROOT}`",
        f"- Configuration: `{(PROJECT_ROOT / 'configs' / 'config.yaml').resolve()}`",
        f"- Raw dataset: `{(PROJECT_ROOT / 'data' / 'raw').resolve()}`",
        f"- Metadata: `{(PROJECT_ROOT / 'data' / 'metadata').resolve()}`",
        f"- Results: `{(PROJECT_ROOT / 'results').resolve()}`",
        "",
        "## Final manifest",
        f"- Valid master manifest rows: {len(master)}",
        f"- Excluded AppleDouble artifacts: {apple_count}",
        f"- Excluded unreadable/invalid files: {unreadable_count}",
        f"- Assertion: `manifest_rows == readable_non_AppleDouble_audio_files` = PASSED",
        f"- Duplicate manifest paths: {duplicate_paths}",
        "",
        "## Common microphones",
        "",
        "| Microphone | Recordings | Speakers | B1 | B2 | B3 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["population_rows"]:
        mic = row["microphone_id"]
        if mic in COMMON_MICROPHONES:
            subset = report["common_subset_rows"][mic]
            bcounts = {b: sum(r["block_id"] == b for r in subset) for b in ("B1", "B2", "B3")}
            lines.append(f"| {mic} | {row['recording_count']} | {row['speaker_count']} | {bcounts['B1']} | {bcounts['B2']} | {bcounts['B3']} |")

    lines += ["", "## Exact coverage and deviations", ""]
    for microphone in COMMON_MICROPHONES:
        subset = report["common_subset_rows"][microphone]
        speaker_counts = {speaker: sum(r["speaker_id"] == speaker for r in subset)
                          for speaker in sorted(report["speaker_meta"])}
        deviations = {speaker: count - 765 for speaker, count in speaker_counts.items() if count != 765}
        block_deviations = []
        for block in ("B1", "B2", "B3"):
            for speaker in sorted(report["speaker_meta"]):
                count = sum(r["speaker_id"] == speaker and r["block_id"] == block for r in subset)
                if count != 255:
                    block_deviations.append(f"{speaker}/{block}={count}(expected 255)")
        lines.append(f"- {microphone}: total={len(subset)}, speaker deviations={deviations or 'none'}, block deviations={block_deviations or 'none'}")

    lines += ["", "## Eligibility", "",
              "- Binary: 13 healthy and 15 dysarthric local speakers.",
              "- Severity: 15 dysarthric speakers only; Healthy excluded.",
              "- M06 and M13 are not added because they have no audio directories.",
              "",
              "## Strict stop condition", "",
              "No LOSO folds, preprocessing, feature extraction, model loading, training, splitting, or metrics were generated.", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    log.info("Fresh master manifest rows=%d", len(master))
    log.info("Excluded AppleDouble=%d unreadable_or_invalid=%d duplicate_paths=%d", apple_count, unreadable_count, duplicate_paths)
    for microphone in COMMON_MICROPHONES:
        log.info("%s subset rows=%d", microphone, len(report["common_subset_rows"][microphone]))
    log.info("Manifest report: %s", md_path)

    print("manifest_rows == readable_non_AppleDouble_audio_files:", len(master) == readable_count)
    print("AppleDouble excluded:", apple_count)
    print("Unreadable/invalid excluded:", unreadable_count)
    print("Master manifest:", PROJECT_ROOT / "data" / "metadata" / "recording_manifest.csv")
    print("Validation report:", md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
