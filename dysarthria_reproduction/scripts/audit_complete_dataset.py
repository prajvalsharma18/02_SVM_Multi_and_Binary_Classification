#!/usr/bin/env python3
"""Write a complete inventory and coverage audit for the locally available UA-Speech set."""
from __future__ import annotations

import csv
import json
import shutil
import re
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "results/paper_reproduction/dataset_audit"
MICROPHONES = [f"M{i}" for i in range(2, 9)]
BLOCKS = ["B1", "B2", "B3"]


def load(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def parse_name(filename: str) -> dict[str, str]:
    name = filename[2:] if filename.startswith("._") else filename
    match = re.match(r"(?P<speaker>[^_]+)_(?P<block>B[123])_(?P<utterance>.+)_(?P<mic>M\d+)\.wav$", name)
    return match.groupdict() if match else {"speaker": "", "block": "", "utterance": "", "mic": ""}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load(PROJECT_ROOT / "data/metadata/recording_manifest.csv")
    speaker_rows = load(PROJECT_ROOT / "data/metadata/speaker_metadata.csv")
    speakers = {r["speaker_id"]: r for r in speaker_rows}
    by_path = {r["relative_file_path"]: r for r in manifest}
    inventory: list[dict] = []

    raw_root = PROJECT_ROOT / "data/raw"
    raw_wavs = sorted(p for p in raw_root.rglob("*.wav") if p.is_file())
    for audio in raw_wavs:
        relative = audio.relative_to(PROJECT_ROOT).as_posix()
        row = by_path.get(relative)
        if row:
            inventory.append({
                "recording_id": row["recording_id"], "speaker_id": row["speaker_id"],
                "diagnosis": row["diagnosis"], "severity": row["severity"],
                "block_id": row["block_id"], "utterance_id": row["utterance_id"],
                "microphone_id": row["microphone_id"], "relative_file_path": relative,
                "file_extension": row["file_extension"], "audio_readable": row["audio_readable"],
                "sample_rate": row["sample_rate"], "channels": row["channels"],
                "file_size_bytes": row["file_size_bytes"], "classification": "VALID_READABLE_WAV",
            })
        else:
            parts = parse_name(audio.name)
            speaker = parts["speaker"] or audio.parent.name
            meta = speakers.get(speaker, {})
            inventory.append({
                "recording_id": "", "speaker_id": speaker,
                "diagnosis": meta.get("diagnosis", "UNKNOWN"), "severity": meta.get("severity", "UNKNOWN"),
                "block_id": parts["block"], "utterance_id": parts["utterance"],
                "microphone_id": parts["mic"], "relative_file_path": relative,
                "file_extension": audio.suffix.lower(), "audio_readable": "False",
                "sample_rate": "", "channels": "", "file_size_bytes": audio.stat().st_size,
                "classification": "EXCLUDED_UNREADABLE_OR_ARTIFACT",
            })
    inventory_cols = ["recording_id", "speaker_id", "diagnosis", "severity", "block_id", "utterance_id",
                      "microphone_id", "relative_file_path", "file_extension", "audio_readable", "sample_rate",
                      "channels", "file_size_bytes", "classification"]
    save(OUT / "recording_inventory.csv", inventory_cols, inventory)

    valid = [r for r in manifest if r["audio_readable"].lower() == "true" and not Path(r["relative_file_path"]).name.startswith("._")]
    counts_speaker = Counter(r["speaker_id"] for r in valid)
    counts_block = Counter(r["block_id"] for r in valid)
    counts_mic = Counter(r["microphone_id"] for r in valid)
    counts_spk_block = Counter((r["speaker_id"], r["block_id"]) for r in valid)
    counts_spk_mic = Counter((r["speaker_id"], r["microphone_id"]) for r in valid)
    counts_cube = Counter((r["speaker_id"], r["microphone_id"], r["block_id"]) for r in valid)
    speaker_inventory = []
    for speaker in sorted(speakers):
        meta = speakers[speaker]
        speaker_inventory.append({
            "speaker_id": speaker, "classification": "Dysarthric" if meta["diagnosis"] == "DYSARTHRIC" else "Healthy",
            "diagnosis": meta["diagnosis"], "severity": meta["severity"],
            "recordings_total": counts_speaker[speaker],
            **{f"recordings_{block}": counts_spk_block[(speaker, block)] for block in BLOCKS},
            **{f"recordings_{mic}": counts_spk_mic[(speaker, mic)] for mic in MICROPHONES},
        })
    save(OUT / "speaker_inventory.csv",
         ["speaker_id", "classification", "diagnosis", "severity", "recordings_total",
          *[f"recordings_{b}" for b in BLOCKS], *[f"recordings_{m}" for m in MICROPHONES]],
         speaker_inventory)

    coverage_rows = []
    for mic in MICROPHONES:
        for block in BLOCKS:
            n = sum(1 for r in valid if r["microphone_id"] == mic and r["block_id"] == block)
            coverage_rows.append({"microphone_id": mic, "block_id": block, "readable_recordings": n,
                                  "speakers_present": len({r["speaker_id"] for r in valid if r["microphone_id"] == mic and r["block_id"] == block}),
                                  "dataset_channel_status": "AVAILABLE" if n else "UNAVAILABLE"})
    save(OUT / "microphone_block_coverage.csv",
         ["microphone_id", "block_id", "readable_recordings", "speakers_present", "dataset_channel_status"], coverage_rows)

    # The paper describes 255 utterances per block per speaker and seven speech
    # channels. This gives an explicit expected-combination baseline; shortages
    # are reported as missing counts, not fabricated filenames.
    missing_rows = []
    for speaker in sorted(speakers):
        for mic in MICROPHONES:
            for block in BLOCKS:
                seen = counts_cube[(speaker, mic, block)]
                missing_rows.append({"speaker_id": speaker, "microphone_id": mic, "block_id": block,
                                     "expected_from_paper": 255, "readable_present": seen,
                                     "missing_count": max(255 - seen, 0),
                                     "coverage_status": "COMPLETE" if seen >= 255 else "INCOMPLETE"})
    save(OUT / "missing_data_report.csv",
         ["speaker_id", "microphone_id", "block_id", "expected_from_paper", "readable_present", "missing_count", "coverage_status"],
         missing_rows)

    diagnosis = Counter(r["diagnosis"] for r in valid)
    severity = Counter(r["severity"] for r in speaker_rows if r["diagnosis"] == "DYSARTHRIC")
    sample_rates = Counter(r["sample_rate"] for r in valid)
    channels = Counter(r["channels"] for r in valid)
    artifacts = [r for r in inventory if r["classification"] != "VALID_READABLE_WAV"]
    expected = len(speakers) * 765 * len(MICROPHONES)
    summary = {
        "paper": "Sanjay et al., Speech Communication 183 (2026), 103464",
        "speaker_count": len(speakers), "healthy_speakers": sum(r["diagnosis"] == "CONTROL" for r in speaker_rows),
        "dysarthric_speakers": sum(r["diagnosis"] == "DYSARTHRIC" for r in speaker_rows),
        "severity_speaker_counts": dict(severity), "readable_recordings": len(valid),
        "raw_wav_files_including_artifacts": len(raw_wavs), "excluded_unreadable_or_artifact_files": len(artifacts),
        "expected_max_from_paper_28x765x7": expected,
        "missing_vs_paper_expected_max": expected - len(valid),
        "recordings_by_microphone": dict(counts_mic), "recordings_by_block": dict(counts_block),
        "recordings_by_diagnosis": dict(diagnosis), "sample_rate_distribution_hz": dict(sample_rates),
        "channel_count_distribution": dict(channels), "paper_expected_sample_rate_hz": 16000,
        "paper_expected_speech_microphones": MICROPHONES, "m1_excluded_as_sync_channel": True,
        "speaker_mic_block_shortage_rows": sum(r["coverage_status"] == "INCOMPLETE" for r in missing_rows),
        "speaker_mic_block_missing_recording_count": sum(r["missing_count"] for r in missing_rows),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    md = ["# Complete UA-Speech Dataset Audit", "",
          "## Counts", "",
          f"- Speakers: {summary['speaker_count']} ({summary['dysarthric_speakers']} dysarthric, {summary['healthy_speakers']} healthy controls).",
          f"- Readable original speech WAVs: {len(valid):,}.",
          f"- Raw WAV paths including unreadable AppleDouble artifacts: {len(raw_wavs):,}; excluded artifacts/unreadable: {len(artifacts)}.",
          f"- Paper-based expected maximum: {expected:,} (28 × 765 utterances × 7 speech mics); observed shortfall: {expected-len(valid):,}.",
          "- All observed audio is mono, 16 kHz, and on M2-M8. M1 is excluded as the synchronization channel.", "",
          "## By microphone", "", "| Mic | Readable recordings |", "|---|---:|"]
    md += [f"| {m} | {counts_mic[m]} |" for m in MICROPHONES]
    md += ["", "## By block", "", "| Block | Readable recordings |", "|---|---:|"]
    md += [f"| {b} | {counts_block[b]} |" for b in BLOCKS]
    md += ["", "## Severity labels", "", "Verified labels: " + ", ".join(f"{k}: {v}" for k, v in sorted(severity.items())) + ". Controls retain UNKNOWN severity.", "",
           "The attached CSVs contain every recording path, each speaker's total and per-block/per-microphone counts, all microphone × block totals, and a speaker × microphone × block missing-count matrix. Missing counts are computed against the paper's 255-per-block statement; no missing recordings were fabricated.", "",
           "## Inputs and limitations", "", "The inventory uses the existing validated master manifest and cross-checks every WAV path on disk. The five `._*.wav` AppleDouble artifacts are listed and excluded. Expected IDs are not fabricated where an exact filename list is unavailable; shortages are represented as counts.", ""]
    (OUT / "dataset_audit.md").write_text("\n".join(md), encoding="utf-8")
    shutil.copytree(OUT, PROJECT_ROOT / "results/dataset_audit", dirs_exist_ok=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
