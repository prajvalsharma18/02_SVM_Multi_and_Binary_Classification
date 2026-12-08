from __future__ import annotations

import csv
import wave
from collections import Counter
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MASTER = PROJECT_ROOT / "data" / "metadata" / "recording_manifest.csv"
SPEAKER_META = PROJECT_ROOT / "data" / "metadata" / "speaker_metadata.csv"
COMMON = ("M3", "M5", "M6", "M7")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_no_appledouble_and_no_unreadable_master_rows():
    rows = read_csv(MASTER)
    assert all(not Path(row["relative_file_path"]).name.startswith("._") for row in rows)
    assert all(row["audio_readable"] == "True" for row in rows)


def test_master_count_paths_and_real_speakers():
    rows = read_csv(MASTER)
    paths = [row["relative_file_path"] for row in rows]
    assert len(paths) == len(set(paths))

    speaker_meta = {row["speaker_id"]: row for row in read_csv(SPEAKER_META)}
    for row in rows:
        assert row["speaker_id"] in speaker_meta
        assert (PROJECT_ROOT / row["relative_file_path"]).exists()

        speaker_dir = PROJECT_ROOT / "data" / "raw" / ("CTL" if row["diagnosis"] == "CONTROL" else "DYS")
        assert speaker_dir.exists()
        assert row["microphone_id"] in {"M2", "M3", "M4", "M5", "M6", "M7", "M8"}


def test_fresh_master_count_equals_readable_non_apple_files():
    rows = read_csv(MASTER)
    raw = PROJECT_ROOT / "data" / "raw"
    readable = 0
    for path in raw.rglob("*.wav"):
        if path.name.startswith("._"):
            continue
        try:
            with wave.open(str(path), "rb") as wav:
                wav.readframes(1)
            readable += 1
        except wave.Error:
            continue
        except EOFError:
            continue
    assert len(rows) == readable


def test_four_subsets_are_isolated_and_unduplicated():
    master = read_csv(MASTER)
    master_paths = {row["relative_file_path"] for row in master}
    for mic in COMMON:
        rows = read_csv(PROJECT_ROOT / "data" / "metadata" / f"recording_manifest_{mic}.csv")
        assert rows
        assert all(row["microphone_id"] == mic for row in rows)
        paths = [row["relative_file_path"] for row in rows]
        assert len(paths) == len(set(paths))
        assert set(paths).issubset(master_paths)


def test_common_microphone_coverage_is_independently_verified():
    coverage = read_csv(PROJECT_ROOT / "results" / "tables" / "microphone_speaker_coverage.csv")
    block_coverage = read_csv(PROJECT_ROOT / "results" / "tables" / "microphone_block_coverage.csv")
    speaker_meta = {row["speaker_id"]: row for row in read_csv(SPEAKER_META)}

    for mic in COMMON:
        subset = read_csv(PROJECT_ROOT / "data" / "metadata" / f"recording_manifest_{mic}.csv")
        mic_rows = [row for row in coverage if row["microphone_id"] == mic]
        assert len(mic_rows) == len(speaker_meta)

        speaker_counts = Counter(row["speaker_id"] for row in subset)
        block_counts = Counter((row["speaker_id"], row["block_id"]) for row in subset)

        for speaker in speaker_meta:
            assert speaker_counts[speaker] == int(next(row["recording_count"] for row in mic_rows if row["speaker_id"] == speaker))
            for block in ("B1", "B2", "B3"):
                observed = block_counts[(speaker, block)]
                reported = next(row["recording_count"] for row in block_coverage
                                 if row["microphone_id"] == mic and row["speaker_id"] == speaker and row["block_id"] == block)
                assert observed == int(reported)


def test_binary_and_severity_labels():
    speaker_meta = read_csv(SPEAKER_META)
    controls = [row for row in speaker_meta if row["diagnosis"] == "CONTROL"]
    dysarthric = [row for row in speaker_meta if row["diagnosis"] == "DYSARTHRIC"]
    assert len(controls) == 13
    assert len(dysarthric) == 15
    assert all(row["severity"] == "UNKNOWN" for row in controls)

    severity_counts = Counter(row["severity"] for row in dysarthric)
    assert severity_counts == Counter({"Very Low": 4, "Low": 3, "Medium": 3, "High": 5})


def test_config_lists_four_conditions_and_loso_only():
    with (PROJECT_ROOT / "configs" / "config.yaml").open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    conditions = config["microphone_conditions"]
    if isinstance(conditions, dict):
        names = set(conditions)
    elif conditions and isinstance(conditions[0], dict):
        names = {
            item["name"] if "name" in item else f"mic_{item['condition']}"
            for item in conditions
        }
    else:
        names = set(conditions)

    assert names == {"mic_M3", "mic_M5", "mic_M6", "mic_M7"}
    assert config["evaluation"]["protocol"] == "LOSO"
