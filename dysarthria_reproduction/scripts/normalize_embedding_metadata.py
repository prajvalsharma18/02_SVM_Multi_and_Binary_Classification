from __future__ import annotations

import csv
import hashlib
import os
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MICROPHONES = {
    "M3": 21165,
    "M5": 21420,
    "M6": 21420,
    "M7": 21420,
}
VALID_SEVERITIES = {"Very Low", "Low", "Medium", "High"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> int:
    npy_hashes_before: dict[str, str] = {}
    for mic in MICROPHONES:
        mic_dir = PROJECT_ROOT / "features" / "wav2vec2_base_960h" / mic
        for layer in (1, 4, 7, 12):
            path = mic_dir / f"layer_{layer}.npy"
            if not path.exists():
                raise FileNotFoundError(f"Required feature matrix missing: {path}")
            npy_hashes_before[str(path)] = sha256(path)

    validation_rows: list[dict] = []
    unexpected: list[str] = []

    for mic, expected_count in MICROPHONES.items():
        path = PROJECT_ROOT / "features" / "wav2vec2_base_960h" / mic / "metadata.csv"
        if not path.exists():
            raise FileNotFoundError(f"Required embedding metadata missing: {path}")

        fieldnames, before_rows = read_csv(path)
        if len(before_rows) != expected_count:
            raise RuntimeError(f"Unexpected pre-normalization row count for {mic}: {len(before_rows)} != {expected_count}")

        required = {"recording_id", "speaker_id", "class_label", "severity_label", "microphone_id",
                    "block_id", "utterance_id", "audio_path", "feature_row_index"}
        missing = required - set(fieldnames)
        if missing:
            raise RuntimeError(f"{mic} metadata missing required columns: {sorted(missing)}")

        if len({row["recording_id"] for row in before_rows}) != len(before_rows):
            raise RuntimeError(f"Duplicate recording_id values found in {mic} metadata")

        if any(row["microphone_id"] != mic for row in before_rows):
            raise RuntimeError(f"Unexpected microphone_id found in {mic} metadata")

        invalid_class_rows = [row["recording_id"] for row in before_rows
                              if row["class_label"] not in {"CONTROL", "DYSARTHRIC"}]
        if invalid_class_rows:
            raise RuntimeError(f"Unexpected class_label values in {mic}: {invalid_class_rows[:5]}")

        healthy_severity_count = sum(row["class_label"] == "CONTROL" for row in before_rows
                                     if row["severity_label"] == "UNKNOWN")
        invalid_dys_severities = [row["recording_id"] for row in before_rows
                                  if row["class_label"] == "DYSARTHRIC"
                                  and row["severity_label"] not in VALID_SEVERITIES]
        if invalid_dys_severities:
            raise RuntimeError(f"Unexpected Dysarthric severity labels in {mic}: {invalid_dys_severities[:5]}")

        after_rows = []
        healthy_to_blank = 0
        dys_to_normalized = 0
        for row in before_rows:
            normalized = dict(row)
            if row["class_label"] == "CONTROL":
                normalized["class_label"] = "Healthy"
                if row["severity_label"] == "UNKNOWN":
                    normalized["severity_label"] = ""
                    healthy_to_blank += 1
                elif row["severity_label"] != "":
                    unexpected.append(f"{mic}/{row['recording_id']} has unexpected Healthy severity {row['severity_label']}")
            elif row["class_label"] == "DYSARTHRIC":
                normalized["class_label"] = "Dysarthric"
                dys_to_normalized += 1
            after_rows.append(normalized)

        if unexpected:
            raise RuntimeError("Unexpected conditions found before atomic write: " + "; ".join(unexpected))

        atomic_write_csv(path, fieldnames, after_rows)

        _, post_rows = read_csv(path)
        if len(post_rows) != expected_count:
            raise RuntimeError(f"Post-normalization row count changed for {mic}")

        if len(post_rows) != len(before_rows):
            raise RuntimeError(f"Post-normalization row count differs from baseline for {mic}")

        unchanged_fields = [field for field in fieldnames if field not in {"class_label", "severity_label"}]
        for before, after in zip(before_rows, post_rows):
            if any(before[field] != after[field] for field in unchanged_fields):
                raise RuntimeError(f"Unexpected non-label metadata change in {mic}, recording {before['recording_id']}")

            if before["recording_id"] != after["recording_id"]:
                raise RuntimeError(f"Recording ID changed in {mic}")

            if before["class_label"] == "CONTROL":
                if after["class_label"] != "Healthy":
                    raise RuntimeError(f"Healthy class mapping failed in {mic}")
                if after["severity_label"] != "":
                    raise RuntimeError(f"Healthy severity not blank in {mic}")
            elif before["class_label"] == "DYSARTHRIC":
                if after["class_label"] != "Dysarthric":
                    raise RuntimeError(f"Dysarthric class mapping failed in {mic}")
                if after["severity_label"] != before["severity_label"]:
                    raise RuntimeError(f"Dysarthric severity changed in {mic}")

        post_class_counts = Counter(row["class_label"] for row in post_rows)
        post_severity_counts = Counter(row["severity_label"] for row in post_rows)

        validation_rows.append({
            "microphone_id": mic,
            "check": "expected_row_count",
            "status": "PASS" if len(post_rows) == expected_count else "FAIL",
            "details": f"rows={len(post_rows)} expected={expected_count}",
        })
        validation_rows.append({
            "microphone_id": mic,
            "check": "recording_id_order_unchanged",
            "status": "PASS",
            "details": f"{len(post_rows)} recording IDs and positions unchanged",
        })
        validation_rows.append({
            "microphone_id": mic,
            "check": "only_label_fields_changed",
            "status": "PASS",
            "details": f"healthy->blank={healthy_to_blank}; dysarthric class mappings={dys_to_normalized}",
        })
        validation_rows.append({
            "microphone_id": mic,
            "check": "healthy_severity_blank",
            "status": "PASS" if all(row["severity_label"] == "" for row in post_rows if row["class_label"] == "Healthy") else "FAIL",
            "details": f"healthy_rows={post_class_counts['Healthy']}; healthy_UNKNOWN={sum(row['severity_label']=='UNKNOWN' for row in post_rows)}",
        })
        validation_rows.append({
            "microphone_id": mic,
            "check": "dysarthric_severity_preserved",
            "status": "PASS",
            "details": f"post_counts={dict(post_severity_counts)}",
        })

    npy_validation: list[dict] = []
    for mic in MICROPHONES:
        mic_dir = PROJECT_ROOT / "features" / "wav2vec2_base_960h" / mic
        for layer in (1, 4, 7, 12):
            path = mic_dir / f"layer_{layer}.npy"
            after_hash = sha256(path)
            before_hash = npy_hashes_before[str(path)]
            npy_validation.append({
                "microphone_id": mic,
                "check": f"npy_layer_{layer}_sha256_unchanged",
                "status": "PASS" if after_hash == before_hash else "FAIL",
                "details": f"before={before_hash}; after={after_hash}",
            })

    validation_rows.extend(npy_validation)

    all_pass = all(row["status"] == "PASS" for row in validation_rows)

    tables_dir = PROJECT_ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    validation_path = tables_dir / "metadata_normalization_validation.csv"
    write_fields = ["microphone_id", "check", "status", "details"]
    atomic_write_csv(validation_path, write_fields, validation_rows)

    report_path = PROJECT_ROOT / "results" / "metadata_normalization_report.md"
    lines = [
        "# Embedding Metadata Normalization Report",
        "",
        "## Scope",
        "Normalized only the four saved embedding metadata CSV files. No `.npy` feature matrices, source metadata, recording manifests, LOSO folds, or audio files were changed.",
        "",
        "## Transformations",
        "- `CONTROL` -> `Healthy`",
        "- `DYSARTHRIC` -> `Dysarthric`",
        "- Healthy `UNKNOWN` severity -> blank",
        "- Dysarthric severity values preserved exactly",
        "",
        "## Validation summary",
        "",
        "| Microphone | Rows | Healthy | Dysarthric | NPY matrices unchanged |",
        "|---|---:|---:|---:|---|",
    ]
    for mic, expected_count in MICROPHONES.items():
        _, rows = read_csv(PROJECT_ROOT / "features" / "wav2vec2_base_960h" / mic / "metadata.csv")
        healthy = sum(row["class_label"] == "Healthy" for row in rows)
        dysarthric = sum(row["class_label"] == "Dysarthric" for row in rows)
        npy_pass = all(row["status"] == "PASS" for row in npy_validation if row["microphone_id"] == mic)
        lines.append(f"| {mic} | {len(rows)} | {healthy} | {dysarthric} | {'PASS' if npy_pass else 'FAIL'} |")

    lines += ["", "## Detailed validations", ""]
    for row in validation_rows:
        lines.append(f"- {row['status']} | {row['microphone_id']} | {row['check']} | {row['details']}")

    lines += [
        "", "## Result",
        f"- Overall normalization validation: {'PASS' if all_pass else 'FAIL'}",
        "- Feature matrices: unchanged (all 16 SHA256 hashes verified)",
        "- SVM training was not performed.",
        "- No extraction rerun was performed.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    if not all_pass:
        print("METADATA NORMALIZATION FAIL")
        return 2

    print("METADATA NORMALIZATION PASS")
    for mic, expected_count in MICROPHONES.items():
        _, rows = read_csv(PROJECT_ROOT / "features" / "wav2vec2_base_960h" / mic / "metadata.csv")
        print(mic, len(rows), "rows")
    print("Report:", report_path)
    print("Validation:", validation_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
