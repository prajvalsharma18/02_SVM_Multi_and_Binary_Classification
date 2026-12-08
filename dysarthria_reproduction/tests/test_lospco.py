from collections import Counter
from pathlib import Path
import unittest

from src.evaluation.lospco import (
    EXPECTED_EXCLUSIONS,
    SEVERITY_ORDER,
    build_lospco_manifests,
    read_csv,
    validate_lospco_manifests,
)
from src.evaluation.lospco_data import inspect_lospco_feature_coverage
from src.evaluation.lospco_full_data_audit import audit_lospco_coverage


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def source_speakers():
    return read_csv(PROJECT_ROOT / "data/metadata/speaker_metadata.csv")


class TestLospco(unittest.TestCase):
    def test_requested_exclusions_match_verified_dysarthric_speaker_metadata(self):
        rows, roster, _ = build_lospco_manifests(source_speakers())
        excluded = {r["speaker_id"]: r for r in roster if r["is_excluded"] == "true"}
        self.assertEqual({s: row["severity_class"] for s, row in excluded.items()}, EXPECTED_EXCLUSIONS)
        self.assertTrue(all(row["diagnosis"] == "DYSARTHRIC" for row in excluded.values()))
        self.assertTrue(all("user-supplied" in row["exclusion_source"] for row in excluded.values()))
        self.assertFalse({r["speaker_id"] for r in rows} & set(EXPECTED_EXCLUSIONS))

    def test_exact_severity_roster_and_cartesian_fold_count(self):
        rows, roster, summary = build_lospco_manifests(source_speakers())
        eligible = [r for r in roster if r["eligibility"] == "eligible"]
        expected = {
            "Very Low": {"F03", "M04", "M12"},
            "Low": {"F02", "M07", "M16"},
            "Medium": {"F04", "M05", "M11"},
            "High": {"F05", "M08", "M10"},
        }
        for severity in SEVERITY_ORDER:
            self.assertEqual({r["speaker_id"] for r in eligible if r["severity_class"] == severity}, expected[severity])
        self.assertEqual(summary["fold_count"], 81)
        self.assertEqual(summary["unique_cartesian_combinations"], 81)
        self.assertEqual(len(rows), 81 * 12)

    def test_fold_counts_disjointness_and_test_frequency(self):
        rows, roster, _ = build_lospco_manifests(source_speakers())
        eligible = {r["speaker_id"] for r in roster if r["eligibility"] == "eligible"}
        held_out = Counter()
        combinations = set()
        for fold_id in sorted({r["fold_id"] for r in rows}):
            fold = [r for r in rows if r["fold_id"] == fold_id]
            train = [r for r in fold if r["split"] == "train"]
            test = [r for r in fold if r["split"] == "test"]
            self.assertEqual(len(train), 8)
            self.assertEqual(len(test), 4)
            self.assertFalse({r["speaker_id"] for r in train} & {r["speaker_id"] for r in test})
            self.assertEqual({r["speaker_id"] for r in train + test}, eligible)
            self.assertEqual(Counter(r["severity_class"] for r in train), Counter({c: 2 for c in SEVERITY_ORDER}))
            self.assertEqual(Counter(r["severity_class"] for r in test), Counter({c: 1 for c in SEVERITY_ORDER}))
            ordered = tuple(next(r["speaker_id"] for r in test if r["severity_class"] == c)
                            for c in SEVERITY_ORDER)
            combinations.add(ordered)
            held_out.update(r["speaker_id"] for r in test)
        self.assertEqual(len(combinations), 81)
        self.assertEqual(set(held_out), eligible)
        self.assertEqual(set(held_out.values()), {27})

    def test_generation_is_deterministic_and_validator_rejects_missing_fold(self):
        rows_a, roster_a, _ = build_lospco_manifests(source_speakers())
        rows_b, roster_b, _ = build_lospco_manifests(source_speakers())
        self.assertEqual(rows_a, rows_b)
        self.assertEqual(roster_a, roster_b)
        with self.assertRaisesRegex(ValueError, "expected 81 unique folds"):
            validate_lospco_manifests(rows_a[:-12], roster_a)

    def test_mismatched_exclusion_severity_fails_without_replacement(self):
        rows = source_speakers()
        for row in rows:
            if row["speaker_id"] == "M01":
                row["severity"] = "Low"
        with self.assertRaisesRegex(ValueError, "expected 'Very Low'"):
            build_lospco_manifests(rows)

    def test_available_feature_coverage_is_explicit_per_microphone(self):
        folds, roster, _ = build_lospco_manifests(source_speakers())
        coverage = inspect_lospco_feature_coverage(PROJECT_ROOT, folds, roster)
        self.assertEqual(coverage["complete_microphones"], ["M3", "M5", "M6", "M7", "M8"])
        self.assertEqual(coverage["blocked_microphones"], ["M2", "M4"])
        self.assertEqual(coverage["microphones"]["M2"]["status"], "blocked_incomplete_feature_coverage")
        self.assertEqual(coverage["microphones"]["M4"]["status"], "blocked_incomplete_feature_coverage")

    def test_recordings_follow_speaker_roles_on_complete_microphones(self):
        folds, roster, _ = build_lospco_manifests(source_speakers())
        excluded = {r["speaker_id"] for r in roster if r["is_excluded"] == "true"}
        eligible = {r["speaker_id"] for r in roster if r["eligibility"] == "eligible"}
        feature_rows_by_mic = {
            mic: read_csv(PROJECT_ROOT / "features/wav2vec2_base_960h" / mic / "metadata.csv")
            for mic in ("M3", "M5", "M6", "M7", "M8")
        }
        for fold_id in {r["fold_id"] for r in folds}:
            assignment = {r["speaker_id"]: r["split"] for r in folds if r["fold_id"] == fold_id}
            self.assertEqual(set(assignment), eligible)
            self.assertFalse(set(assignment) & excluded)
            for feature_rows in feature_rows_by_mic.values():
                selected = [r for r in feature_rows if r["speaker_id"] in assignment]
                self.assertEqual({r["speaker_id"] for r in selected}, eligible)
                self.assertTrue(all(assignment[r["speaker_id"]] in {"train", "test"} for r in selected))

    def test_full_raw_feature_audit_covers_blocks_channels_and_separates_missing_data(self):
        matrix, detail = audit_lospco_coverage(PROJECT_ROOT)
        self.assertEqual(len(matrix), 12 * 3 * 7)
        self.assertEqual({row["block_id"] for row in matrix}, {"B1", "B2", "B3"})
        self.assertEqual({row["microphone_id"] for row in matrix}, {f"M{i}" for i in range(2, 9)})
        self.assertEqual(detail["summary"]["M1_raw_wav_count"], 0)
        self.assertEqual(detail["summary"]["microphone_totals"]["M2"]["status"], "BLOCKED")
        self.assertEqual(detail["summary"]["microphone_totals"]["M4"]["status"], "BLOCKED")
        self.assertEqual(detail["summary"]["microphone_totals"]["M3"]["status"], "COMPLETE")
        self.assertEqual(detail["summary"]["microphone_totals"]["M5"]["status"], "COMPLETE")
        self.assertEqual(detail["summary"]["microphone_totals"]["M6"]["status"], "COMPLETE")
        self.assertEqual(detail["summary"]["microphone_totals"]["M7"]["status"], "COMPLETE")
        self.assertEqual(detail["summary"]["microphone_totals"]["M8"]["status"], "COMPLETE")
        self.assertEqual(sum(row["missing_embedding_count"] for row in matrix), 0)
        self.assertEqual(sum(row["invalid_embedding_count"] for row in matrix), 0)
        blocked_cells = {(row["speaker_id"], row["microphone_id"], row["block_id"])
                         for row in matrix if row["status"] != "COMPLETE"}
        self.assertEqual(blocked_cells, {
            (speaker, "M2", block) for speaker in ("M04", "M11", "M12", "M16")
            for block in ("B1", "B2", "B3")
        } | {
            ("M04", "M4", block) for block in ("B1", "B2", "B3")
        })
