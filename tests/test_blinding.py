import json
import tempfile
import unittest
from pathlib import Path

from cs.blinding import (
    adjudicate,
    agreement_with_gold,
    build_blind_items,
    cohen_kappa,
    evaluate_frozen,
    gold_fields,
    load_annotations,
    load_test_dataset,
    summarize_agreement,
    write_blind_sheets,
)
from cs.dataset import load_dataset


class BlindTestDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_dataset()
        cls.test = load_test_dataset()

    def test_disjoint_from_training(self):
        train_ids = {case.id for case in self.train["cases"]}
        test_ids = {case.id for case in self.test["cases"]}
        self.assertFalse(train_ids & test_ids)

    def test_case_and_variable_counts(self):
        self.assertEqual(len(self.test["cases"]), 4)
        variables = [v for case in self.test["cases"] for v in case.variables]
        self.assertEqual(len(variables), 20)
        self.assertEqual(sum(1 for v in variables if v["role"] == "observation"), 8)
        self.assertEqual(sum(1 for v in variables if v["anomaly_evidence"]), 4)

    def test_blind_items_hide_gold_fields(self):
        items = build_blind_items(self.test["cases"])
        self.assertEqual(len(items), 20)
        for item in items:
            for key in ("label", "anomaly_evidence", "paradigm_concept", "predicted", "observed", "scale"):
                self.assertNotIn(key, item)
            self.assertIn("role", item)
            self.assertIn("item_id", item)

    def test_gold_fields(self):
        gold = gold_fields(self.test["cases"])
        self.assertEqual(len(gold), 20)
        conflicts = [key for key, value in gold.items() if value["evidence"] == "conflict"]
        self.assertEqual(len(conflicts), 4)
        self.assertTrue(all(value["concept"] in ("old", "new", "neutral") for value in gold.values()))


class AgreementTests(unittest.TestCase):
    def test_perfect_kappa(self):
        pairs = [("conflict", "conflict"), ("none", "none")]
        self.assertEqual(cohen_kappa(pairs), 1.0)

    def test_systematic_disagreement_kappa_low(self):
        pairs = [("conflict", "none"), ("none", "conflict")] * 5
        self.assertLessEqual(cohen_kappa(pairs), 0.0)

    def test_adjudication_and_reviewer(self):
        a = {
            "x": {"evidence": "conflict", "concept": "new"},
            "y": {"evidence": "none", "concept": "old"},
            "z": {"evidence": "none", "concept": "old"},
        }
        b = {
            "x": {"evidence": "conflict", "concept": "new"},
            "y": {"evidence": "conflict", "concept": "old"},
            "z": {"evidence": "none", "concept": "new"},
        }
        rows = {row["item_id"]: row for row in adjudicate(a, b)}
        self.assertEqual(rows["x"]["evidence_label"], "conflict")
        self.assertEqual(rows["x"]["concept_label"], "new")
        self.assertIsNone(rows["y"]["evidence_label"])
        self.assertEqual(rows["y"]["evidence_source"], "unresolved")
        self.assertIsNone(rows["z"]["concept_label"])

        reviewed = {
            row["item_id"]: row
            for row in adjudicate(a, b, {"y": {"evidence": "conflict", "concept": "old"}})
        }
        self.assertEqual(reviewed["y"]["evidence_label"], "conflict")
        self.assertEqual(reviewed["y"]["evidence_source"], "reviewer")

    def test_agreement_summary(self):
        rows = adjudicate(
            {
                "x": {"evidence": "conflict", "concept": "new"},
                "y": {"evidence": "none", "concept": "old"},
            },
            {
                "x": {"evidence": "conflict", "concept": "new"},
                "y": {"evidence": "conflict", "concept": "old"},
            },
        )
        summary = summarize_agreement(rows)
        self.assertEqual(summary["evidence"]["items"], 2)
        self.assertEqual(summary["evidence"]["agreements"], 1)
        self.assertEqual(summary["evidence"]["agreement_rate"], 0.5)
        self.assertEqual(summary["concept"]["agreement_rate"], 1.0)

    def test_agreement_with_gold_per_field(self):
        labels = {"a": {"evidence": "conflict", "concept": "new"}}
        gold = {"a": {"evidence": "conflict", "concept": "old"}}
        self.assertEqual(agreement_with_gold(labels, gold, "evidence")["rate"], 1.0)
        self.assertEqual(agreement_with_gold(labels, gold, "concept")["rate"], 0.0)


class FrozenEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test = load_test_dataset()
        cls.gold = gold_fields(cls.test["cases"])

    def test_frozen_threshold_on_observation_evidence(self):
        adjudicated = adjudicate(self.gold, self.gold)
        result = evaluate_frozen(self.test["cases"], adjudicated, 0.55)
        self.assertEqual(result["confusion"], {"tp": 4, "fp": 0, "fn": 0, "tn": 4})
        self.assertAlmostEqual(result["metrics"]["f1"], 1.0, places=4)

    def test_concepts_are_excluded_from_evidence_evaluation(self):
        adjudicated = adjudicate(self.gold, self.gold)
        result = evaluate_frozen(self.test["cases"], adjudicated, 0.55)
        evaluated_ids = {item["item_id"] for item in result["items"]}
        self.assertEqual(len(evaluated_ids), 8)
        self.assertNotIn("darwin-5", evaluated_ids)

    def test_unresolved_items_are_excluded(self):
        flipped = {
            key: {
                "evidence": "none" if value["evidence"] == "conflict" else "conflict",
                "concept": value["concept"],
            }
            for key, value in self.gold.items()
        }
        result = evaluate_frozen(self.test["cases"], adjudicate(self.gold, flipped), 0.55)
        self.assertEqual(result["evaluated"], 0)
        self.assertEqual(result["unresolved"], 20)


class SheetTests(unittest.TestCase):
    def test_sheets_written_without_gold(self):
        test = load_test_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_blind_sheets(test["cases"], Path(tmp))
            for name in ("A", "B"):
                payload = json.loads(Path(paths[name]["json"]).read_text(encoding="utf-8"))
                self.assertEqual(len(payload["items"]), 20)
                for item in payload["items"]:
                    self.assertNotIn("anomaly_evidence", item)
                    self.assertNotIn("paradigm_concept", item)
                csv_text = Path(paths[name]["csv"]).read_text(encoding="utf-8-sig")
                self.assertIn("evidence_annotation", csv_text)
                self.assertIn("concept_annotation", csv_text)
            self.assertTrue(Path(paths["key"]).exists())

    def test_invalid_annotation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(
                '{"annotations": {"x": {"evidence": "maybe", "concept": "new"}}}',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_annotations(path)


if __name__ == "__main__":
    unittest.main()
