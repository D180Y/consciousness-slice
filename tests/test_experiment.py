import tempfile
import unittest
from pathlib import Path

from cs.calibration import ANOMALY_THRESHOLDS, QUALITY_THRESHOLDS, run_calibration
from cs.dataset import _validate_anchor, dataset_summary, load_dataset
from cs.dynamic_variables import DynamicVariableField, demo_dynamic_field
from cs.engine import ConsciousnessEngine
from cs.report import build_report, write_report
from cs.layers import VariableExtractor


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset()
        cls.cases = cls.data["cases"]

    def test_ten_cases_loaded(self):
        self.assertEqual(len(self.cases), 10)
        self.assertEqual(
            {case.id for case in self.cases},
            {
                "quantum",
                "relativity",
                "mercury",
                "oxygen",
                "tectonics",
                "semmelweis",
                "pasteur",
                "hubble",
                "prion",
                "dna",
            },
        )

    def test_non_concept_must_be_neutral(self):
        from cs.dataset import _validate_variable

        variable = dict(self.cases[0].variables[0])
        variable["role"] = "observation"
        variable["paradigm_concept"] = "new"
        with self.assertRaises(ValueError):
            _validate_variable(variable, "case")

    def test_measured_anchors(self):
        summary = dataset_summary(self.cases)
        self.assertEqual(summary["variable_count"], 56)
        self.assertEqual(summary["anchored_variables"], 5)
        self.assertEqual(
            summary["anchored_variables"] + summary["proxy_variables"],
            summary["variable_count"],
        )
        measured = [
            row
            for case in summary["cases"]
            for row in case["variables"]
            if row["anchor_type"] == "measured"
        ]
        self.assertEqual(len(measured), 5)
        quantities = {row["anchor"]["quantity"] for row in measured}
        self.assertIn("干涉条纹位移", quantities)

    def test_anchor_residual_must_match(self):
        base = {
            "type": "measured",
            "quantity": "测试量",
            "unit": "1",
            "predicted_raw": 1.0,
            "observed_raw": 0.0,
            "scale_raw": 1.0,
        }
        _validate_anchor({"name": "匹配", "anchor": base}, 1.0, "case")
        with self.assertRaises(ValueError):
            _validate_anchor({"name": "不匹配", "anchor": base}, 0.2, "case")

    def test_every_case_has_role_and_paradigm_fields(self):
        for case in self.cases:
            self.assertIn("coverage", case.candidate_paradigm)
            self.assertTrue(case.variables)
            for variable in case.variables:
                self.assertIn(variable["role"], ("observation", "concept", "method"))
                self.assertIn(variable["paradigm_concept"], ("old", "new", "neutral"))
                if variable["role"] != "concept":
                    self.assertEqual(variable["paradigm_concept"], "neutral")
                self.assertIsInstance(variable["anomaly_evidence"], bool)
                if variable["anomaly_evidence"]:
                    self.assertEqual(variable["role"], "observation")
                self.assertIn("background", variable)
                self.assertIn("predicted", variable)
                self.assertIn("observed", variable)
                self.assertIn("scale", variable)
                self.assertNotIn("contradiction", variable)

        variables = [variable for case in self.cases for variable in case.variables]
        self.assertEqual(sum(1 for v in variables if v["role"] == "observation"), 20)
        self.assertEqual(sum(1 for v in variables if v["role"] == "concept"), 32)
        self.assertEqual(sum(1 for v in variables if v["role"] == "method"), 4)
        self.assertEqual(sum(1 for v in variables if v["anomaly_evidence"]), 10)
        for case in self.cases:
            self.assertEqual(
                sum(1 for v in case.variables if v["anomaly_evidence"]), 1
            )

    def test_summary_counts(self):
        summary = dataset_summary(self.cases)
        self.assertEqual(summary["sample_size"], 10)
        for item in summary["cases"]:
            self.assertEqual(
                item["knowledge_count"] + item["anomaly_count"], len(item["variables"])
            )

    def test_caloric_review_uses_separate_anomaly_variable(self):
        oxygen = next(case for case in self.cases if case.id == "oxygen")
        variables = {variable["name"]: variable for variable in oxygen.variables}
        caloric = variables["热质说"]
        friction = variables["摩擦生热"]

        self.assertEqual(caloric["label"], "knowledge")
        self.assertGreaterEqual(caloric["background"], 0.8)
        self.assertLess(
            VariableExtractor.residual_contradiction(
                caloric["predicted"], caloric["observed"], caloric["scale"]
            ),
            0.1,
        )

        self.assertEqual(friction["label"], "anomaly")
        self.assertLessEqual(friction["background"], 0.2)
        self.assertGreater(
            VariableExtractor.residual_contradiction(
                friction["predicted"], friction["observed"], friction["scale"]
            ),
            0.6,
        )


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset()
        cls.cases = cls.data["cases"]
        cls.result = run_calibration(cls.cases)

    def test_threshold_in_grid(self):
        self.assertIn(self.result["best"]["theta"], ANOMALY_THRESHOLDS)
        self.assertIn(self.result["baseline"]["theta"], QUALITY_THRESHOLDS)

    def test_metrics_are_valid(self):
        best = self.result["best"]
        self.assertGreaterEqual(best["f1"], 0.5)
        self.assertGreaterEqual(best["recall"], 0.5)
        for key in ("precision", "recall", "f1", "accuracy", "false_positive_rate"):
            self.assertGreaterEqual(best[key], 0.0)
            self.assertLessEqual(best[key], 1.0)

    def test_variables_use_computed_residuals(self):
        rows = [row for case in self.result["per_case"] for row in case["variables"]]
        eligible = [row for row in rows if row["eligible"]]
        excluded = [row for row in rows if not row["eligible"]]
        self.assertTrue(eligible)
        self.assertTrue(excluded)
        self.assertTrue(all(row["contradiction_source"] == "residual" for row in eligible))
        self.assertTrue(
            all(row["contradiction_source"] == "not_applicable" for row in excluded)
        )
        self.assertTrue(all(0.0 <= row["contradiction"] <= 1.0 for row in eligible))
        self.assertTrue(all(row["contradiction"] is None for row in excluded))

    def test_fix_improves_over_baseline(self):
        comparison = self.result["comparison"]
        self.assertGreaterEqual(comparison["fixed_f1"], comparison["baseline_f1"])
        self.assertLessEqual(
            comparison["fixed_false_positives"], comparison["baseline_false_positives"]
        )
        rescued = {item["name"] for item in comparison["rescued_normal_concepts"]}
        self.assertIn("以太", rescued)
        self.assertIn("固定大陆说", rescued)

    def test_per_case_and_paradigm(self):
        self.assertEqual(len(self.result["per_case"]), 10)
        self.assertEqual(self.result["paradigm"]["total"], 10)
        # 朊病毒假说覆盖条件 0.78 < 0.80，保留为未通过而不是调参迎合
        self.assertEqual(self.result["paradigm"]["passed"], 9)

    def test_leave_one_out(self):
        loo = self.result["loo"]
        self.assertEqual(len(loo["cases"]), 10)
        self.assertGreaterEqual(loo["macro_f1"], 0.0)
        self.assertLessEqual(loo["macro_f1"], 1.0)

    def test_ablation_methods(self):
        methods = {item["key"]: item for item in self.result["ablation"]["methods"]}
        self.assertEqual(set(methods), {"quality", "residual", "dual"})
        for method in methods.values():
            self.assertEqual(len(method["loo"]["cases"]), 10)
            self.assertGreaterEqual(method["best"]["f1"], 0.0)
        self.assertGreaterEqual(
            methods["residual"]["best"]["f1"], methods["quality"]["best"]["f1"]
        )
        self.assertEqual(
            methods["dual"]["best"]["confusion"], methods["residual"]["best"]["confusion"]
        )

    def test_report_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_report(self.cases, self.result, Path(tmp))
            html = Path(paths["html"]).read_text(encoding="utf-8")
            self.assertIn("阈值校准实验报告", html)
            self.assertIn("留一验证", html)
            self.assertIn("消融对比", html)
            self.assertIn("量化锚定", html)
            self.assertTrue(Path(paths["json"]).exists())


class DynamicVariableTests(unittest.TestCase):
    def test_seed_and_birth(self):
        field = DynamicVariableField(theta=0.5)
        field.seed([
            {"name": "质量", "R": 0.95, "O": 0.9, "M": 0.85, "C": 0.7, "N": 0.05},
            {"name": "力", "R": 0.9, "O": 0.88, "M": 0.8, "C": 0.65, "N": 0.05},
        ])
        self.assertEqual(field.count, 2)
        result = field.step(tick=1, residual=0.8)
        self.assertEqual(result["count"], 3)
        self.assertEqual(len(result["births"]), 1)
        self.assertEqual(result["births"][0]["state"], "候选")

    def test_observe_and_death(self):
        field = DynamicVariableField(theta=0.5)
        field.seed([
            {"name": "质量", "R": 0.95, "O": 0.9, "M": 0.85, "C": 0.7, "N": 0.05},
            {"name": "力", "R": 0.9, "O": 0.88, "M": 0.8, "C": 0.65, "N": 0.05},
        ])
        field.observe([
            {"name": "高噪音", "R": 0.1, "O": 0.1, "M": 0.1, "C": 0.1, "N": 0.95}
        ], tick=1)
        self.assertEqual(field.count, 3)
        result = field.step(tick=1, noise=0.2)
        self.assertEqual(result["count"], 2)
        self.assertEqual(result["deaths"][0]["name"], "高噪音")

    def test_recombine(self):
        field = DynamicVariableField(theta=0.5)
        field.seed([
            {"name": "A", "R": 0.9, "O": 0.8, "M": 0.8, "C": 0.7, "N": 0.05},
            {"name": "B", "R": 0.9, "O": 0.8, "M": 0.8, "C": 0.7, "N": 0.05},
        ])
        ids = [item["vid"] for item in field.snapshot()["active"]]
        child = field.recombine(ids[0], ids[1], tick=2)
        self.assertEqual(child["parents"], ids)
        self.assertEqual(field.count, 3)

    def test_demo_grows_and_prunes(self):
        demo = demo_dynamic_field()
        counts = [step["count"] for step in demo["steps"]]
        self.assertGreater(max(counts), counts[0])
        self.assertTrue(any(step["births"] for step in demo["steps"]))
        self.assertTrue(any(step["deaths"] for step in demo["steps"]))

    def test_engine_dynamic_summary(self):
        result = ConsciousnessEngine().run()
        dynamic = result["summary"]["dynamic_variables"]
        self.assertEqual(dynamic["initial"], 3)
        self.assertGreater(dynamic["final"], dynamic["initial"])
        self.assertGreater(dynamic["births"], 0)
        self.assertGreater(dynamic["deaths"], 0)
        self.assertEqual(len(dynamic["history"]), 6)


if __name__ == "__main__":
    unittest.main()
