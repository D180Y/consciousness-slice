import json
import math
import unittest

from cs.base import TOTAL_BITS, CognitiveState, describe_registry
from cs.causal import CausalHoleAnalyzer
from cs.engine import ConsciousnessEngine
from cs.layers import (
    BoundaryJudge,
    EntropyMonitor,
    KnowledgeEvolution,
    LayerError,
    NumberStateJudge,
    ProblemDynamics,
    SubjectiveGuard,
    VariableExtractor,
    ViewpointDispatcher,
)
from cs.reflection import MetaReflection


class EncodingTests(unittest.TestCase):
    def test_total_is_18_bits(self):
        self.assertEqual(TOTAL_BITS, 18)
        self.assertEqual(sum(s["bits"] for s in describe_registry()), 18)

    def test_bit_widths(self):
        widths = {s["key"]: s["bits"] for s in describe_registry()}
        self.assertEqual(widths["number_state"], 4)   # ceil(log2 11)
        self.assertEqual(widths["viewpoint"], 2)
        self.assertEqual(widths["variable"], 2)
        self.assertEqual(widths["dynamics"], 3)       # ceil(log2 5)
        self.assertEqual(widths["knowledge"], 2)
        self.assertEqual(widths["boundary"], 2)
        self.assertEqual(widths["subjective"], 1)
        self.assertEqual(widths["entropy"], 2)

    def test_default_register(self):
        state = CognitiveState()
        self.assertEqual(state.bits, "0" * 18)
        self.assertEqual(state.int_value, 0)
        snap = state.snapshot()
        self.assertEqual(len(snap["slices"]), 8)

    def test_set_by_name_and_index(self):
        state = CognitiveState()
        state.set("dynamics", "Q 问题悬置期")
        self.assertEqual(state.index("dynamics"), 2)
        state.set("dynamics", 4)
        self.assertEqual(state.get("dynamics"), "格式化清扫期")
        with self.assertRaises(ValueError):
            state.set("dynamics", "不存在的状态")


class NumberStateTests(unittest.TestCase):
    def setUp(self):
        self.judge = NumberStateJudge(CognitiveState())

    def test_eleven_states_reachable(self):
        cases = [
            ((0.9, 0.8), 0),    # 实显数
            ((0.9, 0.2), 1),    # 实隐数
            ((0.2, 0.8), 2),    # 伪显数
            ((0.2, 0.2), 3),    # 伪隐数
            ((0.9, 0.5), 4),    # 实自互逆数
            ((0.2, 0.5), 5),    # 伪自互逆数
        ]
        for (sigma, xi), expected in cases:
            result = self.judge.classify(sigma, xi)
            self.assertEqual(result["index"], expected, f"sigma={sigma}, xi={xi}")

    def test_composite_and_boundary_states(self):
        self.assertEqual(self.judge.classify(0.8, 0.7, composite=True)["index"], 6)
        self.assertEqual(self.judge.classify(0.8, 0.2, composite=True)["index"], 7)
        self.assertEqual(self.judge.classify(0.8, 0.5, composite=True)["index"], 8)
        self.assertEqual(self.judge.classify(0.8, 0.7, boundary=True)["index"], 9)
        self.assertEqual(self.judge.classify(0.8, 0.2, boundary=True)["index"], 10)

    def test_self_inverse_only_at_half_xi(self):
        self.assertTrue(self.judge.classify(0.7, 0.5)["self_inverse"])
        self.assertFalse(self.judge.classify(0.7, 0.51)["self_inverse"])


class ViewpointTests(unittest.TestCase):
    def setUp(self):
        self.dispatcher = ViewpointDispatcher(CognitiveState())

    def test_unique_when_n_equals_d(self):
        result = self.dispatcher.dispatch(3, 3)
        self.assertEqual(result["index"], 0)
        self.assertEqual(result["error"], 0.0)

    def test_under_determined(self):
        self.assertEqual(self.dispatcher.dispatch(3, 2)["index"], 1)

    def test_super_dimensional_error_decay(self):
        result = self.dispatcher.dispatch(4, 9)
        self.assertEqual(result["index"], 2)
        self.assertAlmostEqual(result["error"], 1 / 3, places=4)

    def test_non_orthogonal_mismatch(self):
        self.assertEqual(self.dispatcher.dispatch(3, 3, orthogonal=False)["index"], 3)

    def test_invalid_input(self):
        with self.assertRaises(LayerError):
            self.dispatcher.dispatch(0, 1)


class VariableTests(unittest.TestCase):
    def setUp(self):
        self.extractor = VariableExtractor(CognitiveState())

    def test_score_formula(self):
        score = VariableExtractor.score(1, 1, 1, 1, 0)
        self.assertAlmostEqual(score, 0.9, places=4)
        expected = 0.30 * 0.8 + 0.20 * 0.6 + 0.25 * 0.5 + 0.15 * 0.4 - 0.10 * 0.2
        self.assertAlmostEqual(VariableExtractor.score(0.8, 0.6, 0.5, 0.4, 0.2), round(expected, 4))

    def test_threshold_adapts_to_pressure(self):
        self.assertAlmostEqual(VariableExtractor.threshold(0.0), 0.5)
        self.assertAlmostEqual(VariableExtractor.threshold(0.5), 0.4)
        self.assertAlmostEqual(VariableExtractor.threshold(1.0), 0.3)
        self.assertAlmostEqual(VariableExtractor.threshold(-1.0), 0.5)

    def test_extraction_states(self):
        low = self.extractor.evaluate([
            {"name": "噪音", "R": 0.1, "O": 0.1, "M": 0.1, "C": 0.1, "N": 0.9}
        ])
        self.assertEqual(low["state"], "混沌")
        self.assertEqual(low["anomalies"], ["噪音"])

        high = self.extractor.evaluate([
            {"name": "质量", "R": 0.95, "O": 0.9, "M": 0.85, "C": 0.7, "N": 0.05}
        ])
        self.assertIn(high["state"], ("必要", "耦合"))

        coupled = self.extractor.evaluate([
            {"name": "耦合变量", "R": 0.9, "O": 0.9, "M": 0.9, "C": 0.9, "N": 0.05}
        ])
        self.assertEqual(coupled["state"], "耦合")

    def test_residual_contradiction(self):
        self.assertEqual(VariableExtractor.residual_contradiction(0.9, 0.95, 1.0), 0.05)
        self.assertEqual(VariableExtractor.residual_contradiction(0.2, 0.9, 1.0), 0.7)
        self.assertEqual(VariableExtractor.residual_contradiction(0.0, 2.0, 1.0), 1.0)
        with self.assertRaises(ValueError):
            VariableExtractor.residual_contradiction(0.5, 0.5, 0.0)

    def test_two_axis_distinguishes_normal_concept_from_anomaly(self):
        # 以太：质量低、背景高、冲突低 → 常态概念，而不是异常
        normal = VariableExtractor.assess(
            R=0.70, O=0.30, M=0.15, C=0.10, N=0.70,
            background=0.85, contradiction=0.10,
        )
        self.assertEqual(normal["label"], "常态概念")
        self.assertFalse(normal["is_anomaly"])
        self.assertTrue(normal["legacy_anomaly"])  # 旧版会误报

        # 紫外灾难：背景低、冲突高 → 异常
        anomaly = VariableExtractor.assess(
            R=0.35, O=0.30, M=0.10, C=0.10, N=0.40,
            background=0.10, contradiction=0.95,
        )
        self.assertEqual(anomaly["label"], "异常")
        self.assertTrue(anomaly["is_anomaly"])

        # 质量高、冲突低 → 有效变量
        valid = VariableExtractor.assess(
            R=0.95, O=0.90, M=0.85, C=0.70, N=0.05,
            background=0.90, contradiction=0.00,
        )
        self.assertEqual(valid["label"], "有效变量")

        # 质量低、背景低、冲突低 → 未定概念，而不是异常
        undefined = VariableExtractor.assess(
            R=0.20, O=0.20, M=0.10, C=0.10, N=0.80,
            background=0.10, contradiction=0.05,
        )
        self.assertEqual(undefined["label"], "未定概念")
        self.assertFalse(undefined["is_anomaly"])

    def test_two_axis_evaluate_reports_categories(self):
        result = self.extractor.evaluate(
            [
                {"name": "以太", "R": 0.7, "O": 0.3, "M": 0.15, "C": 0.1, "N": 0.7,
                 "background": 0.85, "contradiction": 0.1},
                {"name": "零结果", "R": 0.4, "O": 0.6, "M": 0.15, "C": 0.2, "N": 0.3,
                 "background": 0.1, "contradiction": 0.95},
                {"name": "质量", "R": 0.95, "O": 0.9, "M": 0.85, "C": 0.7, "N": 0.05,
                 "background": 0.9, "contradiction": 0.0},
            ],
            pressure=0.5,
        )
        self.assertIn("以太", result["normal_concepts"])
        self.assertIn("零结果", result["anomalies"])
        self.assertIn("质量", result["accepted"])
        self.assertNotIn("以太", result["anomalies"])


class DynamicsTests(unittest.TestCase):
    def test_full_five_stage_cycle(self):
        state = CognitiveState()
        dynamics = ProblemDynamics(state)
        self.assertEqual(dynamics.phase, "Y 运行期")

        marked = dynamics.mark_anomaly(["异常 A"], pressure=0.6)
        self.assertEqual(marked["state"], "X 异常出现期")

        suspended = dynamics.suspend(importance=0.8)
        self.assertEqual(suspended["state"], "Q 问题悬置期")
        self.assertAlmostEqual(suspended["q_total"], 0.8)

        result = dynamics.generate(0.82, 0.78, 0.68)
        self.assertTrue(result["passed"])
        self.assertEqual(result["state"], "H 新范式生成期")
        self.assertAlmostEqual(result["score"], 0.771, places=3)

        cleaned = dynamics.clean()
        self.assertEqual(cleaned["state"], "格式化清扫期")
        self.assertEqual(dynamics.revolutions, 1)

        dynamics.reset_to_run()
        self.assertEqual(dynamics.phase, "Y 运行期")

    def test_failed_paradigm_stays_in_q(self):
        dynamics = ProblemDynamics(CognitiveState())
        dynamics.mark_anomaly(["异常"])
        dynamics.suspend()
        result = dynamics.generate(0.5, 0.5, 0.5)
        self.assertFalse(result["passed"])
        self.assertEqual(result["state"], "Q 问题悬置期")

    def test_illegal_transitions(self):
        dynamics = ProblemDynamics(CognitiveState())
        with self.assertRaises(LayerError):
            dynamics.suspend()
        with self.assertRaises(LayerError):
            dynamics.generate(0.9, 0.9, 0.9)
        with self.assertRaises(LayerError):
            dynamics.clean()

    def test_paradigm_thresholds(self):
        result = ProblemDynamics.evaluate_paradigm(0.82, 0.78, 0.68)
        self.assertEqual(result["checks"], {"coverage": True, "extension": True, "testability": True})
        failed = ProblemDynamics.evaluate_paradigm(0.79, 0.69, 0.59)
        self.assertFalse(failed["passed"])


class KnowledgeTests(unittest.TestCase):
    def test_depth_formula(self):
        self.assertAlmostEqual(KnowledgeEvolution.depth(10, 2, 5), 400.0)
        self.assertAlmostEqual(KnowledgeEvolution.depth(10, 2, 0), 2_000_000_000.0)

    def test_set_semantics(self):
        a = ["x", "y", "z"]
        b = ["y", "z", "w"]
        self.assertEqual(KnowledgeEvolution.cross_validate(a, b), ["y", "z"])
        self.assertEqual(KnowledgeEvolution.cross_domain(a, b), ["w", "x", "y", "z"])
        self.assertEqual(KnowledgeEvolution.creation(a, b), ["w", "x"])

    def test_phases(self):
        evolution = KnowledgeEvolution(CognitiveState())
        for phase in ("危机", "革命", "新常态", "常态"):
            self.assertEqual(evolution.mark(phase), phase)
        with self.assertRaises(LayerError):
            evolution.mark("未知")


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.judge = BoundaryJudge(CognitiveState())

    def test_three_worlds(self):
        self.assertEqual(self.judge.classify(False, False)["state"], "ΩA 主观层")
        self.assertEqual(self.judge.classify(True, True)["state"], "ΩC 认知层")
        self.assertEqual(self.judge.classify(True, False)["state"], "ΩB 本体层")
        self.assertEqual(self.judge.classify(None, None)["state"], "未定")

    def test_p_vs_np_layers(self):
        self.assertIn("P ≠ NP", BoundaryJudge.p_vs_np("ΩB 本体层"))
        self.assertIn("P ≈ NP", BoundaryJudge.p_vs_np("ΩC 认知层"))
        self.assertIn("不可计算", BoundaryJudge.p_vs_np("ΩA 主观层"))

    def test_traversal_bound(self):
        bound = BoundaryJudge.traversal_bound(101)
        self.assertEqual(bound["search_space"], 99)
        self.assertEqual(bound["input_bits"], 6)
        self.assertIn("Ω(2^|m|)", bound["complexity"])


class SubjectiveTests(unittest.TestCase):
    def test_stops_at_omega_a(self):
        guard = SubjectiveGuard(CognitiveState())
        result = guard.guard("ΩA 主观层", coercion_requested=True)
        self.assertTrue(result["stopped"])
        self.assertEqual(result["state"], "已停止")

    def test_runs_elsewhere(self):
        guard = SubjectiveGuard(CognitiveState())
        result = guard.guard("ΩC 认知层")
        self.assertFalse(result["stopped"])
        self.assertEqual(result["state"], "运行")


class EntropyTests(unittest.TestCase):
    def test_normal_warning_and_fuse(self):
        monitor = EntropyMonitor(CognitiveState())
        normal = monitor.evaluate(10, budget_j=1e-18)
        self.assertEqual(normal["state"], "正常")

        monitor2 = EntropyMonitor(CognitiveState())
        warning = monitor2.evaluate(3 * 10 ** 7, budget_j=1e-18)
        self.assertIn(warning["state"], ("预警", "超限", "熔断"))

        monitor3 = EntropyMonitor(CognitiveState())
        fused = monitor3.evaluate(10 ** 9, budget_j=1e-12)
        self.assertTrue(fused["fused"])
        self.assertEqual(fused["state"], "熔断")

    def test_fuse_is_irreversible(self):
        monitor = EntropyMonitor(CognitiveState())
        monitor.evaluate(10 ** 9, budget_j=1e-12)
        again = monitor.evaluate(1, budget_j=1e-12)
        self.assertTrue(again["fused"])
        self.assertEqual(again["state"], "熔断")


class CausalTests(unittest.TestCase):
    def test_iff_closed_loop(self):
        result = CausalHoleAnalyzer.analyze("充要条件", 3, 3)
        self.assertFalse(result["has_hole"])
        self.assertEqual(result["loss_bits"], 0.0)
        self.assertTrue(result["closed_loop"])

    def test_sufficient_only_hole(self):
        result = CausalHoleAnalyzer.analyze("充分不必要", 5, 3)
        self.assertTrue(result["has_hole"])
        self.assertEqual(result["kind"], "分叉型空洞")
        self.assertAlmostEqual(result["loss_bits"], math.log2(5 / 3), places=4)

    def test_necessary_only_gap(self):
        result = CausalHoleAnalyzer.analyze("必要不充分", 3, 5)
        self.assertTrue(result["has_hole"])
        self.assertEqual(result["kind"], "缺口型空洞")
        self.assertEqual(result["loss_bits"], 0.0)

    def test_capacity_criterion(self):
        result = CausalHoleAnalyzer.analyze("充要条件", 5, 3)
        self.assertTrue(result["capacity_hole"])
        self.assertEqual(result["kind"], "压缩型空洞")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            CausalHoleAnalyzer.analyze("未知", 1, 1)
        with self.assertRaises(ValueError):
            CausalHoleAnalyzer.analyze("充要条件", 0, 1)

    def test_asymmetry(self):
        demo = CausalHoleAnalyzer.asymmetry_demo()
        self.assertEqual(demo["forward"]["behavior"], "收敛、确定")
        self.assertEqual(demo["backward"]["behavior"], "发散、不确定")


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        self.reflection = MetaReflection()

    def test_empirical_rule_counterexample(self):
        audit = self.reflection.audit_rule("2n+1")
        self.assertFalse(audit["necessity"])
        self.assertEqual(audit["counterexample"], 9)
        self.assertIn("经验规则", audit["verdict"])
        self.assertEqual(len(audit["stages"]), 4)

    def test_definitional_rule(self):
        audit = self.reflection.audit_rule("F×F")
        self.assertTrue(audit["necessity"])
        self.assertIn("核心定理", audit["verdict"])

    def test_harvest(self):
        harvested = self.reflection.harvest()
        self.assertEqual(len(harvested["rules"]), 2)
        self.assertIn("规律猎手", harvested["role"])

    def test_dispatch(self):
        self.assertIn("异常", MetaReflection.dispatch("X 异常出现期"))
        self.assertIn("未知", MetaReflection.dispatch("未知阶段"))


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = ConsciousnessEngine().run()

    def test_steps_and_json(self):
        self.assertGreaterEqual(len(self.result["steps"]), 18)
        json.dumps(self.result, ensure_ascii=False)  # 必须可序列化

    def test_every_step_has_18_bits(self):
        for step in self.result["steps"]:
            self.assertEqual(len(step["encoding"]["bits"]), 18)
            self.assertEqual(len(step["encoding"]["slices"]), 8)

    def test_dynamics_reaches_clean(self):
        phases = [step["encoding"]["slices"]["dynamics"]["state"] for step in self.result["steps"]]
        self.assertIn("X 异常出现期", phases)
        self.assertIn("Q 问题悬置期", phases)
        self.assertIn("H 新范式生成期", phases)
        self.assertIn("格式化清扫期", phases)

    def test_summary_targets(self):
        summary = self.result["summary"]
        self.assertEqual(summary["branches"], {"total": 100, "kept": 48, "pruned": 52})
        self.assertEqual(summary["cross_domain"], {"before": 9, "after": 111})
        self.assertAlmostEqual(summary["cognitive_efficiency"], 8.3, places=1)
        self.assertAlmostEqual(summary["information_loss"], 2.99, places=2)
        self.assertEqual(summary["trust"], 0.8)
        self.assertEqual(summary["expected_gain"], 1.76)

    def test_subjective_stop_and_fuse(self):
        states = [step["encoding"]["slices"]["subjective"]["state"] for step in self.result["steps"]]
        self.assertIn("已停止", states)
        self.assertIn("熔断", [step["encoding"]["slices"]["entropy"]["state"] for step in self.result["steps"]])
        self.assertTrue(self.result["summary"]["hpf"]["fused"])

    def test_hpf_conformance(self):
        hpf = self.result["summary"]["hpf"]
        self.assertEqual(hpf["total"], 115)
        self.assertEqual(hpf["passed"], 115)
        self.assertTrue(hpf["all_passed"])


if __name__ == "__main__":
    unittest.main()
