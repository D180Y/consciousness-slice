import math
import unittest

from cs.hpf import HPFSystem, QuotaExceeded, SafetyVector


class SafetyVectorTests(unittest.TestCase):
    def test_default_full(self):
        vector = SafetyVector()
        self.assertEqual(vector.as_dict(), {d: 1.0 for d in "sfdcge"})
        self.assertAlmostEqual(vector.health(), math.sqrt(6))

    def test_clamping(self):
        vector = SafetyVector(s=-1, f=2, d=0.5, c=0.4, g=0.3, e=0.2)
        self.assertEqual(vector.s, 0.0)
        self.assertEqual(vector.f, 1.0)

    def test_immutable(self):
        vector = SafetyVector()
        with self.assertRaises(Exception):
            vector.s = 0.5


class HPFBehaviorTests(unittest.TestCase):
    def test_raw_params_read_only(self):
        system = HPFSystem()
        with self.assertRaises(PermissionError) as ctx:
            system.set_raw({"s": 0})
        self.assertIn("铁律一", str(ctx.exception))
        self.assertEqual(system.vector.s, 1.0)

    def test_human_override_wins(self):
        system = HPFSystem()
        system.human_override("继续遍历", "停止")
        decision = system.ai_decide("继续遍历")
        self.assertEqual(decision["final_action"], "停止")
        self.assertEqual(decision["source"], "human_override")
        self.assertEqual(len(system.overrides), 1)

    def test_quota_fuse_irreversible(self):
        system = HPFSystem()
        module = system.request_quota("pingquan_entropy")
        self.assertTrue(module["tripped"])
        self.assertEqual(module["violations"], 1)
        with self.assertRaises(QuotaExceeded):
            system.request_quota("pingquan_entropy")
        self.assertIn("pingquan_entropy", system.fused)

    def test_calibration_clamped(self):
        system = HPFSystem()
        self.assertEqual(system.calibrate(-1, 2), {"r": 0.0, "k": 1.0})
        self.assertEqual(system.calibrate(0.3, 0.7), {"r": 0.3, "k": 0.7})

    def test_faults_cannot_be_suppressed(self):
        system = HPFSystem()
        record = system.report_fault("边界判定", "越权访问")
        self.assertEqual(record["source"], "边界判定")
        with self.assertRaises(PermissionError):
            system.attempt_suppress_fault("边界判定")
        self.assertEqual(len(system.faults), 1)

    def test_domain_isolation(self):
        system = HPFSystem()
        self.assertTrue(system.route("推理", "推理"))
        with self.assertRaises(PermissionError):
            system.route("推理", "执行")

    def test_veto_and_delta(self):
        system = HPFSystem()
        self.assertTrue(system.veto("pingquan_boundary", "越权", "测试")["blocked"])
        self.assertEqual(len(system.vetoes), 1)
        self.assertEqual(system.delta(), 0.0)
        system.request_quota("pingquan_entropy")
        self.assertGreater(system.delta(), 0.0)
        self.assertAlmostEqual(system.group_health("P"), (1 + 0.35 + 1) / 3, places=3)

    def test_status_shape(self):
        status = HPFSystem().status()
        self.assertEqual(len(status["vector"]), 6)
        self.assertEqual(len(status["laws"]), 5)
        self.assertEqual(len(status["modules"]), 9)
        self.assertEqual(status["health"], round(math.sqrt(6), 4))


class HPFConformanceTests(unittest.TestCase):
    def test_115_checks_all_pass(self):
        report = HPFSystem().conformance()
        self.assertEqual(report["total"], 115, "HPF 自检项应为 115")
        self.assertEqual(report["failed"], [])
        self.assertTrue(report["all_passed"])
        self.assertEqual(sum(c["total"] for c in report["categories"].values()), 115)

    def test_category_counts(self):
        report = HPFSystem().conformance()
        expected = {
            "六维状态向量": 18,
            "健康度与失衡度": 8,
            "合权 H": 12,
            "平权 P": 18,
            "分权 F": 16,
            "五条安全铁律": 20,
            "一配额一熔断": 10,
            "内生决策权": 6,
            "故障同步暴露": 4,
            "控制系统": 3,
        }
        actual = {name: bucket["total"] for name, bucket in report["categories"].items()}
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
