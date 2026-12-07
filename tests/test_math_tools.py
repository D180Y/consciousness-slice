import unittest

from cs.llm import _merge_audit, _normalize_claims, needs_math
from cs.math_tools import available, format_results, run_calls, run_tool


class MathHintTests(unittest.TestCase):
    def test_math_question_is_detected(self):
        self.assertTrue(needs_math("求 x^2 在 0 到 1 上的定积分"))
        self.assertTrue(needs_math("解方程 x^2 - 1 = 0"))
        self.assertTrue(needs_math("计算矩阵的行列式"))

    def test_plain_question_is_ignored(self):
        self.assertFalse(needs_math("这篇摘要的主要结论是什么？"))


class SympyToolTests(unittest.TestCase):
    def test_integrate(self):
        if not available()["sympy"]:
            self.skipTest("sympy 未安装")
        result = run_tool(
            {
                "id": "c1",
                "tool": "sympy",
                "op": "integrate",
                "args": {"expr": "x^2", "symbol": "x", "lower": "0", "upper": "1"},
            }
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["result"], "1/3")

    def test_solve(self):
        if not available()["sympy"]:
            self.skipTest("sympy 未安装")
        result = run_tool(
            {
                "id": "c1",
                "tool": "sympy",
                "op": "solve",
                "args": {"expr": "x^2 - 1", "symbol": "x"},
            }
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["result"], "[-1, 1]")

    def test_diff(self):
        if not available()["sympy"]:
            self.skipTest("sympy 未安装")
        result = run_tool(
            {
                "id": "c1",
                "tool": "sympy",
                "op": "diff",
                "args": {"expr": "x^3", "symbol": "x"},
            }
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["result"], "3*x**2")

    def test_determinant(self):
        if not available()["sympy"]:
            self.skipTest("sympy 未安装")
        result = run_tool(
            {
                "id": "c1",
                "tool": "sympy",
                "op": "det",
                "args": {"matrix": [["1", "2"], ["3", "4"]]},
            }
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["result"], "-2")

    def test_string_matrix_is_accepted(self):
        if not available()["sympy"]:
            self.skipTest("sympy 未安装")
        result = run_tool(
            {
                "id": "c1",
                "tool": "sympy",
                "op": "det",
                "args": {"matrix": "[[1,2],[3,4]]"},
            }
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["result"], "-2")


class NumpyToolTests(unittest.TestCase):
    def test_det(self):
        if not available()["numpy"]:
            self.skipTest("numpy 未安装")
        result = run_tool(
            {"id": "c1", "tool": "numpy", "op": "det", "args": {"array": [[1, 2], [3, 4]]}}
        )
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["result"], -2.0, places=6)

    def test_eig(self):
        if not available()["numpy"]:
            self.skipTest("numpy 未安装")
        result = run_tool(
            {"id": "c1", "tool": "numpy", "op": "eig", "args": {"array": [[2, 0], [0, 3]]}}
        )
        self.assertTrue(result["ok"])
        self.assertEqual(sorted(result["result"]["values"]), [2.0, 3.0])

    def test_matrix_key_is_accepted(self):
        if not available()["numpy"]:
            self.skipTest("numpy 未安装")
        result = run_tool(
            {"id": "c1", "tool": "numpy", "op": "det", "args": {"matrix": [[1, 2], [3, 4]]}}
        )
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["result"], -2.0, places=6)


class SafetyTests(unittest.TestCase):
    def test_unknown_op_is_rejected(self):
        result = run_tool({"id": "c1", "tool": "sympy", "op": "exec", "args": {"expr": "1+1"}})
        self.assertFalse(result["ok"])
        self.assertIn("不支持", result["error"])

    def test_arbitrary_code_is_rejected(self):
        result = run_tool(
            {
                "id": "c1",
                "tool": "sympy",
                "op": "simplify",
                "args": {"expr": "__import__('os').system('rm -rf /')"},
            }
        )
        self.assertFalse(result["ok"])

    def test_matrix_size_is_limited(self):
        if not available()["sympy"]:
            self.skipTest("sympy 未安装")
        matrix = [[1] * 51 for _ in range(51)]
        result = run_tool(
            {"id": "c1", "tool": "sympy", "op": "det", "args": {"matrix": matrix}}
        )
        self.assertFalse(result["ok"])
        self.assertIn("过大", result["error"])

    def test_run_calls_and_format(self):
        results = run_calls(
            [
                {"id": "c1", "tool": "numpy", "op": "mean", "args": {"array": [1, 2, 3]}},
                {"id": "c2", "tool": "sympy", "op": "nope", "args": {}},
            ]
        )
        self.assertEqual(len(results), 2)
        text = format_results(results)
        self.assertIn("[c1] ok:", text)
        self.assertIn("[c2] error:", text)


class ToolClaimTests(unittest.TestCase):
    def test_tool_id_keeps_source_support(self):
        claims = _normalize_claims(
            [
                {
                    "text": "定积分结果为 1/3",
                    "support": "source",
                    "source_ids": [],
                    "tool_ids": ["c1"],
                    "confidence": 0.9,
                }
            ]
        )
        self.assertEqual(claims[0]["support"], "source")
        self.assertEqual(claims[0]["tool_ids"], ["c1"])

    def test_tool_evidence_is_supported(self):
        claims = _normalize_claims(
            [
                {
                    "text": "定积分结果为 1/3",
                    "support": "source",
                    "source_ids": [],
                    "tool_ids": ["c1"],
                    "confidence": 0.9,
                }
            ]
        )
        merged = _merge_audit(
            claims,
            {
                "claims": [
                    {
                        "index": 0,
                        "verdict": "supported",
                        "source_id": "c1",
                        "evidence": "1/3",
                        "reason": "工具返回值一致",
                    }
                ]
            },
            [],
            [{"id": "c1", "ok": True, "result": "1/3"}],
        )
        self.assertEqual(merged[0]["audit"], "supported")
        self.assertEqual(merged[0]["tool_ids"], ["c1"])
        self.assertEqual(merged[0]["source_ids"], [])

    def test_tool_evidence_must_match(self):
        claims = _normalize_claims(
            [{"text": "定积分结果为 2/3", "support": "inference", "confidence": 0.6}]
        )
        merged = _merge_audit(
            claims,
            {
                "claims": [
                    {
                        "index": 0,
                        "verdict": "supported",
                        "source_id": "c1",
                        "evidence": "2/3",
                        "reason": "看起来一致",
                    }
                ]
            },
            [],
            [{"id": "c1", "ok": True, "result": "1/3"}],
        )
        self.assertEqual(merged[0]["audit"], "uncertain")

    def test_verdicts_key_is_supported(self):
        claims = _normalize_claims(
            [{"text": "定积分结果为 1/3", "support": "inference", "confidence": 0.5}]
        )
        merged = _merge_audit(
            claims,
            {
                "verdicts": [
                    {
                        "index": 0,
                        "verdict": "supported",
                        "source_id": "c1",
                        "evidence": "1/3",
                    }
                ]
            },
            [],
            [{"id": "c1", "ok": True, "result": "1/3"}],
        )
        self.assertEqual(merged[0]["audit"], "supported")
        self.assertIn("c1", merged[0]["tool_ids"])

    def test_tool_evidence_fallback_when_audit_echoes_claims(self):
        claims = _normalize_claims(
            [
                {
                    "text": "x² 在 0 到 1 上的定积分是 1/3。",
                    "support": "source",
                    "source_ids": [],
                    "tool_ids": ["c1"],
                    "confidence": 0.4,
                }
            ]
        )
        # 本地小模型有时会照抄 claims 而不给 verdict
        merged = _merge_audit(
            claims,
            {"claims": [{"index": 0, "support": "unsupported"}]},
            [],
            [{"id": "c1", "ok": True, "result": "1/3"}],
        )
        self.assertEqual(merged[0]["audit"], "supported")
        self.assertEqual(merged[0]["evidence"], "1/3")
        self.assertGreaterEqual(merged[0]["confidence"], 0.9)

    def test_explicit_unsupported_is_not_overridden(self):
        claims = _normalize_claims(
            [
                {
                    "text": "x² 在 0 到 1 上的定积分是 1/3。",
                    "support": "source",
                    "source_ids": [],
                    "tool_ids": ["c1"],
                    "confidence": 0.9,
                }
            ]
        )
        merged = _merge_audit(
            claims,
            {"verdicts": [{"index": 0, "verdict": "unsupported", "reason": "不成立"}]},
            [],
            [{"id": "c1", "ok": True, "result": "1/3"}],
        )
        self.assertEqual(merged[0]["audit"], "unsupported")

    def test_short_numeric_tool_evidence(self):
        claims = _normalize_claims(
            [
                {
                    "text": "矩阵 [[1,2],[3,4]] 的行列式是 -2。",
                    "support": "inference",
                    "tool_ids": ["c1"],
                    "confidence": 0.5,
                }
            ]
        )
        merged = _merge_audit(
            claims,
            {},
            [],
            [{"id": "c1", "ok": True, "result": "-2"}],
        )
        self.assertEqual(merged[0]["audit"], "supported")
        self.assertEqual(merged[0]["evidence"], "-2")

    def test_tool_evidence_drops_unverified_source_ids(self):
        claims = _normalize_claims(
            [
                {
                    "text": "x² 在 0 到 1 上的定积分是 1/3。",
                    "support": "source",
                    "source_ids": ["S1"],
                    "tool_ids": ["c1"],
                    "confidence": 0.8,
                }
            ]
        )
        merged = _merge_audit(
            claims,
            {
                "verdicts": [
                    {
                        "index": 0,
                        "verdict": "supported",
                        "source_id": "c1",
                        "evidence": "1/3",
                    }
                ]
            },
            [{"id": "S1", "text": "定积分是微积分中的一个基本概念。"}],
            [{"id": "c1", "ok": True, "result": "1/3"}],
        )
        self.assertEqual(merged[0]["audit"], "supported")
        self.assertEqual(merged[0]["source_ids"], [])
        self.assertIn("c1", merged[0]["tool_ids"])


if __name__ == "__main__":
    unittest.main()
