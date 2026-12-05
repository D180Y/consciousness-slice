import unittest

from cs.llm import (
    LLMError,
    LLMSettings,
    _merge_audit,
    _normalize_claims,
    _parse_json,
    generate_verified_answer,
    split_sources,
)


class SourceTests(unittest.TestCase):
    def test_split_paragraphs(self):
        sources = split_sources("第一段\n\n第二段\n\n第三段")
        self.assertEqual([source["id"] for source in sources], ["S1", "S2", "S3"])
        self.assertEqual(sources[1]["text"], "第二段")

    def test_empty_sources(self):
        self.assertEqual(split_sources("  "), [])

    def test_max_sources(self):
        text = "\n\n".join(f"段落{i}" for i in range(20))
        self.assertEqual(len(split_sources(text, max_sources=5)), 5)


class ParseTests(unittest.TestCase):
    def test_code_fence(self):
        payload = _parse_json('```json\n{"answer": "ok"}\n```')
        self.assertEqual(payload["answer"], "ok")

    def test_invalid_json(self):
        with self.assertRaises(LLMError):
            _parse_json("not json")


class ClaimTests(unittest.TestCase):
    def test_source_without_ids_is_downgraded(self):
        claims = _normalize_claims(
            [{"text": "claim", "support": "source", "source_ids": [], "confidence": 0.9}]
        )
        self.assertEqual(claims[0]["support"], "unverified")

    def test_confidence_clamped(self):
        claims = _normalize_claims(
            [{"text": "claim", "support": "inference", "confidence": 3.0}]
        )
        self.assertEqual(claims[0]["confidence"], 1.0)

    def test_audit_unsupported_downgrades_source(self):
        claims = [
            {
                "text": "claim",
                "support": "source",
                "source_ids": ["S1"],
                "confidence": 0.9,
                "audit": "unchecked",
            }
        ]
        merged = _merge_audit(
            claims, {"claims": [{"index": 0, "verdict": "unsupported", "reason": "无依据"}]}
        )
        self.assertEqual(merged[0]["support"], "unverified")
        self.assertEqual(merged[0]["audit"], "unsupported")
        self.assertLessEqual(merged[0]["confidence"], 0.35)

    def test_audit_uncertain_caps_confidence(self):
        claims = [
            {
                "text": "claim",
                "support": "source",
                "source_ids": ["S1"],
                "confidence": 0.9,
                "audit": "unchecked",
            }
        ]
        merged = _merge_audit(
            claims, {"claims": [{"index": 0, "verdict": "uncertain", "reason": "需推理"}]}
        )
        self.assertEqual(merged[0]["support"], "source")
        self.assertEqual(merged[0]["audit"], "uncertain")
        self.assertLessEqual(merged[0]["confidence"], 0.6)


class MockTests(unittest.TestCase):
    def settings(self, mock=True):
        return LLMSettings(
            api_key="" if mock else "test-key",
            base_url="http://127.0.0.1:9",
            model="deepseek-chat",
            mock=mock,
        )

    def test_mock_with_sources(self):
        result = generate_verified_answer(
            [{"role": "user", "content": "这段资料说明了什么？"}],
            "第一段资料\n\n第二段资料",
            settings=self.settings(),
        )
        self.assertTrue(result["meta"]["mock"])
        self.assertEqual(result["meta"]["sources_count"], 2)
        supports = [claim["support"] for claim in result["claims"]]
        self.assertIn("source", supports)
        self.assertIn("inference", supports)
        self.assertIn("unverified", supports)

    def test_mock_without_sources(self):
        result = generate_verified_answer(
            [{"role": "user", "content": "你好"}], "", settings=self.settings()
        )
        self.assertEqual(result["meta"]["sources_count"], 0)
        self.assertNotIn("source", [claim["support"] for claim in result["claims"]])
        self.assertIn("未验证", "".join(result["open_questions"]) + result["answer"])


if __name__ == "__main__":
    unittest.main()
