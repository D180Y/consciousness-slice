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

    def test_audit_supported_without_evidence_is_downgraded(self):
        claims = [
            {
                "text": "干预组体重下降 2.1 kg",
                "support": "source",
                "source_ids": ["S1"],
                "confidence": 0.9,
                "audit": "unchecked",
            }
        ]
        merged = _merge_audit(
            claims,
            {"claims": [{"index": 0, "verdict": "supported", "reason": "看起来支持"}]},
            [{"id": "S1", "text": "8 周后干预组体重平均下降 2.1 kg。"}],
        )
        self.assertEqual(merged[0]["audit"], "uncertain")
        self.assertLessEqual(merged[0]["confidence"], 0.6)

    def test_audit_supported_with_verbatim_evidence(self):
        claims = [
            {
                "text": "干预组体重下降 2.1 kg",
                "support": "inference",
                "source_ids": [],
                "confidence": 0.7,
                "audit": "unchecked",
            }
        ]
        merged = _merge_audit(
            claims,
            {
                "claims": [
                    {
                        "index": 0,
                        "verdict": "supported",
                        "source_id": "S1",
                        "evidence": "干预组体重平均下降 2.1 kg",
                        "reason": "原文一致",
                    }
                ]
            },
            [{"id": "S1", "text": "8 周后干预组体重平均下降 2.1 kg。"}],
        )
        self.assertEqual(merged[0]["audit"], "supported")
        self.assertEqual(merged[0]["support"], "source")
        self.assertIn("S1", merged[0]["source_ids"])
        self.assertTrue(merged[0]["evidence"])

    def test_heading_claims_are_filtered(self):
        claims = _normalize_claims(
            [
                {"text": "1. 核心定义与底层逻辑："},
                {"text": "2. 核心架构与层级权责："},
                {"text": "干预组体重平均下降 2.1 kg。"},
            ]
        )
        self.assertEqual(len(claims), 1)
        self.assertIn("2.1 kg", claims[0]["text"])

    def test_unrelated_sources_are_refused(self):
        result = generate_verified_answer(
            [{"role": "user", "content": "水星近日点异常是多少？"}],
            "实验组显著优于对照组，样本量较小。",
            settings=LLMSettings(
                api_key="", base_url="http://127.0.0.1:9", model="mock", mock=True
            ),
        )
        self.assertTrue(result["meta"].get("mismatch"))
        self.assertEqual(result["claims"], [])
        self.assertIn("没有明显关联", result["answer"])

    def test_short_sources_raise_warning(self):
        result = generate_verified_answer(
            [{"role": "user", "content": "实验组和对照组的结果如何？"}],
            "实验组优于对照组。",
            settings=LLMSettings(
                api_key="", base_url="http://127.0.0.1:9", model="mock", mock=True
            ),
        )
        self.assertIn("source_warning", result["meta"])
        self.assertTrue(result["meta"]["source_warning"])
        self.assertFalse(result["meta"].get("mismatch"))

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

    def test_mock_with_attached_document_pages(self):
        result = generate_verified_answer(
            [{"role": "user", "content": "论文里的实验结果是什么？"}],
            "",
            settings=self.settings(),
            attached_sources=[
                {
                    "text": "论文实验结果：干预组体重平均下降 2.1 kg。",
                    "page": 3,
                    "document": "paper.pdf",
                },
                {
                    "text": "对照组体重平均下降 0.3 kg。",
                    "page": 4,
                    "document": "paper.pdf",
                },
            ],
        )
        self.assertEqual(result["meta"]["sources_count"], 2)
        self.assertEqual(result["meta"]["source_index"][0]["page"], 3)
        self.assertEqual(result["meta"]["source_index"][0]["document"], "paper.pdf")
        self.assertTrue(result["claims"][0]["source_ids"])

    def test_near_duplicate_sources_are_deduped(self):
        base = (
            "研究纳入120名受试者，干预组60人，对照组60人。"
            "8周后干预组体重平均下降2.1 kg，对照组下降0.3 kg。未报告不良事件。"
        )
        result = generate_verified_answer(
            [{"role": "user", "content": "这项研究的主要结果是什么？"}],
            base + "\n\n" + base.replace("未报告不良事件", "未报告严重不良事件"),
            settings=self.settings(),
        )
        self.assertEqual(result["meta"]["sources_deduped"], 1)
        self.assertEqual(result["meta"]["sources_count"], 1)
        self.assertGreater(result["meta"]["context_loss"]["saved_chars"], 0)

    def test_sentence_level_dedupe_reports_savings(self):
        result = generate_verified_answer(
            [{"role": "user", "content": "干预组体重有什么变化？"}],
            "干预组体重平均下降2.1 kg。对照组下降0.3 kg。\n\n"
            "水星近日点异常支持广义相对论。干预组体重平均下降2.1 kg。",
            settings=self.settings(),
        )
        loss = result["meta"]["context_loss"]
        self.assertEqual(loss["sentence_deduped"], 1)
        self.assertGreater(loss["saved_chars"], 0)
        self.assertEqual(result["meta"]["sources_count"], 2)

    def test_dedupe_context_can_be_disabled(self):
        text = (
            "研究纳入120名受试者。干预组体重平均下降2.1 kg。\n\n"
            "研究纳入120名受试者。干预组体重平均下降2.1 kg。"
        )
        result = generate_verified_answer(
            [{"role": "user", "content": "干预组体重有什么变化？"}],
            text,
            settings=self.settings(),
            dedupe_context=False,
        )
        self.assertEqual(result["meta"]["sources_deduped"], 0)
        self.assertEqual(result["meta"]["context_loss"]["saved_chars"], 0)
        self.assertEqual(result["meta"]["sources_count"], 2)


if __name__ == "__main__":
    unittest.main()
