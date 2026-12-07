"""会话级自流失（重复提问检测）的回归测试。"""

import unittest
from datetime import datetime

from cs.self_loss import (
    dedupe_source_sentences,
    dedupe_sources,
    dedupe_turns,
    find_duplicate,
    normalize_question,
    overlap_stats,
    question_similarity,
    split_sentences,
    trim_turns_by_ttl,
)

NOW = datetime.fromisoformat("2026-12-07T11:00:00+08:00")


class QuestionNormalizationTests(unittest.TestCase):
    def test_strips_punctuation_and_space(self):
        self.assertEqual(
            normalize_question("  这项研究的主要结果是什么？ "),
            "这项研究的主要结果是什么",
        )

    def test_similarity_exact_and_different(self):
        self.assertEqual(question_similarity("主要结果是什么？", "主要结果是什么"), 1.0)
        self.assertLess(
            question_similarity(
                "这项研究的主要结果是什么？", "水星近日点为什么会异常？"
            ),
            0.3,
        )


class DuplicateDetectionTests(unittest.TestCase):
    def candidates(self):
        return [
            {
                "question": "这项研究的主要结果是什么？",
                "created_at": "2026-12-07T10:00:00+08:00",
            },
            {
                "question": "水星近日点为什么会异常？",
                "created_at": "2026-12-07T10:05:00+08:00",
            },
        ]

    def test_exact_duplicate_hits(self):
        match = find_duplicate(
            "这项研究的主要结果是什么", self.candidates(), now=NOW
        )
        self.assertIsNotNone(match)
        self.assertEqual(match["index"], 0)
        self.assertEqual(match["reason"], "exact")
        self.assertEqual(match["score"], 1.0)

    def test_near_duplicate_hits(self):
        match = find_duplicate(
            "这项研究的主要结果是什么呀？", self.candidates(), now=NOW
        )
        self.assertIsNotNone(match)
        self.assertEqual(match["index"], 0)
        self.assertEqual(match["reason"], "similar")
        self.assertGreaterEqual(match["score"], 0.9)

    def test_short_question_is_ignored(self):
        self.assertIsNone(find_duplicate("结果？", self.candidates(), now=NOW))

    def test_unrelated_question_is_not_matched(self):
        self.assertIsNone(
            find_duplicate("对照组的不良事件有哪些？", self.candidates(), now=NOW)
        )

    def test_expired_candidate_is_ignored(self):
        later = datetime.fromisoformat("2026-12-09T12:00:00+08:00")
        self.assertIsNone(
            find_duplicate(
                "这项研究的主要结果是什么？",
                self.candidates(),
                ttl_seconds=24 * 3600,
                now=later,
            )
        )


class ContextLossTests(unittest.TestCase):
    def test_near_duplicate_sources_are_dropped(self):
        base = (
            "研究纳入120名受试者，干预组60人，对照组60人。"
            "8周后干预组体重平均下降2.1 kg，对照组下降0.3 kg。未报告不良事件。"
        )
        near = base.replace("未报告不良事件", "未报告严重不良事件")
        kept, dropped = dedupe_sources(
            [{"id": "S1", "text": base}, {"id": "S2", "text": near}]
        )
        self.assertEqual([source["id"] for source in kept], ["S1"])
        self.assertEqual([source["id"] for source in dropped], ["S2"])

    def test_unrelated_sources_are_kept(self):
        kept, dropped = dedupe_sources(
            [
                {"text": "研究纳入120名受试者，干预组体重下降。"},
                {"text": "水星近日点异常与广义相对论有关。"},
            ]
        )
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, [])

    def test_dedupe_turns_keeps_latest(self):
        turns = [
            {
                "question": "这项研究的主要结果是什么？",
                "answer": "旧回答",
                "created_at": "2026-12-07T10:00:00+08:00",
            },
            {
                "question": "对照组的不良事件有哪些？",
                "answer": "另一个回答",
                "created_at": "2026-12-07T10:05:00+08:00",
            },
            {
                "question": "这项研究的主要结果是什么",
                "answer": "新回答",
                "created_at": "2026-12-07T10:10:00+08:00",
            },
        ]
        kept, dropped = dedupe_turns(turns)
        self.assertEqual([turn["answer"] for turn in kept], ["另一个回答", "新回答"])
        self.assertEqual([turn["answer"] for turn in dropped], ["旧回答"])

    def test_ttl_trims_old_turns(self):
        now = datetime.fromisoformat("2026-12-07T12:00:00+08:00")
        turns = [
            {
                "question": "这项研究的主要结果是什么？",
                "answer": "旧回答",
                "created_at": "2026-12-06T08:00:00+08:00",
            },
            {
                "question": "对照组的不良事件有哪些？",
                "answer": "新回答",
                "created_at": "2026-12-07T11:30:00+08:00",
            },
        ]
        kept, dropped = trim_turns_by_ttl(turns, ttl_seconds=3600, now=now)
        self.assertEqual([turn["answer"] for turn in kept], ["新回答"])
        self.assertEqual([turn["answer"] for turn in dropped], ["旧回答"])

    def test_split_sentences(self):
        self.assertEqual(
            split_sentences("第一句。第二句！\n第三句？"),
            ["第一句。", "第二句！", "第三句？"],
        )

    def test_sentence_level_dedupe_keeps_novel_part(self):
        sources = [
            {"id": "S1", "text": "干预组体重平均下降2.1 kg。对照组下降0.3 kg。"},
            {"id": "S2", "text": "水星近日点异常支持广义相对论。干预组体重平均下降2.1 kg。"},
        ]
        kept, dropped = dedupe_source_sentences(sources)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, ["干预组体重平均下降2.1 kg。"])
        self.assertEqual(kept[1]["text"], "水星近日点异常支持广义相对论。")

    def test_fully_duplicate_chunk_is_removed(self):
        sources = [
            {"id": "S1", "text": "同一段文字。另一句说明。"},
            {"id": "S2", "text": "同一段文字。另一句说明。"},
        ]
        kept, dropped = dedupe_source_sentences(sources)
        self.assertEqual([source["id"] for source in kept], ["S1"])
        self.assertEqual(len(dropped), 2)

    def test_overlap_stats(self):
        stats = overlap_stats(
            "共同句子。新增句子。",
            ["共同句子。旧内容。"],
        )
        self.assertEqual(stats["duplicate_chars"], len("共同句子。"))
        self.assertEqual(stats["novel_chars"], len("新增句子。"))
        self.assertGreater(stats["overlap_ratio"], 0)


if __name__ == "__main__":
    unittest.main()
