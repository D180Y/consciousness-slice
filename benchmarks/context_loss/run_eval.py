"""上下文去重对照评测：有/无自流失的节省率与内容保真度。

评测方式（确定性，不调用模型）：
对每条论文断言案例，构造两种重复场景：
  A. 整段重复：原文 + 原文副本，验证整段去重；
  B. 部分重复：原文 + （共享部分原句 + 新句），验证按句分拣。
分别计算有/无去重时进入上下文的字符数，并检查：
  - 唯一原句是否全部保留（不重复的部分必须纳入）；
  - 金标证据是否仍可检索（答案一致性的代理指标）。

用法：python benchmarks/context_loss/run_eval.py [--dataset PATH]
输出：results/run_<timestamp>.json + 终端汇总。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cs.llm import (  # noqa: E402
    MAX_CONTEXT_CHARS,
    _normalize_for_match,
    merge_attached_sources,
    select_sources,
    split_sources,
)
from cs.self_loss import (  # noqa: E402
    dedupe_source_sentences,
    dedupe_sources,
    split_sentences,
)

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
DEFAULT_DATASET = PROJECT_ROOT / "benchmarks" / "paper_claims" / "dataset.json"
NEW_SENTENCE = "补充材料：该研究未进行远期随访，长期效果仍需验证。"


def build_context(sources_text: str, dedupe: bool):
    """返回 (选中资料, 统计信息)。dedupe=False 时只做预算选段。"""
    sources = split_sources(sources_text)
    chunk_dropped = []
    sentence_dropped = []
    if dedupe:
        merged = merge_attached_sources(sources)
        chunked, chunk_dropped = dedupe_sources(merged)
        sources, sentence_dropped = dedupe_source_sentences(chunked)
    selected, budget_dropped = select_sources(
        sources, "", budget=MAX_CONTEXT_CHARS
    )
    return selected, {
        "chunks_dropped": len(chunk_dropped),
        "sentences_dropped": len(sentence_dropped),
        "sentence_chars_saved": sum(len(sentence) for sentence in sentence_dropped),
        "budget_dropped": budget_dropped,
    }


def text_of(sources) -> str:
    return "\n".join(source.get("text", "") for source in sources)


def contains(haystack: str, needle: str) -> bool:
    normalized = _normalize_for_match(needle)
    return bool(normalized) and normalized in _normalize_for_match(haystack)


def evaluate_case(case: dict) -> dict:
    original = str(case.get("source_text", "")).strip()
    sentences = split_sentences(original)
    shared = sentences[-1:] if sentences else []
    partial = "\n\n".join(shared + [NEW_SENTENCE])
    scenarios = {
        "full_duplicate": original + "\n\n" + original,
        "partial_duplicate": original + "\n\n" + partial,
    }
    unique_sentences = {_normalize_for_match(s) for s in sentences}
    unique_sentences.discard("")
    evidences = [
        str(claim["evidence"])
        for claim in case.get("gold_claims", [])
        if claim.get("evidence")
    ]

    per_scenario = {}
    for name, inflated in scenarios.items():
        off_sources, _ = build_context(inflated, dedupe=False)
        on_sources, stats = build_context(inflated, dedupe=True)
        off_text = text_of(off_sources)
        on_text = text_of(on_sources)
        off_chars = len(off_text)
        on_chars = len(on_text)
        missing_sentences = [
            sentence
            for sentence in sentences
            if _normalize_for_match(sentence) not in _normalize_for_match(on_text)
        ]
        missing_evidence = [
            evidence for evidence in evidences if not contains(on_text, evidence)
        ]
        per_scenario[name] = {
            "chars_off": off_chars,
            "chars_on": on_chars,
            "saved_chars": off_chars - on_chars,
            "saved_ratio": round((off_chars - on_chars) / off_chars, 3)
            if off_chars
            else 0.0,
            "chunks_dropped": stats["chunks_dropped"],
            "sentences_dropped": stats["sentences_dropped"],
            "missing_unique_sentences": missing_sentences,
            "missing_evidence": missing_evidence,
            "unique_sentence_recall": round(
                (len(sentences) - len(missing_sentences)) / len(sentences), 3
            )
            if sentences
            else 1.0,
            "evidence_recall": round(
                (len(evidences) - len(missing_evidence)) / len(evidences), 3
            )
            if evidences
            else 1.0,
        }
    return {
        "id": case.get("id", ""),
        "question": case.get("question", ""),
        "unique_sentence_count": len(unique_sentences),
        "evidence_count": len(evidences),
        "scenarios": per_scenario,
    }


def summarize(cases: list) -> dict:
    summary = {}
    for name in ("full_duplicate", "partial_duplicate"):
        rows = [case["scenarios"][name] for case in cases]
        summary[name] = {
            "avg_saved_ratio": round(
                sum(row["saved_ratio"] for row in rows) / len(rows), 3
            )
            if rows
            else 0.0,
            "total_saved_chars": sum(row["saved_chars"] for row in rows),
            "sentences_dropped": sum(row["sentences_dropped"] for row in rows),
            "chunks_dropped": sum(row["chunks_dropped"] for row in rows),
            "unique_sentence_recall": round(
                sum(row["unique_sentence_recall"] for row in rows) / len(rows), 3
            )
            if rows
            else 1.0,
            "evidence_recall": round(
                sum(row["evidence_recall"] for row in rows) / len(rows), 3
            )
            if rows
            else 1.0,
            "cases_with_missing_unique": sum(
                1 for row in rows if row["missing_unique_sentences"]
            ),
            "cases_with_missing_evidence": sum(
                1 for row in rows if row["missing_evidence"]
            ),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="上下文去重对照评测")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    cases = dataset["cases"] if isinstance(dataset, dict) else dataset
    evaluated = [evaluate_case(case) for case in cases]
    summary = summarize(evaluated)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": str(Path(args.dataset).resolve()),
        "case_count": len(evaluated),
        "summary": summary,
        "cases": evaluated,
    }
    result_path = RESULTS_DIR / f"run_{timestamp}.json"
    result_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 60)
    print(f"上下文去重对照评测 · {len(evaluated)} 条案例")
    for name, label in (
        ("full_duplicate", "整段重复"),
        ("partial_duplicate", "部分重复"),
    ):
        row = summary[name]
        print(f"\n[{label}]")
        print(f"  平均节省比例 : {row['avg_saved_ratio'] * 100:.1f}%")
        print(f"  节省字符合计 : {row['total_saved_chars']}")
        print(f"  丢弃整段/句子: {row['chunks_dropped']} / {row['sentences_dropped']}")
        print(f"  唯一原句召回 : {row['unique_sentence_recall'] * 100:.1f}%")
        print(f"  金标证据召回 : {row['evidence_recall'] * 100:.1f}%")
        print(f"  丢失案例数   : 原句 {row['cases_with_missing_unique']} / 证据 {row['cases_with_missing_evidence']}")
    print(f"\n结果已写入：{result_path}")


if __name__ == "__main__":
    main()
