"""真实模型 A/B：有/无上下文去重的答案一致性评测。

对每条论文断言案例构造重复上下文，分别在不开启去重（OFF）和开启去重（ON）时
调用同一个模型，比较：
  - 上下文节省比例
  - 断言条数、有来源断言占比
  - 断言一致性（文本匹配率）与支持类型一致率
  - 回答文本相似度

用法：
  python benchmarks/context_loss/run_llm_ab.py --scenario both --limit 10
  python benchmarks/context_loss/run_llm_ab.py --mock --limit 2   # 冒烟测试
输出：results/llm_ab_<timestamp>.json + 终端汇总。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cs.llm import (  # noqa: E402
    LLMError,
    LLMSettings,
    generate_verified_answer,
    merge_attached_sources,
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
_STRIP = re.compile(r"[\s，。！？；：、,.!?;:'\"“”‘’()（）\[\]【】《》<>·\-—–]+")


def _normalize(text: str) -> str:
    return _STRIP.sub("", (text or "").lower())


def _similarity(first: str, second: str) -> float:
    left = _normalize(first)
    right = _normalize(second)
    if not left or not right:
        return 0.0
    left_set = set(left)
    right_set = set(right)
    return len(left_set & right_set) / len(left_set | right_set)


def _answer_similarity(first: str, second: str) -> float:
    left = _normalize(first)
    right = _normalize(second)
    if not left or not right:
        return 0.0
    left_grams = {left[i : i + 2] for i in range(len(left) - 1)} or {left}
    right_grams = {right[i : i + 2] for i in range(len(right) - 1)} or {right}
    return len(left_grams & right_grams) / len(left_grams | right_grams)


def _match_claims(off_claims: list, on_claims: list, threshold: float = 0.55):
    used = set()
    pairs = []
    for on_index, on_claim in enumerate(on_claims):
        best = None
        for off_index, off_claim in enumerate(off_claims):
            if off_index in used:
                continue
            score = _similarity(on_claim.get("text", ""), off_claim.get("text", ""))
            if best is None or score > best[0]:
                best = (score, off_index)
        if best and best[0] >= threshold:
            used.add(best[1])
            pairs.append((best[1], on_index, best[0]))
    return pairs


def prepare_context(inflated: str, dedupe: bool):
    sources = merge_attached_sources(split_sources(inflated))
    if dedupe:
        sources, _ = dedupe_sources(sources)
        sources, _ = dedupe_source_sentences(sources)
    return "\n\n".join(source.get("text", "") for source in sources)


def build_scenarios(case: dict) -> dict:
    original = str(case.get("source_text", "")).strip()
    sentences = split_sentences(original)
    shared = sentences[-1:] if sentences else []
    partial = "\n\n".join(shared + [NEW_SENTENCE])
    return {
        "full_duplicate": original + "\n\n" + original,
        "partial_duplicate": original + "\n\n" + partial,
    }


def run_arm(question: str, sources_text: str, settings, dedupe: bool) -> dict:
    started = time.time()
    result = generate_verified_answer(
        [{"role": "user", "content": question}],
        sources_text,
        settings=settings,
        dedupe_context=dedupe,
    )
    claims = result.get("claims", [])
    return {
        "answer": result.get("answer", ""),
        "claims": claims,
        "meta": result.get("meta", {}),
        "elapsed_seconds": round(time.time() - started, 2),
        "supported_share": round(
            sum(1 for claim in claims if claim.get("support") == "source") / len(claims), 3
        )
        if claims
        else 0.0,
    }


def evaluate_case(case: dict, scenario_names: list, settings) -> list:
    rows = []
    scenarios = build_scenarios(case)
    question = str(case.get("question", ""))
    for name in scenario_names:
        inflated = scenarios[name]
        off_text = prepare_context(inflated, dedupe=False)
        on_text = prepare_context(inflated, dedupe=True)
        row = {
            "id": case.get("id", ""),
            "scenario": name,
            "question": question,
            "chars_off": len(off_text),
            "chars_on": len(on_text),
        }
        row["saved_ratio"] = (
            round((len(off_text) - len(on_text)) / len(off_text), 3)
            if off_text
            else 0.0
        )
        try:
            off = run_arm(question, off_text, settings, dedupe=False)
            on = run_arm(question, on_text, settings, dedupe=True)
        except LLMError as exc:
            row["error"] = str(exc)
            rows.append(row)
            print(f"  [{row['id']}/{name}] 失败：{exc}", flush=True)
            continue

        pairs = _match_claims(off["claims"], on["claims"])
        support_agree = (
            sum(
                1
                for off_index, on_index, _ in pairs
                if off["claims"][off_index].get("support")
                == on["claims"][on_index].get("support")
            )
            / len(pairs)
            if pairs
            else 1.0
        )
        row.update(
            {
                "off": {
                    "claim_count": len(off["claims"]),
                    "supported_share": off["supported_share"],
                    "audit": off["meta"].get("audit"),
                    "answer": off["answer"],
                    "elapsed_seconds": off["elapsed_seconds"],
                },
                "on": {
                    "claim_count": len(on["claims"]),
                    "supported_share": on["supported_share"],
                    "audit": on["meta"].get("audit"),
                    "answer": on["answer"],
                    "context_loss": on["meta"].get("context_loss"),
                    "elapsed_seconds": on["elapsed_seconds"],
                },
                "consistency": {
                    "matched_claims": len(pairs),
                    "claim_consistency": round(
                        len(pairs) / max(len(off["claims"]), len(on["claims"])), 3
                    )
                    if (off["claims"] or on["claims"])
                    else 1.0,
                    "support_agreement": round(support_agree, 3),
                    "answer_similarity": round(
                        _answer_similarity(off["answer"], on["answer"]), 3
                    ),
                },
            }
        )
        print(
            f"  [{row['id']}/{name}] 节省 {row['saved_ratio'] * 100:.1f}% · "
            f"断言一致 {row['consistency']['claim_consistency'] * 100:.1f}% · "
            f"支持一致 {row['consistency']['support_agreement'] * 100:.1f}% · "
            f"答案相似 {row['consistency']['answer_similarity'] * 100:.1f}%",
            flush=True,
        )
        rows.append(row)
    return rows


def summarize(rows: list) -> dict:
    valid = [row for row in rows if "error" not in row]
    if not valid:
        return {"cases": 0, "errors": len(rows)}

    def average(key: str) -> float:
        return round(sum(row[key] for row in valid) / len(valid), 3)

    return {
        "cases": len(valid),
        "errors": len(rows) - len(valid),
        "avg_saved_ratio": average("saved_ratio"),
        "avg_claim_consistency": round(
            sum(row["consistency"]["claim_consistency"] for row in valid) / len(valid), 3
        ),
        "avg_support_agreement": round(
            sum(row["consistency"]["support_agreement"] for row in valid) / len(valid), 3
        ),
        "avg_answer_similarity": round(
            sum(row["consistency"]["answer_similarity"] for row in valid) / len(valid), 3
        ),
        "avg_supported_share_off": round(
            sum(row["off"]["supported_share"] for row in valid) / len(valid), 3
        ),
        "avg_supported_share_on": round(
            sum(row["on"]["supported_share"] for row in valid) / len(valid), 3
        ),
        "avg_claim_count_off": round(
            sum(row["off"]["claim_count"] for row in valid) / len(valid), 2
        ),
        "avg_claim_count_on": round(
            sum(row["on"]["claim_count"] for row in valid) / len(valid), 2
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="真实模型上下文去重 A/B")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--scenario",
        choices=["both", "partial_duplicate", "full_duplicate"],
        default="both",
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    settings = LLMSettings.from_env()
    if args.mock:
        settings = LLMSettings(
            api_key="", base_url="http://127.0.0.1:9", model="mock", mock=True
        )
    print(
        f"模型：{settings.model} · mock={settings.mock} · "
        f"场景={args.scenario} · 上限={args.limit}",
        flush=True,
    )

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    cases = dataset["cases"] if isinstance(dataset, dict) else dataset
    if args.limit > 0:
        cases = cases[: args.limit]
    scenario_names = (
        ["full_duplicate", "partial_duplicate"]
        if args.scenario == "both"
        else [args.scenario]
    )

    rows = []
    started = time.time()
    for index, case in enumerate(cases, start=1):
        print(f"案例 {index}/{len(cases)}：{case.get('id')}", flush=True)
        rows.extend(evaluate_case(case, scenario_names, settings))
    summary = summarize(rows)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": settings.model,
        "mock": settings.mock,
        "scenario": args.scenario,
        "elapsed_seconds": round(time.time() - started, 1),
        "summary": summary,
        "rows": rows,
    }
    result_path = RESULTS_DIR / f"llm_ab_{timestamp}.json"
    result_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print(f"真实模型 A/B 汇总（{summary.get('cases', 0)} 条案例）")
    if summary.get("cases"):
        print(f"  平均节省比例     : {summary['avg_saved_ratio'] * 100:.1f}%")
        print(f"  断言一致率       : {summary['avg_claim_consistency'] * 100:.1f}%")
        print(f"  支持类型一致率   : {summary['avg_support_agreement'] * 100:.1f}%")
        print(f"  回答相似度       : {summary['avg_answer_similarity'] * 100:.1f}%")
        print(
            f"  有来源断言占比   : OFF {summary['avg_supported_share_off'] * 100:.1f}% "
            f"/ ON {summary['avg_supported_share_on'] * 100:.1f}%"
        )
        print(
            f"  平均断言条数     : OFF {summary['avg_claim_count_off']} "
            f"/ ON {summary['avg_claim_count_on']}"
        )
    if summary.get("errors"):
        print(f"  失败案例数       : {summary['errors']}")
    print(f"  总耗时           : {output['elapsed_seconds']} 秒")
    print(f"结果已写入：{result_path}")


if __name__ == "__main__":
    main()
