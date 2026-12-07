"""论文断言核查评测脚本。

用法：python run_eval.py
  --dataset  默认 benchmarks/paper_claims/dataset.json
  --mode     full（调用模型）或 mock（不调模型，仅跑数据集对齐）

输出：results/run_<timestamp>.json + 终端汇总。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional

# 让脚本可以从项目根目录直接跑
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------- 标签映射 ----------
# gold label -> 系统 claim.support 映射规则
# gold: supported / partial / unsupported
# support: source / inference / unverified
def _map_gold_to_support(gold_label: str) -> str:
    """gold 标签 → 期望的系统 support 值。"""
    return {
        "supported": "source",
        "partial": "inference",
        "unsupported": "unverified",
    }.get(gold_label, "unverified")


def _verdict_from_claim(claim: dict) -> str:
    """把系统 claim 转成一个综合 verdict：supported / partial / unsupported。"""
    support = claim.get("support", "unverified")
    audit = claim.get("audit", "unchecked")
    if audit == "unsupported":
        return "unsupported"
    if audit == "uncertain":
        return "partial"
    if support == "source" and audit in ("supported", "unchecked"):
        return "supported"
    if support == "inference":
        return "partial"
    if support == "unverified":
        return "unsupported"
    # 兜底：有 source_ids 但没 audit → 算 partial
    if claim.get("source_ids"):
        return "partial"
    return "unsupported"


# ---------- 文本相似度 ----------
def _normalize(text: str) -> str:
    import re
    text = (text or "").lower()
    text = re.sub(r"[\s，。！？、；：（）()\[\]【】,.!?:;\-—–''\"<>·]+", "", text)
    return text


def _claim_similarity(a: str, b: str) -> float:
    """两个断言文本的相似度（基于字符 n-gram 重合）。"""
    na, nb = _normalize(a), _normalize(b)
    if not na or not nb:
        return 0.0
    # 简单 Jaccard 字级重合
    sa, sb = set(na), set(nb)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _align_claims(gold_claims: List[dict], sys_claims: List[dict]) -> List[dict]:
    """把 gold_claims 和 sys_claims 对齐（一对一贪心匹配）。

    返回每条 gold 对应的系统 claim verdict；没匹配到的按 "unsupported" 算。
    """
    aligned = []
    used = set()
    for gold in gold_claims:
        best_idx, best_score = -1, 0.0
        for i, sc in enumerate(sys_claims):
            if i in used:
                continue
            score = _claim_similarity(gold["text"], sc.get("text", ""))
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx >= 0 and best_score >= 0.3:  # 相似度阈值
            used.add(best_idx)
            sys_claim = sys_claims[best_idx]
            aligned.append({
                "gold_text": gold["text"],
                "gold_label": gold["label"],
                "gold_evidence": gold.get("evidence"),
                "sys_claim": sys_claim,
                "sys_verdict": _verdict_from_claim(sys_claim),
                "similarity": round(best_score, 3),
            })
        else:
            aligned.append({
                "gold_text": gold["text"],
                "gold_label": gold["label"],
                "gold_evidence": gold.get("evidence"),
                "sys_claim": None,
                "sys_verdict": "unsupported",
                "similarity": 0.0,
            })
    return aligned


# ---------- 证据匹配 ----------
def _evidence_matches(gold_evidence: Optional[str], sys_claims: List[dict]) -> bool:
    """gold 有 evidence 时，系统 claims 里有没有包含这段证据的。"""
    if not gold_evidence:
        return False
    ne = _normalize(gold_evidence)
    if not ne:
        return False
    for claim in sys_claims:
        for sid in claim.get("source_ids") or []:
            pass  # 实际的 source 文本需要在调用侧传入
    return False


def _evidence_hit(gold_evidence: Optional[str], sources_text: str) -> bool:
    """gold evidence 是否能在 sources_text 里找到逐字片段。"""
    if not gold_evidence:
        return True  # gold 没给 evidence 时不计入
    ne = _normalize(gold_evidence)
    ns = _normalize(sources_text)
    if not ne or not ns:
        return False
    return ne in ns


# ---------- Cohen's kappa ----------
def _cohen_kappa(labels_a: List[str], labels_b: List[str]) -> float:
    """两份标签列表的 Cohen's κ。"""
    assert len(labels_a) == len(labels_b), "标签列表长度必须一致"
    n = len(labels_a)
    if n == 0:
        return 0.0
    cats = sorted(set(labels_a) | set(labels_b))
    # 观察一致率
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    # 机会一致率
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    pe = sum((count_a[c] / n) * (count_b[c] / n) for c in cats)
    if 1 - pe == 0:
        return 1.0 if po == 1 else 0.0
    return round((po - pe) / (1 - pe), 3)


# ---------- 评测主流程 ----------
def evaluate_case(case: dict, mode: str, settings=None) -> dict:
    """评测单个 case，返回对齐结果 + 中间数据。"""
    from cs.llm import generate_verified_answer

    question = case["question"]
    sources_text = case["source_text"]
    gold_claims = case["gold_claims"]

    if mode == "mock":
        # 不调模型，让每个 gold 的 support 都猜成它自己（相当于完美但不真实的 baseline）
        fake_claims = []
        for gc in gold_claims:
            fake_claims.append({
                "text": gc["text"],
                "support": _map_gold_to_support(gc["label"]),
                "source_ids": [],
                "evidence": gc.get("evidence"),
                "confidence": 0.8,
                "audit": "unchecked",
                "tool_ids": [],
            })
        sys_result = {"answer": "(mock)", "claims": fake_claims, "meta": {"mock": True}}
    else:
        messages = [{"role": "user", "content": question}]
        sys_result = generate_verified_answer(messages, sources_text, settings=settings)

    aligned = _align_claims(gold_claims, sys_result.get("claims", []))

    # 证据命中率：对 gold 给了 evidence 的条目，看 evidence 是否真的能在 source 里找到
    evidence_hits = []
    for a in aligned:
        if a["gold_evidence"]:
            hit = _evidence_hit(a["gold_evidence"], sources_text)
            evidence_hits.append(hit)

    return {
        "id": case["id"],
        "question": question,
        "sources_chars": len(sources_text),
        "gold_claims_count": len(gold_claims),
        "sys_claims_count": len(sys_result.get("claims", [])),
        "aligned": aligned,
        "evidence_hits": evidence_hits,
        "meta": sys_result.get("meta", {}),
        "sys_answer": sys_result.get("answer", "")[:300],
    }


def compute_metrics(results: List[dict]) -> dict:
    """从所有 case 的对齐结果里算四个核心指标。"""
    all_gold, all_sys = [], []
    false_support_total = 0
    unsupported_total = 0
    unsupported_caught = 0
    evidence_hit_total = 0
    evidence_eval_total = 0

    for res in results:
        for a in res["aligned"]:
            g, s = a["gold_label"], a["sys_verdict"]
            all_gold.append(g)
            all_sys.append(s)

            # 错误支持率：gold=unsupported 但系统说 supported 或 partial
            if g == "unsupported":
                unsupported_total += 1
                if s != "unsupported":
                    false_support_total += 1
                else:
                    unsupported_caught += 1

        # 证据命中率
        for hit in res["evidence_hits"]:
            evidence_eval_total += 1
            if hit:
                evidence_hit_total += 1

    n = len(all_gold)

    return {
        "total_claims": n,
        "total_cases": len(results),
        "false_support_rate": round(false_support_total / unsupported_total, 3) if unsupported_total else 0.0,
        "unsupported_recall": round(unsupported_caught / unsupported_total, 3) if unsupported_total else 0.0,
        "evidence_hit_rate": round(evidence_hit_total / evidence_eval_total, 3) if evidence_eval_total else 1.0,
        "cohen_kappa": _cohen_kappa(all_gold, all_sys),
        # 辅助统计
        "gold_dist": dict(Counter(all_gold)),
        "sys_dist": dict(Counter(all_sys)),
        "false_support_detail": {
            "total_unsupported_gold": unsupported_total,
            "false_support_count": false_support_total,
            "caught_count": unsupported_caught,
        },
        "evidence_detail": {
            "total_gold_with_evidence": evidence_eval_total,
            "hit_count": evidence_hit_total,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="论文断言核查评测")
    parser.add_argument("--dataset", default=str(BENCH_DIR / "dataset.json"))
    parser.add_argument("--mode", choices=["full", "mock"], default="full")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"找不到数据集：{dataset_path}")
        sys.exit(1)

    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    print(f"评测数据集：{len(cases)} 个 case")

    from cs.llm import LLMSettings
    settings = LLMSettings.from_env()

    results = []
    for i, case in enumerate(cases):
        t0 = time.time()
        print(f"[{i+1}/{len(cases)}] {case['id']}...", end=" ", flush=True)
        try:
            res = evaluate_case(case, args.mode, settings=settings)
            elapsed = time.time() - t0
            print(f"{res['sys_claims_count']} claims, {elapsed:.1f}s")
            results.append(res)
        except Exception as e:
            print(f"FAIL: {e}")
            results.append({"id": case["id"], "error": str(e)})

    metrics = compute_metrics([r for r in results if "error" not in r])

    # 保存结果
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out = {
        "timestamp": timestamp,
        "mode": args.mode,
        "model": settings.model,
        "provider": settings.provider,
        "settings": {
            "context_chars": settings.context_chars,
            "max_tokens": settings.max_tokens,
            "math_tools": settings.math_tools,
            "json_mode": settings.json_mode,
        },
        "metrics": metrics,
        "per_case": results,
    }
    out_path = RESULTS_DIR / f"run_{timestamp}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 终端输出
    print("\n" + "=" * 60)
    print(f"  论文断言核查评测  模式={args.mode}  模型={settings.model}")
    print("=" * 60)
    print(f"  评测 case 数      {metrics['total_cases']}")
    print(f"  评测断言总数      {metrics['total_claims']}  (gold: {metrics['gold_dist']})")
    print(f"  系统输出分布      {metrics['sys_dist']}")
    print("-" * 60)
    print(f"  🚨 错误支持率      {metrics['false_support_rate']:.1%}  (gold=unsupported 被说成 supported/partial)")
    print(f"  🎯 无支持召回率    {metrics['unsupported_recall']:.1%}  (gold=unsupported 被系统正确识别)")
    print(f"  📄 证据命中率      {metrics['evidence_hit_rate']:.1%}  (gold evidence 能否在 source 找到)")
    print(f"  📊 Cohen's κ      {metrics['cohen_kappa']}        (与人工标注一致性)")
    print("-" * 60)

    # verdict
    if metrics["false_support_rate"] > 0.05:
        verdict = f"❌ 未过关：错误支持率 {metrics['false_support_rate']:.1%} > 5% 阈值，需先修核查层"
    elif metrics["unsupported_recall"] < 0.7:
        verdict = f"⚠️ 部分过关：无支持召回 {metrics['unsupported_recall']:.1%} < 70%，漏判较多"
    elif metrics["cohen_kappa"] < 0.6:
        verdict = f"⚠️ 部分过关：一致性 κ={metrics['cohen_kappa']} < 0.6，整体判别有偏差"
    else:
        verdict = "✅ 过关：可进入第二层（PDF + 精确引用）"
    print(f"  Verdict: {verdict}")
    print("=" * 60)
    print(f"  详细结果 → {out_path}")


if __name__ == "__main__":
    main()
