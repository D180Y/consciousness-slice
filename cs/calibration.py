"""阈值校准实验：对比"单轴低分即异常"与"双轴冲突度判定"。

旧版把 quality < θ 当作异常，导致以太、燃素、固定大陆说等低可观测的
常态科学概念被误报。新版用 contradiction（观测-范式冲突度）判定异常，
background 只用于把低质量概念区分为"常态概念"而不是"异常"。

诚实声明：样本量为 4 个精选案例，contradiction / background 为初始操作化
标注，结果只能说明流程可复现与修复方向，不构成统计显著性证据。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

from .constants import ANOMALY_THRESHOLD, BACKGROUND_THRESHOLD
from .dataset import Case
from .layers import ProblemDynamics, VariableExtractor

QUALITY_THRESHOLDS = [round(0.30 + 0.01 * i, 2) for i in range(26)]  # 0.30 – 0.55
ANOMALY_THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(14)]  # 0.30 – 0.95

Predicate = Callable[[dict, float], bool]


def case_scores(case: Case) -> List[dict]:
    rows = []
    for variable in case.variables:
        quality = VariableExtractor.score(
            variable["R"], variable["O"], variable["M"], variable["C"], variable["N"]
        )
        eligible = bool(variable.get("eligible"))
        contradiction = (
            VariableExtractor.residual_contradiction(
                variable["predicted"], variable["observed"], variable["scale"]
            )
            if eligible
            else None
        )
        rows.append(
            {
                "name": variable["name"],
                "role": variable["role"],
                "anomaly_evidence": variable["anomaly_evidence"],
                "paradigm_concept": variable["paradigm_concept"],
                "eligible": eligible,
                "label": variable["label"],
                "quality": quality,
                "background": variable["background"],
                "predicted": variable["predicted"],
                "observed": variable["observed"],
                "scale": variable["scale"],
                "contradiction": contradiction,
                "contradiction_source": "residual" if eligible else "not_applicable",
                "source": variable.get("source", ""),
                "anchor_type": (variable.get("anchor") or {}).get("type", "proxy"),
                "anchor": variable.get("anchor"),
            }
        )
    return rows


def _confusion(case: Case, predictor: Predicate, threshold: float) -> Dict[str, int]:
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for row in case_scores(case):
        if not row["eligible"]:
            continue
        predicted_anomaly = predictor(row, threshold)
        if row["label"] == "anomaly":
            counts["tp" if predicted_anomaly else "fn"] += 1
        else:
            counts["fp" if predicted_anomaly else "tn"] += 1
    return counts


def _metrics(conf: Dict[str, int]) -> Dict[str, float]:
    tp, fp, fn, tn = conf["tp"], conf["fp"], conf["fn"], conf["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(1, tp + fp + fn + tn)
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "false_positive_rate": round(false_positive_rate, 4),
    }


def _aggregate(cases: Sequence[Case], threshold: float, predictor: Predicate) -> dict:
    total = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for case in cases:
        conf = _confusion(case, predictor, threshold)
        for key in total:
            total[key] += conf[key]
    return {"theta": threshold, "confusion": total, **_metrics(total)}


def _quality_predictor(row: dict, threshold: float) -> bool:
    return row["quality"] < threshold


def _anomaly_predictor(row: dict, threshold: float) -> bool:
    return row["contradiction"] >= threshold


def _dual_predictor(row: dict, threshold: float) -> bool:
    """双轴：残差判冲突，背景门控排除当前范式的常态概念。"""
    return row["contradiction"] >= threshold and row["background"] < BACKGROUND_THRESHOLD


def _leave_one_out(
    cases: Sequence[Case],
    grid: Sequence[float],
    predictor: Predicate,
    picker: Callable[[List[dict]], dict],
) -> dict:
    items = []
    f1_values = []
    accuracy_values = []
    for index, case in enumerate(cases):
        train = [c for i, c in enumerate(cases) if i != index]
        train_grid = [_aggregate(train, threshold, predictor) for threshold in grid]
        chosen = picker(train_grid)
        conf = _confusion(case, predictor, chosen["theta"])
        metrics = _metrics(conf)
        f1_values.append(metrics["f1"])
        accuracy_values.append(metrics["accuracy"])
        items.append(
            {
                "id": case.id,
                "title": case.title,
                "theta": chosen["theta"],
                "confusion": conf,
                "metrics": metrics,
            }
        )
    return {
        "macro_f1": round(sum(f1_values) / len(f1_values), 4),
        "accuracy": round(sum(accuracy_values) / len(accuracy_values), 4),
        "cases": items,
    }


def _method_result(
    key: str,
    name: str,
    grid: Sequence[float],
    predictor: Predicate,
    picker: Callable[[List[dict]], dict],
    cases: Sequence[Case],
) -> dict:
    """单一判定方法：全样本网格搜索 + 逐案例结果 + 留一验证。"""
    scores = [_aggregate(cases, threshold, predictor) for threshold in grid]
    chosen = picker(list(scores))
    per_case = []
    for case in cases:
        conf = _confusion(case, predictor, chosen["theta"])
        per_case.append(
            {
                "id": case.id,
                "title": case.title,
                "confusion": conf,
                "metrics": _metrics(conf),
            }
        )
    return {
        "key": key,
        "name": name,
        "best": chosen,
        "grid": scores,
        "per_case": per_case,
        "loo": _leave_one_out(list(cases), list(grid), predictor, picker),
        "false_positives": chosen["confusion"]["fp"],
        "false_negatives": chosen["confusion"]["fn"],
    }


def _pick_best_quality(grid: List[dict]) -> dict:
    return sorted(grid, key=lambda row: (-row["f1"], abs(row["theta"] - 0.5), row["theta"]))[0]


def _pick_best_anomaly(grid: List[dict]) -> dict:
    return sorted(
        grid,
        key=lambda row: (-row["f1"], -row["precision"], abs(row["theta"] - ANOMALY_THRESHOLD), row["theta"]),
    )[0]


def _paradigm_result(case: Case) -> dict:
    paradigm = case.candidate_paradigm
    result = ProblemDynamics.evaluate_paradigm(
        paradigm["coverage"], paradigm["extension"], paradigm["testability"]
    )
    return {
        "case": case.id,
        "name": paradigm["name"],
        "score": result["score"],
        "passed": result["passed"],
        "thresholds": result["thresholds"],
        "values": result["values"],
        "source": paradigm.get("source", ""),
    }


def run_calibration(cases: Sequence[Case]) -> dict:
    if not cases:
        raise ValueError("校准至少需要一个案例")

    # 三种判定方式的消融：仅质量轴 / 仅残差轴 / 双轴（残差 + 背景门控）
    ablation = [
        _method_result(
            "quality", "仅质量轴", QUALITY_THRESHOLDS, _quality_predictor, _pick_best_quality, cases
        ),
        _method_result(
            "residual", "仅残差轴", ANOMALY_THRESHOLDS, _anomaly_predictor, _pick_best_anomaly, cases
        ),
        _method_result(
            "dual", "双轴（残差 + 背景门控）", ANOMALY_THRESHOLDS, _dual_predictor, _pick_best_anomaly, cases
        ),
    ]
    quality_grid = ablation[0]["grid"]
    anomaly_grid = ablation[1]["grid"]
    baseline = {
        **ablation[0]["best"],
        "threshold_kind": "quality",
        "description": "旧版：quality < θ 即判为异常",
    }
    best = {
        **ablation[2]["best"],
        "threshold_kind": "contradiction",
        "default_threshold": ANOMALY_THRESHOLD,
    }
    c_star = best["theta"]

    per_case = []
    rescued = []
    for case in cases:
        conf = _confusion(case, _dual_predictor, c_star)
        baseline_conf = _confusion(case, _quality_predictor, baseline["theta"])
        rows = []
        for row in case_scores(case):
            if row["eligible"]:
                predicted = _dual_predictor(row, c_star)
                judgement = "anomaly" if predicted else "knowledge"
            else:
                judgement = "excluded"
            rows.append({**row, "judgement": judgement})
            if (
                row["role"] == "concept"
                and row["paradigm_concept"] == "old"
                and row["quality"] < baseline["theta"]
                and row["background"] >= BACKGROUND_THRESHOLD
            ):
                rescued.append(
                    {
                        "case": case.title,
                        "name": row["name"],
                        "quality": row["quality"],
                        "background": row["background"],
                        "contradiction": row["contradiction"],
                        "reason": "旧范式常态概念；v2 按 role=concept 排除在异常证据评估之外",
                    }
                )
        per_case.append(
            {
                "id": case.id,
                "title": case.title,
                "domain": case.domain,
                "period": case.period,
                "confusion": conf,
                "metrics": _metrics(conf),
                "baseline_confusion": baseline_conf,
                "baseline_metrics": _metrics(baseline_conf),
                "variables": rows,
                "paradigm": _paradigm_result(case),
            }
        )

    loo = ablation[2]["loo"]

    paradigms = [_paradigm_result(case) for case in cases]
    passed = sum(1 for item in paradigms if item["passed"])
    variables = [variable for case in cases for variable in case.variables]
    role_counts = {
        "observation": sum(1 for v in variables if v["role"] == "observation"),
        "concept": sum(1 for v in variables if v["role"] == "concept"),
        "method": sum(1 for v in variables if v["role"] == "method"),
        "evidence": sum(1 for v in variables if v["anomaly_evidence"]),
    }

    return {
        "sample_size": len(cases),
        "role_counts": role_counts,
        "threshold_grid": ANOMALY_THRESHOLDS,
        "grid": anomaly_grid,
        "quality_grid": quality_grid,
        "best": best,
        "baseline": baseline,
        "comparison": {
            "baseline_f1": baseline["f1"],
            "fixed_f1": best["f1"],
            "delta_f1": round(best["f1"] - baseline["f1"], 4),
            "baseline_false_positives": baseline["confusion"]["fp"],
            "fixed_false_positives": best["confusion"]["fp"],
            "false_positive_reduction": baseline["confusion"]["fp"] - best["confusion"]["fp"],
            "rescued_normal_concepts": rescued,
        },
        "ablation": {"background_gate": BACKGROUND_THRESHOLD, "methods": ablation},
        "per_case": per_case,
        "paradigm": {"passed": passed, "total": len(paradigms), "items": paradigms},
        "loo": loo,
        "notes": [
            "v2 标签体系把单一 label 拆为 role（observation / concept / method）、anomaly_evidence（布尔）与 paradigm_concept（old / new / neutral）。",
            f"异常证据评估只在 {role_counts['observation']} 个 observation 变量上进行，其中正类 {role_counts['evidence']} 个；{role_counts['concept']} 个概念与 {role_counts['method']} 个方法变量不参与异常 F1。",
            "concept / method 变量不能再标记为 anomaly_evidence=true，加载器会拒绝这种组合；这消除了“新范式概念被判成异常”的旧混淆。",
            "5 个变量使用真实测量值锚定（紫外灾难、以太漂移零结果、水星近日点、产褥热死亡率、宇宙微波背景），其余观测变量仍是历史重建的归一化代理值。",
            "锚定变量的原始量、单位、归一化方式与来源写在数据文件的 anchor 字段中，并由加载器校验原始残差与归一化残差一致（容差 0.005）。",
            "消融对比：仅质量轴、仅残差轴、双轴（残差 + 背景门控）。当前样本上仅残差轴与双轴结果一致，说明背景门控是保守约束而非主要增益来源。",
            f"样本量为 {len(cases)} 个精选案例、{len(variables)} 个变量，其中 {role_counts['observation']} 个观测变量、{role_counts['evidence']} 个异常证据正类，结果不构成统计显著性证据。",
            "范式三条件阈值仍采用 0.8 / 0.7 / 0.6 的初始猜想，本实验只校准异常阈值。",
        ],
    }
