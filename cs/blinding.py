"""独立测试集与双盲重标注协议（v2 标签体系）。

v2 每项标注两个字段：
- evidence: conflict / none —— 该观测是否与旧范式预测冲突；
- concept: old / new / neutral —— 该概念属于旧范式、新范式还是中性工具。

只有 role=observation 的变量参与 evidence 评估；concept 字段对全部变量标注。
盲评表剥离 gold 的 evidence / concept 以及 predicted / observed / scale。

诚实声明：若标注者不是独立人类专家，结果只能验证流程，不能替代人工双盲。
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .dataset import Case, load_dataset
from .layers import VariableExtractor

DEFAULT_TEST_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "science_revolutions_test.json"
)
ANNOTATION_DIR = Path(__file__).resolve().parent.parent / "data" / "annotations"
EVIDENCE_LABELS = ("conflict", "none")
CONCEPT_LABELS = ("old", "new", "neutral")
FIELDS = ("evidence", "concept")

BLIND_FIELDS = (
    "item_id",
    "case",
    "domain",
    "old_paradigm",
    "variable",
    "source",
    "role",
    "R",
    "O",
    "M",
    "C",
    "N",
    "background",
)
CONCEPT_NAMES = {"old": "旧范式", "new": "新范式", "neutral": "中性"}
ROLE_NAMES = {"observation": "观测", "concept": "概念", "method": "方法"}


def load_test_dataset(path: Optional[Path] = None) -> dict:
    return load_dataset(Path(path) if path else DEFAULT_TEST_PATH)


def _item_id(case: Case, index: int) -> str:
    return f"{case.id}-{index + 1}"


def build_blind_items(cases: Sequence[Case]) -> List[dict]:
    items = []
    for case in cases:
        for index, variable in enumerate(case.variables):
            items.append(
                {
                    "item_id": _item_id(case, index),
                    "case": case.title,
                    "domain": case.domain,
                    "old_paradigm": case.old_paradigm,
                    "variable": variable["name"],
                    "source": variable.get("source", ""),
                    "role": variable["role"],
                    "R": variable["R"],
                    "O": variable["O"],
                    "M": variable["M"],
                    "C": variable["C"],
                    "N": variable["N"],
                    "background": variable["background"],
                }
            )
    return items


def gold_fields(cases: Sequence[Case]) -> Dict[str, dict]:
    return {
        _item_id(case, index): {
            "evidence": "conflict" if variable["anomaly_evidence"] else "none",
            "concept": variable["paradigm_concept"],
        }
        for case in cases
        for index, variable in enumerate(case.variables)
    }


def write_blind_sheets(
    cases: Sequence[Case],
    out_dir: Path = ANNOTATION_DIR,
    seeds: Tuple[int, int] = (17, 29),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = build_blind_items(cases)
    key = {
        item["item_id"]: {
            "case_id": item["item_id"].rsplit("-", 1)[0],
            "case": item["case"],
            "variable": item["variable"],
            "role": item["role"],
        }
        for item in items
    }
    (out_dir / "blind_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    paths = {}
    for name, seed in zip(("A", "B"), seeds):
        shuffled = [dict(item) for item in items]
        random.Random(seed).shuffle(shuffled)
        json_path = out_dir / f"blind_sheet_{name}.json"
        json_path.write_text(
            json.dumps({"sheet": name, "items": shuffled}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        csv_path = out_dir / f"blind_sheet_{name}.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(BLIND_FIELDS) + ["evidence_annotation", "concept_annotation"],
            )
            writer.writeheader()
            for item in shuffled:
                writer.writerow(
                    {**item, "evidence_annotation": "", "concept_annotation": ""}
                )
        paths[name] = {"json": str(json_path), "csv": str(csv_path)}
    paths["key"] = str(out_dir / "blind_key.json")
    return paths


def load_annotations(path: Path) -> Tuple[str, Dict[str, dict]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "annotations" not in payload:
        raise ValueError(f"标注文件必须包含 annotations 对象：{path}")
    annotator = str(payload.get("annotator", Path(path).stem))
    labels = payload["annotations"]
    if not isinstance(labels, dict):
        raise ValueError(f"annotations 必须是 item_id → 标注对象：{path}")
    result = {}
    for item_id, value in labels.items():
        if not isinstance(value, dict):
            raise ValueError(f"标注 {item_id} 必须是包含 evidence / concept 的对象")
        evidence = value.get("evidence")
        concept = value.get("concept")
        if evidence not in EVIDENCE_LABELS:
            raise ValueError(f"标注 {item_id} 的 evidence 非法：{evidence}")
        if concept not in CONCEPT_LABELS:
            raise ValueError(f"标注 {item_id} 的 concept 非法：{concept}")
        result[str(item_id)] = {"evidence": evidence, "concept": concept}
    return annotator, result


def cohen_kappa(pairs: Sequence[Tuple[str, str]]) -> float:
    if not pairs:
        return 0.0
    total = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / total
    categories = sorted({label for pair in pairs for label in pair})
    expected = 0.0
    for category in categories:
        p_a = sum(1 for a, _ in pairs if a == category) / total
        p_b = sum(1 for _, b in pairs if b == category) / total
        expected += p_a * p_b
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def adjudicate(
    labels_a: Dict[str, dict],
    labels_b: Dict[str, dict],
    reviewer: Optional[Dict[str, dict]] = None,
) -> List[dict]:
    rows = []
    for item_id in sorted(set(labels_a) | set(labels_b)):
        row = {"item_id": item_id}
        for field in FIELDS:
            a = (labels_a.get(item_id) or {}).get(field)
            b = (labels_b.get(item_id) or {}).get(field)
            if a is None or b is None:
                row.update(
                    {
                        f"{field}_a": a,
                        f"{field}_b": b,
                        f"{field}_agreed": False,
                        f"{field}_label": None,
                        f"{field}_source": "missing",
                    }
                )
                continue
            if a == b:
                label, source, agreed = a, "agreement", True
            elif reviewer and (reviewer.get(item_id) or {}).get(field) in (
                EVIDENCE_LABELS if field == "evidence" else CONCEPT_LABELS
            ):
                label, source, agreed = reviewer[item_id][field], "reviewer", False
            else:
                label, source, agreed = None, "unresolved", False
            row.update(
                {
                    f"{field}_a": a,
                    f"{field}_b": b,
                    f"{field}_agreed": agreed,
                    f"{field}_label": label,
                    f"{field}_source": source,
                }
            )
        rows.append(row)
    return rows


def summarize_agreement(rows: Sequence[dict]) -> dict:
    summary = {"items": len(rows)}
    for field in FIELDS:
        pairs = [
            (row[f"{field}_a"], row[f"{field}_b"])
            for row in rows
            if row[f"{field}_a"] and row[f"{field}_b"]
        ]
        agreements = sum(1 for a, b in pairs if a == b)
        summary[field] = {
            "items": len(pairs),
            "agreements": agreements,
            "agreement_rate": round(agreements / len(pairs), 4) if pairs else 0.0,
            "kappa": round(cohen_kappa(pairs), 4),
            "disagreements": [
                row
                for row in rows
                if row[f"{field}_a"]
                and row[f"{field}_b"]
                and row[f"{field}_a"] != row[f"{field}_b"]
            ],
            "unresolved": [row for row in rows if not row[f"{field}_label"]],
        }
    return summary


def _metrics(confusion: Dict[str, int]) -> Dict[str, float]:
    tp, fp, fn, tn = (
        confusion["tp"],
        confusion["fp"],
        confusion["fn"],
        confusion["tn"],
    )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(1, tp + fp + fn + tn)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def evaluate_frozen(
    cases: Sequence[Case],
    adjudicated: Sequence[dict],
    threshold: float,
) -> dict:
    resolved = {
        row["item_id"]: row["evidence_label"]
        for row in adjudicated
        if row["evidence_label"]
    }
    total = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    per_case = []
    items = []
    for case in cases:
        case_conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        case_items = []
        for index, variable in enumerate(case.variables):
            item_id = _item_id(case, index)
            if variable["role"] != "observation" or item_id not in resolved:
                continue
            contradiction = VariableExtractor.residual_contradiction(
                variable["predicted"], variable["observed"], variable["scale"]
            )
            predicted = "conflict" if contradiction >= threshold else "none"
            gold = resolved[item_id]
            if gold == "conflict":
                key = "tp" if predicted == "conflict" else "fn"
            else:
                key = "fp" if predicted == "conflict" else "tn"
            case_conf[key] += 1
            total[key] += 1
            case_items.append(
                {
                    "item_id": item_id,
                    "variable": variable["name"],
                    "gold": gold,
                    "predicted": predicted,
                    "contradiction": contradiction,
                    "correct": gold == predicted,
                }
            )
        items.extend(case_items)
        per_case.append(
            {
                "id": case.id,
                "title": case.title,
                "confusion": case_conf,
                "metrics": _metrics(case_conf),
                "items": case_items,
            }
        )
    return {
        "threshold": threshold,
        "evaluated": sum(1 for row in adjudicated if row["evidence_label"]),
        "unresolved": sum(1 for row in adjudicated if not row["evidence_label"]),
        "confusion": total,
        "metrics": _metrics(total),
        "per_case": per_case,
        "items": items,
    }


def agreement_with_gold(
    labels: Dict[str, dict], gold: Dict[str, dict], field: str
) -> dict:
    common = [item_id for item_id in labels if item_id in gold]
    correct = sum(
        1 for item_id in common if labels[item_id].get(field) == gold[item_id].get(field)
    )
    return {
        "items": len(common),
        "correct": correct,
        "rate": round(correct / len(common), 4) if common else 0.0,
    }


def build_blind_report(
    test_cases: Sequence[Case],
    agreement: dict,
    evaluation: dict,
    annotators: Sequence[str],
    frozen_from: str,
    gold_comparison: Optional[dict] = None,
) -> str:
    evidence_rows = "".join(
        f"<tr class=\"{'bad' if not row['correct'] else ''}\">"
        f"<td>{row['item_id']}</td><td>{row['variable']}</td>"
        f"<td>{row['gold']}</td><td>{row['predicted']}</td>"
        f"<td class='num'>{row['contradiction']:.2f}</td>"
        f"<td>{'✓' if row['correct'] else '✗'}</td></tr>"
        for row in evaluation["items"]
    )
    disagreement_rows = "".join(
        f"<tr><td>{row['item_id']}</td><td>{field}</td><td>{row[f'{field}_a']}</td>"
        f"<td>{row[f'{field}_b']}</td><td>{row[f'{field}_label'] or '未裁决'}</td></tr>"
        for field in FIELDS
        for row in agreement[field]["disagreements"]
    )
    case_rows = "".join(
        f"<tr><td>{case['title']}</td><td class='num'>{case['confusion']['tp']}</td>"
        f"<td class='num'>{case['confusion']['fp']}</td>"
        f"<td class='num'>{case['confusion']['fn']}</td>"
        f"<td class='num'>{case['confusion']['tn']}</td>"
        f"<td class='num'>{case['metrics']['f1']:.3f}</td></tr>"
        for case in evaluation["per_case"]
    )
    gold_block = ""
    if gold_comparison:
        gold_rows = "".join(
            f"<tr><td>{name}</td><td class='num'>{item['correct']} / {item['items']}</td>"
            f"<td class='num'>{item['rate']:.3f}</td></tr>"
            for name, item in gold_comparison.items()
            if isinstance(item, dict)
        )
        gold_block = f"""
  <h2>与原始 gold 的一致性</h2>
  <table>
    <thead><tr><th>字段 / 来源</th><th>一致</th><th>一致率</th></tr></thead>
    <tbody>{gold_rows}</tbody>
  </table>
  <p class="sub">evidence 与 concept 分开统计；若标注者彼此高度一致但与 gold 不一致，说明 gold 定义仍有问题。</p>
"""
    names = " 与 ".join(annotators)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>意识切片 · 独立测试集双盲重标注报告</title>
<style>
  :root {{ --bg:#05080f; --panel:#0d1526; --line:rgba(120,180,255,.16);
    --text:#dbe7ff; --muted:#8397b8; --cyan:#38e1ff; --green:#34d399; --amber:#fbbf24; --red:#fb7185; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text);
    font-family:"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; line-height:1.65; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:42px 28px 64px; }}
  h1 {{ font-size:26px; margin:0 0 6px; }}
  h2 {{ font-size:15px; letter-spacing:1px; color:#b9cdf0; margin:34px 0 12px;
    border-left:3px solid var(--cyan); padding-left:10px; }}
  .sub {{ color:var(--muted); font-size:12.5px; margin-bottom:20px; }}
  .note {{ border:1px solid rgba(251,191,36,.3); background:rgba(251,191,36,.06);
    color:#f3d489; border-radius:10px; padding:10px 14px; font-size:12px; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:14px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }}
  .card span {{ display:block; font-size:10px; color:var(--muted); }}
  .card strong {{ font-family:"Cascadia Code",Consolas,monospace; font-size:22px; }}
  .card strong.cyan {{ color:var(--cyan); }}
  .card strong.green {{ color:var(--green); }}
  .card strong.amber {{ color:var(--amber); }}
  table {{ width:100%; border-collapse:collapse; font-size:11.5px; margin-top:8px; }}
  th {{ text-align:left; font-size:9.5px; letter-spacing:.6px; color:var(--muted);
    border-bottom:1px solid var(--line); padding:7px 8px; }}
  td {{ border-bottom:1px dashed rgba(120,180,255,.09); padding:7px 8px; color:#b6c6e2; }}
  td.num {{ font-family:"Cascadia Code",Consolas,monospace; text-align:right; }}
  tr.bad td {{ color:var(--red); }}
  footer {{ margin-top:40px; color:#55688a; font-size:10.5px; border-top:1px solid var(--line); padding-top:14px; }}
  @media (max-width:760px) {{ .cards {{ grid-template-columns:repeat(2,1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <h1>独立测试集 · 双盲重标注报告</h1>
  <div class="sub">测试集 {len(test_cases)} 个案例 · 标注者 {names} · 冻结阈值来自 {frozen_from}</div>
  <div class="note">本报告只评估流程与泛化表现。若标注者不是独立人类专家，kappa 与 F1 都不能替代人工双盲结论。</div>

  <h2>标注一致性（v2 双字段）</h2>
  <div class="cards">
    <div class="card"><span>evidence 一致率</span><strong class="cyan">{agreement['evidence']['agreement_rate']:.3f}</strong></div>
    <div class="card"><span>evidence κ</span><strong class="green">{agreement['evidence']['kappa']:.3f}</strong></div>
    <div class="card"><span>concept 一致率</span><strong class="cyan">{agreement['concept']['agreement_rate']:.3f}</strong></div>
    <div class="card"><span>concept κ</span><strong class="green">{agreement['concept']['kappa']:.3f}</strong></div>
  </div>

  <h2>冻结阈值下的 evidence 表现</h2>
  <div class="cards">
    <div class="card"><span>冻结阈值 c*</span><strong class="cyan">{evaluation['threshold']:.2f}</strong></div>
    <div class="card"><span>F1</span><strong class="green">{evaluation['metrics']['f1']:.3f}</strong></div>
    <div class="card"><span>Precision</span><strong>{evaluation['metrics']['precision']:.3f}</strong></div>
    <div class="card"><span>Recall</span><strong>{evaluation['metrics']['recall']:.3f}</strong></div>
  </div>
  <table>
    <thead><tr><th>案例</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>F1</th></tr></thead>
    <tbody>{case_rows}</tbody>
  </table>

  <h2>逐项 evidence 判定</h2>
  <table>
    <thead><tr><th>item</th><th>变量</th><th>裁决</th><th>模型</th><th>冲突度</th><th>正确</th></tr></thead>
    <tbody>{evidence_rows}</tbody>
  </table>

  <h2>标注分歧</h2>
  <table>
    <thead><tr><th>item</th><th>字段</th><th>标注者 A</th><th>标注者 B</th><th>裁决</th></tr></thead>
    <tbody>{disagreement_rows or '<tr><td colspan="5">无分歧。</td></tr>'}</tbody>
  </table>
  {gold_block}

  <footer>意识切片认知引擎 · 独立测试集双盲重标注 v2 · 本报告由程序自动生成，可重新运行复现。</footer>
</div>
</body>
</html>
"""
