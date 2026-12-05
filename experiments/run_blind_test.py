"""独立测试集双盲重标注实验。

用法：
    python experiments/run_blind_test.py

首次运行会生成盲评表：
    data/annotations/blind_sheet_A.csv / .json
    data/annotations/blind_sheet_B.csv / .json

把两名标注者填好的结果保存为：
    data/annotations/annotator_A.json  {"annotator": "...", "annotations": {"kepler-1": "anomaly"}}
    data/annotations/annotator_B.json
可选第三人裁决：
    data/annotations/reviewer.json

注意：冻结阈值来自训练集校准，绝不在测试集上重新搜索。
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cs.blinding import (  # noqa: E402
    ANNOTATION_DIR,
    adjudicate,
    agreement_with_gold,
    build_blind_report,
    evaluate_frozen,
    gold_fields,
    load_annotations,
    load_test_dataset,
    summarize_agreement,
    write_blind_sheets,
)
from cs.calibration import run_calibration  # noqa: E402
from cs.dataset import load_dataset  # noqa: E402
from cs.report import REPORT_DIR  # noqa: E402


def main() -> None:
    train = load_dataset()
    test = load_test_dataset()
    train_ids = {case.id for case in train["cases"]}
    test_ids = {case.id for case in test["cases"]}
    overlap = train_ids & test_ids
    if overlap:
        raise SystemExit(f"测试集与训练集案例重叠：{sorted(overlap)}")

    frozen = run_calibration(train["cases"])["best"]
    threshold = frozen["theta"]

    sheet_paths = write_blind_sheets(test["cases"])
    print("盲评表已生成：")
    for name in ("A", "B"):
        print(f"  {name}: {sheet_paths[name]['csv']}")

    ann_a_path = ANNOTATION_DIR / "annotator_A.json"
    ann_b_path = ANNOTATION_DIR / "annotator_B.json"
    if not ann_a_path.exists() or not ann_b_path.exists():
        print("\n尚未找到标注结果，请先完成盲评：")
        print(f"  {ann_a_path}")
        print(f"  {ann_b_path}")
        print("格式：{\"annotator\": \"A\", \"annotations\": {\"kepler-1\": \"anomaly\"}}")
        return

    name_a, labels_a = load_annotations(ann_a_path)
    name_b, labels_b = load_annotations(ann_b_path)
    reviewer = {}
    reviewer_path = ANNOTATION_DIR / "reviewer.json"
    if reviewer_path.exists():
        _, reviewer = load_annotations(reviewer_path)

    adjudicated = adjudicate(labels_a, labels_b, reviewer)
    agreement = summarize_agreement(adjudicated)
    evaluation = evaluate_frozen(test["cases"], adjudicated, threshold)
    gold = gold_fields(test["cases"])
    observation_ids = {
        f"{case.id}-{index + 1}"
        for case in test["cases"]
        for index, variable in enumerate(case.variables)
        if variable["role"] == "observation"
    }
    evidence_gold = {key: value for key, value in gold.items() if key in observation_ids}
    consensus_evidence = {
        row["item_id"]: {"evidence": row["evidence_label"]}
        for row in adjudicated
        if row["evidence_label"]
    }
    consensus_concept = {
        row["item_id"]: {"concept": row["concept_label"]}
        for row in adjudicated
        if row["concept_label"]
    }
    gold_comparison = {
        "evidence · A（仅观测）": agreement_with_gold(
            {k: v for k, v in labels_a.items() if k in observation_ids},
            evidence_gold,
            "evidence",
        ),
        "evidence · B（仅观测）": agreement_with_gold(
            {k: v for k, v in labels_b.items() if k in observation_ids},
            evidence_gold,
            "evidence",
        ),
        "evidence · 共识（仅观测）": agreement_with_gold(
            consensus_evidence, evidence_gold, "evidence"
        ),
        "concept · A（全部）": agreement_with_gold(labels_a, gold, "concept"),
        "concept · B（全部）": agreement_with_gold(labels_b, gold, "concept"),
        "concept · 共识（全部）": agreement_with_gold(consensus_concept, gold, "concept"),
    }

    html = build_blind_report(
        test["cases"],
        agreement,
        evaluation,
        (name_a, name_b),
        f"训练集 c* = {threshold:.2f}",
        gold_comparison,
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_path = REPORT_DIR / "blind_test_report.html"
    json_path = REPORT_DIR / "blind_test_result.json"
    html_path.write_text(html, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "frozen_threshold": threshold,
                "annotators": [name_a, name_b],
                "agreement": agreement,
                "gold_comparison": gold_comparison,
                "evaluation": evaluation,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 64)
    print("独立测试集 · 双盲重标注")
    print(f"测试案例      : {len(test['cases'])} 个 / {sum(len(c.variables) for c in test['cases'])} 个变量")
    print(f"标注者        : {name_a} / {name_b}")
    print(f"evidence 一致率: {agreement['evidence']['agreement_rate']:.4f}")
    print(f"evidence kappa : {agreement['evidence']['kappa']:.4f}")
    print(f"concept 一致率 : {agreement['concept']['agreement_rate']:.4f}")
    print(f"concept kappa  : {agreement['concept']['kappa']:.4f}")
    print(f"evidence 分歧  : {len(agreement['evidence']['disagreements'])} / {len(agreement['evidence']['unresolved'])}（分歧/未裁决）")
    print(f"concept 分歧   : {len(agreement['concept']['disagreements'])} / {len(agreement['concept']['unresolved'])}（分歧/未裁决）")
    print(f"共识 vs gold   : evidence {gold_comparison['evidence · 共识（仅观测）']['rate']:.4f}（仅观测） / concept {gold_comparison['concept · 共识（全部）']['rate']:.4f}（全部）")
    print(f"冻结阈值 c*    : {threshold:.2f}（来自训练集）")
    print(f"evidence F1    : {evaluation['metrics']['f1']:.4f}")
    print(f"Precision      : {evaluation['metrics']['precision']:.4f}")
    print(f"Recall         : {evaluation['metrics']['recall']:.4f}")
    print(f"混淆矩阵      : {evaluation['confusion']}")
    print(f"HTML 报告     : {html_path}")
    print(f"JSON 结果     : {json_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
