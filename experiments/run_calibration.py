"""重新运行真实科学史阈值校准实验并生成报告。

用法：
    python experiments/run_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cs.calibration import run_calibration  # noqa: E402
from cs.dataset import load_dataset  # noqa: E402
from cs.report import write_report  # noqa: E402


def main() -> None:
    data = load_dataset()
    result = run_calibration(data["cases"])
    paths = write_report(data["cases"], result)
    best = result["best"]
    comparison = result["comparison"]
    anchored = sum(
        1
        for case in data["cases"]
        for variable in case.variables
        if (variable.get("anchor") or {}).get("type") == "measured"
    )
    total = sum(len(case.variables) for case in data["cases"])
    print("=" * 64)
    print("意识切片 · 双轴异常判定校准实验")
    print(f"样本量      : {result['sample_size']} 个科学史案例 / {total} 个变量")
    print(f"真实锚定    : {anchored} 个变量（其余为代理值）")
    print(f"异常阈值 c* : {best['theta']:.2f}")
    print(f"双轴 F1     : {best['f1']:.4f}")
    print(f"Precision   : {best['precision']:.4f}")
    print(f"Recall      : {best['recall']:.4f}")
    for method in result["ablation"]["methods"]:
        print(
            f"  - {method['name']:<16} F1={method['best']['f1']:.3f} "
            f"LOO F1={method['loo']['macro_f1']:.3f} FP={method['best']['confusion']['fp']}"
        )
    print(f"FP 减少     : {comparison['false_positive_reduction']}")
    print(f"救回常态概念: {', '.join(item['name'] for item in comparison['rescued_normal_concepts']) or '无'}")
    print(f"留一宏平均 F1: {result['loo']['macro_f1']:.4f}")
    print(f"范式三条件   : {result['paradigm']['passed']} / {result['paradigm']['total']} 通过")
    print(f"HTML 报告   : {paths['html']}")
    print(f"JSON 结果   : {paths['json']}")
    print("=" * 64)


if __name__ == "__main__":
    main()
