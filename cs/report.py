"""生成可复现的阈值校准 HTML 报告。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Sequence

from .dataset import Case, dataset_summary

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
RESEARCH_DIR = DOCS_DIR / "research"
SERVICE_DIR = DOCS_DIR / "services" / "label-audit"
BUSINESS_DIR = DOCS_DIR / "business"
REPORT_DIR = RESEARCH_DIR

CONCEPT_NAMES = {"old": "旧范式", "new": "新范式", "neutral": "中性"}
ROLE_NAMES = {"observation": "观测", "concept": "概念", "method": "方法"}


def _fmt(value, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _svg_curve(grid: list) -> str:
    width, height = 760, 240
    pad_l, pad_r, pad_t, pad_b = 52, 18, 18, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    thetas = [row["theta"] for row in grid]
    x_min, x_max = min(thetas), max(thetas)

    def x(theta: float) -> float:
        return pad_l + (theta - x_min) / (x_max - x_min) * plot_w

    def y(value: float) -> float:
        return pad_t + (1 - value) * plot_h

    series = [
        ("F1", [row["f1"] for row in grid], "#38e1ff"),
        ("Precision", [row["precision"] for row in grid], "#a78bfa"),
        ("Recall", [row["recall"] for row in grid], "#34d399"),
    ]

    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="chart">']
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="none"/>')
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="rgba(120,180,255,0.14)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 3:.1f}" fill="#8397b8" font-size="10" '
            f'text-anchor="end">{tick:.2f}</text>'
        )
    for idx in range(0, len(thetas), 5):
        xx = x(thetas[idx])
        parts.append(
            f'<text x="{xx:.1f}" y="{height - 12}" fill="#8397b8" font-size="9" '
            f'text-anchor="middle">{thetas[idx]:.2f}</text>'
        )
    for series_index, (name, values, color) in enumerate(series):
        points = " ".join(f"{x(theta):.1f},{y(value):.1f}" for theta, value in zip(thetas, values))
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.2" '
            f'stroke-linejoin="round"/>'
        )
        parts.append(
            f'<text x="{width - pad_r - 76}" y="{pad_t + 10 + series_index * 14}" '
            f'fill="{color}" font-size="10">{name}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def build_report(cases: Sequence[Case], result: dict) -> str:
    best = result["best"]
    baseline = result["baseline"]
    comparison = result["comparison"]
    loo = result["loo"]
    paradigm = result["paradigm"]
    summary = dataset_summary(list(cases))
    role_counts = result.get("role_counts", {})
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    per_case_rows = "".join(
        f"<tr><td>{item['title']}</td><td>{item['domain']}</td><td>{item['period']}</td>"
        f"<td class='num'>{item['confusion']['tp']}</td><td class='num'>{item['confusion']['fp']}</td>"
        f"<td class='num'>{item['confusion']['fn']}</td><td class='num'>{item['confusion']['tn']}</td>"
        f"<td class='num'>{item['metrics']['f1']:.3f}</td>"
        f"<td class='num'>{item['paradigm']['score']:.3f}</td>"
        f"<td>{'通过' if item['paradigm']['passed'] else '未通过'}</td></tr>"
        for item in result["per_case"]
    )

    loo_rows = "".join(
        f"<tr><td>{item['title']}</td><td class='num'>{item['theta']:.2f}</td>"
        f"<td class='num'>{item['metrics']['f1']:.3f}</td>"
        f"<td class='num'>{item['metrics']['accuracy']:.3f}</td>"
        f"<td class='num'>{item['confusion']['tp']}</td><td class='num'>{item['confusion']['fp']}</td>"
        f"<td class='num'>{item['confusion']['fn']}</td><td class='num'>{item['confusion']['tn']}</td></tr>"
        for item in loo["cases"]
    )

    variable_rows = "".join(
        f"<tr><td>{case['title']}</td><td>{row['name']}</td>"
        f"<td>{ROLE_NAMES.get(row['role'], row['role'])}</td>"
        f"<td>{'是' if row['anomaly_evidence'] else '否'}</td>"
        f"<td>{CONCEPT_NAMES.get(row['paradigm_concept'], row['paradigm_concept'])}</td>"
        f"<td class='num'>{row['quality']:.3f}</td><td class='num'>{row['background']:.2f}</td>"
        f"<td class='num'>{_fmt(row['contradiction'])}</td>"
        f"<td>{'异常证据' if row['judgement'] == 'anomaly' else ('非异常' if row['judgement'] == 'knowledge' else '不参与')}</td>"
        f"<td>{'实测锚定' if (row.get('anchor') or {}).get('type') == 'measured' else '代理'}</td>"
        f"<td>{row['source']}</td></tr>"
        for case in result["per_case"]
        for row in case["variables"]
    )

    rescued_rows = "".join(
        f"<tr><td>{item['case']}</td><td>{item['name']}</td>"
        f"<td class='num'>{item['quality']:.3f}</td><td class='num'>{item['background']:.2f}</td>"
        f"<td>{_fmt(item['contradiction'])}</td><td>{item['reason']}</td></tr>"
        for item in comparison["rescued_normal_concepts"]
    )

    notes = "".join(f"<li>{note}</li>" for note in result["notes"])

    ablation = result.get("ablation", {})
    method_rows = "".join(
        f"<tr><td>{method['name']}</td><td class='num'>{method['best']['theta']:.2f}</td>"
        f"<td class='num'>{method['best']['precision']:.3f}</td>"
        f"<td class='num'>{method['best']['recall']:.3f}</td>"
        f"<td class='num'>{method['best']['f1']:.3f}</td>"
        f"<td class='num'>{method['best']['confusion']['fp']}</td>"
        f"<td class='num'>{method['best']['confusion']['fn']}</td>"
        f"<td class='num'>{method['loo']['macro_f1']:.3f}</td>"
        f"<td class='num'>{method['loo']['accuracy']:.3f}</td></tr>"
        for method in ablation.get("methods", [])
    )

    anchor_rows = "".join(
        f"<tr><td>{case['title']}</td><td>{row['name']}</td>"
        f"<td>{row['anchor']['quantity']}</td><td class='num'>{row['anchor']['predicted_raw']}</td>"
        f"<td class='num'>{row['anchor']['observed_raw']}</td>"
        f"<td>{row['anchor']['unit']}</td><td class='num'>{row['contradiction']:.3f}</td>"
        f"<td>{row['anchor'].get('reference', '')}</td></tr>"
        for case in summary["cases"]
        for row in case["variables"]
        if row.get("anchor_type") == "measured"
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>意识切片 · 阈值校准实验报告</title>
<style>
  :root {{ --bg:#05080f; --panel:#0d1526; --line:rgba(120,180,255,.16);
    --text:#dbe7ff; --muted:#8397b8; --cyan:#38e1ff; --violet:#a78bfa; --green:#34d399; --amber:#fbbf24; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text);
    font-family:"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; line-height:1.65; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:42px 28px 64px; }}
  h1 {{ font-size:26px; margin:0 0 6px; }}
  h2 {{ font-size:15px; letter-spacing:1px; text-transform:uppercase; color:#b9cdf0;
    margin:34px 0 12px; border-left:3px solid var(--cyan); padding-left:10px; }}
  .sub {{ color:var(--muted); font-size:12.5px; margin-bottom:24px; }}
  .note {{ border:1px solid rgba(251,191,36,.3); background:rgba(251,191,36,.06);
    color:#f3d489; border-radius:10px; padding:10px 14px; font-size:12px; }}
  .cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }}
  .card span {{ display:block; font-size:10px; color:var(--muted); letter-spacing:.6px; }}
  .card strong {{ font-family:"Cascadia Code",Consolas,monospace; font-size:22px; }}
  .card strong.cyan {{ color:var(--cyan); }}
  .card strong.green {{ color:var(--green); }}
  .card strong.amber {{ color:var(--amber); }}
  table {{ width:100%; border-collapse:collapse; font-size:11.5px; margin-top:8px; }}
  th {{ text-align:left; font-size:9.5px; letter-spacing:.6px; color:var(--muted);
    text-transform:uppercase; border-bottom:1px solid var(--line); padding:7px 8px; }}
  td {{ border-bottom:1px dashed rgba(120,180,255,.09); padding:7px 8px; color:#b6c6e2; }}
  td.num {{ font-family:"Cascadia Code",Consolas,monospace; text-align:right; }}
  .chart {{ width:100%; background:var(--panel); border:1px solid var(--line); border-radius:12px; }}
  ul {{ margin:8px 0 0 18px; padding:0; font-size:12px; color:#a9bddd; }}
  li {{ margin:5px 0; }}
  footer {{ margin-top:40px; color:#55688a; font-size:10.5px; border-top:1px solid var(--line); padding-top:14px; }}
  @media (max-width:760px) {{ .cards {{ grid-template-columns:repeat(2,1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <h1>意识切片 · 阈值校准实验报告</h1>
  <div class="sub">数据集：{summary['sample_size']} 个科学史范式革命案例 · {summary.get('variable_count', 0)} 个变量
    （观测 {role_counts.get('observation', 0)} / 概念 {role_counts.get('concept', 0)} / 方法 {role_counts.get('method', 0)}）
    · 异常证据 {role_counts.get('evidence', 0)} · 真实锚定 {summary.get('anchored_variables', 0)} / {summary.get('variable_count', 0)} · 生成时间 {generated}</div>
  <div class="note">本报告用于原型验证：样本量小、评分为初始标注，结论不构成统计显著性证据，也不能外推到全部科学史。</div>

  <h2>核心结果</h2>
  <div class="cards">
    <div class="card"><span>样本量</span><strong>{result['sample_size']}</strong></div>
    <div class="card"><span>异常阈值 c*</span><strong class="cyan">{best['theta']:.2f}</strong></div>
    <div class="card"><span>修复后 F1</span><strong class="green">{best['f1']:.3f}</strong></div>
    <div class="card"><span>旧版基线 F1</span><strong class="amber">{baseline['f1']:.3f}</strong></div>
  </div>
  <table>
    <thead><tr><th>指标</th><th>数值</th><th>指标</th><th>数值</th></tr></thead>
    <tbody>
      <tr><td>Precision</td><td class="num">{best['precision']:.3f}</td>
          <td>Recall</td><td class="num">{best['recall']:.3f}</td></tr>
      <tr><td>Accuracy</td><td class="num">{best['accuracy']:.3f}</td>
          <td>False Positive Rate</td><td class="num">{best['false_positive_rate']:.3f}</td></tr>
      <tr><td>留一宏平均 F1</td><td class="num">{loo['macro_f1']:.3f}</td>
          <td>留一 Accuracy</td><td class="num">{loo['accuracy']:.3f}</td></tr>
      <tr><td>范式三条件通过</td><td class="num">{paradigm['passed']} / {paradigm['total']}</td>
          <td>TP / FP</td>
          <td class="num">{best['confusion']['tp']} / {best['confusion']['fp']}</td></tr>
    </tbody>
  </table>

  <h2>消融对比：质量轴 / 残差轴 / 双轴</h2>
  <table>
    <thead><tr><th>判定方式</th><th>阈值</th><th>Precision</th><th>Recall</th><th>F1</th><th>FP</th><th>FN</th><th>留一 F1</th><th>留一 Acc</th></tr></thead>
    <tbody>{method_rows}</tbody>
  </table>
  <p class="sub">修复后 F1 变化量：{comparison['delta_f1']:+.3f}；当前样本上仅残差轴与双轴结果一致，说明背景门控是保守约束而非主要增益来源。</p>

  <h2>量化锚定：真实测量值</h2>
  <table>
    <thead><tr><th>案例</th><th>变量</th><th>真实量</th><th>范式预测</th><th>实测</th><th>单位</th><th>冲突度</th><th>来源</th></tr></thead>
    <tbody>{anchor_rows or '<tr><td colspan="8">当前数据集没有实测锚定。</td></tr>'}</tbody>
  </table>
  <p class="sub">其余变量仍为历史重建的归一化代理值，不能与实测锚定等同看待。</p>

  <h2>阈值扫描曲线（contradiction）</h2>
  {_svg_curve(result['grid'])}

  <h2>逐案例结果（c* = {best['theta']:.2f}）</h2>
  <table>
    <thead><tr><th>案例</th><th>领域</th><th>时期</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>F1</th><th>范式得分</th><th>三条件</th></tr></thead>
    <tbody>{per_case_rows}</tbody>
  </table>

  <h2>留一验证</h2>
  <table>
    <thead><tr><th>留出案例</th><th>训练阈值</th><th>F1</th><th>Accuracy</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th></tr></thead>
    <tbody>{loo_rows}</tbody>
  </table>

  <h2>变量级判定（v2 标签体系）</h2>
  <table>
    <thead><tr><th>案例</th><th>变量</th><th>角色</th><th>异常证据</th><th>范式概念</th><th>质量 S</th><th>背景</th><th>冲突度</th><th>判定</th><th>锚定</th><th>来源</th></tr></thead>
    <tbody>{variable_rows}</tbody>
  </table>

  <h2>被角色拆分保护的旧范式概念</h2>
  <table>
    <thead><tr><th>案例</th><th>变量</th><th>质量 S</th><th>背景</th><th>冲突度</th><th>原因</th></tr></thead>
    <tbody>{rescued_rows or '<tr><td colspan="6">本次实验没有被救回的误报。</td></tr>'}</tbody>
  </table>

  <h2>限制与开放问题</h2>
  <ul>{notes}</ul>

  <footer>意识切片认知引擎 · 阈值校准实验 · 本报告由程序自动生成，可重新运行复现。</footer>
</div>
</body>
</html>
"""


def write_report(cases: Sequence[Case], result: dict, out_dir: Path = REPORT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "calibration_report.html"
    json_path = out_dir / "calibration_result.json"
    html_path.write_text(build_report(cases, result), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {"generated_at": datetime.now().isoformat(timespec="seconds"), "result": result},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"html": str(html_path), "json": str(json_path)}
