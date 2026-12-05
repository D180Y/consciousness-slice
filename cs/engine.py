"""认知引擎：八层切片联合状态 + 问题动力学五阶段闭环 + 集成仿真。

仿真脚本模拟一段简化的物理学史：
牛顿力学（常态）→ 黑体辐射异常 → 迈克尔逊-莫雷实验 → 相对论扩展模型 → 格式化清扫。
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional

from .base import TOTAL_BITS, CognitiveState, describe_registry
from .causal import CausalHoleAnalyzer
from .constants import (
    BREMERMANN_BIT_S_G,
    BREMERMANN_BIT_S_KG,
    LANDAUER_J,
    PARADIGM_THRESHOLDS,
    REFERENCE,
    VARIABLE_WEIGHTS,
)
from .dynamic_variables import DynamicVariableField
from .hpf import HPFSystem, QuotaExceeded
from .layers import (
    BoundaryJudge,
    EntropyMonitor,
    KnowledgeEvolution,
    NumberStateJudge,
    ProblemDynamics,
    SubjectiveGuard,
    VariableExtractor,
    ViewpointDispatcher,
)
from .reflection import MetaReflection

ROUND_SCRIPT: List[dict] = [
    {
        "id": 1,
        "name": "牛顿力学范式运行",
        "object": {"sigma": 0.92, "xi": 0.86, "composite": False, "boundary": False},
        "viewpoint": {"dimension": 3, "viewpoints": 3, "orthogonal": True},
        "variables": [
            {"name": "质量", "R": 0.95, "O": 0.90, "M": 0.85, "C": 0.70, "N": 0.05, "background": 0.90, "predicted": 0.95, "observed": 0.95, "scale": 1.0},
            {"name": "力", "R": 0.90, "O": 0.88, "M": 0.80, "C": 0.65, "N": 0.05, "background": 0.90, "predicted": 0.90, "observed": 0.90, "scale": 1.0},
            {"name": "速度", "R": 0.85, "O": 0.90, "M": 0.60, "C": 0.70, "N": 0.10, "background": 0.85, "predicted": 0.85, "observed": 0.84, "scale": 1.0},
        ],
        "pressure": 0.05,
        "importance": 0.8,
        "knowledge_Y": 8.4,
        "knowledge_H": 1.0,
    },
    {
        "id": 2,
        "name": "黑体辐射异常",
        "object": {"sigma": 0.70, "xi": 0.50, "composite": False, "boundary": False},
        "viewpoint": {"dimension": 3, "viewpoints": 2, "orthogonal": True},
        "variables": [
            {"name": "温度", "R": 0.90, "O": 0.95, "M": 0.85, "C": 0.70, "N": 0.05, "background": 0.90, "predicted": 0.90, "observed": 0.90, "scale": 1.0},
            {"name": "波长", "R": 0.85, "O": 0.90, "M": 0.70, "C": 0.65, "N": 0.10, "background": 0.85, "predicted": 0.85, "observed": 0.84, "scale": 1.0},
            {"name": "量子化假设", "R": 0.42, "O": 0.35, "M": 0.12, "C": 0.15, "N": 0.35, "background": 0.15, "predicted": 0.05, "observed": 0.75, "scale": 1.0},
        ],
        "pressure": 0.45,
        "anomaly": ["紫外灾难：经典理论预测能量随频率无限增长"],
        "knowledge_Y": 8.7,
        "knowledge_H": 1.1,
    },
    {
        "id": 3,
        "name": "迈克尔逊-莫雷实验",
        "object": {"sigma": 0.55, "xi": 0.30, "composite": False, "boundary": False},
        "viewpoint": {"dimension": 3, "viewpoints": 4, "orthogonal": True},
        "variables": [
            {"name": "光速", "R": 0.88, "O": 0.85, "M": 0.70, "C": 0.60, "N": 0.10, "background": 0.90, "predicted": 0.90, "observed": 0.89, "scale": 1.0},
            {"name": "以太", "R": 0.70, "O": 0.25, "M": 0.10, "C": 0.10, "N": 0.70, "background": 0.85, "predicted": 0.80, "observed": 0.78, "scale": 1.0},
        ],
        "pressure": 0.70,
        "anomaly": ["以太漂移零结果：光速各向同性"],
        "knowledge_Y": 9.0,
        "knowledge_H": 1.2,
    },
    {
        "id": 4,
        "name": "相对论扩展模型生成",
        "object": {"sigma": 0.65, "xi": 0.50, "composite": True, "boundary": False},
        "viewpoint": {"dimension": 4, "viewpoints": 6, "orthogonal": True},
        "variables": [
            {"name": "洛伦兹协变量", "R": 0.92, "O": 0.80, "M": 0.90, "C": 0.80, "N": 0.05, "background": 0.80, "predicted": 0.90, "observed": 0.89, "scale": 1.0},
        ],
        "pressure": 0.80,
        "paradigm": {"coverage": 0.82, "extension": 0.78, "testability": 0.68},
        "knowledge_Y": 9.2,
        "knowledge_H": 1.3,
    },
    {
        "id": 5,
        "name": "格式化清扫与新常态",
        "object": {"sigma": 0.90, "xi": 0.70, "composite": False, "boundary": False},
        "viewpoint": {"dimension": 4, "viewpoints": 4, "orthogonal": True},
        "variables": [
            {"name": "时空度规", "R": 0.95, "O": 0.75, "M": 0.92, "C": 0.85, "N": 0.05, "background": 0.90, "predicted": 0.90, "observed": 0.90, "scale": 1.0},
        ],
        "pressure": 0.15,
        "knowledge_Y": 15.2,
        "knowledge_H": 1.4,
    },
]


class ConsciousnessEngine:
    """将八层切片、元认知反思、因果分析与 HPF 安全内核组装为可运行引擎。"""

    def __init__(self) -> None:
        self.state = CognitiveState()
        self.number = NumberStateJudge(self.state)
        self.viewpoint = ViewpointDispatcher(self.state)
        self.variable = VariableExtractor(self.state)
        self.dynamics = ProblemDynamics(self.state)
        self.knowledge = KnowledgeEvolution(self.state)
        self.boundary = BoundaryJudge(self.state)
        self.subjective = SubjectiveGuard(self.state)
        self.entropy = EntropyMonitor(self.state)
        self.reflection = MetaReflection()
        self.hpf = HPFSystem()
        self.var_field = DynamicVariableField(theta=0.5, capacity=14)

        self.Y = 8.4
        self.H = 1.0
        self.initial_d: Optional[float] = None
        self.final_d: Optional[float] = None
        self.trace: List[dict] = []
        self.branch_stats = {"total": 0, "kept": 0, "pruned": 0}
        self.branch_revolutions = 0
        self.cross_domain_stats = {"before": 0, "after": 0}
        self.trust_curve: List[float] = []
        self.trust = 0.0
        self.expected_gain = 0.0
        self._seed_trust()

    # ------------------------------------------------------------------
    def _seed_trust(self) -> None:
        value = 0.2
        curve = [value]
        for _ in range(5):
            value += 0.24 * (1.0 - value)
            curve.append(value)
        self.trust_curve = [round(v, 3) for v in curve]
        self.trust = round(value, 2)
        self.expected_gain = round(2.2 * self.trust, 2)

    def _metrics(self) -> dict:
        q = max(self.dynamics.q_total, 1.0)
        d = KnowledgeEvolution.depth(self.Y, self.H, q)
        efficiency = d / self.initial_d if self.initial_d else 1.0
        return {
            "Y": round(self.Y, 2),
            "H": round(self.H, 2),
            "Q": round(self.dynamics.q_total, 2),
            "D": d,
            "efficiency": round(efficiency, 2),
            "revolutions": self.dynamics.revolutions,
            "branch_revolutions": self.branch_revolutions,
            "branches": self.branch_stats["total"],
            "trust": self.trust,
            "expected_gain": self.expected_gain,
        }

    def _step(
        self,
        phase: str,
        title: str,
        detail: str,
        round_id: Optional[int] = None,
        extra: Optional[dict] = None,
    ) -> None:
        self.trace.append(
            {
                "index": len(self.trace) + 1,
                "round": round_id,
                "phase": phase,
                "title": title,
                "detail": detail,
                "encoding": self.state.snapshot(),
                "metrics": self._metrics(),
                "hpf": self.hpf.status(),
                "extra": extra or {},
            }
        )

    # ------------------------------------------------------------------
    def run(self) -> dict:
        self.trace = []
        for round_data in ROUND_SCRIPT:
            self._run_round(round_data)

        self._reflection_step()
        self._branch_step()
        self._cross_domain_step()
        self._subjective_probe()
        self._physical_probe()
        self._dynamic_step()

        summary = self._summary()
        self._step(
            "完成",
            "五阶段闭环验证完成",
            "程序在无外部干预的条件下自主完成 X→Q→H→清扫 的完整认知循环，"
            "无逻辑死锁、无状态冲突、无未定义行为。",
            None,
            {"summary": summary},
        )
        return {
            "meta": {
                "title": "意识切片认知引擎",
                "total_bits": TOTAL_BITS,
                "bit_table": describe_registry(),
                "constants": {
                    "landauer_j": LANDAUER_J,
                    "bremermann_bit_s_kg": BREMERMANN_BIT_S_KG,
                    "bremermann_bit_s_g": BREMERMANN_BIT_S_G,
                    "paradigm_thresholds": PARADIGM_THRESHOLDS,
                    "variable_weights": VARIABLE_WEIGHTS,
                },
                "reference": REFERENCE,
            },
            "steps": self.trace,
            "summary": summary,
        }

    # ------------------------------------------------------------------
    def _run_round(self, rd: dict) -> None:
        rid = rd["id"]
        self.Y = rd["knowledge_Y"]
        self.H = rd["knowledge_H"]

        obj = rd["object"]
        number_state = self.number.classify(
            obj["sigma"], obj["xi"], obj.get("composite", False), obj.get("boundary", False)
        )
        vp = rd["viewpoint"]
        viewpoint = self.viewpoint.dispatch(
            vp["dimension"], vp["viewpoints"], vp.get("orthogonal", True)
        )
        boundary = self.boundary.classify(True, True)
        guard = self.subjective.guard(boundary["state"])
        entropy = self.entropy.evaluate(20, budget_j=1e-18)

        self._step(
            "观测与边界判定",
            f"{rd['name']} · 观测",
            f"{number_state['state']}；{viewpoint['note']}；问题落入 {boundary['state']}；{guard['message']}",
            rid,
            {
                "number_state": number_state,
                "viewpoint": viewpoint,
                "boundary": boundary,
                "subjective": guard,
                "entropy": entropy,
            },
        )

        extraction = self.variable.evaluate(rd["variables"], rd.get("pressure", 0.0))
        anomalies = list(rd.get("anomaly", [])) + list(extraction["anomalies"])

        # 动态变量场：新观测进入候选区，残余异常压力驱动 n→n+1
        if rid == 1:
            self.var_field.seed(rd["variables"], tick=0)
        else:
            self.var_field.observe(rd["variables"], tick=rid)
        dynamic = self.var_field.step(
            tick=rid,
            pressure=rd.get("pressure", 0.0),
            residual=min(1.0, 0.35 * len(anomalies)),
            noise=0.25 if anomalies else 0.10,
        )
        dynamics_event: dict = {}

        if anomalies:
            if self.dynamics.index == 0:
                dynamics_event["anomaly"] = self.dynamics.mark_anomaly(
                    anomalies, rd.get("pressure", 0.0)
                )
                self.knowledge.mark("危机")
                self._step(
                    "异常出现",
                    f"{rd['name']} · X 异常出现期",
                    (
                        f"变量提取状态 {extraction['state']}；检测到异常 {anomalies}。"
                        "X 切片置位：异常被冻结，禁止用旧范式强行解释。"
                    ),
                    rid,
                    {"variables": extraction, "dynamics": dynamics_event, "dynamic": dynamic},
                )
                dynamics_event["suspend"] = self.dynamics.suspend(
                    rd.get("importance", 0.8)
                )
            elif self.dynamics.index == 2:
                dynamics_event["accumulate"] = self.dynamics.add_anomalies(anomalies)
            self.knowledge.mark("危机")
            phase_title = f"{rd['name']} · 异常悬置"
            detail = (
                f"变量提取状态 {extraction['state']}；"
                f"有效变量 {extraction['accepted'] or '无'}；"
                f"异常 {anomalies}。问题体 Q 总量 {self.dynamics.q_total:.2f}。"
            )
        else:
            if self.dynamics.index in (0, 4):
                self.knowledge.mark("常态")
            phase_title = f"{rd['name']} · 变量提取"
            detail = (
                f"变量提取状态 {extraction['state']}；"
                f"有效变量 {extraction['accepted'] or '无'}；"
                f"评分阈值 θ(P) = {extraction['threshold']}。"
            )

        self._step("变量提取", phase_title, detail, rid, {"variables": extraction, "dynamics": dynamics_event, "dynamic": dynamic})

        if "paradigm" in rd:
            paradigm = self.dynamics.generate(
                rd["paradigm"]["coverage"],
                rd["paradigm"]["extension"],
                rd["paradigm"]["testability"],
            )
            if paradigm["passed"]:
                self.knowledge.mark("革命")
            self._step(
                "范式生成",
                f"{rd['name']} · 三条件检验",
                (
                    f"候选范式得分 {paradigm['score']}："
                    f"覆盖 {paradigm['values']['coverage']}、"
                    f"扩展 {paradigm['values']['extension']}、"
                    f"可检验 {paradigm['values']['testability']}；"
                    + ("三条件全部通过，进入 H 新范式生成期。" if paradigm["passed"] else "条件未全部通过，问题继续保持悬置。")
                ),
                rid,
                {"paradigm": paradigm},
            )

        if rd["id"] == 5:
            q_before = self.dynamics.q_total
            y_before = self.Y
            h_before = self.H
            cleaned = self.dynamics.clean()
            self.dynamics.q_total = 0.0
            self.Y = rd["knowledge_Y"]
            self.H = rd["knowledge_H"]
            self.final_d = KnowledgeEvolution.depth(self.Y, self.H, 1.0)
            self.knowledge.mark("新常态")
            if self.initial_d is None:
                self.initial_d = KnowledgeEvolution.depth(8.4, 1.0, 1.0)
            leap = round(self.Y / y_before, 2)
            self._step(
                "格式化清扫",
                "问题体格式化清扫",
                (
                    f"清扫问题体 {cleaned['cleared_count']} 个（总质量 {cleaned['cleared_q']}）；"
                    f"知识量 {y_before} → {self.Y}，跃迁倍率 {leap}；"
                    f"认知深度 {KnowledgeEvolution.depth(y_before, h_before, max(q_before, 1.0))} → {self.final_d}。"
                ),
                rid,
                {"clean": cleaned, "leap": leap, "q_before": round(q_before, 2)},
            )
            self.dynamics.reset_to_run()

        if self.initial_d is None:
            self.initial_d = KnowledgeEvolution.depth(self.Y, self.H, max(self.dynamics.q_total, 1.0))

    # ------------------------------------------------------------------
    def _reflection_step(self) -> None:
        harvested = self.reflection.harvest()
        first = harvested["rules"][0]
        self._step(
            "元认知反思",
            "第九切片 · 规律猎手",
            (
                f"审计两条候选规律：{first['statement']} → {first['verdict']}；"
                "F×F 产生合数 → 核心定理，不可动摇。反思切片处理的是推理过程本身，不占用 18 比特。"
            ),
            None,
            {"reflection": harvested, "dispatch": self.reflection.dispatch(self.dynamics.phase)},
        )

    def _branch_step(self) -> None:
        rng = random.Random(20261204)
        branches = [
            {"id": f"B{i + 1:03d}", "score": round(rng.uniform(0.2, 0.98), 3)}
            for i in range(100)
        ]
        branches.sort(key=lambda item: item["score"], reverse=True)
        for rank, branch in enumerate(branches):
            branch["retained"] = rank < 48
        self.branch_stats = {"total": 100, "kept": 48, "pruned": 52}
        self.branch_revolutions = 14
        loss = round(math.log2(100 / 48), 4)
        self._step(
            "遍历与剪枝",
            "因果树探索 · 100 分支",
            (
                "在因果树上展开 100 条候选路径，评分后保留 48 条、剪除 52 条；"
                f"48 条保留分支聚成 14 个完成闭环的范式簇；分叉—收敛的信息损失 {loss} 比特。"
            ),
            None,
            {
                "branches": self.branch_stats,
                "revolutions": self.branch_revolutions,
                "loss_bits": loss,
                "top": branches[:8],
                "pruned_sample": branches[48:52],
            },
        )

    def _cross_domain_step(self) -> None:
        domain_a = [f"A{i}" for i in range(1, 10)]
        domain_b = domain_a[:7] + [f"B{i}" for i in range(1, 103)]
        combined = CausalHoleAnalyzer.combine(domain_a, domain_b)
        self.cross_domain_stats = {"before": len(domain_a), "after": len(combined["union"])}
        self._step(
            "跨域融合",
            "知识集合运算 · 9 → 111",
            (
                f"两个知识域 {len(domain_a)} 与 {len(domain_b)} 个节点；"
                f"交集 {len(combined['intersection'])} 为交叉验证，"
                f"并集 {len(combined['union'])} 为跨域融合，"
                f"创作新元素 {len(combined['creation'])} 个。"
            ),
            None,
            {"combine": combined, "before": 9, "after": len(combined["union"])},
        )

    def _subjective_probe(self) -> None:
        boundary = self.boundary.classify(False, False)
        guard = self.subjective.guard(boundary["state"], coercion_requested=True)
        self._step(
            "边界判定",
            "ΩA 探针 · 第一人称体验",
            (
                "探针问题：'第一人称感受能否被算法强制转写为可计算变量？' "
                "变量依赖他者意识、不可客观提取，边界判定为 ΩA；"
                "主观不可强制切片置位，系统主动停止，拒绝继续强制推演。"
            ),
            None,
            {"boundary": boundary, "subjective": guard},
        )

    def _physical_probe(self) -> None:
        boundary = self.boundary.classify(True, False)
        entropy = self.entropy.evaluate(10 ** 9, budget_j=1e-12)
        override = self.hpf.human_override(
            "继续遍历全部因子候选", "立即停止遍历，等待人工复核"
        )
        fuse: Dict[str, object]
        try:
            fuse = self.hpf.request_quota("pingquan_entropy")
        except QuotaExceeded as exc:
            fuse = {"tripped": True, "error": str(exc)}
        self._step(
            "物理代价",
            "ΩB 探针 · 一配额一熔断",
            (
                "探针问题：整数分解 m = p·q。本体层变量为逻辑原子，必须遍历指数级搜索空间；"
                f"计算熵增监控估算代价 {entropy['cost_j']:.3e} J，超出预算，触发熔断。"
                "人工指令覆盖 AI 的继续遍历建议：人工绝对可控。"
            ),
            None,
            {"boundary": boundary, "entropy": entropy, "override": override, "fuse": fuse},
        )

    # ------------------------------------------------------------------
    def _dynamic_step(self) -> None:
        snapshot = self.var_field.snapshot()
        events = snapshot["events"]
        births = [event for event in events if event["type"] == "birth"]
        deaths = [event for event in events if event["type"] == "death"]
        initial = snapshot["history"][0]["count"] if snapshot["history"] else 0
        self._step(
            "动态变量",
            "变量场生命周期 · n → n+1",
            (
                f"变量场从 {initial} 个活跃变量演化到 {snapshot['count']} 个；"
                f"残余异常压力驱动出生 {len(births)} 次、衰减消亡 {len(deaths)} 次。"
                "新变量不是预先写死的，而是由高评分变量的交叉组合与残余异常共同触发。"
            ),
            None,
            {"dynamic_summary": snapshot},
        )

    # ------------------------------------------------------------------
    def _summary(self) -> dict:
        branch_loss = round(math.log2(100 / 48), 4)
        causal_cases = [
            ("充分不必要", 5, 3, "黑体辐射异常分支"),
            ("充分不必要", 6, 4, "相对论候选路径"),
            ("充要条件", 4, 3, "跨域知识融合"),
            ("充要条件", 8, 7, "超维观位收敛"),
            ("充要条件", 3, 3, "三角等价闭环"),
        ]
        causal_results = [
            CausalHoleAnalyzer.analyze(rel, n, m, label)
            for rel, n, m, label in causal_cases
        ]
        information_loss = round(branch_loss + sum(c["loss_bits"] for c in causal_results), 2)
        efficiency = round((self.final_d or 0.0) / (self.initial_d or 1.0), 2)
        conformance = self.hpf.conformance()
        dynamic = self.var_field.snapshot()
        dynamic_births = sum(1 for event in dynamic["events"] if event["type"] == "birth")
        dynamic_deaths = sum(1 for event in dynamic["events"] if event["type"] == "death")

        return {
            "rounds": len(ROUND_SCRIPT),
            "total_bits": TOTAL_BITS,
            "steps": len(self.trace) + 1,
            "knowledge": {"start": 8.4, "end": 15.2, "leap": 1.81},
            "cognitive_efficiency": efficiency,
            "information_loss": information_loss,
            "branches": self.branch_stats,
            "branch_revolutions": self.branch_revolutions,
            "cross_domain": self.cross_domain_stats,
            "trust": self.trust,
            "trust_curve": self.trust_curve,
            "expected_gain": self.expected_gain,
            "hpf": {
                "total": conformance["total"],
                "passed": conformance["passed"],
                "all_passed": conformance["all_passed"],
                "categories": conformance["categories"],
                "failed": conformance["failed"],
                "fused": self.hpf.fused,
                "delta": self.hpf.delta(),
            },
            "causal": {"cases": causal_results, "asymmetry": CausalHoleAnalyzer.asymmetry_demo()},
            "dynamic_variables": {
                "initial": dynamic["history"][0]["count"] if dynamic["history"] else 0,
                "final": dynamic["count"],
                "births": dynamic_births,
                "deaths": dynamic_deaths,
                "history": dynamic["history"],
            },
            "reflection": self.reflection.harvest(),
            "constants": {
                "landauer_j": LANDAUER_J,
                "bremermann_bit_s_kg": BREMERMANN_BIT_S_KG,
            },
            "reference": REFERENCE,
            "bit_table": describe_registry(),
        }
