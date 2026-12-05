"""因果空洞判据与因果不对称性原理。

- 充要条件判据：充分不必要 → 分叉空洞；必要不充分 → 缺口空洞；充要 → 逻辑闭环。
- 容量判据：起点状态数 n > 终点状态数 m 时，由鸽笼原理必然出现信息损失。
"""

from __future__ import annotations

import math
from typing import Iterable, List

RELATIONS = ("充要条件", "充分不必要", "必要不充分", "无关")


class CausalHoleAnalyzer:
    """因果链空洞分析器。"""

    @staticmethod
    def analyze(
        relation: str,
        n_start: int,
        n_end: int,
        label: str = "",
    ) -> dict:
        if relation not in RELATIONS:
            raise ValueError(f"未知因果条件关系：{relation}")
        if n_start < 1 or n_end < 1:
            raise ValueError("起点与终点的状态数必须为正整数")

        capacity_loss = (
            round(math.log2(n_start / n_end), 4) if n_start > n_end else 0.0
        )
        capacity_hole = n_start > n_end

        if relation == "充分不必要":
            condition_hole = True
            kind = "分叉型空洞"
            mechanism = "A 可推出 B，但 B 还可由其他原因产生；正向可走、反向不可唯一确定。"
        elif relation == "必要不充分":
            condition_hole = True
            kind = "缺口型空洞"
            mechanism = "A 是 B 的必要条件但不足以到达 B；存在无法补齐的中间步骤。"
        elif relation == "无关":
            condition_hole = True
            kind = "断链型空洞"
            mechanism = "A 与 B 之间不存在可用的因果通道。"
        else:
            condition_hole = False
            if capacity_hole:
                kind = "压缩型空洞"
                mechanism = "逻辑虽闭环，但多对一汇聚造成信息损失（容量判据）。"
            else:
                kind = ""
                mechanism = "充要条件且容量不缩减，推演构成完整无分叉的逻辑链。"

        has_hole = condition_hole or capacity_hole
        return {
            "label": label,
            "relation": relation,
            "n_start": n_start,
            "n_end": n_end,
            "has_hole": has_hole,
            "kind": kind if has_hole else "无空洞",
            "condition_hole": condition_hole,
            "capacity_hole": capacity_hole,
            "loss_bits": capacity_loss,
            "mechanism": mechanism,
            "closed_loop": not has_hole,
        }

    @staticmethod
    def asymmetry_demo() -> dict:
        return {
            "forward": {
                "direction": "原因 → 结果",
                "behavior": "收敛、确定",
                "example": "下雨 ⇒ 地面湿",
                "outcomes": 1,
            },
            "backward": {
                "direction": "结果 → 原因",
                "behavior": "发散、不确定",
                "example": "地面湿 ⇐ 下雨 / 洒水 / 水管破裂 / ……",
                "outcomes": 4,
            },
            "principle": "正向推演收敛，反向推演发散；原因到结果是确定的，结果到原因是不确定的。",
        }

    @staticmethod
    def combine(a: Iterable[str], b: Iterable[str]) -> dict:
        sa, sb = set(a), set(b)
        return {
            "intersection": sorted(sa & sb),
            "union": sorted(sa | sb),
            "creation": sorted(sa ^ sb),
            "closure": sorted(sa | sb),
            "semantics": {
                "intersection": "交叉验证：被两条因果共同推出，可信度更高",
                "union": "跨领域融合：知识体系 K 的扩张",
                "creation": "创作：单条因果链无法单独得到的新元素",
            },
        }
