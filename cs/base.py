"""切片注册表与 18 比特状态编码。

意识切片 = 某一认知功能维度上完备且不可简化的状态机模型。
最小编码比特数 B = ceil(log2 N)，八层合计 18 比特。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class SliceSpec:
    """一个意识切片的静态定义。"""

    key: str
    name: str
    layer: str
    states: Tuple[str, ...]
    function: str

    @property
    def bits(self) -> int:
        return max(1, math.ceil(math.log2(len(self.states))))

    @property
    def capacity(self) -> int:
        return 2 ** self.bits


SLICES: Tuple[SliceSpec, ...] = (
    SliceSpec(
        key="number_state",
        name="数态判定",
        layer="基础层 · 数态论",
        states=(
            "实显数", "实隐数", "伪显数", "伪隐数",
            "实自互逆数", "伪自互逆数",
            "复合显数", "复合隐数", "复合自互逆数",
            "边界显数", "边界隐数",
        ),
        function="判定信息对象的 11 种存在形态",
    ),
    SliceSpec(
        key="viewpoint",
        name="观位调度",
        layer="基础层 · 数态论",
        states=("唯一解", "欠定", "超维精准", "失配"),
        function="管理观位集合，执行维度匹配与超维精准",
    ),
    SliceSpec(
        key="variable",
        name="变量提取",
        layer="认知层 · 问题动力学",
        states=("混沌", "候选", "必要", "耦合"),
        function="从混沌中识别有效变量",
    ),
    SliceSpec(
        key="dynamics",
        name="问题动力学",
        layer="认知层 · 问题动力学",
        states=("Y 运行期", "X 异常出现期", "Q 问题悬置期", "H 新范式生成期", "格式化清扫期"),
        function="发现矛盾、悬置问题、范式革命",
    ),
    SliceSpec(
        key="knowledge",
        name="知识演化",
        layer="认知层 · 问题动力学",
        states=("常态", "危机", "革命", "新常态"),
        function="宏观演化节律反思",
    ),
    SliceSpec(
        key="boundary",
        name="边界判定",
        layer="边界层",
        states=("ΩA 主观层", "ΩC 认知层", "ΩB 本体层", "未定"),
        function="判定问题属于 ΩA / ΩC / ΩB",
    ),
    SliceSpec(
        key="subjective",
        name="主观不可强制",
        layer="边界层",
        states=("运行", "已停止"),
        function="触及 ΩA 边界时主动停止",
    ),
    SliceSpec(
        key="entropy",
        name="计算熵增监控",
        layer="物理层",
        states=("正常", "预警", "超限", "熔断"),
        function="监控 ΩB 求解的物理代价",
    ),
)

SPEC_BY_KEY: Dict[str, SliceSpec] = {spec.key: spec for spec in SLICES}


def _offsets() -> Dict[str, int]:
    offset = 0
    result: Dict[str, int] = {}
    for spec in SLICES:
        result[spec.key] = offset
        offset += spec.bits
    return result


OFFSETS = _offsets()
TOTAL_BITS = sum(spec.bits for spec in SLICES)

assert TOTAL_BITS == 18, f"八层切片总编码应为 18 比特，实际为 {TOTAL_BITS}"


def spec(key: str) -> SliceSpec:
    return SPEC_BY_KEY[key]


def describe_registry() -> List[dict]:
    """返回用于前端渲染的切片表（含位偏移与状态列表）。"""
    return [
        {
            "key": s.key,
            "name": s.name,
            "layer": s.layer,
            "bits": s.bits,
            "offset": OFFSETS[s.key],
            "capacity": s.capacity,
            "states": list(s.states),
            "function": s.function,
            "encoded_states": len(s.states),
        }
        for s in SLICES
    ]


class CognitiveState:
    """八层切片的联合状态，可序列化为 18 比特寄存器。"""

    def __init__(self) -> None:
        self._index: Dict[str, int] = {s.key: 0 for s in SLICES}

    def set(self, key: str, state) -> str:
        s = spec(key)
        if isinstance(state, str):
            try:
                value = s.states.index(state)
            except ValueError as exc:
                raise ValueError(f"{s.name} 不存在状态：{state}") from exc
        else:
            value = int(state)
        if not 0 <= value < len(s.states):
            raise ValueError(f"{s.name} 状态索引越界：{value}")
        self._index[key] = value
        return s.states[value]

    def get(self, key: str) -> str:
        return spec(key).states[self._index[key]]

    def index(self, key: str) -> int:
        return self._index[key]

    def code(self, key: str) -> str:
        s = spec(key)
        return format(self._index[key], f"0{s.bits}b")

    @property
    def bits(self) -> str:
        return "".join(self.code(s.key) for s in SLICES)

    @property
    def int_value(self) -> int:
        return int(self.bits, 2)

    def snapshot(self) -> dict:
        slices = {}
        for s in SLICES:
            idx = self._index[s.key]
            slices[s.key] = {
                "state": s.states[idx],
                "index": idx,
                "code": format(idx, f"0{s.bits}b"),
                "bits": s.bits,
            }
        return {"bits": self.bits, "int": self.int_value, "slices": slices}
