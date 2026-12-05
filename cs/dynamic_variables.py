"""动态变量场：变量不是静态集合，而会随推演产生、衰减、消亡与重组。

对应论文开放问题（2）：因果推演中变量会动态产生、消减与重组
（n 个变量之后会出现第 n+1 个），静态比特编码只刻画切片结构，
本模块补上推演过程中的变量生命周期。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .layers import VariableExtractor

ALIVE_STATES = ("候选", "活跃", "衰减")


@dataclass
class DynamicVariable:
    vid: str
    name: str
    R: float
    O: float
    M: float
    C: float
    N: float
    born_at: int
    state: str = "候选"
    parents: Tuple[str, ...] = ()
    age: int = 0
    low_streak: int = 0

    @property
    def score(self) -> float:
        return VariableExtractor.score(self.R, self.O, self.M, self.C, self.N)

    def as_dict(self) -> dict:
        return {
            "vid": self.vid,
            "name": self.name,
            "score": self.score,
            "state": self.state,
            "age": self.age,
            "born_at": self.born_at,
            "parents": list(self.parents),
            "attrs": {
                "R": round(self.R, 3),
                "O": round(self.O, 3),
                "M": round(self.M, 3),
                "C": round(self.C, 3),
                "N": round(self.N, 3),
            },
        }


class DynamicVariableField:
    """管理变量的生命周期、出生与合并。"""

    def __init__(self, theta: float = 0.5, capacity: int = 16) -> None:
        self.theta = theta
        self.capacity = capacity
        self._counter = 0
        self._alive: Dict[str, DynamicVariable] = {}
        self.tombstones: List[dict] = []
        self.events: List[dict] = []
        self.history: List[dict] = []
        self._seen_names = set()

    # ------------------------------------------------------------------
    def _next_id(self) -> str:
        self._counter += 1
        return f"V{self._counter:02d}"

    def _create(
        self,
        name: str,
        R: float,
        O: float,
        M: float,
        C: float,
        N: float,
        tick: int,
        state: str,
        parents: Sequence[str] = (),
    ) -> DynamicVariable:
        variable = DynamicVariable(
            vid=self._next_id(),
            name=name,
            R=min(1.0, max(0.0, R)),
            O=min(1.0, max(0.0, O)),
            M=min(1.0, max(0.0, M)),
            C=min(1.0, max(0.0, C)),
            N=min(1.0, max(0.0, N)),
            born_at=tick,
            state=state,
            parents=tuple(parents),
        )
        self._alive[variable.vid] = variable
        self._seen_names.add(variable.name)
        return variable

    def seed(self, variables: Iterable[dict], tick: int = 0) -> List[dict]:
        added = []
        for item in variables:
            name = str(item.get("name", "未命名变量"))
            if name in self._seen_names:
                continue
            variable = self._create(
                name,
                item.get("R", 0.0),
                item.get("O", 0.0),
                item.get("M", 0.0),
                item.get("C", 0.0),
                item.get("N", 0.0),
                tick,
                state="活跃",
            )
            added.append(variable.as_dict())
        self._record(tick, 0, 0, added, [])
        return added

    def observe(self, variables: Iterable[dict], tick: int) -> List[dict]:
        """把新观测到的变量以"候选"状态加入变量场。"""
        added = []
        for item in variables:
            name = str(item.get("name", "未命名变量"))
            if name in self._seen_names:
                continue
            variable = self._create(
                name,
                item.get("R", 0.0),
                item.get("O", 0.0),
                item.get("M", 0.0),
                item.get("C", 0.0),
                item.get("N", 0.0),
                tick,
                state="候选",
            )
            added.append(variable.as_dict())
        return added

    # ------------------------------------------------------------------
    def step(
        self,
        tick: int,
        pressure: float = 0.0,
        residual: float = 0.0,
        noise: float = 0.0,
    ) -> dict:
        births: List[dict] = []
        deaths: List[dict] = []

        # 1) 评分、衰减与消亡
        for variable in list(self._alive.values()):
            variable.age += 1
            variable.N = min(1.0, variable.N + max(0.0, noise) * 0.05)
            if variable.score >= self.theta:
                variable.state = "活跃"
                variable.low_streak = 0
            else:
                variable.low_streak += 1
                variable.state = "衰减"

            if variable.N > 0.75 or variable.low_streak >= 2:
                variable.state = "消亡"
                deaths.append(self._kill(variable, tick))

        # 2) 残余异常压力驱动新变量出生（n → n+1）
        alive = list(self._alive.values())
        if residual > 0.3 and len(alive) >= 2 and len(alive) < self.capacity:
            pairs = [
                (alive[i], alive[j])
                for i in range(len(alive))
                for j in range(i + 1, len(alive))
            ]
            pairs.sort(
                key=lambda pair: (
                    not (pair[0].parents or pair[1].parents),
                    pair[0].score + pair[1].score,
                ),
                reverse=True,
            )
            for left, right in pairs:
                if left.score < self.theta or right.score < 0.2:
                    continue
                child = self._combine(left, right, tick)
                if child is not None:
                    births.append(child.as_dict())
                    self.events.append(
                        {
                            "tick": tick,
                            "type": "birth",
                            "vid": child.vid,
                            "name": child.name,
                            "parents": list(child.parents),
                            "reason": f"残余异常压力 {round(residual, 2)} 触发交叉变量生成",
                        }
                    )
                    break

        self._record(tick, len(births), len(deaths), births, deaths)
        return {
            "tick": tick,
            "count": len(self._alive),
            "births": births,
            "deaths": deaths,
            "active": [v.as_dict() for v in sorted(self._alive.values(), key=lambda v: v.score, reverse=True)],
            "history": list(self.history[-10:]),
            "note": f"变量场 n = {len(self._alive)}；本轮出生 {len(births)}，消亡 {len(deaths)}",
        }

    def _combine(self, a: DynamicVariable, b: DynamicVariable, tick: int) -> Optional[DynamicVariable]:
        name = f"{a.name}×{b.name}"
        if name in self._seen_names:
            return None
        if len(self._alive) >= self.capacity:
            return None
        return self._create(
            name,
            R=min(1.0, max(a.R, b.R) + 0.04),
            O=min(1.0, (a.O + b.O) / 2 * 0.92),
            M=min(1.0, (a.M + b.M) / 2 + 0.16),
            C=min(1.0, (a.C + b.C) / 2 + 0.26),
            N=max(0.0, (a.N + b.N) / 2 - 0.06),
            tick=tick,
            state="候选",
            parents=(a.vid, b.vid),
        )

    def recombine(self, vid_a: str, vid_b: str, tick: int) -> dict:
        if vid_a not in self._alive or vid_b not in self._alive:
            raise KeyError("变量不存在或已消亡")
        child = self._combine(self._alive[vid_a], self._alive[vid_b], tick)
        if child is None:
            raise ValueError("组合变量已存在或变量场已满")
        self.events.append(
            {
                "tick": tick,
                "type": "recombine",
                "vid": child.vid,
                "name": child.name,
                "parents": [vid_a, vid_b],
                "reason": "显式跨变量重组",
            }
        )
        return child.as_dict()

    def _kill(self, variable: DynamicVariable, tick: int) -> dict:
        self._alive.pop(variable.vid, None)
        tombstone = variable.as_dict()
        tombstone["died_at"] = variable.age
        self.tombstones.append(tombstone)
        self.events.append(
            {
                "tick": tick,
                "type": "death",
                "vid": variable.vid,
                "name": variable.name,
                "reason": "噪音超限或连续低分",
            }
        )
        return tombstone

    def _record(
        self,
        tick: int,
        births: int,
        deaths: int,
        birth_items: List[dict],
        death_items: List[dict],
    ) -> None:
        self.history.append(
            {
                "tick": tick,
                "count": len(self._alive),
                "births": births,
                "deaths": deaths,
                "birth_names": [item["name"] for item in birth_items],
                "death_names": [item["name"] for item in death_items],
            }
        )

    # ------------------------------------------------------------------
    @property
    def count(self) -> int:
        return len(self._alive)

    def snapshot(self) -> dict:
        return {
            "count": len(self._alive),
            "capacity": self.capacity,
            "theta": self.theta,
            "active": [v.as_dict() for v in sorted(self._alive.values(), key=lambda v: v.score, reverse=True)],
            "tombstones": list(self.tombstones),
            "history": list(self.history),
            "events": list(self.events),
        }


def demo_dynamic_field() -> dict:
    """独立的动态变量演示：数量随异常压力增长，高噪音变量被剪除。"""
    field = DynamicVariableField(theta=0.5)
    field.seed(
        [
            {"name": "质量", "R": 0.95, "O": 0.9, "M": 0.85, "C": 0.7, "N": 0.05},
            {"name": "力", "R": 0.9, "O": 0.88, "M": 0.8, "C": 0.65, "N": 0.05},
            {"name": "速度", "R": 0.85, "O": 0.9, "M": 0.6, "C": 0.7, "N": 0.1},
        ]
    )
    steps = []
    script = [
        {"pressure": 0.1, "residual": 0.0, "noise": 0.0},
        {"pressure": 0.6, "residual": 0.8, "noise": 0.0},
        {"pressure": 0.7, "residual": 0.6, "noise": 0.0},
        {"pressure": 0.5, "residual": 0.0, "noise": 0.9},
        {"pressure": 0.8, "residual": 0.5, "noise": 0.0},
        {"pressure": 0.2, "residual": 0.0, "noise": 0.0},
    ]
    for i, item in enumerate(script, start=1):
        if i == 4:
            field.observe(
                [{"name": "高噪音观测", "R": 0.15, "O": 0.1, "M": 0.05, "C": 0.05, "N": 0.95}],
                tick=i,
            )
        steps.append(field.step(tick=i, **item))
    return {
        "initial_count": 3,
        "steps": steps,
        "snapshot": field.snapshot(),
        "note": "残余异常压力驱动 n→n+1；高噪音变量在下一轮被剪除。",
    }
