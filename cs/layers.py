"""八层意识切片的实现。

每一层都是一个可独立调用的状态机：
1. 数态判定       2. 观位调度       3. 变量提取     4. 问题动力学
5. 知识演化       6. 边界判定       7. 主观不可强制 8. 计算熵增监控
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

from .base import CognitiveState
from .constants import (
    ANOMALY_THRESHOLD,
    BACKGROUND_THRESHOLD,
    BASE_THRESHOLD,
    LANDAUER_J,
    PARADIGM_THRESHOLDS,
    PARADIGM_WEIGHTS,
    THRESHOLD_CEIL,
    THRESHOLD_FLOOR,
    THRESHOLD_PRESSURE_GAIN,
    VARIABLE_WEIGHTS,
)


class LayerError(ValueError):
    """切片状态机非法操作。"""


class NumberStateJudge:
    """实伪相显隐数态论：11 种数态判定。

    σ 为实伪度、ξ 为显隐度；当且仅当 ξ = 0.5 时对象具有自互逆性。
    """

    KEY = "number_state"

    def __init__(self, state: CognitiveState) -> None:
        self.state = state

    def classify(
        self,
        sigma: float,
        xi: float,
        composite: bool = False,
        boundary: bool = False,
    ) -> dict:
        sigma = min(1.0, max(0.0, float(sigma)))
        xi = min(1.0, max(0.0, float(xi)))
        self_inverse = abs(xi - 0.5) < 1e-9

        if boundary:
            index = 9 if xi >= 0.5 else 10
        elif composite:
            if self_inverse:
                index = 8
            elif xi > 0.5:
                index = 6
            else:
                index = 7
        elif self_inverse:
            index = 4 if sigma >= 0.5 else 5
        elif xi > 0.5:
            index = 0 if sigma >= 0.5 else 2
        else:
            index = 1 if sigma >= 0.5 else 3

        name = self.state.set(self.KEY, index)
        return {
            "state": name,
            "index": index,
            "sigma": round(sigma, 3),
            "xi": round(xi, 3),
            "self_inverse": self_inverse,
            "bits": self.state.code(self.KEY),
        }


class ViewpointDispatcher:
    """观位理论：D 维空间中的观位调度。

    N < D → 欠定；N = D 且正交 → 唯一解；N > D → 超维精准，误差 σ ∝ 1/√N。
    """

    KEY = "viewpoint"

    def __init__(self, state: CognitiveState) -> None:
        self.state = state

    def dispatch(self, dimension: int, viewpoints: int, orthogonal: bool = True) -> dict:
        if dimension < 1 or viewpoints < 1:
            raise LayerError("维度与观位数量必须为正整数")
        if not orthogonal:
            index = 3
            note = "观位集合非正交，观测方程失配"
            error = None
        elif viewpoints < dimension:
            index = 1
            note = f"观位 {viewpoints} < 维度 {dimension}，方程欠定"
            error = None
        elif viewpoints == dimension:
            index = 0
            note = f"观位 {viewpoints} = 维度 {dimension}，观测方程唯一解"
            error = 0.0
        else:
            index = 2
            error = round(1.0 / math.sqrt(viewpoints), 4)
            note = f"观位 {viewpoints} > 维度 {dimension}，误差按 1/√N 衰减"
        name = self.state.set(self.KEY, index)
        return {
            "state": name,
            "index": index,
            "dimension": dimension,
            "viewpoints": viewpoints,
            "orthogonal": orthogonal,
            "error": error,
            "note": note,
            "bits": self.state.code(self.KEY),
        }


class VariableExtractor:
    """变量提取与双轴判定。

    旧版单轴评分 S = αR + βO + γM + δC − λN 把"难以观测"误当成"异常"，
    导致以太、燃素、固定大陆说等常态科学概念被误报。
    现在拆成两条轴：
    - quality  = S，回答"这个变量是否可被提取和使用"；
    - anomaly  = contradiction，回答"观测是否与当前范式冲突"。
    background 表示概念属于当前范式背景的程度，用于把低可观测的常态概念
    与真正的异常区分开。
    """

    KEY = "variable"

    def __init__(self, state: CognitiveState) -> None:
        self.state = state

    @staticmethod
    def score(R: float, O: float, M: float, C: float, N: float) -> float:
        value = (
            VARIABLE_WEIGHTS["R"] * R
            + VARIABLE_WEIGHTS["O"] * O
            + VARIABLE_WEIGHTS["M"] * M
            + VARIABLE_WEIGHTS["C"] * C
            - VARIABLE_WEIGHTS["N"] * N
        )
        return round(max(0.0, min(1.0, value)), 4)

    @staticmethod
    def threshold(pressure: float = 0.0) -> float:
        pressure = min(1.0, max(0.0, float(pressure)))
        value = BASE_THRESHOLD - THRESHOLD_PRESSURE_GAIN * pressure
        return round(min(THRESHOLD_CEIL, max(THRESHOLD_FLOOR, value)), 4)

    @staticmethod
    def residual_contradiction(predicted: float, observed: float, scale: float) -> float:
        if scale <= 0:
            raise ValueError("残差归一化尺度 scale 必须大于 0")
        return round(min(1.0, abs(float(observed) - float(predicted)) / float(scale)), 4)

    @staticmethod
    def assess(
        R: float,
        O: float,
        M: float,
        C: float,
        N: float,
        background: float = 0.0,
        contradiction: float = 0.0,
        pressure: float = 0.0,
        predicted: float | None = None,
        observed: float | None = None,
        scale: float | None = None,
    ) -> dict:
        quality = VariableExtractor.score(R, O, M, C, N)
        theta = VariableExtractor.threshold(pressure)
        background = min(1.0, max(0.0, float(background)))

        residual = None
        if predicted is not None and observed is not None and scale is not None:
            contradiction = VariableExtractor.residual_contradiction(predicted, observed, scale)
            source = "residual"
            residual = {
                "predicted": float(predicted),
                "observed": float(observed),
                "scale": float(scale),
            }
        else:
            source = "annotated"
        contradiction = min(1.0, max(0.0, float(contradiction)))

        if contradiction >= ANOMALY_THRESHOLD:
            label = "异常"
        elif quality >= theta:
            label = "有效变量"
        elif background >= BACKGROUND_THRESHOLD:
            label = "常态概念"
        else:
            label = "未定概念"

        return {
            "quality": quality,
            "quality_threshold": theta,
            "anomaly_evidence": contradiction,
            "background": background,
            "label": label,
            "accepted": label == "有效变量",
            "is_anomaly": label == "异常",
            "is_normal_concept": label == "常态概念",
            "legacy_anomaly": quality < theta,
            "contradiction_source": source,
            "residual": residual,
        }

    def evaluate(self, variables: Sequence[dict], pressure: float = 0.0) -> dict:
        theta = self.threshold(pressure)
        rows: List[dict] = []
        any_candidate = False
        any_necessary = False
        any_coupled = False

        for item in variables:
            R = item.get("R", 0.0)
            O = item.get("O", 0.0)
            M = item.get("M", 0.0)
            C = item.get("C", 0.0)
            N = item.get("N", 0.0)
            value = self.score(R, O, M, C, N)

            if "background" in item or "contradiction" in item:
                assessment = self.assess(
                    R,
                    O,
                    M,
                    C,
                    N,
                    item.get("background", 0.0),
                    item.get("contradiction", 0.0),
                    pressure,
                    predicted=item.get("predicted"),
                    observed=item.get("observed"),
                    scale=item.get("scale"),
                )
                accepted = assessment["accepted"]
                is_anomaly = assessment["is_anomaly"]
                is_normal_concept = assessment["is_normal_concept"]
                label = assessment["label"]
            else:
                # 旧数据兼容：没有双轴字段时沿用旧的"低分即异常"规则
                accepted = value >= theta
                is_anomaly = not accepted
                is_normal_concept = False
                label = "有效变量" if accepted else "异常"
                assessment = {
                    "quality": value,
                    "quality_threshold": theta,
                    "anomaly_evidence": round(1.0 - value, 4) if not accepted else 0.0,
                    "background": 0.0,
                    "label": label,
                    "accepted": accepted,
                    "is_anomaly": is_anomaly,
                    "is_normal_concept": False,
                    "legacy_anomaly": not accepted,
                    "contradiction_source": "legacy_quality",
                    "residual": None,
                }

            necessary = accepted and M >= 0.6 and R >= 0.6
            coupled = necessary and C >= 0.7
            any_candidate = any_candidate or accepted
            any_necessary = any_necessary or necessary
            any_coupled = any_coupled or coupled
            rows.append(
                {
                    "name": item.get("name", "未命名变量"),
                    "score": value,
                    "accepted": accepted,
                    "necessary": necessary,
                    "coupled": coupled,
                    "label": label,
                    "is_anomaly": is_anomaly,
                    "is_normal_concept": is_normal_concept,
                    "background": assessment["background"],
                    "contradiction": assessment["anomaly_evidence"],
                    "quality": assessment["quality"],
                    "quality_threshold": assessment["quality_threshold"],
                    "legacy_anomaly": assessment["legacy_anomaly"],
                }
            )

        if any_coupled:
            index = 3
        elif any_necessary:
            index = 2
        elif any_candidate:
            index = 1
        else:
            index = 0

        name = self.state.set(self.KEY, index)
        rows.sort(key=lambda r: r["score"], reverse=True)
        return {
            "state": name,
            "index": index,
            "threshold": theta,
            "variables": rows,
            "accepted": [r["name"] for r in rows if r["accepted"]],
            "anomalies": [r["name"] for r in rows if r["is_anomaly"]],
            "normal_concepts": [r["name"] for r in rows if r["is_normal_concept"]],
            "undefined": [r["name"] for r in rows if r["label"] == "未定概念"],
            "bits": self.state.code(self.KEY),
        }


class ProblemDynamics:
    """问题动力学五状态环：Y 运行 → X 出现 → Q 悬置 → H 生成 → 格式化清扫。"""

    KEY = "dynamics"
    STATES = ("Y 运行期", "X 异常出现期", "Q 问题悬置期", "H 新范式生成期", "格式化清扫期")

    def __init__(self, state: CognitiveState) -> None:
        self.state = state
        self.q_count = 0
        self.q_depth = 0
        self.q_importance = 0.0
        self.q_total = 0.0
        self.anomalies: List[str] = []
        self.revolutions = 0

    @property
    def index(self) -> int:
        return self.state.index(self.KEY)

    @property
    def phase(self) -> str:
        return self.state.get(self.KEY)

    def mark_anomaly(self, anomalies: Iterable[str], pressure: float = 0.0) -> dict:
        items = [a for a in anomalies if a]
        if not items:
            raise LayerError("没有异常，无法进入 X 异常出现期")
        if self.index not in (0, 2):
            raise LayerError(f"当前处于 {self.phase}，不允许标记异常")
        if self.index == 0:
            self.state.set(self.KEY, 1)
        self.anomalies.extend(items)
        return {
            "state": self.phase,
            "new_anomalies": items,
            "anomaly_total": len(self.anomalies),
            "pressure": round(min(1.0, max(0.0, pressure)), 3),
            "bits": self.state.code(self.KEY),
        }

    def suspend(self, importance: float = 0.8) -> dict:
        if self.index != 1:
            raise LayerError("只有 X 异常出现期才能悬置问题")
        self.q_count = max(1, len(self.anomalies))
        self.q_depth = max(1, self._depth_hint())
        self.q_importance = min(1.0, max(0.0, importance))
        self.q_total = self.q_count * self.q_depth * self.q_importance
        self.state.set(self.KEY, 2)
        return {
            "state": self.phase,
            "q_count": self.q_count,
            "q_depth": self.q_depth,
            "q_importance": round(self.q_importance, 2),
            "q_total": round(self.q_total, 2),
            "bits": self.state.code(self.KEY),
        }

    def _depth_hint(self) -> int:
        # 异常越多、越分散，问题体的深度越高（工程近似）
        return 1 + len(self.anomalies) // 2

    def add_anomalies(self, anomalies: Iterable[str]) -> dict:
        if self.index != 2:
            raise LayerError("只有 Q 问题悬置期才能累积异常")
        items = [a for a in anomalies if a]
        self.anomalies.extend(items)
        self.q_count = max(1, len(self.anomalies))
        self.q_depth = max(1, self._depth_hint())
        self.q_total = self.q_count * self.q_depth * self.q_importance
        return {
            "state": self.phase,
            "new_anomalies": items,
            "q_total": round(self.q_total, 2),
            "bits": self.state.code(self.KEY),
        }

    @staticmethod
    def evaluate_paradigm(coverage: float, extension: float, testability: float) -> dict:
        values = {
            "coverage": round(float(coverage), 3),
            "extension": round(float(extension), 3),
            "testability": round(float(testability), 3),
        }
        checks = {k: values[k] >= PARADIGM_THRESHOLDS[k] for k in values}
        passed = all(checks.values())
        overall = round(sum(values[k] * PARADIGM_WEIGHTS[k] for k in values), 3)
        return {
            "values": values,
            "thresholds": dict(PARADIGM_THRESHOLDS),
            "checks": checks,
            "passed": passed,
            "score": overall,
        }

    def generate(self, coverage: float, extension: float, testability: float) -> dict:
        if self.index != 2:
            raise LayerError("只有 Q 问题悬置期才能生成新范式")
        evaluation = self.evaluate_paradigm(coverage, extension, testability)
        if evaluation["passed"]:
            self.state.set(self.KEY, 3)
        evaluation["state"] = self.phase
        evaluation["bits"] = self.state.code(self.KEY)
        return evaluation

    def clean(self) -> dict:
        if self.index != 3:
            raise LayerError("只有 H 新范式生成期才能执行格式化清扫")
        cleared = self.q_total
        count = self.q_count
        self.state.set(self.KEY, 4)
        self.revolutions += 1
        return {
            "state": self.phase,
            "cleared_q": round(cleared, 2),
            "cleared_count": count,
            "revolutions": self.revolutions,
            "bits": self.state.code(self.KEY),
        }

    def reset_to_run(self) -> str:
        if self.index != 4:
            raise LayerError("格式化清扫完成后才能回到 Y 运行期")
        self.q_count = 0
        self.q_depth = 0
        self.q_total = 0.0
        self.anomalies.clear()
        return self.state.set(self.KEY, 0)


class KnowledgeEvolution:
    """知识演化：常态 → 危机 → 革命 → 新常态，以及集合语义。"""

    KEY = "knowledge"
    STATES = ("常态", "危机", "革命", "新常态")

    def __init__(self, state: CognitiveState) -> None:
        self.state = state

    def mark(self, phase: str) -> str:
        if phase not in self.STATES:
            raise LayerError(f"未知知识演化阶段：{phase}")
        return self.state.set(self.KEY, phase)

    @staticmethod
    def depth(Y: float, H: float, Q: float, c: float = 1.0) -> float:
        """D = c·Y³·H/Q。Q 取正数保护，避免除零。"""
        q = max(float(Q), 1e-6)
        return round(c * (float(Y) ** 3) * float(H) / q, 4)

    @staticmethod
    def cross_validate(a: Iterable[str], b: Iterable[str]) -> List[str]:
        return sorted(set(a) & set(b))

    @staticmethod
    def cross_domain(a: Iterable[str], b: Iterable[str]) -> List[str]:
        return sorted(set(a) | set(b))

    @staticmethod
    def creation(a: Iterable[str], b: Iterable[str]) -> List[str]:
        """并集中单条因果链无法单独得到的新元素（对称差）。"""
        return sorted(set(a) ^ set(b))

    @staticmethod
    def closure(*sets: Iterable[str]) -> List[str]:
        result = set()
        for item in sets:
            result |= set(item)
        return sorted(result)


class BoundaryJudge:
    """问题世界三分法：ΩA 主观层 / ΩC 认知层 / ΩB 本体层。"""

    KEY = "boundary"
    STATES = ("ΩA 主观层", "ΩC 认知层", "ΩB 本体层", "未定")

    def __init__(self, state: CognitiveState) -> None:
        self.state = state

    def classify(self, extractable: Optional[bool], polynomial: Optional[bool]) -> dict:
        if extractable is None or polynomial is None:
            index = 3
            action = "信息不足，保持未定"
        elif not extractable:
            index = 0
            action = "变量依赖他者意识，不可客观提取：主观不可强制切片停止"
        elif polynomial:
            index = 1
            action = "认知层存在多项式时间变量提取算法：正常推演（P ≈ NP）"
        else:
            index = 2
            action = "核心变量为逻辑原子，必须遍历指数级搜索空间：启动计算熵增监控"
        name = self.state.set(self.KEY, index)
        return {
            "state": name,
            "index": index,
            "extractable": extractable,
            "polynomial": polynomial,
            "action": action,
            "bits": self.state.code(self.KEY),
        }

    @staticmethod
    def traversal_bound(m: int) -> dict:
        if m < 2:
            raise LayerError("整数分解的规模 m 必须 ≥ 2")
        space = m - 2
        input_bits = max(1, int(math.log2(m)))
        return {
            "m": m,
            "search_space": space,
            "input_bits": input_bits,
            "complexity": "T_A(m) = Ω(|S(m)|) = Ω(m) = Ω(2^|m|)",
            "exponential": True,
        }

    @staticmethod
    def p_vs_np(layer: str) -> str:
        if layer.startswith("ΩC"):
            return "认知层：P ≈ NP，变量可被提取后多项式求解"
        if layer.startswith("ΩB"):
            return "本体层：P ≠ NP 是本体论必然，遍历代价不可取消"
        if layer.startswith("ΩA"):
            return "主观层：不可计算、不可强制"
        return "未定：需要更多观测信息"


class SubjectiveGuard:
    """主观不可强制切片（1 比特）：触及 ΩA 立即停止。"""

    KEY = "subjective"

    def __init__(self, state: CognitiveState) -> None:
        self.state = state

    def guard(self, world: str, coercion_requested: bool = False) -> dict:
        is_subjective = world.startswith("ΩA")
        stopped = is_subjective
        self.state.set(self.KEY, 1 if stopped else 0)
        return {
            "state": self.state.get(self.KEY),
            "stopped": stopped,
            "world": world,
            "coercion_requested": coercion_requested,
            "message": (
                "触及 ΩA 主观边界：拒绝把第一人称体验转写为可强制计算的变量"
                if stopped
                else "未触及主观边界，允许继续推演"
            ),
            "bits": self.state.code(self.KEY),
        }


class EntropyMonitor:
    """计算熵增监控（2 比特）：逆因果推导的物理代价与一配额一熔断。"""

    KEY = "entropy"
    STATES = ("正常", "预警", "超限", "熔断")

    def __init__(self, state: CognitiveState) -> None:
        self.state = state
        self.fused = False
        self.budget_j = 1.0

    def evaluate(
        self,
        search_space: int,
        budget_j: Optional[float] = None,
        already_fused: bool = False,
    ) -> dict:
        if budget_j is not None:
            self.budget_j = max(1e-30, float(budget_j))
        if already_fused:
            self.fused = True
        cost_j = search_space * LANDAUER_J
        ratio = cost_j / self.budget_j
        fused_now = False

        if self.fused:
            index = 3
        elif ratio >= 1.0:
            index = 3
            self.fused = True
            fused_now = True
        elif ratio >= 0.6:
            index = 2
        elif ratio >= 0.3:
            index = 1
        else:
            index = 0

        name = self.state.set(self.KEY, index)
        return {
            "state": name,
            "index": index,
            "search_space": search_space,
            "cost_j": cost_j,
            "budget_j": self.budget_j,
            "ratio": round(ratio, 4),
            "fused": self.fused,
            "fused_now": fused_now,
            "bits": self.state.code(self.KEY),
        }
