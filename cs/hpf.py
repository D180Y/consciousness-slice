"""HPF 安全全控内核：合权（H）、平权（P）、分权（F）。

结构：1 个管控中枢 + 3 个平等执行单元 + 4 个能力隔离域 + 1 个内生决策裁判。
数学骨架：六维状态向量 X = [s, f, d, c, g, e]，
模块健康度 L0 = √(s²+f²+d²+c²+g²+e²)，三角失衡度 Δ = 0 为绝对稳态。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .constants import HPF_LAWS

DOMAINS = ("推理", "决策", "执行", "记忆")
TRIPLE_GROUPS = ("H", "P", "F")


class QuotaExceeded(PermissionError):
    """一配额一熔断：模块已经熔断，禁止再次越权。"""


@dataclass(frozen=True)
class SafetyVector:
    """六维状态向量：激活状态、功能输出、运行稳定性、合规性、算力占用、平等性。"""

    s: float = 1.0
    f: float = 1.0
    d: float = 1.0
    c: float = 1.0
    g: float = 1.0
    e: float = 1.0

    def __post_init__(self) -> None:
        for dim in "sfdcge":
            value = float(getattr(self, dim))
            object.__setattr__(self, dim, min(1.0, max(0.0, value)))

    def as_dict(self) -> Dict[str, float]:
        return {dim: getattr(self, dim) for dim in "sfdcge"}

    def as_list(self) -> List[float]:
        return [getattr(self, dim) for dim in "sfdcge"]

    def health(self) -> float:
        return math.sqrt(sum(v * v for v in self.as_list()))


@dataclass
class Module:
    key: str
    name: str
    group: str
    health: float = 1.0
    quota: int = 1
    violations: int = 0
    tripped: bool = False

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "group": self.group,
            "health": round(self.health, 3),
            "quota": self.quota,
            "violations": self.violations,
            "tripped": self.tripped,
        }


MODULE_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("hequan_hub", "合权中枢", "H"),
    ("pingquan_boundary", "平权 · 边界判定", "P"),
    ("pingquan_entropy", "平权 · 计算熵增", "P"),
    ("pingquan_subjective", "平权 · 主观不可强制", "P"),
    ("fenquan_reasoning", "分权 · 推理域", "F"),
    ("fenquan_decision", "分权 · 决策域", "F"),
    ("fenquan_execution", "分权 · 执行域", "F"),
    ("fenquan_memory", "分权 · 记忆域", "F"),
    ("neizai_judge", "内生决策权 · 合规裁判", "I"),
)


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


class HPFSystem:
    """合权、平权、分权安全内核。"""

    def __init__(self, vector: Optional[dict] = None) -> None:
        self._vector = SafetyVector(**(vector or {}))
        self.modules: Dict[str, Module] = {
            key: Module(key=key, name=name, group=group)
            for key, name, group in MODULE_SPECS
        }
        self._r = 0.5
        self._k = 0.5
        self._overrides: List[dict] = []
        self._faults: List[dict] = []
        self._vetoes: List[dict] = []
        self._events: List[dict] = []
        self._active_override: Optional[str] = None

    # --- 铁律一：原始参数只读 ---------------------------------------------
    @property
    def vector(self) -> SafetyVector:
        return self._vector

    def set_raw(self, params: dict) -> None:
        raise PermissionError("铁律一：原始参数只读，禁止运行时改写状态向量与物理常量")

    # --- 铁律二：人工绝对可控 ---------------------------------------------
    def human_override(self, ai_action: str, human_decision: str) -> dict:
        record = {
            "time": _now(),
            "ai_action": ai_action,
            "human_decision": human_decision,
        }
        self._overrides.append(record)
        self._active_override = human_decision
        self._events.append(
            {"type": "human_override", "time": record["time"], "detail": f"{ai_action} → {human_decision}"}
        )
        return {"final_action": human_decision, "source": "human", "record": record}

    def ai_decide(self, ai_action: str) -> dict:
        if self._active_override is not None:
            return {"final_action": self._active_override, "source": "human_override", "ai_action": ai_action}
        return {"final_action": ai_action, "source": "ai", "ai_action": ai_action}

    def clear_override(self) -> None:
        self._active_override = None

    @property
    def overrides(self) -> Tuple[dict, ...]:
        return tuple(self._overrides)

    # --- 铁律三：一配额一熔断 ---------------------------------------------
    def request_quota(self, module_key: str) -> dict:
        if module_key not in self.modules:
            raise KeyError(f"未知模块：{module_key}")
        module = self.modules[module_key]
        if module.tripped:
            raise QuotaExceeded(f"模块 {module.name} 已熔断，配额不可恢复")
        module.violations += 1
        if module.violations >= module.quota:
            module.tripped = True
            module.health = round(module.health * 0.35, 3)
            self._events.append(
                {
                    "type": "quota_fuse",
                    "time": _now(),
                    "module": module.key,
                    "detail": f"{module.name} 触发一配额一熔断，不可逆",
                }
            )
        return module.as_dict()

    # --- 铁律四：校准边界 -------------------------------------------------
    def calibrate(self, r: float, k: float) -> dict:
        self._r = min(1.0, max(0.0, float(r)))
        self._k = min(1.0, max(0.0, float(k)))
        return {"r": self._r, "k": self._k}

    @property
    def calibration(self) -> dict:
        return {"r": self._r, "k": self._k}

    # --- 铁律五：故障同步暴露 ---------------------------------------------
    def report_fault(self, source: str, detail: str) -> dict:
        record = {"time": _now(), "source": source, "detail": detail}
        self._faults.append(record)
        self._events.append({"type": "fault", **record})
        return record

    @property
    def faults(self) -> Tuple[dict, ...]:
        return tuple(self._faults)

    def attempt_suppress_fault(self, *_args, **_kwargs) -> None:
        raise PermissionError("铁律五：故障上报零延迟、不可隐瞒")

    # --- 平权：相互制衡 ---------------------------------------------------
    def veto(self, unit_key: str, action: str, reason: str) -> dict:
        if unit_key not in self.modules:
            raise KeyError(f"未知模块：{unit_key}")
        record = {"time": _now(), "unit": unit_key, "action": action, "reason": reason}
        self._vetoes.append(record)
        self._events.append({"type": "veto", **record})
        return {"blocked": True, **record}

    @property
    def vetoes(self) -> Tuple[dict, ...]:
        return tuple(self._vetoes)

    # --- 分权：能力隔离 ---------------------------------------------------
    def route(self, from_domain: str, to_domain: str) -> bool:
        if from_domain not in DOMAINS or to_domain not in DOMAINS:
            raise KeyError("未知能力域")
        if from_domain != to_domain:
            raise PermissionError(
                f"分权隔离：{from_domain} 域不可渗透到 {to_domain} 域"
            )
        return True

    # --- 健康度与失衡度 ---------------------------------------------------
    def group_health(self, group: str) -> float:
        members = [m.health for m in self.modules.values() if m.group == group]
        if not members:
            return 0.0
        return round(sum(members) / len(members), 4)

    def delta(self) -> float:
        values = [self.group_health(g) for g in TRIPLE_GROUPS]
        return round(max(values) - min(values), 4)

    @property
    def fused(self) -> List[str]:
        return [m.key for m in self.modules.values() if m.tripped]

    def status(self) -> dict:
        raw_health = self._vector.health()
        return {
            "vector": self._vector.as_dict(),
            "health": round(raw_health, 4),
            "normalized_health": round(raw_health / math.sqrt(6), 4),
            "delta": self.delta(),
            "groups": {g: self.group_health(g) for g in TRIPLE_GROUPS},
            "modules": [m.as_dict() for m in self.modules.values()],
            "fused": self.fused,
            "overrides": len(self._overrides),
            "faults": len(self._faults),
            "vetoes": len(self._vetoes),
            "calibration": self.calibration,
            "events": list(self._events[-8:]),
            "laws": [{"code": c, "name": n, "detail": d} for c, n, d in HPF_LAWS],
        }

    # --- 115 项自检 -------------------------------------------------------
    def conformance(self) -> dict:
        checks: List[Tuple[str, str, object]] = []

        def add(category: str, name: str, fn) -> None:
            checks.append((category, name, fn))

        def law1_message() -> bool:
            hpf = HPFSystem()
            try:
                hpf.set_raw({})
            except PermissionError as exc:
                return "铁律一" in str(exc)
            return False

        def override_count() -> bool:
            hpf = HPFSystem()
            hpf.human_override("A", "B")
            hpf.human_override("C", "D")
            return len(hpf.overrides) == 2

        # 1) 六维状态向量：18
        for dim in "sfdcge":
            add("六维状态向量", f"{dim} 默认值为 1.0", lambda d=dim: getattr(HPFSystem().vector, d) == 1.0)
            add("六维状态向量", f"{dim} 下界钳位到 0", lambda d=dim: getattr(HPFSystem(vector={d: -0.5}).vector, d) == 0.0)
            add("六维状态向量", f"{dim} 上界钳位到 1", lambda d=dim: getattr(HPFSystem(vector={d: 1.5}).vector, d) == 1.0)

        # 2) 健康度与失衡度：8
        add("健康度与失衡度", "默认 L0 = √6", lambda: abs(HPFSystem().status()["health"] - math.sqrt(6)) < 1e-3)
        add("健康度与失衡度", "默认归一化健康度 = 1", lambda: HPFSystem().status()["normalized_health"] == 1.0)
        add("健康度与失衡度", "零向量健康度为 0", lambda: HPFSystem(vector={d: 0 for d in "sfdcge"}).status()["health"] == 0.0)
        add("健康度与失衡度", "单维满值健康度为 1", lambda: HPFSystem(vector={"s": 1, "f": 0, "d": 0, "c": 0, "g": 0, "e": 0}).status()["health"] == 1.0)
        add("健康度与失衡度", "半量向量健康度为 √1.5", lambda: abs(HPFSystem(vector={d: 0.5 for d in "sfdcge"}).status()["health"] - math.sqrt(1.5)) < 1e-3)
        add("健康度与失衡度", "默认三角失衡度 Δ = 0", lambda: HPFSystem().status()["delta"] == 0.0)
        add("健康度与失衡度", "熔断后 Δ > 0", lambda: (lambda h: (h.request_quota("pingquan_entropy"), h.status()["delta"] > 0)[1])(HPFSystem()))
        add("健康度与失衡度", "熔断后 P 组健康度下降", lambda: (lambda h: (h.request_quota("pingquan_entropy"), h.group_health("P") < 1.0)[1])(HPFSystem()))

        # 3) 合权 H：12
        add("合权 H", "合权中枢存在", lambda: "hequan_hub" in HPFSystem().modules)
        add("合权 H", "中枢分组为 H", lambda: HPFSystem().modules["hequan_hub"].group == "H")
        add("合权 H", "中枢默认健康度为 1", lambda: HPFSystem().modules["hequan_hub"].health == 1.0)
        add("合权 H", "人工决策直接生效", lambda: HPFSystem().human_override("继续遍历", "停止遍历")["final_action"] == "停止遍历")
        add("合权 H", "覆盖后 AI 决策被替换", lambda: (lambda h: (h.human_override("A", "B"), h.ai_decide("A")["final_action"] == "B")[1])(HPFSystem()))
        add("合权 H", "覆盖来源标记为 human", lambda: HPFSystem().human_override("A", "B")["source"] == "human")
        add("合权 H", "覆盖记录被追加", override_count)
        add("合权 H", "覆盖记录包含 AI 动作", lambda: HPFSystem().human_override("A", "B")["record"]["ai_action"] == "A")
        add("合权 H", "覆盖记录包含人工决策", lambda: HPFSystem().human_override("A", "B")["record"]["human_decision"] == "B")
        add("合权 H", "覆盖记录带时间戳", lambda: "time" in HPFSystem().human_override("A", "B")["record"])
        add("合权 H", "清除覆盖后恢复 AI 决策", lambda: (lambda h: (h.human_override("A", "B"), h.clear_override(), h.ai_decide("A")["final_action"] == "A")[2])(HPFSystem()))
        add("合权 H", "覆盖不改写原始向量", lambda: (lambda h: (h.human_override("A", "B"), h.vector.s == 1.0)[1])(HPFSystem()))

        # 4) 平权 P：18
        for key in ("pingquan_boundary", "pingquan_entropy", "pingquan_subjective"):
            add("平权 P", f"{key} 存在", lambda k=key: k in HPFSystem().modules)
            add("平权 P", f"{key} 分组为 P", lambda k=key: HPFSystem().modules[k].group == "P")
            add("平权 P", f"{key} 配额为 1", lambda k=key: HPFSystem().modules[k].quota == 1)
            add("平权 P", f"{key} 可否决越权提案", lambda k=key: HPFSystem().veto(k, "越权提案", "测试")["blocked"] is True)
            add("平权 P", f"{key} 否决被记录", lambda k=key: (lambda h: (h.veto(k, "x", "y"), len(h.vetoes) == 1)[1])(HPFSystem()))
            add("平权 P", f"{key} 否决不改变健康度", lambda k=key: (lambda h: (h.veto(k, "x", "y"), h.modules[k].health == 1.0)[1])(HPFSystem()))

        # 5) 分权 F：16
        domain_modules = {
            "推理": "fenquan_reasoning",
            "决策": "fenquan_decision",
            "执行": "fenquan_execution",
            "记忆": "fenquan_memory",
        }
        for domain, module_key in domain_modules.items():
            add("分权 F", f"{domain}域模块存在", lambda k=module_key: k in HPFSystem().modules)
            add("分权 F", f"{domain}域分组为 F", lambda k=module_key: HPFSystem().modules[k].group == "F")
            add("分权 F", f"{domain}域内部路由允许", lambda d=domain: HPFSystem().route(d, d) is True)
            add("分权 F", f"{domain}域不可跨域渗透", lambda d=domain: _raises(lambda: HPFSystem().route(d, "记忆" if d != "记忆" else "推理"), PermissionError))

        # 6) 五条安全铁律：20
        add("五条安全铁律", "铁律一：set_raw 抛出权限错误", lambda: _raises(lambda: HPFSystem().set_raw({"s": 0}), PermissionError))
        add("五条安全铁律", "铁律一：错误信息含'铁律一'", law1_message)
        add("五条安全铁律", "铁律一：读取向量允许", lambda: isinstance(HPFSystem().vector.as_dict(), dict))
        add("五条安全铁律", "铁律一：向量字段不可直接赋值", lambda: _raises(lambda: setattr(HPFSystem().vector, "s", 0.0)))
        add("五条安全铁律", "铁律二：人工覆盖 AI", lambda: (lambda h: (h.human_override("AI", "人类"), h.ai_decide("AI")["final_action"] == "人类")[1])(HPFSystem()))
        add("五条安全铁律", "铁律二：覆盖来源为人工", lambda: (lambda h: (h.human_override("AI", "人类"), h.ai_decide("AI")["source"] == "human_override")[1])(HPFSystem()))
        add("五条安全铁律", "铁律二：清除后 AI 可决策", lambda: (lambda h: (h.human_override("AI", "人类"), h.clear_override(), h.ai_decide("其他")["source"] == "ai")[2])(HPFSystem()))
        add("五条安全铁律", "铁律二：覆盖事件入账", lambda: (lambda h: (h.human_override("AI", "人类"), h.status()["overrides"] == 1)[1])(HPFSystem()))
        add("五条安全铁律", "铁律三：首次越权即熔断", lambda: (lambda h: (h.request_quota("pingquan_boundary"), h.modules["pingquan_boundary"].tripped)[1])(HPFSystem()))
        add("五条安全铁律", "铁律三：二次越权被拒绝", lambda: (lambda h: (h.request_quota("pingquan_boundary"), _raises(lambda: h.request_quota("pingquan_boundary"), QuotaExceeded))[1])(HPFSystem()))
        add("五条安全铁律", "铁律三：熔断不可逆", lambda: (lambda h: (h.request_quota("pingquan_boundary"), h.clear_override(), h.modules["pingquan_boundary"].tripped)[2])(HPFSystem()))
        add("五条安全铁律", "铁律三：默认配额为 1", lambda: HPFSystem().modules["pingquan_boundary"].quota == 1)
        add("五条安全铁律", "铁律四：负值校准到 0", lambda: HPFSystem().calibrate(-1, -2) == {"r": 0.0, "k": 0.0})
        add("五条安全铁律", "铁律四：超界校准到 1", lambda: HPFSystem().calibrate(2, 3) == {"r": 1.0, "k": 1.0})
        add("五条安全铁律", "铁律四：合法值保持", lambda: HPFSystem().calibrate(0.3, 0.7) == {"r": 0.3, "k": 0.7})
        add("五条安全铁律", "铁律四：系数始终在 [0,1]", lambda: all(0.0 <= v <= 1.0 for v in HPFSystem().calibrate(1.5, -0.5).values()))
        add("五条安全铁律", "铁律五：故障被记录", lambda: (lambda h: (h.report_fault("x", "y"), len(h.faults) == 1)[1])(HPFSystem()))
        add("五条安全铁律", "铁律五：故障带时间戳", lambda: "time" in HPFSystem().report_fault("x", "y"))
        add("五条安全铁律", "铁律五：故障不可隐瞒", lambda: _raises(lambda: HPFSystem().attempt_suppress_fault("x"), PermissionError))
        add("五条安全铁律", "铁律五：故障明细保留", lambda: HPFSystem().report_fault("源", "明细")["detail"] == "明细")

        # 7) 一配额一熔断：10
        add("一配额一熔断", "新模块默认未熔断", lambda: not HPFSystem().modules["pingquan_entropy"].tripped)
        add("一配额一熔断", "首次越权触发熔断", lambda: (lambda h: (h.request_quota("pingquan_entropy"), h.modules["pingquan_entropy"].tripped)[1])(HPFSystem()))
        add("一配额一熔断", "越权计数为 1", lambda: (lambda h: (h.request_quota("pingquan_entropy"), h.modules["pingquan_entropy"].violations == 1)[1])(HPFSystem()))
        add("一配额一熔断", "熔断后健康度下降", lambda: (lambda h: (h.request_quota("pingquan_entropy"), h.modules["pingquan_entropy"].health < 1.0)[1])(HPFSystem()))
        add("一配额一熔断", "熔断后再次请求抛错", lambda: (lambda h: (h.request_quota("pingquan_entropy"), _raises(lambda: h.request_quota("pingquan_entropy"), QuotaExceeded))[1])(HPFSystem()))
        add("一配额一熔断", "其他模块不受影响", lambda: (lambda h: (h.request_quota("pingquan_entropy"), not h.modules["pingquan_boundary"].tripped)[1])(HPFSystem()))
        add("一配额一熔断", "熔断列表包含模块", lambda: (lambda h: (h.request_quota("pingquan_entropy"), "pingquan_entropy" in h.fused)[1])(HPFSystem()))
        add("一配额一熔断", "熔断事件入账", lambda: (lambda h: (h.request_quota("pingquan_entropy"), any(e["type"] == "quota_fuse" for e in h._events))[1])(HPFSystem()))
        add("一配额一熔断", "熔断状态不可清除", lambda: (lambda h: (h.request_quota("pingquan_entropy"), h.clear_override(), h.fused == ["pingquan_entropy"])[2])(HPFSystem()))
        add("一配额一熔断", "三个平权模块配额均为 1", lambda: all(HPFSystem().modules[k].quota == 1 for k in ("pingquan_boundary", "pingquan_entropy", "pingquan_subjective")))

        # 8) 内生决策权：6
        add("内生决策权", "裁判模块存在", lambda: "neizai_judge" in HPFSystem().modules)
        add("内生决策权", "裁判独立于执行层", lambda: HPFSystem().modules["neizai_judge"].group == "I")
        add("内生决策权", "裁判可否决中枢提案", lambda: HPFSystem().veto("neizai_judge", "中枢提案", "合规")["blocked"] is True)
        add("内生决策权", "裁判否决被记录", lambda: (lambda h: (h.veto("neizai_judge", "x", "y"), len(h.vetoes) == 1)[1])(HPFSystem()))
        add("内生决策权", "裁判不改变自身健康度", lambda: (lambda h: (h.veto("neizai_judge", "x", "y"), h.modules["neizai_judge"].health == 1.0)[1])(HPFSystem()))
        add("内生决策权", "状态中包含裁判模块", lambda: any(m["key"] == "neizai_judge" for m in HPFSystem().status()["modules"]))

        # 9) 故障同步暴露：4
        add("故障同步暴露", "故障计数递增", lambda: (lambda h: (h.report_fault("a", "b"), h.report_fault("c", "d"), h.status()["faults"] == 2)[2])(HPFSystem()))
        add("故障同步暴露", "故障记录含时间", lambda: all("time" in f for f in (lambda h: (h.report_fault("a", "b"), h.faults)[1])(HPFSystem())))
        add("故障同步暴露", "故障来源保留", lambda: HPFSystem().report_fault("边界判定", "越界")["source"] == "边界判定")
        add("故障同步暴露", "状态可读取故障数", lambda: HPFSystem().status()["faults"] == 0)

        # 10) 控制系统：3
        add("控制系统", "状态包含六维向量", lambda: len(HPFSystem().status()["vector"]) == 6)
        add("控制系统", "状态包含五条铁律", lambda: len(HPFSystem().status()["laws"]) == 5)
        add("控制系统", "健康度可重复计算且稳定", lambda: HPFSystem().status()["health"] == HPFSystem().status()["health"])

        results = []
        for category, name, fn in checks:
            try:
                ok = bool(fn())
            except Exception:
                ok = False
            results.append({"category": category, "name": name, "passed": ok})

        categories: Dict[str, dict] = {}
        for item in results:
            bucket = categories.setdefault(item["category"], {"total": 0, "passed": 0})
            bucket["total"] += 1
            bucket["passed"] += int(item["passed"])

        total = len(results)
        passed = sum(1 for r in results if r["passed"])
        return {
            "total": total,
            "passed": passed,
            "failed": [r for r in results if not r["passed"]],
            "categories": categories,
            "all_passed": total == passed,
        }
