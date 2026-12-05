"""元认知反思切片（第九切片）。

处理对象是推理过程本身，而非推理对象：
规律提炼 → 必然性追溯 → 逆向验证 → 策略分派。

该切片不进入 18 比特寄存器——它是"反思模型"，不属于八层"思考模型"。
"""

from __future__ import annotations


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


class MetaReflection:
    STAGES = ("规律提炼", "必然性追溯", "逆向验证", "策略分派")

    RULES = {
        "2n+1": {
            "statement": "2n+1 形式的数都是质数",
            "kind": "empirical",
        },
        "F×F": {
            "statement": "两个大于 1 的整数之积必为合数",
            "kind": "definitional",
        },
    }

    def audit_rule(self, rule_id: str) -> dict:
        if rule_id not in self.RULES:
            raise KeyError(f"未知规则：{rule_id}")
        rule = self.RULES[rule_id]
        stages = []

        stages.append(
            {
                "stage": "规律提炼",
                "detail": f"从样本中提炼候选规律：{rule['statement']}",
            }
        )

        if rule_id == "2n+1":
            samples = [2 * n + 1 for n in range(1, 11)]
            counterexample = next((v for v in samples if not _is_prime(v)), None)
            stages.append(
                {
                    "stage": "必然性追溯",
                    "detail": "检查规律是否由定义或已知定理强制成立：2n+1 只约束奇偶性，不约束因数结构。",
                    "counterexample": counterexample,
                }
            )
            stages.append(
                {
                    "stage": "逆向验证",
                    "detail": (
                        f"反例：{counterexample} = 2×4+1，但 {counterexample} = 3×3 是合数，规律被证伪。"
                        if counterexample
                        else "未找到反例。"
                    ),
                    "samples": samples,
                }
            )
            verdict = "经验规则，优先使用但不绝对依赖"
            necessity = False
        else:
            stages.append(
                {
                    "stage": "必然性追溯",
                    "detail": "由乘法定义与算术基本定理严格推出：任何合数都可分解，两个大于 1 的整数之积天然具备非平凡因子。",
                    "counterexample": None,
                }
            )
            stages.append(
                {
                    "stage": "逆向验证",
                    "detail": "不存在反例：若 F = a·b（a,b>1），则 F 至少有 a、b 两个非平凡因子，故必为合数。",
                    "samples": [4, 6, 9, 10, 15],
                }
            )
            verdict = "核心定理，不可动摇"
            necessity = True

        stages.append(
            {
                "stage": "策略分派",
                "detail": (
                    "标记为核心定理：可作为推演链的刚性节点。"
                    if necessity
                    else "标记为经验规则：放入候选层，遇到反例立即降级。"
                ),
                "verdict": verdict,
            }
        )

        return {
            "rule": rule_id,
            "statement": rule["statement"],
            "stages": stages,
            "verdict": verdict,
            "necessity": necessity,
            "counterexample": next(
                (s.get("counterexample") for s in stages if s.get("counterexample")),
                None,
            ),
        }

    def harvest(self) -> dict:
        audits = [self.audit_rule(rule_id) for rule_id in self.RULES]
        return {
            "role": "规律猎手",
            "rules": audits,
            "summary": (
                f"审计 {len(audits)} 条候选规律："
                f"{sum(1 for a in audits if a['necessity'])} 条核心定理，"
                f"{sum(1 for a in audits if not a['necessity'])} 条经验规则。"
            ),
        }

    @staticmethod
    def dispatch(dynamics_phase: str) -> str:
        mapping = {
            "Y 运行期": "常规科学：沿用当前范式，积累变量与样本。",
            "X 异常出现期": "异常捕获：冻结异常，禁止用旧范式强行解释。",
            "Q 问题悬置期": "问题悬置：度量问题体的数量、深度与重要性。",
            "H 新范式生成期": "范式生成：检查覆盖、扩展、可检验三条件。",
            "格式化清扫期": "清扫：对问题体分类处理，记录认知效率跃升。",
        }
        return mapping.get(dynamics_phase, "未知阶段：保持观测，不自动分派策略。")
