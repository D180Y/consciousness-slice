"""固化 evidence 规则：每个案例恰好一个决定性异常变量。

同时做三处必要的史料与结构修正：
1. 水星近日点从“以太漂移与狭义相对论”拆成独立案例（牛顿引力 vs 广义相对论）；
2. 板块构造补入海底磁异常条带作为决定性异常；
3. DNA 案例把肺炎球菌转化标为决定性异常；测试集达尔文案例把化石过渡类型标为决定性异常。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "science_revolutions.json"
TEST_PATH = ROOT / "data" / "science_revolutions_test.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    train = load(TRAIN_PATH)
    cases = {case["id"]: case for case in train["cases"]}

    # 1. 拆分水星案例
    relativity = cases["relativity"]
    mercury = next(
        variable
        for variable in relativity["variables"]
        if variable["name"] == "水星近日点进动"
    )
    relativity["variables"] = [
        variable
        for variable in relativity["variables"]
        if variable["name"] != "水星近日点进动"
    ]
    if not any(case["id"] == "mercury" for case in train["cases"]):
        mercury_case = {
            "id": "mercury",
            "title": "水星近日点与广义相对论",
            "domain": "物理学",
            "period": "1859–1915",
            "old_paradigm": "牛顿引力",
            "pressure": 0.8,
            "variables": [
                mercury,
                {
                    "name": "牛顿引力",
                    "R": 0.95,
                    "O": 0.75,
                    "M": 0.9,
                    "C": 0.85,
                    "N": 0.05,
                    "role": "concept",
                    "anomaly_evidence": False,
                    "paradigm_concept": "old",
                    "background": 0.9,
                    "predicted": 0.55,
                    "observed": 0.53,
                    "scale": 1.0,
                    "source": "Newton 1687（革命前属常态科学）",
                },
                {
                    "name": "广义相对论",
                    "R": 0.85,
                    "O": 0.7,
                    "M": 0.85,
                    "C": 0.8,
                    "N": 0.1,
                    "role": "concept",
                    "anomaly_evidence": False,
                    "paradigm_concept": "new",
                    "background": 0.6,
                    "predicted": 0.6,
                    "observed": 0.58,
                    "scale": 1.0,
                    "source": "Einstein 1915",
                },
                {
                    "name": "等效原理",
                    "R": 0.8,
                    "O": 0.7,
                    "M": 0.75,
                    "C": 0.7,
                    "N": 0.1,
                    "role": "concept",
                    "anomaly_evidence": False,
                    "paradigm_concept": "new",
                    "background": 0.6,
                    "predicted": 0.55,
                    "observed": 0.53,
                    "scale": 1.0,
                    "source": "Einstein 1907–1915",
                },
                {
                    "name": "其他行星摄动",
                    "R": 0.85,
                    "O": 0.85,
                    "M": 0.8,
                    "C": 0.75,
                    "N": 0.1,
                    "role": "method",
                    "anomaly_evidence": False,
                    "paradigm_concept": "neutral",
                    "background": 0.7,
                    "predicted": 0.6,
                    "observed": 0.58,
                    "scale": 1.0,
                    "source": "Le Verrier / Newcomb 摄动计算",
                },
            ],
            "candidate_paradigm": {
                "name": "广义相对论",
                "coverage": 0.86,
                "extension": 0.8,
                "testability": 0.78,
                "year": 1915,
                "source": "Einstein 1915",
            },
            "outcome": "范式革命",
        }
        index = next(
            i for i, case in enumerate(train["cases"]) if case["id"] == "relativity"
        )
        train["cases"].insert(index + 1, mercury_case)

    # 2. 板块构造补入决定性异常
    tectonics = cases["tectonics"]
    if not any(variable["name"] == "海底磁异常条带" for variable in tectonics["variables"]):
        tectonics["variables"].insert(
            4,
            {
                "name": "海底磁异常条带",
                "R": 0.8,
                "O": 0.9,
                "M": 0.5,
                "C": 0.6,
                "N": 0.1,
                "role": "observation",
                "anomaly_evidence": True,
                "paradigm_concept": "neutral",
                "background": 0.1,
                "predicted": 0.2,
                "observed": 0.9,
                "scale": 1.0,
                "source": "Vine–Matthews 1963 海底磁异常对称条带",
            },
        )

    # 3. DNA 案例：肺炎球菌转化是决定性异常
    dna = cases["dna"]
    transformation = next(
        variable for variable in dna["variables"] if variable["name"] == "肺炎球菌转化"
    )
    transformation.update(
        {"anomaly_evidence": True, "predicted": 0.2, "observed": 0.8, "scale": 1.0}
    )

    # 4. 测试集达尔文案例：化石过渡类型是决定性异常
    test = load(TEST_PATH)
    darwin = next(case for case in test["cases"] if case["id"] == "darwin")
    fossil = next(
        variable for variable in darwin["variables"] if variable["name"] == "化石过渡类型"
    )
    fossil.update(
        {"anomaly_evidence": True, "predicted": 0.2, "observed": 0.8, "scale": 1.0}
    )

    # 5. 校验每案例恰好一个决定性异常
    for case in train["cases"] + test["cases"]:
        count = sum(1 for variable in case["variables"] if variable["anomaly_evidence"])
        if count != 1:
            raise SystemExit(f"案例 {case['id']} 的 anomaly_evidence 数量为 {count}，应为 1")

    save(TRAIN_PATH, train)
    save(TEST_PATH, test)
    print(
        f"训练集：{len(train['cases'])} 案例 / "
        f"{sum(len(c['variables']) for c in train['cases'])} 变量"
    )
    print(
        f"测试集：{len(test['cases'])} 案例 / "
        f"{sum(len(c['variables']) for c in test['cases'])} 变量"
    )


if __name__ == "__main__":
    main()
