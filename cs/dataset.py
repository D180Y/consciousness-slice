"""真实科学史案例数据集加载与校验。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .layers import ProblemDynamics, VariableExtractor

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "science_revolutions.json"

REQUIRED_CASE_KEYS = (
    "id",
    "title",
    "domain",
    "period",
    "old_paradigm",
    "variables",
    "candidate_paradigm",
)
REQUIRED_VARIABLE_KEYS = (
    "name",
    "R",
    "O",
    "M",
    "C",
    "N",
    "role",
    "anomaly_evidence",
    "paradigm_concept",
    "background",
    "predicted",
    "observed",
    "scale",
)
ROLES = ("observation", "concept", "method")
CONCEPT_STATUSES = ("old", "new", "neutral")
REQUIRED_ANCHOR_KEYS = (
    "quantity",
    "unit",
    "predicted_raw",
    "observed_raw",
    "scale_raw",
)
ANCHOR_TOLERANCE = 0.005


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    domain: str
    period: str
    old_paradigm: str
    pressure: float
    variables: tuple
    candidate_paradigm: dict
    outcome: str
    references: tuple

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "domain": self.domain,
            "period": self.period,
            "old_paradigm": self.old_paradigm,
            "pressure": self.pressure,
            "variables": [dict(v) for v in self.variables],
            "candidate_paradigm": dict(self.candidate_paradigm),
            "outcome": self.outcome,
            "references": list(self.references),
        }


def _validate_anchor(item: dict, contradiction: float, case_id: str) -> None:
    """校验可选的量化锚定元数据。

    anchor.type = "measured" 表示该变量的 predicted/observed/scale 来自真实
    测量值，此时必须给出原始量，并且原始残差要与归一化残差一致；缺省视为
    "proxy"（历史重建的归一化代理值）。
    """
    anchor = item.get("anchor")
    if anchor is None:
        return
    if not isinstance(anchor, dict):
        raise ValueError(f"案例 {case_id} 的变量 {item['name']} 的 anchor 必须是对象")
    kind = anchor.get("type", "measured")
    if kind not in ("measured", "proxy"):
        raise ValueError(f"案例 {case_id} 的变量 {item['name']} 的 anchor.type 非法：{kind}")
    if kind == "proxy":
        return
    for key in REQUIRED_ANCHOR_KEYS:
        if key not in anchor:
            raise ValueError(f"案例 {case_id} 的变量 {item['name']} 的 anchor 缺少字段：{key}")
    scale_raw = float(anchor["scale_raw"])
    if scale_raw <= 0:
        raise ValueError(f"案例 {case_id} 的变量 {item['name']} 的 anchor.scale_raw 必须大于 0")
    raw_residual = min(
        1.0,
        abs(float(anchor["observed_raw"]) - float(anchor["predicted_raw"])) / scale_raw,
    )
    if abs(raw_residual - contradiction) > ANCHOR_TOLERANCE:
        raise ValueError(
            f"案例 {case_id} 的变量 {item['name']} 锚定残差 {raw_residual:.4f} "
            f"与归一化残差 {contradiction:.4f} 不一致"
        )


def _validate_variable(item: dict, case_id: str) -> None:
    for key in REQUIRED_VARIABLE_KEYS:
        if key not in item:
            raise ValueError(f"案例 {case_id} 的变量缺少字段：{key}")
    if item["role"] not in ROLES:
        raise ValueError(f"案例 {case_id} 的变量角色非法：{item['role']}")
    if item["paradigm_concept"] not in CONCEPT_STATUSES:
        raise ValueError(
            f"案例 {case_id} 的变量范式概念非法：{item['paradigm_concept']}"
        )
    if not isinstance(item["anomaly_evidence"], bool):
        raise ValueError(f"案例 {case_id} 的 anomaly_evidence 必须是布尔值")
    if item["role"] != "concept" and item["paradigm_concept"] != "neutral":
        raise ValueError(
            f"案例 {case_id} 的变量 {item['name']} 不是 concept，"
            f"paradigm_concept 必须为 neutral"
        )
    if item["anomaly_evidence"] and item["role"] != "observation":
        raise ValueError(
            f"案例 {case_id} 的变量 {item['name']} 不是 observation，不能标记为异常证据"
        )
    # 兼容字段：仅由 anomaly_evidence 派生，不再作为独立标注
    item["label"] = "anomaly" if item["anomaly_evidence"] else "knowledge"
    item["eligible"] = item["role"] == "observation"
    for key in "ROMCN":
        value = float(item[key])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"案例 {case_id} 的变量 {item['name']} 字段 {key} 越界：{value}")
    for key in ("background", "predicted", "observed"):
        value = float(item[key])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"案例 {case_id} 的变量 {item['name']} 字段 {key} 越界：{value}")
    if float(item["scale"]) <= 0:
        raise ValueError(f"案例 {case_id} 的变量 {item['name']} 的 scale 必须大于 0")
    VariableExtractor.score(item["R"], item["O"], item["M"], item["C"], item["N"])
    if item["eligible"]:
        contradiction = VariableExtractor.residual_contradiction(
            item["predicted"], item["observed"], item["scale"]
        )
        _validate_anchor(item, contradiction, case_id)
    elif item.get("anchor"):
        raise ValueError(
            f"案例 {case_id} 的变量 {item['name']} 不是 observation，不能带量化锚定"
        )


def _validate_case(item: dict) -> Case:
    for key in REQUIRED_CASE_KEYS:
        if key not in item:
            raise ValueError(f"案例缺少字段：{key}")
    case_id = item["id"]
    if not item["variables"]:
        raise ValueError(f"案例 {case_id} 没有变量")
    for variable in item["variables"]:
        _validate_variable(variable, case_id)
    evidence_count = sum(1 for variable in item["variables"] if variable["anomaly_evidence"])
    if evidence_count != 1:
        raise ValueError(
            f"案例 {case_id} 必须恰好有一个 anomaly_evidence=true 的观测变量，"
            f"当前 {evidence_count} 个"
        )
    paradigm = item["candidate_paradigm"]
    for key in ("name", "coverage", "extension", "testability"):
        if key not in paradigm:
            raise ValueError(f"案例 {case_id} 的候选范式缺少字段：{key}")
    for key in ("coverage", "extension", "testability"):
        if not 0.0 <= float(paradigm[key]) <= 1.0:
            raise ValueError(f"案例 {case_id} 的候选范式字段 {key} 越界")
    ProblemDynamics.evaluate_paradigm(
        paradigm["coverage"], paradigm["extension"], paradigm["testability"]
    )
    return Case(
        id=case_id,
        title=item["title"],
        domain=item["domain"],
        period=item["period"],
        old_paradigm=item["old_paradigm"],
        pressure=float(item.get("pressure", 0.5)),
        variables=tuple(dict(v) for v in item["variables"]),
        candidate_paradigm=dict(paradigm),
        outcome=item.get("outcome", "范式革命"),
        references=tuple(item.get("references", ())),
    )


def load_dataset(path: Optional[Path] = None) -> dict:
    data_path = Path(path) if path else DEFAULT_DATA_PATH
    with data_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("数据集必须包含非空的 cases 列表")
    cases = [_validate_case(item) for item in raw_cases]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("案例 id 重复")
    return {
        "version": payload.get("version", "unknown"),
        "title": payload.get("title", "科学史案例集"),
        "note": payload.get("note", ""),
        "cases": cases,
    }


def _contradiction(variable: dict) -> Optional[float]:
    if not variable.get("eligible"):
        return None
    return VariableExtractor.residual_contradiction(
        variable["predicted"], variable["observed"], variable["scale"]
    )


def dataset_summary(cases: List[Case]) -> dict:
    variables = [variable for case in cases for variable in case.variables]
    anchored = sum(
        1 for variable in variables if (variable.get("anchor") or {}).get("type") == "measured"
    )
    return {
        "sample_size": len(cases),
        "variable_count": len(variables),
        "anchored_variables": anchored,
        "proxy_variables": len(variables) - anchored,
        "observation_count": sum(1 for v in variables if v["role"] == "observation"),
        "concept_count": sum(1 for v in variables if v["role"] == "concept"),
        "method_count": sum(1 for v in variables if v["role"] == "method"),
        "evidence_count": sum(1 for v in variables if v["anomaly_evidence"]),
        "old_concept_count": sum(
            1 for v in variables if v["role"] == "concept" and v["paradigm_concept"] == "old"
        ),
        "new_concept_count": sum(
            1 for v in variables if v["role"] == "concept" and v["paradigm_concept"] == "new"
        ),
        "cases": [
            {
                "id": case.id,
                "title": case.title,
                "domain": case.domain,
                "period": case.period,
                "old_paradigm": case.old_paradigm,
                "pressure": case.pressure,
                "knowledge_count": sum(1 for v in case.variables if v["label"] == "knowledge"),
                "anomaly_count": sum(1 for v in case.variables if v["label"] == "anomaly"),
                "observation_count": sum(
                    1 for v in case.variables if v["role"] == "observation"
                ),
                "concept_count": sum(1 for v in case.variables if v["role"] == "concept"),
                "method_count": sum(1 for v in case.variables if v["role"] == "method"),
                "evidence_count": sum(
                    1 for v in case.variables if v["anomaly_evidence"]
                ),
                "paradigm": case.candidate_paradigm["name"],
                "outcome": case.outcome,
                "variables": [
                    {
                        "name": v["name"],
                        "role": v["role"],
                        "anomaly_evidence": v["anomaly_evidence"],
                        "paradigm_concept": v["paradigm_concept"],
                        "eligible": v["eligible"],
                        "label": v["label"],
                        "score": VariableExtractor.score(v["R"], v["O"], v["M"], v["C"], v["N"]),
                        "background": v["background"],
                        "predicted": v["predicted"],
                        "observed": v["observed"],
                        "scale": v["scale"],
                        "contradiction": _contradiction(v),
                        "source": v.get("source", ""),
                        "anchor_type": (v.get("anchor") or {}).get("type", "proxy"),
                        "anchor": v.get("anchor"),
                    }
                    for v in case.variables
                ],
            }
            for case in cases
        ],
    }
