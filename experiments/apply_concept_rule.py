"""固化 concept 规则：只有 role=concept 可以取 old/new，观测与方法一律 neutral。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATHS = (
    ROOT / "data" / "science_revolutions.json",
    ROOT / "data" / "science_revolutions_test.json",
)


def main() -> None:
    for path in PATHS:
        payload = json.loads(path.read_text(encoding="utf-8"))
        changed = []
        for case in payload["cases"]:
            for variable in case["variables"]:
                if variable["role"] != "concept" and variable["paradigm_concept"] != "neutral":
                    changed.append(f"{case['id']}·{variable['name']}")
                    variable["paradigm_concept"] = "neutral"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{path.name}: 修正 {len(changed)} 项 -> {', '.join(changed) or '无'}")


if __name__ == "__main__":
    main()
