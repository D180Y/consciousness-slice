"""把 v1 的单一 label 迁移为 v2 三字段标签体系。

v2 字段：
- role: observation / concept / method
- anomaly_evidence: bool；只有 observation 角色可以为 true
- paradigm_concept: old / new / neutral

旧 label 不再写入数据文件；加载器会据 anomaly_evidence 派生兼容字段 label。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "science_revolutions.json"
TEST_PATH = ROOT / "data" / "science_revolutions_test.json"

SCHEMA = {
    # --- 训练集 ---
    ("quantum", "黑体辐射谱"): ("observation", False, "neutral"),
    ("quantum", "温度"): ("method", False, "neutral"),
    ("quantum", "能量连续假设"): ("concept", False, "old"),
    ("quantum", "对应原理"): ("concept", False, "new"),
    ("quantum", "紫外灾难"): ("observation", True, "neutral"),
    ("quantum", "能量量子化"): ("concept", False, "new"),
    ("relativity", "麦克斯韦方程"): ("concept", False, "old"),
    ("relativity", "光速不变"): ("concept", False, "new"),
    ("relativity", "洛伦兹变换"): ("concept", False, "new"),
    ("relativity", "以太"): ("concept", False, "old"),
    ("relativity", "以太漂移零结果"): ("observation", True, "neutral"),
    ("relativity", "绝对时空"): ("concept", False, "old"),
    ("relativity", "水星近日点进动"): ("observation", True, "neutral"),
    ("oxygen", "燃烧现象"): ("observation", False, "neutral"),
    ("oxygen", "金属煅烧增重"): ("observation", False, "neutral"),
    ("oxygen", "氧气"): ("concept", False, "new"),
    ("oxygen", "热质说"): ("concept", False, "old"),
    ("oxygen", "摩擦生热"): ("observation", True, "neutral"),
    ("oxygen", "燃素说"): ("concept", False, "old"),
    ("oxygen", "燃素负质量"): ("concept", False, "old"),
    ("tectonics", "大陆轮廓吻合"): ("observation", False, "neutral"),
    ("tectonics", "古生物分布"): ("observation", False, "neutral"),
    ("tectonics", "海底扩张"): ("concept", False, "new"),
    ("tectonics", "地幔对流"): ("concept", False, "new"),
    ("tectonics", "大陆漂移驱动力缺失"): ("concept", False, "neutral"),
    ("tectonics", "固定大陆说"): ("concept", False, "old"),
    ("semmelweis", "产褥热死亡率"): ("observation", False, "neutral"),
    ("semmelweis", "尸检带菌传播"): ("concept", False, "new"),
    ("semmelweis", "氯水洗手"): ("method", False, "new"),
    ("semmelweis", "瘴气说"): ("concept", False, "old"),
    ("semmelweis", "洗手后死亡率骤降"): ("observation", True, "neutral"),
    ("pasteur", "微生物普遍存在"): ("observation", False, "neutral"),
    ("pasteur", "鹅颈瓶灭菌"): ("method", False, "new"),
    ("pasteur", "发酵与微生物"): ("observation", False, "neutral"),
    ("pasteur", "自然发生说"): ("concept", False, "old"),
    ("pasteur", "灭菌后无微生物生长"): ("observation", True, "neutral"),
    ("hubble", "星系红移"): ("observation", False, "neutral"),
    ("hubble", "哈勃定律"): ("concept", False, "new"),
    ("hubble", "宇宙膨胀"): ("concept", False, "new"),
    ("hubble", "稳态宇宙"): ("concept", False, "old"),
    ("hubble", "宇宙微波背景"): ("observation", True, "neutral"),
    ("prion", "核酸复制中心法则"): ("concept", False, "old"),
    ("prion", "蛋白质构象"): ("concept", False, "new"),
    ("prion", "传染性蛋白质"): ("concept", False, "new"),
    ("prion", "病原体必有核酸"): ("concept", False, "old"),
    ("prion", "无核酸仍可传染"): ("observation", True, "neutral"),
    ("dna", "肺炎球菌转化"): ("observation", False, "neutral"),
    ("dna", "噬菌体同位素标记"): ("observation", False, "neutral"),
    ("dna", "碱基配对"): ("concept", False, "new"),
    ("dna", "蛋白质遗传说"): ("concept", False, "old"),
    ("dna", "DNA 而非蛋白质携带遗传信息"): ("concept", False, "new"),
    # --- 独立测试集 ---
    ("kepler", "火星轨道观测"): ("observation", False, "neutral"),
    ("kepler", "太阳位于焦点"): ("concept", False, "new"),
    ("kepler", "面积定律"): ("concept", False, "new"),
    ("kepler", "正圆轨道假说"): ("concept", False, "old"),
    ("kepler", "火星位置 8 角分偏差"): ("observation", True, "neutral"),
    ("mendel", "豌豆性状分离"): ("observation", False, "neutral"),
    ("mendel", "显隐性关系"): ("concept", False, "new"),
    ("mendel", "统计方法"): ("method", False, "new"),
    ("mendel", "融合遗传"): ("concept", False, "old"),
    ("mendel", "F2 显性表型 3:1 分离比"): ("observation", True, "neutral"),
    ("faraday", "电流磁效应"): ("observation", False, "neutral"),
    ("faraday", "电磁感应"): ("concept", False, "new"),
    ("faraday", "场与力线"): ("concept", False, "new"),
    ("faraday", "超距作用"): ("concept", False, "old"),
    ("faraday", "感应电流依赖磁通变化"): ("observation", True, "neutral"),
    ("darwin", "加拉帕戈斯雀喙变异"): ("observation", False, "neutral"),
    ("darwin", "化石过渡类型"): ("observation", False, "neutral"),
    ("darwin", "人工选择"): ("concept", False, "new"),
    ("darwin", "物种不变论"): ("concept", False, "old"),
    ("darwin", "适应性变异非随机"): ("concept", False, "new"),
}


def migrate(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    counts = {"observation": 0, "concept": 0, "method": 0, "evidence": 0}
    for case in payload["cases"]:
        for variable in case["variables"]:
            key = (case["id"], variable["name"])
            if key not in SCHEMA:
                raise KeyError(f"缺少标签映射：{key}")
            role, evidence, concept = SCHEMA[key]
            variable.pop("label", None)
            variable["role"] = role
            variable["anomaly_evidence"] = evidence
            variable["paradigm_concept"] = concept
            counts[role] += 1
            counts["evidence"] += int(evidence)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return counts


if __name__ == "__main__":
    for target in (TRAIN_PATH, TEST_PATH):
        result = migrate(target)
        print(f"{target.name}: {result}")
