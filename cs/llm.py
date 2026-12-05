"""DeepSeek / OpenAI 兼容接口 + 可验证回答层。

产品定位：不训练基础模型，而是在现有大模型外包一层“断言核查”，
把回答拆成 source / inference / unverified 三类，降低幻觉。

配置优先级：环境变量 > config.local.json > 默认值。
    DEEPSEEK_API_KEY   必填；缺失时自动进入演示模式
    DEEPSEEK_BASE_URL  默认 https://api.deepseek.com
    DEEPSEEK_MODEL     默认 deepseek-chat
    LLM_MOCK=1         强制演示模式

config.local.json 位于项目根目录，已被 .gitignore 忽略：
    {"api_key": "sk-...", "base_url": "https://api.deepseek.com", "model": "deepseek-chat"}
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.local.json"

SUPPORTS = ("source", "inference", "unverified")


class LLMError(RuntimeError):
    """模型接口或结构化输出失败。"""


@dataclass
class LLMSettings:
    api_key: str
    base_url: str
    model: str
    mock: bool
    timeout: int = 60

    @classmethod
    def from_env(cls) -> "LLMSettings":
        local = _read_local_config()
        api_key = (
            os.environ.get("DEEPSEEK_API_KEY", "").strip()
            or str(local.get("api_key", "")).strip()
        )
        base_url = (
            os.environ.get("DEEPSEEK_BASE_URL", "").strip()
            or str(local.get("base_url", "")).strip()
            or "https://api.deepseek.com"
        )
        model = (
            os.environ.get("DEEPSEEK_MODEL", "").strip()
            or str(local.get("model", "")).strip()
            or "deepseek-chat"
        )
        force_mock = os.environ.get("LLM_MOCK", "").strip().lower() in ("1", "true", "yes")
        force_mock = force_mock or bool(local.get("mock"))
        return cls(
            api_key=api_key,
            base_url=base_url.rstrip("/"),
            model=model,
            mock=force_mock or not api_key,
        )


def _read_local_config() -> Dict[str, object]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def split_sources(text: str, max_sources: int = 12, max_chars: int = 2000) -> List[dict]:
    text = (text or "").strip()
    if not text:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        paragraphs = [text]
    return [
        {"id": f"S{index + 1}", "text": paragraph[:max_chars]}
        for index, paragraph in enumerate(paragraphs[:max_sources])
    ]


def _source_block(sources: Sequence[dict]) -> str:
    if not sources:
        return "无可用资料。"
    return "\n\n".join(f"[{source['id']}] {source['text']}" for source in sources)


def _generation_messages(messages: Sequence[dict], sources: Sequence[dict]) -> List[dict]:
    system = f"""你是「意识切片」认知助手。你的首要目标是降低幻觉，让每条事实性断言都可核查。

可用资料：
{_source_block(sources)}

规则：
1. 只把资料中明确支持的内容标为 source，并在 source_ids 中列出资料编号。
2. 由资料或对话推理得出、但不是资料原文的内容，标为 inference。
3. 没有资料支持、属于常识/猜测/待验证的内容，标为 unverified；不要虚构来源。
4. answer 用中文自然语言回答，可以引用 [S1]；claims 必须覆盖回答中的关键事实性断言。
5. 只输出严格 JSON，不要 Markdown，不要额外解释。

JSON 结构：
{{"answer": "...", "claims": [{{"text": "...", "support": "source|inference|unverified", "source_ids": ["S1"], "confidence": 0.0}}], "open_questions": ["..."]}}"""
    return [{"role": "system", "content": system}, *messages]


def _audit_messages(sources: Sequence[dict], claims: Sequence[dict]) -> List[dict]:
    system = """你是严格的事实核查员。根据资料逐条核查 claim 是否被资料直接支持。

规则：
- 只有资料原文明确支持，才给 supported；
- 资料未提及、或需要额外推理，给 uncertain；
- 与资料矛盾，给 unsupported；
- 不要因为 claim 听起来合理就给 supported。
只输出严格 JSON，不要 Markdown：
{"claims": [{"index": 0, "verdict": "supported|unsupported|uncertain", "reason": "..."}], "overall_confidence": 0.0}"""
    payload = {
        "sources": [{"id": source["id"], "text": source["text"]} for source in sources],
        "claims": [
            {
                "index": index,
                "text": claim["text"],
                "support": claim["support"],
                "source_ids": claim["source_ids"],
            }
            for index, claim in enumerate(claims)
        ],
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _parse_json(content: str) -> dict:
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("模型没有返回 JSON 对象")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"模型返回的 JSON 无法解析：{exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("模型返回的 JSON 顶层必须是对象")
    return data


def _call_json(settings: LLMSettings, messages: Sequence[dict]) -> dict:
    payload = {
        "model": settings.model,
        "messages": list(messages),
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        f"{settings.base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise LLMError(f"模型接口返回 {exc.code}：{body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"无法连接模型接口：{exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMError("模型接口超时") from exc

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("模型响应缺少 choices[0].message.content") from exc
    return _parse_json(content)


def _normalize_claims(raw) -> List[dict]:
    claims = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        support = item.get("support")
        if support not in SUPPORTS:
            support = "unverified"
        source_ids = [
            str(value)
            for value in (item.get("source_ids") or [])
            if isinstance(value, (str, int))
        ]
        if support == "source" and not source_ids:
            support = "unverified"
        try:
            confidence = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        claims.append(
            {
                "text": text,
                "support": support,
                "source_ids": source_ids,
                "confidence": round(min(1.0, max(0.0, confidence)), 3),
                "audit": "unchecked",
            }
        )
    return claims


def _merge_audit(claims: List[dict], audit: dict) -> List[dict]:
    verdicts = {}
    for item in audit.get("claims") or []:
        if isinstance(item, dict) and isinstance(item.get("index"), int):
            verdicts[item["index"]] = item
    merged = []
    for index, claim in enumerate(claims):
        item = verdicts.get(index)
        updated = dict(claim)
        if not item:
            updated["audit"] = "unavailable"
            merged.append(updated)
            continue
        verdict = item.get("verdict")
        reason = str(item.get("reason", ""))[:200]
        updated["audit_reason"] = reason
        if verdict == "unsupported":
            updated["audit"] = "unsupported"
            if updated["support"] == "source":
                updated["support"] = "unverified"
            updated["confidence"] = min(updated["confidence"], 0.35)
        elif verdict == "uncertain":
            updated["audit"] = "uncertain"
            updated["confidence"] = min(updated["confidence"], 0.6)
        else:
            updated["audit"] = "supported"
        merged.append(updated)
    return merged


def _mock_answer(messages: Sequence[dict], sources: Sequence[dict], settings: LLMSettings) -> dict:
    question = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            question = str(message.get("content", ""))[:120]
            break
    claims = []
    if sources:
        claims.append(
            {
                "text": f"资料 [{sources[0]['id']}] 提供了与问题相关的上下文，可作为回答依据。",
                "support": "source",
                "source_ids": [sources[0]["id"]],
                "confidence": 0.9,
                "audit": "mock",
            }
        )
    claims.append(
        {
            "text": "当前回答由演示模式生成，用于验证“断言 + 依据 + 置信度”的输出结构。",
            "support": "inference",
            "source_ids": [],
            "confidence": 0.8,
            "audit": "mock",
        }
    )
    claims.append(
        {
            "text": "未配置 DEEPSEEK_API_KEY，因此没有调用真实大模型。",
            "support": "unverified",
            "source_ids": [],
            "confidence": 0.5,
            "audit": "mock",
        }
    )
    source_note = f"我已读取 {len(sources)} 段资料。" if sources else "当前没有附加资料，所有事实性内容都应按未验证处理。"
    answer = (
        "演示模式：这是可验证回答层的结构示例。"
        f"{source_note}"
        "配置 DEEPSEEK_API_KEY 后，这里会返回真实模型回答，并经过第二遍核查。"
    )
    if question:
        answer = f"关于“{question}”，{answer}"
    return {
        "answer": answer,
        "claims": claims,
        "open_questions": [
            "这条回答中的哪些断言需要外部来源才能确认？",
            "是否存在与资料相矛盾的隐含假设？",
        ],
        "meta": {
            "model": "mock",
            "audit": "mock",
            "mock": True,
            "sources_count": len(sources),
            "settings_model": settings.model,
        },
    }


def generate_verified_answer(
    messages: Sequence[dict],
    sources_text: str = "",
    settings: Optional[LLMSettings] = None,
) -> dict:
    settings = settings or LLMSettings.from_env()
    sources = split_sources(sources_text)
    if settings.mock:
        return _mock_answer(messages, sources, settings)

    generated = _call_json(settings, _generation_messages(messages, sources))
    answer = str(generated.get("answer", "")).strip()
    if not answer:
        raise LLMError("模型没有返回 answer")
    claims = _normalize_claims(generated.get("claims"))
    open_questions = [
        str(item).strip()
        for item in (generated.get("open_questions") or [])
        if str(item).strip()
    ]

    audit_status = "ok"
    overall_confidence = None
    if claims:
        try:
            audit = _call_json(settings, _audit_messages(sources, claims))
            claims = _merge_audit(claims, audit)
            try:
                overall_confidence = round(
                    min(1.0, max(0.0, float(audit.get("overall_confidence", 0.0)))), 3
                )
            except (TypeError, ValueError):
                overall_confidence = None
        except LLMError:
            audit_status = "unavailable"
            for claim in claims:
                claim["audit"] = "unavailable"

    return {
        "answer": answer,
        "claims": claims,
        "open_questions": open_questions,
        "meta": {
            "model": settings.model,
            "audit": audit_status,
            "mock": False,
            "sources_count": len(sources),
            "overall_confidence": overall_confidence,
        },
    }


def status() -> dict:
    settings = LLMSettings.from_env()
    return {
        "configured": bool(settings.api_key),
        "mock": settings.mock,
        "model": settings.model,
        "base_url": settings.base_url,
    }
