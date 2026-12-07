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

from .math_tools import available as math_available
from .math_tools import format_results, run_calls
from .self_loss import dedupe_source_sentences, dedupe_sources

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.local.json"

SUPPORTS = ("source", "inference", "unverified")

SOURCE_CHUNK_CHARS = 6000
MAX_CONTEXT_CHARS = 48000


class LLMError(RuntimeError):
    """模型接口或结构化输出失败。"""


@dataclass
class LLMSettings:
    api_key: str
    base_url: str
    model: str
    mock: bool
    timeout: int = 60
    provider: str = "deepseek"
    json_mode: bool = True
    context_chars: int = MAX_CONTEXT_CHARS
    max_tokens: int = 1600
    num_ctx: int = 16384
    math_tools: bool = True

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
        provider = (
            os.environ.get("LLM_PROVIDER", "").strip()
            or str(local.get("provider", "")).strip()
        )
        if not provider:
            provider = "ollama" if any(key in base_url for key in ("11434", "ollama")) else "deepseek"

        json_mode_raw = os.environ.get("LLM_JSON_MODE", "").strip()
        if json_mode_raw:
            json_mode = json_mode_raw.lower() in ("1", "true", "yes")
        elif "json_mode" in local:
            json_mode = bool(local.get("json_mode"))
        else:
            json_mode = provider not in ("ollama", "local")

        try:
            timeout = int(
                os.environ.get("LLM_TIMEOUT", "").strip()
                or local.get("timeout", 60)
                or 60
            )
        except (TypeError, ValueError):
            timeout = 60

        try:
            context_chars = int(
                os.environ.get("LLM_CONTEXT_CHARS", "").strip()
                or local.get("context_chars", MAX_CONTEXT_CHARS)
                or MAX_CONTEXT_CHARS
            )
        except (TypeError, ValueError):
            context_chars = MAX_CONTEXT_CHARS

        try:
            max_tokens = int(
                os.environ.get("LLM_MAX_TOKENS", "").strip()
                or local.get("max_tokens", 1600)
                or 1600
            )
        except (TypeError, ValueError):
            max_tokens = 1600

        try:
            num_ctx = int(
                os.environ.get("LLM_NUM_CTX", "").strip()
                or local.get("num_ctx", 16384)
                or 16384
            )
        except (TypeError, ValueError):
            num_ctx = 16384

        math_tools_raw = os.environ.get("LLM_MATH_TOOLS", "").strip()
        if math_tools_raw:
            math_tools = math_tools_raw.lower() in ("1", "true", "yes")
        else:
            math_tools = bool(local.get("math_tools", True))

        force_mock = os.environ.get("LLM_MOCK", "").strip().lower() in ("1", "true", "yes")
        force_mock = force_mock or bool(local.get("mock"))
        return cls(
            api_key=api_key,
            base_url=base_url.rstrip("/"),
            model=model,
            mock=force_mock or not api_key,
            timeout=max(5, timeout),
            provider=provider,
            json_mode=json_mode,
            context_chars=max(2000, context_chars),
            max_tokens=max(256, max_tokens),
            num_ctx=max(2048, num_ctx),
            math_tools=math_tools,
        )


def _read_local_config() -> Dict[str, object]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


_SENTENCE_BREAK = re.compile(r"(?<=[。！？!?；;\n])")


def _chunk_paragraph(paragraph: str, max_chars: int) -> List[str]:
    """把超长段落按句子边界切块，避免丢字或截断句子。"""
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    if len(paragraph) <= max_chars:
        return [paragraph]

    chunks: List[str] = []
    current = ""
    for piece in _SENTENCE_BREAK.split(paragraph):
        if not piece:
            continue
        if len(current) + len(piece) <= max_chars:
            current += piece
            continue
        if current:
            chunks.append(current)
            current = ""
        while len(piece) > max_chars:
            chunks.append(piece[:max_chars])
            piece = piece[max_chars:]
        current = piece
    if current:
        chunks.append(current)
    return chunks


def split_sources(
    text: str, max_sources: int = 200, max_chars: int = SOURCE_CHUNK_CHARS
) -> List[dict]:
    """按空行分段，超长段落继续切块，返回带编号的资料来源。"""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks: List[str] = []
    for paragraph in paragraphs:
        chunks.extend(_chunk_paragraph(paragraph, max_chars))
        if len(chunks) >= max_sources:
            break

    return [
        {"id": f"S{index + 1}", "text": chunk}
        for index, chunk in enumerate(chunks[:max_sources])
    ]


def source_stats(sources: Sequence[dict]) -> dict:
    return {
        "count": len(sources),
        "chars": sum(len(source.get("text", "")) for source in sources),
    }


def merge_attached_sources(
    sources: Sequence[dict], attached: Optional[Sequence[dict]] = None
) -> List[dict]:
    """把手填资料与资料库分块合并：去掉重复文本，再按顺序统一编号。"""
    merged = [dict(source) for source in sources]
    seen = {
        _normalize_for_match(source.get("text", ""))
        for source in merged
        if source.get("text")
    }
    for item in attached or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        key = _normalize_for_match(text)
        if key and key in seen:
            continue
        seen.add(key)
        merged.append(
            {
                "text": text,
                "page": item.get("page"),
                "document": str(item.get("document") or ""),
            }
        )
    for index, source in enumerate(merged):
        source["id"] = f"S{index + 1}"
    return merged


def _source_index(sources: Sequence[dict]) -> List[dict]:
    """给前端/报告用的资料索引：编号、来源文档与页码。"""
    return [
        {
            "id": source["id"],
            "document": source.get("document") or "",
            "page": source.get("page"),
            "chars": len(source.get("text", "")),
        }
        for source in sources
    ]


def _tokens(text: str) -> set:
    text = (text or "").lower()
    latin = re.findall(r"[a-z0-9_]{2,}", text)
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    bigrams = ["".join(chinese[i : i + 2]) for i in range(len(chinese) - 1)]
    return set(latin + chinese + bigrams)


def _relevance_tokens(text: str) -> set:
    """只保留中文二元组和英文词，避免单字造成虚假重合。"""
    text = (text or "").lower()
    latin = re.findall(r"[a-z0-9_]{2,}", text)
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    bigrams = ["".join(chinese[i : i + 2]) for i in range(len(chinese) - 1)]
    return set(latin + bigrams)


def source_relevance(sources: Sequence[dict], question: str) -> float:
    query = _relevance_tokens(question)
    if not query:
        return 1.0
    best = 0.0
    for source in sources:
        source_tokens = _relevance_tokens(source.get("text", ""))
        if not source_tokens:
            continue
        best = max(best, len(query & source_tokens) / len(query))
    return round(best, 3)


def select_sources(
    sources: Sequence[dict], question: str, budget: int = MAX_CONTEXT_CHARS
) -> tuple:
    """资料超出上下文预算时，按与问题的词面相关性选取，保持原始顺序。"""
    total = sum(len(source.get("text", "")) for source in sources)
    if total <= budget:
        return list(sources), 0

    query = _tokens(question)
    scored = sorted(
        enumerate(sources),
        key=lambda pair: (-len(_tokens(pair[1].get("text", "")) & query), pair[0]),
    )
    chosen = []
    used = 0
    for index, source in scored:
        size = len(source.get("text", ""))
        if used + size <= budget:
            chosen.append((index, source))
            used += size
    chosen.sort(key=lambda pair: pair[0])
    selected = [source for _, source in chosen]
    return selected, len(sources) - len(selected)


def _source_block(sources: Sequence[dict]) -> str:
    if not sources:
        return "无可用资料。"
    return "\n\n".join(f"[{source['id']}] {source['text']}" for source in sources)


_MATH_HINT = re.compile(
    r"(积分|微分|导数|求导|方程|求解|矩阵|特征值|行列式|线性代数|微积分|极限|级数|"
    r"因式分解|化简|sympy|numpy|∫|∑|√|\d+\s*[\+\-\*/^=]\s*\d+|x\s*\^)"
)


def needs_math(question: str) -> bool:
    return bool(_MATH_HINT.search(question or ""))


def _tool_plan_messages(messages: Sequence[dict]) -> List[dict]:
    question = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            question = str(message.get("content", ""))
            break
    system = """你是数学工具编排器。你的任务不是心算，而是判断是否需要调用 sympy / numpy。

规则：
1. 涉及符号推导、方程求解、微积分、矩阵运算、数值线性代数、统计计算时，必须调用工具。
2. 不要生成任意 Python 代码，只能从允许的 op 中选择。
3. 缺少必要参数时，不要猜，need_tool=false 并在 clarify 中说明。
4. 不需要工具时 need_tool=false。
5. 只输出严格 JSON。

允许的 op：
- sympy：simplify, expand, factor, solve, diff, integrate, limit, series,
  eigenvals, det, inv, latex, evalf
- numpy：det, inv, eig, solve, norm, mean, std, dot, matmul, rank

参数约定：
- 表达式类：{"expr": "x**2", "symbol": "x"}；integrate 另给 "lower"/"upper"；
  limit 给 "point"；series 给 "n"；diff 给 "order"
- sympy 矩阵类（det/inv/eigenvals）：{"matrix": [[1,2],[3,4]]}
- numpy 数组类：{"array": [[1,2],[3,4]]}；solve/dot/matmul 另给 {"b": [...]}

JSON 结构：
{"need_tool": true, "calls": [{"id": "c1", "tool": "sympy", "op": "integrate",
"args": {"expr": "x**2", "symbol": "x", "lower": "0", "upper": "1"}, "reason": "..."}],
"clarify": ""}"""
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


def _plan_tools(settings: "LLMSettings", messages: Sequence[dict]) -> List[dict]:
    plan = _call_json(settings, _tool_plan_messages(messages))
    if not isinstance(plan, dict) or not plan.get("need_tool"):
        return []
    calls = []
    for call in plan.get("calls") or []:
        if not isinstance(call, dict):
            continue
        if call.get("tool") not in ("sympy", "numpy"):
            continue
        if not isinstance(call.get("op"), str) or not call.get("op"):
            continue
        calls.append(call)
    return calls[:4]


def _generation_messages(
    messages: Sequence[dict],
    sources: Sequence[dict],
    note: str = "",
    tool_block: str = "",
) -> List[dict]:
    note_line = f"\n说明：{note}\n" if note else ""
    tool_line = f"\n工具执行结果：\n{tool_block}\n" if tool_block else ""
    tool_rule = (
        "4. 使用工具结果时，support 标为 source，并在 tool_ids 中列出工具编号；"
        "只能引用工具返回值，不得改写；标记为 error 的工具结果不能作为依据，不要引用。\n"
        if tool_block
        else ""
    )
    source_rule = (
        "1. 只把资料中明确支持的内容标为 source，并在 source_ids 中列出资料编号。"
        if sources
        else "1. 当前没有可用资料，所有断言都不要填写 source_ids。"
    )
    system = f"""你是「意识切片」认知助手。你的首要目标是降低幻觉，让每条事实性断言都可核查。
{note_line}{tool_line}
可用资料：
{_source_block(sources)}

规则：
{source_rule}
2. 由资料或对话推理得出、但不是资料原文的内容，标为 inference。
3. 没有资料支持、属于常识/猜测/待验证的内容，标为 unverified；不要虚构来源。
{tool_rule}5. answer 用中文自然语言回答，可以引用 [S1]；claims 必须覆盖回答中的关键事实性断言。
6. 只输出严格 JSON，不要 Markdown，不要额外解释。

JSON 结构：
{{"answer": "...", "claims": [{{"text": "...", "support": "source|inference|unverified", "source_ids": ["S1"], "tool_ids": ["c1"], "confidence": 0.0}}], "open_questions": ["..."]}}"""
    return [{"role": "system", "content": system}, *messages]


def _audit_messages(
    sources: Sequence[dict],
    claims: Sequence[dict],
    tool_results: Optional[Sequence[dict]] = None,
) -> List[dict]:
    system = """你是严格的事实核查员。根据资料和工具结果逐条核查 claim 是否被直接支持。

规则：
- 只有资料原文或工具返回值明确支持，才给 supported；
- supported 必须同时给出 source_id 和 evidence：evidence 是资料原文或工具返回值中的逐字片段（不超过 60 字），不能改写、不能概括；
- 资料编号用 S1、S2；工具结果用 c1、c2；
- 找不到逐字证据、或需要额外推理，给 uncertain；
- 与资料矛盾，给 unsupported；
- 不要因为 claim 听起来合理就给 supported。
只输出严格 JSON，只输出 verdicts 数组，不要重复 claim 原文，不要照抄输入结构：
{"verdicts": [{"index": 0, "verdict": "supported|unsupported|uncertain",
"source_id": "S1 或 c1", "evidence": "原文或工具返回片段", "reason": "..."}],
"overall_confidence": 0.0}"""
    payload = {
        "sources": [{"id": source["id"], "text": source["text"]} for source in sources],
        "tools": [
            {
                "id": result.get("id"),
                "ok": result.get("ok"),
                "result": result.get("result") if result.get("ok") else result.get("error"),
            }
            for result in (tool_results or [])
        ],
        "claims": [
            {
                "index": index,
                "text": claim["text"],
                "support": claim["support"],
                "source_ids": claim["source_ids"],
                "tool_ids": claim.get("tool_ids", []),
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


def _call_ollama(settings: LLMSettings, messages: Sequence[dict]) -> dict:
    """走 Ollama 原生接口，以便按请求设置 num_ctx。"""
    base = settings.base_url
    if base.endswith("/v1"):
        base = base[:-3]
    payload = {
        "model": settings.model,
        "messages": list(messages),
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.2,
            "num_ctx": settings.num_ctx,
            "num_predict": settings.max_tokens,
        },
    }
    request = urllib.request.Request(
        f"{base.rstrip('/')}/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        hint = ""
        if "context size" in body or "context length" in body:
            hint = "本地模型上下文不足，请增大 num_ctx（当前配置 {}）".format(settings.num_ctx)
        raise LLMError(f"Ollama 返回 {exc.code}：{hint or body[:200]}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"无法连接 Ollama：{exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMError("本地模型推理超时，可在配置中增大 timeout") from exc

    content = ""
    if isinstance(data, dict):
        content = str((data.get("message") or {}).get("content", ""))
    if not content:
        raise LLMError("Ollama 没有返回内容")
    return _parse_json(content)


def _call_json(settings: LLMSettings, messages: Sequence[dict]) -> dict:
    if settings.provider == "ollama":
        return _call_ollama(settings, messages)
    payload = {
        "model": settings.model,
        "messages": list(messages),
        "temperature": 0.2,
        "max_tokens": settings.max_tokens,
    }
    if settings.json_mode:
        payload["response_format"] = {"type": "json_object"}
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
        hints = {
            401: "API Key 无效或已过期",
            402: "DeepSeek 账户余额不足，请充值，或设置 LLM_MOCK=1 使用演示模式",
            403: "当前 Key 没有访问该模型的权限",
            429: "请求过于频繁，请稍后重试",
        }
        hint = hints.get(exc.code)
        prefix = f"{hint}（HTTP {exc.code}）" if hint else f"模型接口返回 {exc.code}"
        raise LLMError(f"{prefix}：{body[:200]}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"无法连接模型接口：{exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMError("模型接口超时") from exc

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("模型响应缺少 choices[0].message.content") from exc
    return _parse_json(content)


_HEADING_PREFIX = re.compile(
    r"^(\d+[.、)]|[一二三四五六七八九十]+[、.)]|第[一二三四五六七八九十]+[章节部分])\s*"
)


def _looks_like_heading(text: str) -> bool:
    """过滤“1. 核心定义：”这类章节标题，它们不是可核查的事实断言。"""
    stripped = text.strip()
    if len(stripped) < 4:
        return True
    if stripped.endswith(("：", ":")) and len(stripped) < 30:
        return True
    if _HEADING_PREFIX.match(stripped) and len(stripped) < 40:
        return True
    return False


def _normalize_claims(raw) -> List[dict]:
    claims = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text or _looks_like_heading(text):
            continue
        support = item.get("support")
        if support not in SUPPORTS:
            support = "unverified"
        source_ids = [
            str(value)
            for value in (item.get("source_ids") or [])
            if isinstance(value, (str, int))
        ]
        tool_ids = [
            str(value)
            for value in (item.get("tool_ids") or [])
            if isinstance(value, (str, int))
        ]
        if support == "source" and not source_ids and not tool_ids:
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
                "tool_ids": tool_ids,
                "confidence": round(min(1.0, max(0.0, confidence)), 3),
                "audit": "unchecked",
            }
        )
    return claims


_MATCH_STRIP = re.compile(r"[\s，。！？；：、,.!?;:'\"“”‘’()（）\[\]【】]")


_DASH_UNIFY = re.compile(r"[—–\-―]")


def _normalize_for_match(text: str) -> str:
    # 统一各种破折号（en-dash、em-dash、hyphen）为 hyphen，然后去标点
    text = _DASH_UNIFY.sub("-", text or "")
    return _MATCH_STRIP.sub("", text)


def _evidence_in_source(
    evidence: str,
    source_id: str,
    sources: Optional[Sequence[dict]],
    tool_results: Optional[Sequence[dict]] = None,
) -> bool:
    if not evidence or not source_id:
        return False
    normalized = _normalize_for_match(evidence)
    if not normalized:
        return False
    for result in tool_results or []:
        if str(result.get("id")) == source_id and result.get("ok"):
            if normalized in _normalize_for_match(str(result.get("result", ""))):
                return True
    # 资料证据要求足够的长度，避免“1”这类过短片段造成误判
    if len(normalized) < 4:
        return False
    for source in sources or []:
        if source.get("id") != source_id:
            continue
        return normalized in _normalize_for_match(source.get("text", ""))
    return False


def _tool_evidence_for_claim(
    claim: dict, tool_results: Optional[Sequence[dict]]
) -> tuple:
    """工具返回值若逐字出现在断言里，可跳过模型核查直接确认。"""
    claim_text = _normalize_for_match(claim.get("text", ""))
    if not claim_text:
        return "", ""
    cited = {str(item) for item in claim.get("tool_ids", [])}
    for result in tool_results or []:
        if not result.get("ok") or str(result.get("id")) not in cited:
            continue
        value = str(result.get("result", ""))
        normalized = _normalize_for_match(value)
        if len(normalized) >= 2 and normalized in claim_text:
            return value, str(result.get("id"))
    return "", ""


def _merge_audit(
    claims: List[dict],
    audit: dict,
    sources: Optional[Sequence[dict]] = None,
    tool_results: Optional[Sequence[dict]] = None,
) -> List[dict]:
    verdicts = {}
    for item in audit.get("verdicts") or audit.get("claims") or []:
        if isinstance(item, dict) and isinstance(item.get("index"), int):
            verdicts[item["index"]] = item
    tool_id_set = {str(result.get("id")) for result in tool_results or []}
    merged = []
    for index, claim in enumerate(claims):
        item = verdicts.get(index)
        updated = dict(claim)

        def mark_supported(evidence: str, source_id: str = "") -> None:
            updated["audit"] = "supported"
            updated["evidence"] = evidence[:120]
            if source_id and source_id in tool_id_set:
                updated["tool_ids"] = sorted(set(updated.get("tool_ids", []) + [source_id]))
                # 证据由工具确认时，不保留未经核查的资料编号
                updated["source_ids"] = []
            elif source_id:
                updated["source_ids"] = sorted(set(updated["source_ids"] + [source_id]))
            if updated["support"] != "source":
                updated["support"] = "source"
            updated["confidence"] = min(
                1.0, max(updated["confidence"], 0.9)
            )

        if not item:
            evidence, tool_id = _tool_evidence_for_claim(claim, tool_results)
            if evidence:
                mark_supported(evidence, tool_id)
                updated["audit_reason"] = "工具返回值逐字匹配"
            else:
                updated["audit"] = "unavailable"
            merged.append(updated)
            continue
        verdict = item.get("verdict")
        reason = str(item.get("reason", ""))[:200]
        updated["audit_reason"] = reason

        if verdict == "supported":
            source_id = str(item.get("source_id", "")).strip()
            evidence = str(item.get("evidence", "")).strip()
            if _evidence_in_source(evidence, source_id, sources, tool_results):
                mark_supported(evidence, source_id)
            else:
                fallback, tool_id = _tool_evidence_for_claim(claim, tool_results)
                if fallback:
                    mark_supported(fallback, tool_id)
                    updated["audit_reason"] = "工具返回值逐字匹配"
                else:
                    # 没有逐字原文/工具证据，不允许标记为已支持
                    updated["audit"] = "uncertain"
                    updated["audit_reason"] = "核查未提供可验证的原文证据"
                    updated["confidence"] = min(updated["confidence"], 0.6)
        elif verdict == "unsupported":
            updated["audit"] = "unsupported"
            if updated["support"] == "source":
                updated["support"] = "unverified"
            updated["confidence"] = min(updated["confidence"], 0.35)
        else:
            fallback, tool_id = _tool_evidence_for_claim(claim, tool_results)
            if fallback:
                mark_supported(fallback, tool_id)
                updated["audit_reason"] = "工具返回值逐字匹配"
            else:
                updated["audit"] = "uncertain"
                updated["confidence"] = min(updated["confidence"], 0.6)
        merged.append(updated)
    return merged


def _mock_answer(
    messages: Sequence[dict],
    sources: Sequence[dict],
    settings: LLMSettings,
    note: str = "",
    stats: Optional[dict] = None,
) -> dict:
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
    note_text = f"{note}" if note else ""
    answer = (
        "演示模式：这是可验证回答层的结构示例。"
        f"{source_note}{note_text}"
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
            **(stats or {}),
        },
    }


def generate_verified_answer(
    messages: Sequence[dict],
    sources_text: str = "",
    settings: Optional[LLMSettings] = None,
    attached_sources: Optional[Sequence[dict]] = None,
    dedupe_context: bool = True,
) -> dict:
    settings = settings or LLMSettings.from_env()
    merged_sources = merge_attached_sources(
        split_sources(sources_text), attached_sources
    )
    if dedupe_context:
        chunk_sources, duplicate_sources = dedupe_sources(merged_sources)
        all_sources, dropped_sentences = dedupe_source_sentences(chunk_sources)
    else:
        all_sources = merged_sources
        duplicate_sources = []
        dropped_sentences = []
    for index, source in enumerate(all_sources):
        source["id"] = f"S{index + 1}"
    dedupe_chars = sum(len(source.get("text", "")) for source in duplicate_sources)
    sentence_chars = sum(len(sentence) for sentence in dropped_sentences)
    context_loss = {
        "history_trimmed": 0,
        "history_deduped": 0,
        "source_deduped": len(duplicate_sources),
        "sentence_deduped": len(dropped_sentences),
        "saved_chars": dedupe_chars + sentence_chars,
    }
    question = ""
    for message in reversed(messages):
        if message.get("role") == "user":
            question = str(message.get("content", ""))
            break

    sources, dropped = select_sources(
        all_sources, question, budget=settings.context_chars
    )
    total_chars = sum(len(source["text"]) for source in all_sources)
    stats = {
        "sources_total": len(merged_sources),
        "sources_deduped": len(duplicate_sources),
        "sentences_deduped": len(dropped_sentences),
        "sources_dropped": dropped,
        "source_chars": sum(len(source["text"]) for source in sources),
        "source_index": _source_index(sources),
        "context_loss": context_loss,
    }
    if not all_sources:
        source_warning = "没有附加资料，所有事实性内容都应按未验证处理。"
    elif total_chars < 100:
        source_warning = f"资料只有 {total_chars} 字，回答可能主要来自模型记忆，请谨慎使用。"
    else:
        source_warning = ""
    relevance = source_relevance(all_sources, question) if all_sources else None
    # 短资料（<500 字）阈值放宽到 0.03——通常用户只贴一份完整资料，用代词提问时
    # 词面重合度会偏低（"这项研究"vs"减肥干预"）；真正不相关的资料通常 < 0.03
    # 长资料或多段资料保持 0.1，避免无关论文被放行
    rel_threshold = 0.03 if total_chars < 500 else 0.1
    if all_sources and relevance is not None and relevance < rel_threshold:
        return {
            "answer": (
                "现有资料与这个问题没有明显关联，无法据此回答。"
                "请补充相关论文、摘要或数据后再提问。"
            ),
            "claims": [],
            "open_questions": ["需要补充哪些资料才能回答这个问题？"],
            "meta": {
                "model": settings.model,
                "audit": "skipped",
                "mock": settings.mock,
                "sources_count": len(sources),
                "overall_confidence": None,
                "mismatch": True,
                "relevance": relevance,
                "source_warning": "资料与问题不匹配，已停止生成",
                "source_index": _source_index(sources),
                "context_loss": context_loss,
                **stats,
            },
        }
    stats["relevance"] = relevance
    stats["source_warning"] = source_warning
    notes = []
    if dropped:
        notes.append(f"资料共 {len(all_sources)} 段，因上下文限制按相关性选取 {len(sources)} 段。")
    if source_warning:
        notes.append(source_warning)
    note = " ".join(notes)
    if settings.mock:
        return _mock_answer(messages, sources, settings, note=note, stats=stats)

    tool_results: List[dict] = []
    tools_used: List[dict] = []
    tool_block = ""
    tool_plan = "skipped"
    if settings.math_tools and needs_math(question):
        availability = math_available()
        if not (availability.get("sympy") or availability.get("numpy")):
            tool_plan = "unavailable"
        else:
            try:
                calls = _plan_tools(settings, messages)
            except LLMError:
                calls = []
                tool_plan = "unavailable"
            if calls:
                tool_results = run_calls(calls)
                tool_block = format_results(tool_results)
                tools_used = [
                    {
                        "id": result.get("id"),
                        "tool": str(call.get("tool", "")),
                        "op": str(call.get("op", "")),
                        "ok": bool(result.get("ok")),
                    }
                    for call, result in zip(calls, tool_results)
                ]
                tool_plan = (
                    "ok" if any(result.get("ok") for result in tool_results) else "failed"
                )

    generation_messages = _generation_messages(messages, sources, note, tool_block)
    try:
        generated = _call_json(settings, generation_messages)
    except LLMError:
        if settings.json_mode:
            raise
        # 本地模型首次可能没按 JSON 输出，重试一次
        generated = _call_json(settings, generation_messages)
    answer = str(generated.get("answer", "")).strip()
    if not answer:
        raise LLMError("模型没有返回 answer")
    claims = _normalize_claims(generated.get("claims"))
    known_source_ids = {source["id"] for source in sources}
    known_tool_ids = {
        str(result.get("id")) for result in tool_results if result.get("ok")
    }
    for claim in claims:
        claim["source_ids"] = [
            item for item in claim["source_ids"] if item in known_source_ids
        ]
        claim["tool_ids"] = [item for item in claim["tool_ids"] if item in known_tool_ids]
        if claim["support"] == "source" and not claim["source_ids"] and not claim["tool_ids"]:
            claim["support"] = "unverified"
    open_questions = [
        str(item).strip()
        for item in (generated.get("open_questions") or [])
        if str(item).strip()
    ]

    audit_status = "ok"
    overall_confidence = None
    if claims:
        try:
            audit = _call_json(settings, _audit_messages(sources, claims, tool_results))
            claims = _merge_audit(claims, audit, sources, tool_results)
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
            "tool_plan": tool_plan,
            "tools_used": tools_used,
            **stats,
        },
    }


def status() -> dict:
    settings = LLMSettings.from_env()
    return {
        "configured": bool(settings.api_key),
        "mock": settings.mock,
        "provider": settings.provider,
        "model": settings.model,
        "base_url": settings.base_url,
        "json_mode": settings.json_mode,
        "context_chars": settings.context_chars,
        "num_ctx": settings.num_ctx,
        "math_tools": settings.math_tools,
        "math_available": math_available(),
    }
