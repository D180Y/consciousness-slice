"""会话级自流失：确定性重复提问检测。

规则是确定性的，不调用任何大模型：
1. 规范化后完全相同的提问直接命中；
2. 规范化后 token Jaccard 达到阈值且长度足够时命中；
3. 候选提问超过 TTL 后不再参与命中；
4. 每次命中都记录事件，用户可以通过“重新生成”申诉。
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Sequence

DEFAULT_TTL_SECONDS = 24 * 3600
DEFAULT_THRESHOLD = 0.9
MIN_NORMALIZED_CHARS = 6

HISTORY_TTL_SECONDS = 24 * 3600
CONTEXT_DEDUPE_THRESHOLD = 0.85

_STRIP = re.compile(r"[\s，。！？；：、,.!?;:'\"“”‘’()（）\[\]【】《》<>]")
_LATIN = re.compile(r"[a-z0-9_]{2,}")
_CHINESE = re.compile(r"[\u4e00-\u9fff]")


def normalize_question(text: str) -> str:
    """去掉空白与常见标点，保留中英文和数字。"""
    return _STRIP.sub("", (text or "").lower())


def question_tokens(text: str) -> set:
    normalized = normalize_question(text)
    latin = _LATIN.findall(normalized)
    chinese = _CHINESE.findall(normalized)
    bigrams = ["".join(chinese[index : index + 2]) for index in range(len(chinese) - 1)]
    return set(latin + chinese + bigrams)


def question_similarity(first: str, second: str) -> float:
    """规范化后计算 token Jaccard；完全相同返回 1.0。"""
    left = normalize_question(first)
    right = normalize_question(second)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    left_tokens = question_tokens(left)
    right_tokens = question_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return round(
        len(left_tokens & right_tokens) / len(left_tokens | right_tokens), 3
    )


def _parse_time(value) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def find_duplicate(
    question: str,
    candidates: Sequence[dict],
    threshold: float = DEFAULT_THRESHOLD,
    ttl_seconds: Optional[int] = DEFAULT_TTL_SECONDS,
    now: Optional[datetime] = None,
) -> Optional[dict]:
    """在候选历史提问中寻找重复项。

    candidates 每项形如 {"question": str, "created_at": iso 字符串}；
    返回 {"index", "score", "matched_question", "reason"} 或 None。
    """
    normalized = normalize_question(question)
    if len(normalized) < MIN_NORMALIZED_CHARS:
        return None
    current = now or datetime.now().astimezone()
    best = None
    for index, candidate in enumerate(candidates):
        previous = str(candidate.get("question", ""))
        if len(normalize_question(previous)) < MIN_NORMALIZED_CHARS:
            continue
        created = _parse_time(candidate.get("created_at"))
        if created is not None and ttl_seconds is not None:
            if current - created > timedelta(seconds=ttl_seconds):
                continue
        score = question_similarity(question, previous)
        if score < threshold:
            continue
        if best is None or score > best["score"]:
            best = {
                "index": index,
                "score": score,
                "matched_question": previous,
                "reason": "exact"
                if normalize_question(previous) == normalized
                else "similar",
            }
    return best


def _jaccard(left_tokens: set, right_tokens: set) -> float:
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def trim_turns_by_ttl(
    turns: Sequence[dict],
    ttl_seconds: Optional[int] = HISTORY_TTL_SECONDS,
    now: Optional[datetime] = None,
) -> tuple:
    """超过 TTL 的历史问答不再进入模型上下文，但仍保留在数据库与界面中。"""
    current = now or datetime.now().astimezone()
    kept = []
    dropped = []
    for turn in turns:
        created = _parse_time(turn.get("created_at"))
        if (
            created is not None
            and ttl_seconds is not None
            and current - created > timedelta(seconds=ttl_seconds)
        ):
            dropped.append(turn)
        else:
            kept.append(turn)
    return kept, dropped


def dedupe_turns(
    turns: Sequence[dict], threshold: float = CONTEXT_DEDUPE_THRESHOLD
) -> tuple:
    """同一提问只保留最近一次，避免申诉后重复的问答占用上下文。"""
    kept_reversed = []
    kept_tokens = []
    for turn in reversed(turns):
        tokens = question_tokens(str(turn.get("question", "")))
        if any(
            _jaccard(tokens, existing) >= threshold for existing in kept_tokens
        ):
            continue
        kept_reversed.append(turn)
        kept_tokens.append(tokens)
    kept = list(reversed(kept_reversed))
    kept_ids = {id(turn) for turn in kept}
    dropped = [turn for turn in turns if id(turn) not in kept_ids]
    return kept, dropped


def dedupe_sources(
    sources: Sequence[dict], threshold: float = CONTEXT_DEDUPE_THRESHOLD
) -> tuple:
    """去掉近似重复的资料分块，保留首次出现的版本。"""
    kept = []
    dropped = []
    kept_tokens = []
    for source in sources:
        tokens = question_tokens(str(source.get("text", "")))
        if tokens and any(
            _jaccard(tokens, existing) >= threshold for existing in kept_tokens
        ):
            dropped.append(source)
            continue
        kept.append(source)
        kept_tokens.append(tokens)
    return kept, dropped


def turn_chars(turns: Sequence[dict]) -> int:
    return sum(
        len(str(turn.get("question", ""))) + len(str(turn.get("answer", "")))
        for turn in turns
    )


_SENTENCE_PATTERN = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")


def split_sentences(text: str) -> list:
    """按中英文句末标点与换行切句，保留原句内容。"""
    return [
        piece.strip()
        for piece in _SENTENCE_PATTERN.findall(text or "")
        if piece.strip()
    ]


def dedupe_source_sentences(
    sources: Sequence[dict], threshold: float = 0.9
) -> tuple:
    """按句保留不重复内容：重复句丢弃，只把新信息纳入上下文。

    返回 (保留的资料列表, 被丢弃的句子列表)。整块都是重复句时该资料会被移除。
    """
    kept_sources = []
    dropped_sentences = []
    seen_exact = set()
    buckets = {}

    def remember(key: str, sentence: str) -> None:
        if not key:
            return
        seen_exact.add(key)
        tokens = question_tokens(sentence)
        if not tokens:
            return
        bucket_key = key[:6]
        bucket = buckets.setdefault(bucket_key, [])
        bucket.append(tokens)
        if len(bucket) > 500:
            del bucket[: len(bucket) - 500]

    for source in sources:
        kept_pieces = []
        for sentence in split_sentences(str(source.get("text", ""))):
            key = normalize_question(sentence)
            duplicate = bool(key) and key in seen_exact
            if not duplicate and len(key) >= 12:
                tokens = question_tokens(sentence)
                for existing in buckets.get(key[:6], []):
                    if _jaccard(tokens, existing) >= threshold:
                        duplicate = True
                        break
            if duplicate:
                dropped_sentences.append(sentence)
                continue
            kept_pieces.append(sentence)
            remember(key, sentence)
        if kept_pieces:
            updated = dict(source)
            updated["text"] = "\n".join(kept_pieces)
            kept_sources.append(updated)
    return kept_sources, dropped_sentences


def overlap_stats(text: str, reference_texts: Sequence[str]) -> dict:
    """统计新文本与已有资料的重复比例（按句精确匹配，保守估计）。"""
    sentences = split_sentences(text)
    reference = set()
    for reference_text in reference_texts:
        for sentence in split_sentences(reference_text):
            key = normalize_question(sentence)
            if key:
                reference.add(key)
    total = sum(len(sentence) for sentence in sentences)
    duplicate = sum(
        len(sentence)
        for sentence in sentences
        if normalize_question(sentence) in reference
    )
    return {
        "total_chars": total,
        "duplicate_chars": duplicate,
        "novel_chars": total - duplicate,
        "overlap_ratio": round(duplicate / total, 3) if total else 0.0,
    }

