from __future__ import annotations

import json
import re
from typing import Any


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def word_count(text: str) -> int:
    text = normalize_text(text)
    return len(text.split()) if text else 0


def sentence_count(text: str) -> int:
    text = text.strip()
    if not text:
        return 0
    parts = re.split(r"[.!?]+", text)
    parts = [p.strip() for p in parts if p.strip()]
    return len(parts)


def contains_substring_casefold(text: str, needle: str) -> bool:
    return needle.casefold() in text.casefold()


def score_factual(output: str, constraints: dict[str, Any]) -> dict[str, Any]:
    """
    Простая автоматическая проверка короткого фактологического ответа.

    Здесь нет "истинного" semantic eval, но для учебного проекта это полезно:
    можно прозрачно показать, что даже на простых задачах параметры влияют
    на краткость и дисциплину формата.
    """
    must_include = constraints.get("must_include", [])
    forbidden = constraints.get("forbidden", [])
    max_words = constraints.get("max_words")
    max_sentences = constraints.get("max_sentences")

    must_hits = sum(contains_substring_casefold(output, token) for token in must_include)
    forbidden_hits = sum(contains_substring_casefold(output, token) for token in forbidden)
    wc = word_count(output)
    sc = sentence_count(output)

    includes_score = must_hits / max(len(must_include), 1)
    forbidden_score = 1.0 if forbidden_hits == 0 else 0.0
    length_score = 1.0 if (max_words is None or wc <= max_words) else 0.0
    sentence_score = 1.0 if (max_sentences is None or sc <= max_sentences) else 0.0

    overall = 0.45 * includes_score + 0.20 * forbidden_score + 0.20 * length_score + 0.15 * sentence_score

    return {
        "must_hits": must_hits,
        "must_total": len(must_include),
        "forbidden_hits": forbidden_hits,
        "word_count": wc,
        "sentence_count": sc,
        "includes_score": round(includes_score, 4),
        "forbidden_score": round(forbidden_score, 4),
        "length_score": round(length_score, 4),
        "sentence_score": round(sentence_score, 4),
        "overall_score": round(overall, 4),
    }


def extract_json_candidate(text: str) -> str:
    """
    Пытаемся достать JSON даже если модель всё-таки добавила лишний текст.

    Для строгого режима отдельной метрикой проверяем, был ли ответ чистым JSON.
    """
    text = text.strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0).strip() if match else text


def score_json(output: str, constraints: dict[str, Any]) -> dict[str, Any]:
    required_keys = constraints.get("required_keys", [])
    strict_json_only = constraints.get("strict_json_only", True)

    raw = output.strip()
    candidate = extract_json_candidate(raw)
    is_strict_json_only = raw == candidate

    is_valid = False
    parsed: dict[str, Any] | None = None
    try:
        parsed = json.loads(candidate)
        is_valid = isinstance(parsed, dict)
    except Exception:
        parsed = None
        is_valid = False

    present_keys = 0
    non_empty_keys = 0
    if parsed:
        for key in required_keys:
            if key in parsed:
                present_keys += 1
                value = parsed.get(key)
                if value not in (None, "", [], {}):
                    non_empty_keys += 1

    validity_score = 1.0 if is_valid else 0.0
    structure_score = present_keys / max(len(required_keys), 1)
    fill_score = non_empty_keys / max(len(required_keys), 1)
    strict_score = 1.0 if (not strict_json_only or is_strict_json_only) else 0.0

    overall = 0.40 * validity_score + 0.25 * structure_score + 0.20 * fill_score + 0.15 * strict_score

    return {
        "json_valid": is_valid,
        "strict_json_only": is_strict_json_only,
        "required_keys_present": present_keys,
        "required_keys_total": len(required_keys),
        "non_empty_required_keys": non_empty_keys,
        "validity_score": round(validity_score, 4),
        "structure_score": round(structure_score, 4),
        "fill_score": round(fill_score, 4),
        "strict_score": round(strict_score, 4),
        "overall_score": round(overall, 4),
        "parsed_json": parsed,
    }


def score_style(output: str, constraints: dict[str, Any]) -> dict[str, Any]:
    """
    Эвристическая оценка стиля.

    Это не идеальная стилистическая метрика, но она прозрачная и воспроизводимая:
    для учебного проекта важно показать измеримый способ сравнения параметров.
    """
    target_markers = constraints.get("target_markers", [])
    forbidden_markers = constraints.get("forbidden_markers", [])
    min_words = constraints.get("min_words")
    max_words = constraints.get("max_words")

    wc = word_count(output)
    target_hits = sum(contains_substring_casefold(output, token) for token in target_markers)
    forbidden_hits = sum(contains_substring_casefold(output, token) for token in forbidden_markers)

    target_score = target_hits / max(len(target_markers), 1)
    forbidden_score = 1.0 if forbidden_hits == 0 else max(0.0, 1.0 - forbidden_hits / max(len(forbidden_markers), 1))

    length_ok = True
    if min_words is not None and wc < min_words:
        length_ok = False
    if max_words is not None and wc > max_words:
        length_ok = False
    length_score = 1.0 if length_ok else 0.0

    overall = 0.45 * target_score + 0.30 * forbidden_score + 0.25 * length_score

    return {
        "word_count": wc,
        "target_hits": target_hits,
        "target_total": len(target_markers),
        "forbidden_hits": forbidden_hits,
        "target_score": round(target_score, 4),
        "forbidden_score": round(forbidden_score, 4),
        "length_score": round(length_score, 4),
        "overall_score": round(overall, 4),
    }


def score_output(task_type: str, output: str, constraints: dict[str, Any]) -> dict[str, Any]:
    if task_type == "factual":
        return score_factual(output, constraints)
    if task_type == "json":
        return score_json(output, constraints)
    if task_type == "style":
        return score_style(output, constraints)
    raise ValueError(f"Неизвестный тип задачи: {task_type}")
