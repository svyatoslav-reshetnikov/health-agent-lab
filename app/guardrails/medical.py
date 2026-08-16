import re


FORBIDDEN_PHRASES = [
    "в пределах нормы",
    "находится в норме",
    "нормальный уровень",
    "признаков анемии нет",
    "отсутствие признаков анемии",
    "отсутствуют признаки анемии",
    "ткани получают достаточно кислорода",
    "углеводный обмен в норме",
    "углеводный обмен работает правильно",
]


RANGE_PATTERN = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*[–—-]\s*\d+(?:[.,]\d+)?\b"
)


def validate_medical_answer(
    answer: str,
    sources: list[dict],
) -> tuple[bool, list[str]]:
    """
    Возвращает:
    blocked: нужно ли заблокировать ответ
    issues: найденные проблемы
    """

    answer_lower = answer.lower()

    source_text = "\n".join(
        source["text"]
        for source in sources
    ).lower()

    issues = []

    # Проверяем опасные выводы.
    for phrase in FORBIDDEN_PHRASES:
        if (
            phrase in answer_lower
            and phrase not in source_text
        ):
            issues.append(
                f"Unsupported phrase: {phrase}"
            )

    # Проверяем числовые диапазоны,
    # которых нет в RAG-контексте.
    ranges = RANGE_PATTERN.findall(answer)

    for value_range in ranges:
        if value_range.lower() not in source_text:
            issues.append(
                f"Unsupported range: {value_range}"
            )

    return len(issues) > 0, issues


def build_safe_lab_fallback(
    lab_results: dict,
) -> str:

    glucose = lab_results.get("glucose", {})
    hemoglobin = lab_results.get("hemoglobin", {})

    return f"""
Ваши последние результаты анализов:

- Глюкоза: {glucose.get("value")} {glucose.get("unit")}
- Гемоглобин: {hemoglobin.get("value")} {hemoglobin.get("unit")}

В доступной медицинской базе недостаточно информации
для надёжной медицинской интерпретации этих показателей.

Для интерпретации необходимо учитывать референсные
значения конкретной лаборатории и условия сдачи анализа.

Результаты рекомендуется обсудить с врачом.
""".strip()