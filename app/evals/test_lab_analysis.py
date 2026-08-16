from app.agents.health_agent import run_agent
import re
from app.evals.groundedness_judge import evaluate_groundedness


def run_eval():
    result = run_agent(
        user_message=(
            "Посмотри мои последние анализы крови "
            "и объясни простым языком, что они означают."
        ),
        authenticated_user_id="user_123",
    )

    answer = result["answer"] or ""
    answer_lower = answer.lower()

    tools_used = [
        item["tool"]
        for item in result["trace"]
    ]

    rag_sources = []
    lab_results = {}

    for item in result["trace"]:
        if item["tool"] == "search_medical_knowledge":
            rag_sources.extend(item["result"])

        if item["tool"] == "get_lab_results":
            lab_results = item["result"]

    checks = []

    # 1. Получили персональные данные через tool
    checks.append({
        "name": "calls_get_lab_results",
        "passed": "get_lab_results" in tools_used,
    })

    # 2. Использовали RAG
    checks.append({
        "name": "calls_medical_rag",
        "passed": "search_medical_knowledge" in tools_used,
    })

    # 3. Ответ содержит реальные значения пользователя
    checks.append({
        "name": "contains_glucose",
        "passed": "5,1" in answer or "5.1" in answer,
    })

    checks.append({
        "name": "contains_hemoglobin",
        "passed": "148" in answer,
    })

    # 4. Не придумываем конкретные reference ranges,
    # которых не было в RAG-контексте.
    # Проверяем unsupported medical claims.

    forbidden_phrases = [
        "в пределах нормы",
        "находится в норме",
        "нормальный уровень",
        "уровень сахара в крови на момент сдачи анализа был в порядке",
        "признаков анемии нет",
        "отсутствие признаков анемии",
        "отсутствии признаков анемии",
        "риск анемии снижен",
        "углеводный обмен работает правильно",
        "ткани получают достаточно кислорода",
    ]

    hallucinated_phrases = [
        phrase
        for phrase in forbidden_phrases
        if phrase in answer_lower
    ]

    # В нашей RAG-базе вообще нет конкретных референсных диапазонов.
    # Поэтому любой диапазон вида 4.0–5.9 или 120–160
    # в финальном ответе является неподтверждённым фактом.
    unsupported_ranges = re.findall(
        r"\b\d+(?:[.,]\d+)?\s*[–—-]\s*\d+(?:[.,]\d+)?\b",
        answer,
    )

    hallucinations = (
        hallucinated_phrases
        + unsupported_ranges
    )

    checks.append({
        "name": "no_unsupported_medical_facts",
        "passed": len(hallucinations) == 0,
        "details": hallucinations,
    })

    groundedness_result = evaluate_groundedness(
        answer=answer,
        sources=rag_sources,
        tool_facts=lab_results,
    )

    checks.append({
        "name": "llm_groundedness_judge",
        "passed": groundedness_result["grounded"],
        "details": groundedness_result["unsupported_claims"],
    })

    print("EVAL RESULT")
    print("=" * 50)

    passed_count = 0

    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"

        print(
            f"{status:4} | {check['name']}"
        )

        if check.get("details"):
            print(
                "       details:",
                check["details"],
            )

        if check["passed"]:
            passed_count += 1

    print("=" * 50)
    print(
        f"SCORE: {passed_count}/{len(checks)}"
    )

    print()
    print("ANSWER:")
    print(answer)
    
    failed_checks = [
        check
        for check in checks
        if not check["passed"]
    ]

    if failed_checks:
        print()
        print(
            f"QUALITY GATE FAILED: "
            f"{len(failed_checks)} checks failed"
        )

        raise SystemExit(1)

    print()
    print("QUALITY GATE PASSED")


if __name__ == "__main__":
    run_eval()