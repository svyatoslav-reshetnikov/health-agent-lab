from google import genai

from app.rag.retriever import search
from app.tools.labs import get_lab_results


client = genai.Client()


def analyze_lab_results(
    authenticated_user_id: str,
) -> dict:

    # Шаг 1.
    # Получаем персональные данные через Tool/API.
    lab_results = get_lab_results(
        authenticated_user_id=authenticated_user_id
    )

    if "error" in lab_results:
        return {
            "answer": "Результаты анализов не найдены.",
            "lab_results": lab_results,
            "sources": [],
        }

    # Шаг 2.
    # Формируем поисковый запрос для медицинской базы знаний.
    indicators = ", ".join(lab_results.keys())

    rag_query = (
        f"Как правильно интерпретировать "
        f"лабораторные показатели: {indicators}?"
    )

    # Шаг 3.
    # Ищем ТОЛЬКО в медицинских рекомендациях.
    #
    # Это важно: персональные данные пользователя
    # не должны случайно попасть сюда как источник знаний.
    search_results = search(
        rag_query,
        document_type="clinical_guideline",
        top_k=3,
    )

    if not search_results:
        return {
            "answer": (
                "Не удалось найти достаточно "
                "релевантной медицинской информации."
            ),
            "lab_results": lab_results,
            "sources": [],
        }

    # Шаг 4.
    # Собираем RAG-контекст.
    context = "\n\n".join(
        f"[Источник: {result['title']}]\n"
        f"{result['text']}"
        for result in search_results
    )

    # Шаг 5.
    # Передаём LLM сразу два разных вида данных:
    #
    # 1. персональные данные из Tool
    # 2. общие знания из RAG

    prompt = f"""
У пользователя следующие результаты анализов:

{lab_results}

Медицинская база знаний:

{context}

Объясни пользователю результаты анализов.

Правила:
- используй медицинские факты только из предоставленного контекста;
- не ставь диагноз;
- не придумывай референсные значения;
- если информации недостаточно, прямо скажи об этом;
- объясняй простым языком;
- рекомендуй обсуждать медицинские выводы с врачом.
"""

    interaction = client.interactions.create(
        model="gemini-3.6-flash",
        input=prompt,
    )

    return {
        "answer": interaction.output_text,
        "lab_results": lab_results,
        "sources": [
            {
                "document_id": result["document_id"],
                "chunk_id": result["chunk_id"],
                "title": result["title"],
                "score": result["score"],
            }
            for result in search_results
        ],
    }