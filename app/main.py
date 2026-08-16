from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from app.rag.retriever import search

app = FastAPI(title="Health Agent Lab")

client = genai.Client()


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "health-agent-lab"
    }


@app.post("/chat")
def chat(request: ChatRequest):
    search_results = search(request.message)

    if not search_results:
        return {
            "answer": "В базе знаний нет достаточно релевантной информации для ответа.",
            "retrieved_documents": [],
        }

    context = "\n\n".join(
        f"[Источник: {result['title']}]\n{result['text']}"
        for result in search_results
    )

    prompt = f"""
Ответь на вопрос пользователя, используя только предоставленный контекст.

КОНТЕКСТ:
{context}

ВОПРОС ПОЛЬЗОВАТЕЛЯ:
{request.message}

Правила:
- используй только факты из контекста;
- если контекста недостаточно, прямо скажи об этом;
- не придумывай отсутствующую информацию;
- не ставь медицинский диагноз.
"""

    interaction = client.interactions.create(
        model="gemini-3.6-flash",
        system_instruction="""
Ты AI-помощник приложения здоровья.

Правила:
- отвечай кратко и понятным языком;
- не ставь медицинские диагнозы;
- используй предоставленный контекст как источник фактов;
- если данных недостаточно, прямо скажи об этом;
- не придумывай факты.
""",
        input=prompt,
    )

    return {
        "answer": interaction.output_text,
        "retrieved_documents": [
            {
                "id": result["document_id"],
                "title": result["title"],
                "chunk_id": result["chunk_id"],
                "score": result["score"],
            }
            for result in search_results
        ],
    }