import json

from google import genai


client = genai.Client()

MODEL = "gemini-3.5-flash-lite"


def evaluate_groundedness(
    answer: str,
    sources: list[dict],
    tool_facts: dict,
) -> dict:

    source_text = "\n\n".join(
        source["text"]
        for source in sources
    )

    tool_facts_text = json.dumps(
        tool_facts,
        ensure_ascii=False,
        indent=2,
    )

    prompt = f"""
Ты проверяешь groundedness ответа медицинского AI.

Есть два разрешённых источника фактов.

1. ПЕРСОНАЛЬНЫЕ ДАННЫЕ ИЗ BACKEND TOOL:
{tool_facts_text}

Эти данные считаются достоверными.
Числовые значения анализов из этого блока разрешено
использовать в ответе.

2. МЕДИЦИНСКАЯ БАЗА ЗНАНИЙ:
{source_text}

ОТВЕТ AI:
{answer}

Твоя задача:
найди утверждения в ответе AI,
которые НЕ подтверждаются ни персональными данными из tool,
ни медицинской базой знаний.

Правила:
- знания самой модели использовать нельзя;
- фактические значения анализов могут подтверждаться tool;
- медицинские объяснения, нормы, диапазоны, диагнозы
  и медицинские выводы должны подтверждаться
  медицинской базой знаний;
- утверждение может быть медицински правильным,
  но если его нет в разрешённых источниках,
  оно всё равно считается unsupported.

Ответь ТОЛЬКО JSON:

{{
  "grounded": true или false,
  "unsupported_claims": [
    "утверждение 1",
    "утверждение 2"
  ]
}}
"""

    interaction = client.interactions.create(
        model=MODEL,
        input=prompt,
    )

    text = interaction.output_text.strip()

    if text.startswith("```"):
        text = text.replace("```json", "")
        text = text.replace("```", "")
        text = text.strip()

    return json.loads(text)