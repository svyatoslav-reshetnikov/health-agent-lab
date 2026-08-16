import json

from google import genai


client = genai.Client()

MODEL = "gemini-3.5-flash-lite"


def evaluate_groundedness(
    answer: str,
    sources: list[dict],
) -> dict:

    source_text = "\n\n".join(
        source["text"]
        for source in sources
    )

    prompt = f"""
Ты проверяешь groundedness ответа медицинского AI.

ИСТОЧНИКИ:
{source_text}

ОТВЕТ AI:
{answer}

Твоя задача:
найди медицинские утверждения в ответе AI,
которые НЕ подтверждаются предоставленными источниками.

Важно:
- знания самой модели использовать нельзя;
- если факт медицински правильный, но его нет в источниках,
  он всё равно считается unsupported;
- значения анализов пользователя проверять не нужно;
- оценивай именно медицинские объяснения, нормы,
  диапазоны, диагнозы и выводы.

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

    # На случай markdown ```json ... ```
    if text.startswith("```"):
        text = text.replace("```json", "")
        text = text.replace("```", "")
        text = text.strip()

    return json.loads(text)