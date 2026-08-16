import json

from google import genai

from app.rag.retriever import search
from app.tools.labs import get_lab_results

from app.guardrails.medical import (
    validate_medical_answer,
    build_safe_lab_fallback,
)


client = genai.Client()

MODEL = "gemini-3.5-flash-lite"


get_lab_results_tool = {
    "type": "function",
    "name": "get_lab_results",
    "description": (
        "Получает последние лабораторные анализы "
        "текущего аутентифицированного пользователя. "
        "Используй этот tool, когда пользователь спрашивает "
        "про свои анализы или просит их интерпретировать."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


search_medical_knowledge_tool = {
    "type": "function",
    "name": "search_medical_knowledge",
    "description": (
        "Ищет релевантную информацию в проверенной "
        "медицинской базе знаний. "
        "Используй для интерпретации медицинских показателей "
        "и получения медицинского контекста."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Поисковый запрос к медицинской базе знаний."
                ),
            }
        },
        "required": ["query"],
    },
}


TOOLS = [
    get_lab_results_tool,
    search_medical_knowledge_tool,
]


def execute_tool(
    name: str,
    arguments: dict,
    authenticated_user_id: str,
):
    if name == "get_lab_results":
        return get_lab_results(
            authenticated_user_id=authenticated_user_id
        )

    if name == "search_medical_knowledge":
        query = arguments["query"]

        results = search(
            query=query,
            document_type="clinical_guideline",
            top_k=3,
        )

        return [
            {
                "title": result["title"],
                "text": result["text"],
                "score": result["score"],
            }
            for result in results
        ]

    raise ValueError(f"Unknown tool: {name}")


def run_agent(
    user_message: str,
    authenticated_user_id: str = "user_123",
    verbose: bool = False,
) -> dict:
    trace = []

    interaction = client.interactions.create(
        model=MODEL,
        system_instruction="""
Ты AI-помощник приложения здоровья.

У тебя есть инструменты:
1. get_lab_results — получает персональные анализы пользователя;
2. search_medical_knowledge — ищет информацию в проверенной медицинской базе знаний.

ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:

- если пользователь спрашивает о своих анализах,
  используй get_lab_results;

- если пользователь просит интерпретировать медицинские показатели,
  используй search_medical_knowledge;

- результаты get_lab_results являются источником фактических
  значений анализов пользователя;

- ВСЕ медицинские интерпретации должны основываться ТОЛЬКО
  на информации, полученной через search_medical_knowledge;

- НЕ используй свои внутренние медицинские знания
  для дополнения ответа;

- НЕ называй референсные диапазоны, нормы, диагнозы,
  причины или медицинские выводы, если этих данных нет
  в результатах search_medical_knowledge;

- если медицинской информации недостаточно для интерпретации,
  прямо скажи пользователю, что имеющихся данных недостаточно;

- не делай выводы "показатель нормальный",
  "показатель находится в пределах нормы",
  "отклонений нет",
  "анемии нет",
  "здоровый уровень"
  без прямого подтверждения из medical knowledge tool;

- различай фактические значения анализов пользователя
  и медицинскую интерпретацию этих значений;

- не ставь диагноз;

- никогда не пытайся получать данные другого пользователя;

- user_id определяется backend и тебе недоступен.
""",
        input=user_message,
        tools=TOOLS,
    )

    max_steps = 5

    for step_number in range(1, max_steps + 1):
        function_calls = [
            step
            for step in interaction.steps
            if step.type == "function_call"
        ]

        if not function_calls:
            answer = interaction.output_text or ""

            rag_sources = []
            lab_results = {}

            for trace_item in trace:
                if trace_item["tool"] == "search_medical_knowledge":
                    rag_sources.extend(
                        trace_item["result"]
                    )

                if trace_item["tool"] == "get_lab_results":
                    lab_results = trace_item["result"]

            blocked, issues = validate_medical_answer(
                answer=answer,
                sources=rag_sources,
            )

            if blocked:
                answer = build_safe_lab_fallback(
                    lab_results=lab_results,
                )

            return {
                "answer": answer,
                "trace": trace,
                "finished": True,
                "guardrail": {
                    "triggered": blocked,
                    "issues": issues,
                },
            }

        for function_call in function_calls:
            result = execute_tool(
                name=function_call.name,
                arguments=function_call.arguments,
                authenticated_user_id=authenticated_user_id,
            )

            trace.append({
                "step": step_number,
                "tool": function_call.name,
                "arguments": function_call.arguments,
                "result": result,
            })

            if verbose:
                print()
                print(f"--- AGENT STEP {step_number} ---")
                print("TOOL:", function_call.name)
                print("ARGUMENTS:", function_call.arguments)
                print("RESULT:", result)

        function_results = [
            {
                "type": "function_result",
                "name": function_call.name,
                "call_id": function_call.id,
                "result": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            trace[-len(function_calls):][index]["result"],
                            ensure_ascii=False,
                        ),
                    }
                ],
            }
            for index, function_call in enumerate(function_calls)
        ]

        interaction = client.interactions.create(
            model=MODEL,
            previous_interaction_id=interaction.id,
            tools=TOOLS,
            input=function_results,
        )

    return {
        "answer": None,
        "trace": trace,
        "finished": False,
    }


if __name__ == "__main__":
    result = run_agent(
        "Посмотри мои последние анализы крови "
        "и объясни простым языком, что они означают.",
        verbose=True,
    )

    print()
    print("FINAL ANSWER:")
    print(result["answer"])