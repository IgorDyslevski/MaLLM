import json
import re

from psycopg import Error as DatabaseError
from pydantic import ValidationError
from sympy import SympifyError, sympify

from src.config import AgentSettings, DatabaseSettings
from src.exceptions import AgentExecutionError, AgentUnavailableError
from src.schemas import (
    EvaluateMathArgs,
    GetTaskResultArgs,
    ListTrainingSamplesArgs,
    SearchSimilarTasksArgs,
    TrainingFeedbackInput,
)
from src.services.rag import find_similar_tasks
from src.services.task_store import (
    get_task_result,
    list_training_samples,
    save_training_sample,
)
from src.telemetry import get_tracer

ALLOWED_MATH_PATTERN = re.compile(r"^[0-9+\-*/().,^\s]+$")

TOOL_DEFINITIONS: list[dict[str, object]] = [
    {
        "type": "function",
        "function": {
            "name": "get_task_result",
            "description": (
                "Получить вопрос (prompt) и ответ модели MaLLM из БД по task_id."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "string",
                        "description": "Идентификатор задачи из POST /api/v1/tasks.",
                    }
                },
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_math",
            "description": (
                "Точно вычислить арифметическое выражение через sympy "
                "и вернуть короткий ответ."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Арифметическое выражение, например '3 * 7'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_training_sample",
            "description": (
                "Сохранить исправленный пример в таблицу training_feedback "
                "для дообучения MaLLM."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "prompt": {"type": "string"},
                    "model_response": {"type": "string"},
                    "corrected_response": {
                        "type": "string",
                        "description": (
                            "Короткий правильный ответ строго одной строкой plain text "
                            "без Markdown, LaTeX, пояснений и эссе (например: 21)."
                        ),
                    },
                    "comment": {"type": "string"},
                },
                "required": [
                    "task_id",
                    "prompt",
                    "model_response",
                    "corrected_response",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_training_samples",
            "description": (
                "Показать сохранённые в training_feedback примеры "
                "и их общее количество."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Максимум возвращаемых примеров (1..50).",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_similar_tasks",
            "description": (
                "Векторный RAG-поиск похожих прошлых задач в pgvector "
                "с отметкой, исправлены ли они уже в training_feedback."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Текст задачи для поиска похожих заданий.",
                    },
                    "exclude_task_id": {
                        "type": "string",
                        "description": "Необязательный task_id для исключения.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Сколько похожих задач вернуть (1..10).",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def evaluate_math(expression: str) -> str:
    """Безопасно вычислить простое математическое выражение и вернуть одну строку."""
    cleaned = expression.strip()
    if not cleaned or not ALLOWED_MATH_PATTERN.match(cleaned):
        raise ValueError("Допустимы только числа, скобки и арифметические операторы")
    normalized = cleaned.replace("^", "**")
    try:
        result = sympify(normalized, evaluate=True)
    except (SympifyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("Не удалось вычислить выражение") from exc
    if result.is_finite is False:
        raise ValueError("Выражение не имеет конечного значения")
    return str(result)


def _parse_arguments(raw_arguments: str) -> dict[str, str | int | float | bool]:
    try:
        parsed = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError("Аргументы инструмента не являются корректным JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Аргументы инструмента должны быть JSON-объектом")
    normalized: dict[str, str | int | float | bool] = {}
    for key, value in parsed.items():
        if isinstance(key, str) and isinstance(value, str | int | float | bool):
            normalized[key] = value
    return normalized


async def _run_tool(
    name: str,
    arguments: dict[str, str | int | float | bool],
    database: DatabaseSettings,
    agent: AgentSettings,
) -> str:
    if name == "get_task_result":
        query = GetTaskResultArgs.model_validate(arguments)
        stored = await get_task_result(database, query.task_id)
        if stored is None:
            return json.dumps(
                {"error": f"Задача {query.task_id} не найдена"},
                ensure_ascii=False,
            )
        return stored.model_dump_json()

    if name == "evaluate_math":
        parsed = EvaluateMathArgs.model_validate(arguments)
        return json.dumps(
            {
                "expression": parsed.expression,
                "result": evaluate_math(parsed.expression),
            },
            ensure_ascii=False,
        )

    if name == "save_training_sample":
        sample = TrainingFeedbackInput.model_validate(arguments)
        saved = await save_training_sample(database, sample)
        return saved.model_dump_json()

    if name == "list_training_samples":
        listing = ListTrainingSamplesArgs.model_validate(arguments)
        records = await list_training_samples(database, listing.limit)
        return records.model_dump_json()

    if name == "search_similar_tasks":
        search_args = SearchSimilarTasksArgs.model_validate(arguments)
        similar = await find_similar_tasks(
            query=search_args.query,
            database=database,
            settings=agent,
            exclude_task_id=search_args.exclude_task_id,
            top_k=search_args.top_k,
        )
        return similar.model_dump_json()

    return json.dumps({"error": f"Неизвестный инструмент: {name}"}, ensure_ascii=False)


async def execute_tool(
    name: str,
    raw_arguments: str,
    database: DatabaseSettings,
    agent: AgentSettings,
) -> tuple[dict[str, str | int | float | bool], str]:
    """Выполнить вызов инструмента агента и вернуть аргументы и JSON-результат."""
    with get_tracer().start_as_current_span(f"agent.tool.{name}"):
        try:
            arguments = _parse_arguments(raw_arguments)
        except ValueError as exc:
            return {}, json.dumps({"error": str(exc)}, ensure_ascii=False)
        try:
            output = await _run_tool(name, arguments, database, agent)
        except (
            ValidationError,
            ValueError,
            DatabaseError,
            AgentUnavailableError,
            AgentExecutionError,
        ) as exc:
            return arguments, json.dumps({"error": str(exc)}, ensure_ascii=False)
        return arguments, output
