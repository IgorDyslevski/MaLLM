import logging
from collections.abc import Awaitable, Callable

import aiohttp
from pydantic import BaseModel, Field, ValidationError

from src.config import AgentSettings, DatabaseSettings
from src.exceptions import AgentExecutionError, AgentUnavailableError
from src.schemas import AgentChatResponse, AgentToolTrace
from src.services.agent_tools import TOOL_DEFINITIONS, execute_tool
from src.telemetry import get_tracer, mark_span_error

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Ты — старший математический агент-верификатор проекта MaLLM. "
    "У тебя есть инструменты get_task_result, evaluate_math, "
    "save_training_sample, list_training_samples и search_similar_tasks. "
    "Строгие правила работы с БД: никогда не выдумывай содержимое "
    "training_feedback или inference_results — при любом вопросе о задачах или "
    "обучающей выборке ОБЯЗАТЕЛЬНО сначала вызови list_training_samples, "
    "get_task_result или search_similar_tasks. Никогда не пиши, что задача "
    "исправлена или сохранена, пока реально не вызовешь save_training_sample "
    "для её task_id и не получишь подтверждение. "
    "При дизлайке задачи: 1) получи её через get_task_result; "
    "2) проверь ответ через evaluate_math и сохрани через save_training_sample; "
    "3) найди похожие прошлые задачи через search_similar_tasks (указав "
    "exclude_task_id текущей задачи); 4) для КАЖДОЙ найденной похожей задачи "
    "с corrected_response == null, где MaLLM ошиблась, ОБЯЗАТЕЛЬНО вызови "
    "evaluate_math И вызови save_training_sample для её task_id, и только после "
    "этого пиши финальный ответ. "
    "Формат поля corrected_response для обучающей выборки: строго ОДНА короткая "
    "строка plain text без Markdown, LaTeX, пояснений и эссе (например: 4 или 21), "
    "так как MaLLM обучается на парах prompt\\nresponse с контекстом 128 символов. "
    "Финальный ответ пользователю пиши кратко на русском: 1-2 предложения с точным "
    "результатом и числом фактически сохранённых похожих задач."
)


class LlmToolFunction(BaseModel):
    name: str
    arguments: str = "{}"


class LlmToolCall(BaseModel):
    id: str
    type: str = "function"
    function: LlmToolFunction


class LlmMessage(BaseModel):
    role: str = "assistant"
    content: str | None = None
    tool_calls: list[LlmToolCall] = Field(default_factory=list)


class LlmChoice(BaseModel):
    message: LlmMessage


class LlmCompletionResponse(BaseModel):
    choices: list[LlmChoice] = Field(min_length=1)


type CompletionCaller = Callable[
    [list[dict[str, object]], list[dict[str, object]]],
    Awaitable[LlmCompletionResponse],
]


async def _post_completion(
    url: str,
    headers: dict[str, str],
    payload: dict[str, object],
    timeout_seconds: float,
) -> tuple[int, str]:
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.post(url, headers=headers, json=payload) as response,
    ):
        return response.status, await response.text()


async def request_completion(
    messages: list[dict[str, object]],
    tools: list[dict[str, object]],
    settings: AgentSettings,
) -> LlmCompletionResponse:
    """Выполнить запрос к OpenAI-compatible Chat Completions API."""
    if not settings.api_key:
        raise AgentUnavailableError("AGENT_API_KEY не задан")
    url = f"{settings.base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, object] = {
        "model": settings.model,
        "messages": messages,
        "tools": tools,
        "temperature": 0,
    }
    try:
        status, body = await _post_completion(
            url, headers, payload, settings.timeout_seconds
        )
    except (aiohttp.ClientError, TimeoutError) as exc:
        raise AgentUnavailableError("LLM-провайдер недоступен") from exc
    if status in (401, 403) or status >= 500:
        raise AgentUnavailableError(f"LLM-провайдер вернул статус {status}")
    if status >= 400:
        raise AgentExecutionError(f"Запрос к LLM отклонён со статусом {status}")
    try:
        return LlmCompletionResponse.model_validate_json(body)
    except ValidationError as exc:
        raise AgentExecutionError("Некорректный формат ответа LLM") from exc


def _serialize_tool_calls(tool_calls: list[LlmToolCall]) -> list[dict[str, object]]:
    return [
        {
            "id": call.id,
            "type": call.type,
            "function": {
                "name": call.function.name,
                "arguments": call.function.arguments,
            },
        }
        for call in tool_calls
    ]


async def _run_agent_steps(
    message: str,
    settings: AgentSettings,
    database: DatabaseSettings,
    caller: CompletionCaller,
) -> tuple[str, list[AgentToolTrace]]:
    messages: list[dict[str, object]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message},
    ]
    traces: list[AgentToolTrace] = []
    for _ in range(settings.max_steps):
        completion = await caller(messages, TOOL_DEFINITIONS)
        assistant = completion.choices[0].message
        if not assistant.tool_calls:
            reply = (assistant.content or "").strip()
            if not reply:
                raise AgentExecutionError("Агент вернул пустой ответ")
            return reply, traces
        messages.append(
            {
                "role": "assistant",
                "content": assistant.content or "",
                "tool_calls": _serialize_tool_calls(assistant.tool_calls),
            }
        )
        for call in assistant.tool_calls:
            arguments, output = await execute_tool(
                call.function.name, call.function.arguments, database, settings
            )
            traces.append(
                AgentToolTrace(
                    name=call.function.name,
                    arguments=arguments,
                    output=output,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": output,
                }
            )
    raise AgentExecutionError(f"Превышен лимит шагов агента ({settings.max_steps})")


async def run_agent(
    message: str,
    settings: AgentSettings,
    database: DatabaseSettings,
    complete: CompletionCaller | None = None,
) -> AgentChatResponse:
    """Выполнить цикл tool calling и вернуть краткий ответ с трассой инструментов."""
    caller = complete or (lambda msgs, tools: request_completion(msgs, tools, settings))
    with get_tracer().start_as_current_span("agent.run") as span:
        try:
            reply, traces = await _run_agent_steps(message, settings, database, caller)
        except (AgentUnavailableError, AgentExecutionError) as exc:
            mark_span_error(exc, type(exc).__name__)
            raise
        span.set_attribute("agent.tool_calls", len(traces))
        return AgentChatResponse(reply=reply, tool_calls=traces)


async def handle_task_dislike(
    task_id: str,
    comment: str,
    settings: AgentSettings,
    database: DatabaseSettings,
    complete: CompletionCaller | None = None,
) -> AgentChatResponse:
    """Проверить задачу с дизлайком и сохранить исправленный пример в выборку."""
    note = f" Комментарий пользователя: {comment.strip()}" if comment.strip() else ""
    prompt = (
        f"Пользователь поставил дизлайк результату задачи task_id='{task_id}'.{note} "
        "1) Получи задачу через get_task_result, вычисли ответ через evaluate_math "
        "и сохрани его в training_feedback через save_training_sample. "
        "2) Найди похожие прошлые задачи через search_similar_tasks "
        f"(exclude_task_id='{task_id}'). "
        "3) Для каждой похожей задачи с corrected_response=null, где ответ MaLLM "
        "неверный, вычисли правильный ответ через evaluate_math и обязательно "
        "сохрани его через save_training_sample (одна короткая строка без эссе). "
        "4) Только после всех вызовов save_training_sample кратко ответь пользователю."
    )
    logger.info(
        "Handling task dislike with agent",
        extra={"fields": {"event": "agent_dislike_started", "task_id": task_id}},
    )
    return await run_agent(prompt, settings, database, complete)
