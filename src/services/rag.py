from collections.abc import Awaitable, Callable

import aiohttp
from pydantic import BaseModel, Field, ValidationError

from src.config import AgentSettings, DatabaseSettings
from src.exceptions import AgentExecutionError, AgentUnavailableError
from src.schemas import SimilarTasksResult
from src.services.task_store import (
    list_unembedded_tasks,
    save_task_embeddings,
    search_task_embeddings,
)
from src.telemetry import get_tracer, mark_span_error

type EmbeddingCaller = Callable[[list[str]], Awaitable[list[list[float]]]]


class EmbeddingDatum(BaseModel):
    index: int = Field(ge=0)
    embedding: list[float] = Field(min_length=1)


class EmbeddingResponse(BaseModel):
    data: list[EmbeddingDatum] = Field(min_length=1)


async def _post_embeddings(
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


async def request_embeddings(
    texts: list[str], settings: AgentSettings
) -> list[list[float]]:
    """Получить плотные эмбеддинги через OpenAI-compatible Embeddings API."""
    if not texts:
        return []
    if not settings.api_key:
        raise AgentUnavailableError("AGENT_API_KEY не задан")
    url = f"{settings.base_url.rstrip('/')}/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, object] = {
        "model": settings.embedding_model,
        "input": texts,
    }
    try:
        status, body = await _post_embeddings(
            url, headers, payload, settings.timeout_seconds
        )
    except (aiohttp.ClientError, TimeoutError) as exc:
        raise AgentUnavailableError("Провайдер эмбеддингов недоступен") from exc
    if status in (401, 403) or status >= 500:
        raise AgentUnavailableError(f"Провайдер эмбеддингов вернул статус {status}")
    if status >= 400:
        raise AgentExecutionError(f"Запрос эмбеддингов отклонён со статусом {status}")
    try:
        parsed = EmbeddingResponse.model_validate_json(body)
    except ValidationError as exc:
        raise AgentExecutionError("Некорректный формат ответа эмбеддингов") from exc
    ordered = sorted(parsed.data, key=lambda item: item.index)
    if len(ordered) != len(texts):
        raise AgentExecutionError("Число эмбеддингов не совпадает с числом текстов")
    return [item.embedding for item in ordered]


async def index_missing_tasks(
    database: DatabaseSettings,
    settings: AgentSettings,
    embed: EmbeddingCaller,
    limit: int = 100,
) -> int:
    """Доиндексировать в pgvector последние задачи без эмбеддинга текущей модели."""
    pending = await list_unembedded_tasks(
        database, settings.embedding_model, limit=limit
    )
    if not pending:
        return 0
    vectors = await embed([task.prompt for task in pending])
    items = [
        (task.task_id, task.prompt, vector)
        for task, vector in zip(pending, vectors, strict=True)
    ]
    await save_task_embeddings(database, items, settings.embedding_model)
    return len(items)


async def find_similar_tasks(
    query: str,
    database: DatabaseSettings,
    settings: AgentSettings,
    exclude_task_id: str | None = None,
    top_k: int = 5,
    embed: EmbeddingCaller | None = None,
) -> SimilarTasksResult:
    """Найти похожие прошлые задачи по плотным эмбеддингам в pgvector."""
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return SimilarTasksResult(query=query, matches=[])
    caller = embed or (lambda texts: request_embeddings(texts, settings))
    with get_tracer().start_as_current_span("agent.rag.search_similar_tasks") as span:
        span.set_attribute("rag.model", settings.embedding_model)
        span.set_attribute("rag.top_k", top_k)
        try:
            indexed = await index_missing_tasks(database, settings, caller)
        except (AgentUnavailableError, AgentExecutionError) as exc:
            mark_span_error(exc, type(exc).__name__)
            raise
        try:
            query_vectors = await caller([cleaned_query])
        except (AgentUnavailableError, AgentExecutionError) as exc:
            mark_span_error(exc, type(exc).__name__)
            raise
        matches = await search_task_embeddings(
            database,
            query_vectors[0],
            settings.embedding_model,
            exclude_task_id=exclude_task_id,
            top_k=top_k,
        )
        span.set_attribute("rag.indexed", indexed)
        span.set_attribute("rag.hits", len(matches))
        return SimilarTasksResult(query=query, matches=matches)
