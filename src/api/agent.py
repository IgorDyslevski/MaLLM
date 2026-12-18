from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from src.config import AgentSettings, DatabaseSettings
from src.exceptions import AgentExecutionError, AgentUnavailableError
from src.schemas import AgentChatRequest, AgentChatResponse, DislikeRequest
from src.services.agent import handle_task_dislike, run_agent

agent_router = APIRouter(tags=["Agent"])


def current_agent(request: Request) -> AgentSettings:
    return request.state.agent


def current_database(request: Request) -> DatabaseSettings:
    return request.state.database


@agent_router.post(
    "/api/v1/tasks/{task_id}/dislike",
    responses={
        502: {"description": "Агент вернул некорректный ответ"},
        503: {"description": "LLM-провайдер недоступен или не настроен"},
    },
)
async def dislike_task(
    task_id: str,
    request: DislikeRequest,
    agent: Annotated[AgentSettings, Depends(current_agent)],
    database: Annotated[DatabaseSettings, Depends(current_database)],
) -> AgentChatResponse:
    """Перепроверить ответ задачи агентом и сохранить исправление для дообучения."""
    try:
        return await handle_task_dislike(task_id, request.comment, agent, database)
    except AgentUnavailableError as exc:
        raise HTTPException(503, detail=str(exc)) from exc
    except AgentExecutionError as exc:
        raise HTTPException(502, detail=str(exc)) from exc


@agent_router.post(
    "/api/v1/agent/chat",
    responses={
        502: {"description": "Агент вернул некорректный ответ"},
        503: {"description": "LLM-провайдер недоступен или не настроен"},
    },
)
async def chat_with_agent(
    request: AgentChatRequest,
    agent: Annotated[AgentSettings, Depends(current_agent)],
    database: Annotated[DatabaseSettings, Depends(current_database)],
) -> AgentChatResponse:
    """Задать вопрос или поручить действие старшему агенту-верификатору."""
    try:
        return await run_agent(request.message, agent, database)
    except AgentUnavailableError as exc:
        raise HTTPException(503, detail=str(exc)) from exc
    except AgentExecutionError as exc:
        raise HTTPException(502, detail=str(exc)) from exc
