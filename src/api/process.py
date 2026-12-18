import asyncio
import logging
from math import ceil
from typing import Annotated
from uuid import uuid4

from aio_pika.exceptions import AMQPException
from fastapi import APIRouter, Depends, HTTPException, Request
from faststream.rabbit import RabbitBroker
from opentelemetry import trace
from psycopg import Error as DatabaseError

from src.config import DatabaseSettings, PipelineSettings
from src.logs import task_context
from src.schemas import (
    GenerationRequest,
    InferenceTask,
    StoredTaskResult,
    TaskAccepted,
)
from src.services.pipeline import PUBLISH_TIMEOUT_SECONDS, QueueFullError, publish_once
from src.services.task_store import get_task_result
from src.telemetry import mark_span_error

process_router = APIRouter(tags=["Inference"])
logger = logging.getLogger(__name__)


def current_broker(request: Request) -> RabbitBroker:
    return request.state.broker


def current_pipeline(request: Request) -> PipelineSettings:
    return request.state.pipeline


def current_database(request: Request) -> DatabaseSettings:
    return request.state.database


@process_router.post(
    "/api/v1/tasks",
    status_code=202,
    responses={
        503: {
            "description": "Очередь переполнена или брокер недоступен",
            "headers": {
                "Retry-After": {
                    "description": "Пауза в секундах",
                    "schema": {"type": "integer"},
                }
            },
        }
    },
)
async def submit_task(
    request: GenerationRequest,
    broker: Annotated[RabbitBroker, Depends(current_broker)],
    settings: Annotated[PipelineSettings, Depends(current_pipeline)],
) -> TaskAccepted:
    task = InferenceTask(task_id=uuid4().hex, request=request)
    trace.get_current_span().set_attribute("mallm.task_id", task.task_id)
    with task_context(task.task_id):
        try:
            async with asyncio.timeout(PUBLISH_TIMEOUT_SECONDS):
                await publish_once(task, broker, settings)
        except (QueueFullError, AMQPException, OSError, RuntimeError) as exc:
            mark_span_error(exc, "Task queue unavailable")
            logger.warning(
                "Task rejected with HTTP 503",
                extra={
                    "fields": {
                        "event": "task_rejected",
                        "status_code": 503,
                        "retry_after": ceil(settings.inference_seconds),
                    }
                },
            )
            raise HTTPException(
                503,
                detail="Task queue unavailable",
                headers={"Retry-After": str(ceil(settings.inference_seconds))},
            ) from exc
        logger.info("Task accepted", extra={"fields": {"event": "task_accepted"}})
    return TaskAccepted(task_id=task.task_id)


@process_router.get(
    "/api/v1/tasks/{task_id}",
    responses={
        404: {"description": "Результат задачи не найден"},
        503: {"description": "База данных недоступна"},
    },
)
async def fetch_task_result(
    task_id: str,
    database: Annotated[DatabaseSettings, Depends(current_database)],
) -> StoredTaskResult:
    """Вернуть сохранённый ответ модели по идентификатору задачи."""
    try:
        stored = await get_task_result(database, task_id)
    except DatabaseError as exc:
        raise HTTPException(503, detail="Database unavailable") from exc
    if stored is None:
        raise HTTPException(404, detail="Task result not found")
    return stored
