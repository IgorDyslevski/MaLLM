import asyncio
import logging
from contextvars import copy_context
from hashlib import sha256
from time import monotonic

from faststream import AckPolicy, FastStream
from faststream.rabbit import RabbitMessage, RabbitQueue
from mlflow.pyfunc import PyFuncModel
from mlflow.tracking import MlflowClient
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from psycopg import Error as DatabaseError

from src.config import DatabaseSettings, PipelineSettings
from src.exceptions import InferenceError
from src.logs import task_context
from src.schemas import GenerationResult, InferenceTask, TaskResult
from src.services.inference import process
from src.services.model_registry import load_registered_model, resolve_model_metadata
from src.services.pipeline import PUBLISH_TIMEOUT_SECONDS, create_broker, task_queue
from src.services.task_store import initialize_tables, record_failure, save_result
from src.telemetry import (
    add_worker_inflight,
    get_tracer,
    mark_span_error,
    record_inference_duration,
    record_worker_redelivery,
    record_worker_task,
)

logger = logging.getLogger(__name__)
INFERENCE_SLOTS = 1
MAX_ATTEMPTS = 3


async def execute_task(
    task: InferenceTask,
    model: PyFuncModel,
    inference_seconds: float,
    model_alias: str = "champion",
    model_version: str = "unknown",
) -> TaskResult:
    def run_traced_inference() -> GenerationResult:
        with get_tracer().start_as_current_span(
            "inference",
            attributes={
                "model.alias": model_alias,
                "model.version": model_version,
                "mallm.task_id": task.task_id,
            },
        ):
            try:
                return process(task.request, model)
            except InferenceError as exc:
                mark_span_error(exc, "Inference failed")
                raise

    started = monotonic()
    ctx = copy_context()
    outcome = await asyncio.get_running_loop().run_in_executor(
        None, ctx.run, run_traced_inference
    )
    await asyncio.sleep(max(0, inference_seconds - (monotonic() - started)))
    duration = monotonic() - started
    record_inference_duration(duration, model_alias, model_version)
    return TaskResult(
        task_id=task.task_id, outcome=outcome, processing_seconds=duration
    )


def raw_body(message: RabbitMessage) -> bytes:
    """Отложить валидацию до обработчика, чтобы повреждённый JSON попал в DLQ."""
    return message.raw_message.body


def create_worker(
    settings: PipelineSettings,
    model: PyFuncModel,
    database: DatabaseSettings,
    model_alias: str = "champion",
    model_version: str = "unknown",
) -> FastStream:
    broker = create_broker(settings)
    app = FastStream(broker, logger=logging.getLogger("faststream"))
    dlq = RabbitQueue(f"{settings.queue}.dlq", durable=True)

    @app.on_startup
    async def prepare() -> None:
        await initialize_tables(database)
        await broker.connect()
        await broker.declare_queue(dlq)

    @app.on_shutdown
    async def shutdown_started() -> None:
        logger.info(
            "Graceful shutdown started", extra={"fields": {"event": "shutdown_started"}}
        )

    @app.after_shutdown
    async def shutdown_completed() -> None:
        logger.info(
            "Graceful shutdown completed",
            extra={"fields": {"event": "shutdown_completed"}},
        )

    slots = asyncio.Semaphore(INFERENCE_SLOTS)

    async def process_delivery(body: bytes) -> None:
        task = InferenceTask.model_validate_json(body)
        logger.info(
            "Task processing started", extra={"fields": {"event": "task_started"}}
        )
        async with slots:
            result = await execute_task(
                task, model, settings.inference_seconds, model_alias, model_version
            )
            await save_result(database, result, task.submitted_at, task.request.prompt)
        logger.info("Task completed", extra={"fields": {"event": "task_completed"}})

    @broker.subscriber(
        task_queue(settings),
        ack_policy=AckPolicy.NACK_ON_ERROR,
        decoder=raw_body,
        no_reply=True,
    )
    async def handle(body: bytes, message: RabbitMessage) -> None:
        key = message.raw_message.message_id or sha256(body).hexdigest()
        correlation = message.correlation_id or key
        trace.get_current_span().set_attribute("mallm.task_id", correlation)
        with task_context(correlation):
            await handle_delivery(body, message, key)

    async def handle_delivery(body: bytes, message: RabbitMessage, key: str) -> None:
        add_worker_inflight(1, settings.queue)
        try:
            await process_delivery(body)
        except Exception as exc:
            span = trace.get_current_span()
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            attempts = await _record_failed_attempt(key)
            span.set_attribute("messaging.delivery.attempt", attempts)
            logger.exception(
                "Task processing failed",
                extra={"fields": {"event": "task_failed", "attempt": attempts}},
            )
            await _route_failed_delivery(body, message, key, attempts, exc)
        else:
            record_worker_task("ok", settings.queue)
        finally:
            add_worker_inflight(-1, settings.queue)

    async def _record_failed_attempt(key: str) -> int:
        try:
            return await record_failure(database, key)
        except DatabaseError:
            # Пока БД недоступна, доставка остаётся без подтверждения.
            logger.exception(
                "Could not record failed delivery",
                extra={"fields": {"event": "failure_record_unavailable"}},
            )
            await asyncio.sleep(settings.retry_seconds)
            raise

    async def _route_failed_delivery(
        body: bytes,
        message: RabbitMessage,
        key: str,
        attempts: int,
        exc: Exception,
    ) -> None:
        span = trace.get_current_span()
        if attempts < MAX_ATTEMPTS:
            record_worker_task("error", settings.queue)
            record_worker_redelivery(settings.queue)
            span.add_event("task_requeued", {"attempt": attempts})
            await message.nack(requeue=True)
            logger.warning(
                "Task requeued",
                extra={"fields": {"event": "task_requeued", "attempt": attempts}},
            )
            return
        record_worker_task("dlq", settings.queue)
        span.add_event("task_moved_to_dlq", {"attempt": attempts, "queue": dlq.name})
        # Сначала получить confirm от DLQ, затем вернуть управление для ack.
        await broker.publish(
            body,
            queue=dlq,
            persist=True,
            mandatory=True,
            message_id=key,
            correlation_id=message.correlation_id,
            headers={"attempts": attempts, "error": type(exc).__name__},
            content_type=message.content_type,
            timeout=PUBLISH_TIMEOUT_SECONDS,
        )
        logger.error(
            "Task moved to DLQ",
            extra={
                "fields": {
                    "event": "task_dlq",
                    "attempt": attempts,
                    "queue": dlq.name,
                }
            },
        )

    return app


async def initialize_worker(
    settings: PipelineSettings, client: MlflowClient, database: DatabaseSettings
) -> FastStream:
    model_alias, model_version = resolve_model_metadata(client, settings.model_uri)
    model = await asyncio.to_thread(load_registered_model, client, settings.model_uri)
    return create_worker(settings, model, database, model_alias, model_version)
