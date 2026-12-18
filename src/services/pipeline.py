import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from time import monotonic

from aio_pika.exceptions import DeliveryError
from faststream.rabbit import Channel, RabbitBroker, RabbitQueue
from faststream.rabbit.opentelemetry import RabbitTelemetryMiddleware
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import SpanKind
from pamqp.commands import Basic

from src.config import PipelineSettings
from src.logs import task_context
from src.schemas import BatchResult, GenerationRequest, InferenceTask
from src.telemetry import (
    get_tracer,
    record_source_published,
    record_source_rejection,
)

PUBLISH_TIMEOUT_SECONDS = 2.0
logger = logging.getLogger(__name__)


class QueueFullError(Exception):
    """Брокер отклонил публикацию в заполненную очередь."""


def task_queue(settings: PipelineSettings) -> RabbitQueue:
    arguments: dict[str, str | int] = {"x-queue-type": "classic"}
    if settings.queue_capacity is not None:
        arguments.update(
            {"x-max-length": settings.queue_capacity, "x-overflow": "reject-publish"}
        )
    return RabbitQueue(settings.queue, durable=True, arguments=arguments)


def create_broker(settings: PipelineSettings) -> RabbitBroker:
    return RabbitBroker(
        settings.rabbit_url,
        logger=logging.getLogger("faststream.rabbit"),
        middlewares=(RabbitTelemetryMiddleware(),),
        timeout=10,
        graceful_timeout=max(60, settings.inference_seconds + 30),
        default_channel=Channel(
            prefetch_count=settings.prefetch_count,
            publisher_confirms=True,
            on_return_raises=True,
        ),
    )


async def publish_once(
    task: InferenceTask, broker: RabbitBroker, settings: PipelineSettings
) -> None:
    try:
        await broker.publish(
            task,
            queue=task_queue(settings),
            persist=True,
            mandatory=True,
            timeout=PUBLISH_TIMEOUT_SECONDS,
            message_id=task.task_id,
            correlation_id=task.task_id,
        )
    except DeliveryError as exc:
        if isinstance(exc.frame, Basic.Nack):
            logger.warning(
                "Broker rejected publication",
                extra={
                    "fields": {"event": "publish_rejected", "queue": settings.queue}
                },
            )
            raise QueueFullError from exc
        raise RuntimeError("RabbitMQ could not route the task") from exc


async def publish_task(
    task: InferenceTask, broker: RabbitBroker, settings: PipelineSettings
) -> None:
    rejections = 0
    waited = 0.0
    span = trace.get_current_span()
    while True:
        try:
            await publish_once(task, broker, settings)
            if rejections > 0:
                span.set_attribute("mallm.backpressure.rejections", rejections)
                span.set_attribute("mallm.backpressure.wait_seconds", round(waited, 4))
            record_source_published(settings.queue)
            return
        except QueueFullError:
            rejections += 1
            waited += settings.retry_seconds
            record_source_rejection(settings.queue, settings.retry_seconds)
            span.add_event(
                "queue_full_retry",
                {
                    "attempt": rejections,
                    "retry_seconds": settings.retry_seconds,
                },
            )
            logger.warning(
                "Source waiting for queue capacity",
                extra={
                    "fields": {
                        "event": "source_backpressure",
                        "retry_seconds": settings.retry_seconds,
                    }
                },
            )
            await asyncio.sleep(settings.retry_seconds)


async def publish_file(
    source: Path,
    run_id: str,
    broker: RabbitBroker,
    settings: PipelineSettings,
    on_confirm: Callable[[int], None] | None = None,
) -> BatchResult:
    """Опубликовать JSONL построчно без накопления задач в памяти."""
    started = monotonic()
    published = 0
    await broker.declare_queue(task_queue(settings))
    with source.open(encoding="utf-8") as records:
        for line_number, line in enumerate(records, start=1):
            request = GenerationRequest.model_validate_json(line)
            task = InferenceTask(task_id=f"{run_id}:{line_number}", request=request)
            with (
                task_context(task.task_id),
                get_tracer().start_as_current_span(
                    "source.publish_task",
                    context=Context(),
                    kind=SpanKind.PRODUCER,
                    attributes={"mallm.task_id": task.task_id, "mallm.run_id": run_id},
                ),
            ):
                logger.info(
                    "Publishing task", extra={"fields": {"event": "task_publishing"}}
                )
                await publish_task(task, broker, settings)
                logger.info(
                    "Task publication confirmed",
                    extra={"fields": {"event": "task_published"}},
                )
            published += 1
            if on_confirm is not None:
                on_confirm(published)
            if settings.source_interval_seconds:
                await asyncio.sleep(settings.source_interval_seconds)
    return BatchResult(
        run_id=run_id, published=published, elapsed_seconds=monotonic() - started
    )
