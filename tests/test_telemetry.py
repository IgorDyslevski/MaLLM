import asyncio
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from aio_pika.exceptions import DeliveryError
from fastapi.testclient import TestClient
from faststream.rabbit import RabbitBroker, TestRabbitBroker
from mlflow.pyfunc import PyFuncModel
from mlflow.tracking import MlflowClient
from opentelemetry import trace
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pamqp.commands import Basic

from src.app import create_app
from src.config import PipelineSettings, Settings
from src.logs import JsonFormatter
from src.schemas import GenerationRequest, InferenceTask
from src.services.model_registry import ensure_default_models, resolve_model_metadata
from src.services.pipeline import publish_file, publish_task, task_queue
from src.services.worker import create_worker
from src.telemetry import (
    TelemetryRuntime,
    build_meter_provider,
    inference_buckets,
    process_rss_bytes,
    setup_telemetry,
    shutdown_telemetry,
)


@pytest.fixture
def captured_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider(resource=Resource.create({"service.name": "test"}))
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        "src.telemetry.get_tracer", lambda: provider.get_tracer("mallm")
    )
    yield exporter
    exporter.clear()


def test_end_to_end_trace_links_api_rabbit_worker_inference_and_db(
    api_broker: AsyncMock,
    captured_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = PipelineSettings(inference_seconds=0.001, _env_file=None)
    model = Mock(spec=PyFuncModel)
    model.predict.return_value = pd.DataFrame([{"text": "2+2=4"}])
    conn = AsyncMock()
    conn.__aenter__.return_value = conn
    monkeypatch.setattr("src.services.task_store.connect", AsyncMock(return_value=conn))
    monkeypatch.setattr("src.services.worker.initialize_tables", AsyncMock())
    worker_app = create_worker(
        settings, model, Settings().database, model_alias="champion", model_version="7"
    )
    published_messages: list[tuple[InferenceTask, dict[str, str]]] = []

    async def capture_publish(task: InferenceTask, **kwargs: object) -> None:
        headers: dict[str, str] = {}
        async with TestRabbitBroker(worker_app.broker) as test_broker:
            await test_broker.publish(
                task,
                queue=task_queue(settings),
                headers=headers,
                correlation_id=str(kwargs.get("correlation_id", task.task_id)),
                message_id=str(kwargs.get("message_id", task.task_id)),
            )
        published_messages.append((task, headers))

    api_broker.publish.side_effect = capture_publish
    with TestClient(create_app()) as client:
        response = client.post("/api/v1/tasks", json={"prompt": "2+2="})
    assert response.status_code == 202
    assert len(published_messages) == 1

    spans = captured_spans.get_finished_spans()
    http_span = next(span for span in spans if span.name == "POST /api/v1/tasks")
    process_span = next(span for span in spans if span.name.endswith("process"))
    inference_span = next(span for span in spans if span.name == "inference")
    db_span = next(span for span in spans if span.name == "db.save_result")

    trace_ids = {
        span.context.trace_id
        for span in (http_span, process_span, inference_span, db_span)
    }
    assert len(trace_ids) == 1
    assert inference_span.parent is not None
    assert inference_span.parent.span_id == process_span.context.span_id
    assert inference_span.attributes is not None
    assert inference_span.attributes["model.alias"] == "champion"
    assert inference_span.attributes["model.version"] == "7"
    assert db_span.parent is not None
    assert db_span.parent.span_id == process_span.context.span_id


def test_http_503_records_error_and_exception_on_span(
    api_broker: AsyncMock,
    captured_spans: InMemorySpanExporter,
) -> None:
    api_broker.publish.side_effect = DeliveryError(None, Basic.Nack())
    with TestClient(create_app()) as client:
        response = client.post("/api/v1/tasks", json={"prompt": "a"})
    assert response.status_code == 503
    http_span = next(
        span
        for span in captured_spans.get_finished_spans()
        if span.name == "POST /api/v1/tasks"
    )
    assert http_span.status.status_code == StatusCode.ERROR
    assert any(event.name == "exception" for event in http_span.events)


def test_poison_message_records_error_and_dlq_span(
    captured_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = PipelineSettings(_env_file=None)
    monkeypatch.setattr("src.services.worker.initialize_tables", AsyncMock())
    monkeypatch.setattr("src.services.worker.record_failure", AsyncMock(return_value=3))
    app = create_worker(settings, Mock(), Settings().database)

    @app.broker.subscriber(f"{settings.queue}.dlq")
    async def sink(body: bytes) -> None:
        return None

    async def scenario() -> None:
        async with TestRabbitBroker(app.broker) as broker:
            await broker.publish(b"broken", queue=task_queue(settings))

    asyncio.run(scenario())
    spans: list[ReadableSpan] = list(captured_spans.get_finished_spans())
    process_span = next(
        span
        for span in spans
        if span.name.endswith("process") and span.status.status_code == StatusCode.ERROR
    )
    dlq_span = next(span for span in spans if span.name.endswith(".dlq publish"))
    assert process_span.context.trace_id == dlq_span.context.trace_id
    assert any(event.name == "task_moved_to_dlq" for event in process_span.events)


def test_publish_file_creates_separate_trace_per_task_and_records_backpressure(
    tmp_path: Path,
    captured_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "input.jsonl"
    source.write_text('{"prompt":"1+1="}\n{"prompt":"2+2="}\n')
    broker = Mock(spec=RabbitBroker)
    broker.declare_queue = AsyncMock()
    broker.publish = AsyncMock(
        side_effect=[DeliveryError(None, Basic.Nack()), None, None]
    )
    monkeypatch.setattr("src.services.pipeline.asyncio.sleep", AsyncMock())

    asyncio.run(publish_file(source, "batch", broker, PipelineSettings(_env_file=None)))
    task_spans = [
        span
        for span in captured_spans.get_finished_spans()
        if span.name == "source.publish_task"
    ]
    assert len(task_spans) == 2
    assert task_spans[0].context.trace_id != task_spans[1].context.trace_id
    assert any(event.name == "queue_full_retry" for event in task_spans[0].events)


def test_json_formatter_adds_trace_and_span_ids_inside_active_span(
    captured_spans: InMemorySpanExporter,
) -> None:
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "inside", (), None)
    outside = json.loads(JsonFormatter().format(record))
    assert "trace_id" not in outside
    assert "span_id" not in outside

    tracer = trace.get_tracer("mallm")
    with tracer.start_as_current_span("active") as span:
        inside = json.loads(JsonFormatter().format(record))
        ctx = span.get_span_context()
        assert inside["trace_id"] == f"{ctx.trace_id:032x}"
        assert inside["span_id"] == f"{ctx.span_id:016x}"


def test_metrics_use_custom_buckets_and_low_cardinality_labels(
    api_broker: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = InMemoryMetricReader()
    resource = Resource.create({"service.name": "api", "service.instance.id": "api-1"})
    meter_provider = build_meter_provider(resource, 0.2, [reader], "mallm.inference", 8)
    monkeypatch.setattr(
        "src.telemetry.get_meter", lambda: meter_provider.get_meter("mallm")
    )

    with TestClient(create_app()) as client:
        client.post("/api/v1/tasks", json={"prompt": "2+2="})

    broker = Mock(spec=RabbitBroker)
    broker.publish = AsyncMock(side_effect=[DeliveryError(None, Basic.Nack()), None])
    monkeypatch.setattr("src.services.pipeline.asyncio.sleep", AsyncMock())
    asyncio.run(
        publish_task(
            InferenceTask(task_id="t1", request=GenerationRequest(prompt="a")),
            broker,
            PipelineSettings(_env_file=None),
        )
    )

    data = reader.get_metrics_data()
    metric_map = {
        metric.name: metric
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
    }
    assert "mallm.http.requests" in metric_map
    assert "mallm.source.published" in metric_map
    assert "mallm.source.rejections" in metric_map
    assert "mallm.process.memory.rss" in metric_map
    assert "mallm.queue.capacity" in metric_map
    for metric in metric_map.values():
        for point in metric.data.data_points:
            assert "task_id" not in point.attributes
            assert "trace_id" not in point.attributes

    assert 0.2 in inference_buckets(0.2)
    assert process_rss_bytes() > 0


def test_setup_telemetry_disabled_and_shutdown_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    runtime = setup_telemetry("api", "0.1.0", "test")
    assert runtime == TelemetryRuntime(None, None)
    shutdown_telemetry(runtime)

    monkeypatch.delenv("OTEL_SDK_DISABLED")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318")
    enabled = setup_telemetry("api", "0.1.0", "test")
    assert enabled.tracer_provider is not None
    assert enabled.meter_provider is not None
    monkeypatch.setattr(
        enabled.tracer_provider, "force_flush", Mock(side_effect=OSError("offline"))
    )
    monkeypatch.setattr(
        enabled.meter_provider, "force_flush", Mock(side_effect=OSError("offline"))
    )
    shutdown_telemetry(enabled)


def test_task_store_initialize_and_record_failure_create_spans(
    captured_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.task_store import initialize_tables, record_failure

    cursor = AsyncMock()
    cursor.fetchone.return_value = (2,)
    conn = AsyncMock()
    conn.__aenter__.return_value = conn
    conn.execute.return_value = cursor
    monkeypatch.setattr("src.services.task_store.connect", AsyncMock(return_value=conn))
    database = Settings().database
    asyncio.run(initialize_tables(database))
    attempts = asyncio.run(record_failure(database, "msg-1"))
    assert attempts == 2
    assert any(
        span.name == "db.record_failure" for span in captured_spans.get_finished_spans()
    )


def test_resolve_model_metadata_and_ensure_default_models(tmp_path: Path) -> None:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    ensure_default_models(client)
    alias, version = resolve_model_metadata(client, "models:/MaLLM@champion")
    assert alias == "champion"
    assert version == "1"
    ensure_default_models(client)
    assert str(client.get_model_version_by_alias("MaLLM", "champion").version) == "1"
