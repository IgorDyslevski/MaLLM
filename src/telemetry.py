import os
import resource
import socket
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import CallbackOptions, Meter, Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode, Tracer


@dataclass(frozen=True)
class TelemetryRuntime:
    """Хранить созданные провайдеры OpenTelemetry для корректного завершения."""

    tracer_provider: TracerProvider | None
    meter_provider: MeterProvider | None


def current_trace_fields() -> dict[str, str]:
    """Вернуть trace_id и span_id активного спана для связывания с логами."""
    span_context = trace.get_current_span().get_span_context()
    if not span_context.is_valid:
        return {}
    return {
        "trace_id": f"{span_context.trace_id:032x}",
        "span_id": f"{span_context.span_id:016x}",
    }


def process_rss_bytes() -> int:
    """Вернуть текущий объём резидентной памяти процесса в байтах."""
    try:
        statm = Path("/proc/self/statm").read_text(encoding="ascii")
    except OSError:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return usage if sys.platform == "darwin" else usage * 1024
    parts = statm.split()
    if len(parts) < 2:
        return 0
    return int(parts[1]) * os.sysconf("SC_PAGE_SIZE")


def inference_buckets(target_seconds: float) -> list[float]:
    """Построить границы бакетов гистограммы вокруг целевого времени inference."""
    factors = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0, 10.0)
    base = {0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.5, 5.0}
    scaled = {round(target_seconds * factor, 4) for factor in factors}
    return sorted(value for value in base | scaled if value > 0)


def build_resource(service: str, version: str, environment: str) -> Resource:
    """Собрать OpenTelemetry Resource из параметров сервиса и переменных среды."""
    return Resource.create(
        {
            "service.name": os.getenv("OTEL_SERVICE_NAME") or service,
            "service.version": version,
            "deployment.environment.name": environment,
            "service.instance.id": (
                os.getenv("OTEL_SERVICE_INSTANCE_ID") or socket.gethostname()
            ),
        }
    )


def build_views(inference_seconds: float) -> list[View]:
    """Настроить явные границы бакетов гистограмм HTTP и inference."""
    http_buckets = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
    return [
        View(
            instrument_name="mallm.inference.duration",
            aggregation=ExplicitBucketHistogramAggregation(
                inference_buckets(inference_seconds)
            ),
        ),
        View(
            instrument_name="mallm.http.request.duration",
            aggregation=ExplicitBucketHistogramAggregation(http_buckets),
        ),
    ]


def build_meter_provider(
    resource: Resource,
    inference_seconds: float,
    readers: list[MetricReader],
    queue_name: str,
    queue_capacity: int | None,
) -> MeterProvider:
    """Создать MeterProvider с бакетами гистограмм и метриками памяти и лимита."""
    provider = MeterProvider(
        resource=resource,
        metric_readers=readers,
        views=build_views(inference_seconds),
    )
    meter = provider.get_meter("mallm")

    def observe_memory(_options: CallbackOptions) -> Iterable[Observation]:
        yield Observation(process_rss_bytes())

    meter.create_observable_gauge(
        name="mallm.process.memory.rss",
        callbacks=[observe_memory],
        unit="By",
        description="Резидентная память процесса в байтах.",
    )
    if queue_capacity is not None:

        def observe_capacity(_options: CallbackOptions) -> Iterable[Observation]:
            yield Observation(queue_capacity, {"queue": queue_name})

        meter.create_observable_gauge(
            name="mallm.queue.capacity",
            callbacks=[observe_capacity],
            unit="1",
            description="Настроенная вместимость очереди RabbitMQ.",
        )
    return provider


def get_tracer() -> Tracer:
    """Вернуть текущий Tracer проекта."""
    return trace.get_tracer("mallm")


def get_meter() -> Meter:
    """Вернуть текущий Meter проекта."""
    return metrics.get_meter("mallm")


def setup_telemetry(
    service: str,
    version: str,
    environment: str,
    inference_seconds: float = 0.2,
    queue_name: str = "mallm.inference",
    queue_capacity: int | None = 50,
) -> TelemetryRuntime:
    """Инициализировать провайдеры трассировки и метрик по переменным среды."""
    if os.getenv("OTEL_SDK_DISABLED", "").lower() == "true":
        return TelemetryRuntime(None, None)

    traces_endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    metrics_endpoint = os.getenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT") or os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT"
    )
    if not traces_endpoint and not metrics_endpoint:
        return TelemetryRuntime(None, None)

    resource = build_resource(service, version, environment)
    tracer_provider = TracerProvider(resource=resource)
    if traces_endpoint:
        tracer_provider.add_span_processor(
            BatchSpanProcessor(
                OTLPSpanExporter(timeout=2),
                schedule_delay_millis=1000,
                export_timeout_millis=2000,
            )
        )

    readers: list[MetricReader] = []
    if metrics_endpoint:
        readers.append(
            PeriodicExportingMetricReader(
                OTLPMetricExporter(timeout=2),
                export_interval_millis=5000,
                export_timeout_millis=2000,
            )
        )

    meter_provider = build_meter_provider(
        resource, inference_seconds, readers, queue_name, queue_capacity
    )
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        trace.set_tracer_provider(tracer_provider)
    if not isinstance(metrics.get_meter_provider(), MeterProvider):
        metrics.set_meter_provider(meter_provider)
    return TelemetryRuntime(tracer_provider, meter_provider)


def _flush_tracer(provider: TracerProvider) -> None:
    try:
        provider.force_flush(timeout_millis=1500)
    except OSError:
        return


def _shutdown_tracer(provider: TracerProvider) -> None:
    try:
        provider.shutdown()
    except OSError:
        return


def _flush_meter(provider: MeterProvider) -> None:
    try:
        provider.force_flush(timeout_millis=1500)
    except OSError:
        return


def _shutdown_meter(provider: MeterProvider) -> None:
    try:
        provider.shutdown()
    except OSError:
        return


def shutdown_telemetry(runtime: TelemetryRuntime) -> None:
    """Сбросить буферы телеметрии и корректно остановить провайдеры."""
    if runtime.tracer_provider is not None:
        _flush_tracer(runtime.tracer_provider)
        _shutdown_tracer(runtime.tracer_provider)
    if runtime.meter_provider is not None:
        _flush_meter(runtime.meter_provider)
        _shutdown_meter(runtime.meter_provider)


def record_http_request(
    method: str, route: str, status_code: int, duration_seconds: float
) -> None:
    """Записать счётчик и длительность HTTP-запроса."""
    meter = get_meter()
    attributes = {
        "method": method,
        "route": route,
        "status_code": str(status_code),
    }
    meter.create_counter(
        name="mallm.http.requests",
        unit="1",
        description="Число обработанных HTTP-запросов.",
    ).add(1, attributes)
    meter.create_histogram(
        name="mallm.http.request.duration",
        unit="s",
        description="Длительность обработки HTTP-запроса.",
    ).record(duration_seconds, {"method": method, "route": route})


def record_source_published(queue: str) -> None:
    """Зафиксировать публикацию задачи источником."""
    get_meter().create_counter(
        name="mallm.source.published",
        unit="1",
        description="Число опубликованных источником задач.",
    ).add(1, {"queue": queue})


def record_source_rejection(queue: str, wait_seconds: float) -> None:
    """Зафиксировать отказ брокера и паузу источника при переполнении."""
    meter = get_meter()
    attributes = {"queue": queue}
    meter.create_counter(
        name="mallm.source.rejections",
        unit="1",
        description="Число отказов брокера источнику при переполнении.",
    ).add(1, attributes)
    meter.create_counter(
        name="mallm.source.wait.seconds",
        unit="s",
        description="Суммарное время ожидания источника при переполнении очереди.",
    ).add(wait_seconds, attributes)


def record_worker_task(outcome: str, queue: str) -> None:
    """Зафиксировать итог обработки задачи воркером."""
    get_meter().create_counter(
        name="mallm.worker.tasks",
        unit="1",
        description="Число обработанных воркером задач по исходам.",
    ).add(1, {"outcome": outcome, "queue": queue})


def record_worker_redelivery(queue: str) -> None:
    """Зафиксировать повторную доставку сообщения воркеру."""
    get_meter().create_counter(
        name="mallm.worker.redeliveries",
        unit="1",
        description="Число повторных доставок сообщений воркером.",
    ).add(1, {"queue": queue})


def add_worker_inflight(delta: int, queue: str) -> None:
    """Изменить счётчик активных задач в обработке воркера."""
    get_meter().create_up_down_counter(
        name="mallm.worker.inflight",
        unit="1",
        description="Текущее число задач в обработке у воркера.",
    ).add(delta, {"queue": queue})


def record_inference_duration(
    duration_seconds: float, model_alias: str, model_version: str
) -> None:
    """Записать длительность шага inference в гистограмму."""
    get_meter().create_histogram(
        name="mallm.inference.duration",
        unit="s",
        description="Длительность выполнения inference модели.",
    ).record(
        duration_seconds,
        {"model_alias": model_alias, "model_version": model_version},
    )


def mark_span_error(exc: BaseException, description: str) -> None:
    """Отметить текущий спан ошибочным и прикрепить исключение."""
    span = trace.get_current_span()
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, description))
