import argparse
import asyncio
import logging
import os
from contextlib import nullcontext
from pathlib import Path
from time import time
from uuid import uuid4

from src.config import PipelineSettings
from src.logs import setup_logging
from src.services.pipeline import create_broker, publish_file
from src.services.version import get_version
from src.telemetry import setup_telemetry, shutdown_telemetry

logger = logging.getLogger(__name__)


async def _publish_batch(
    source: Path, run_id: str, settings: PipelineSettings, confirms: Path | None
) -> None:
    output = confirms.open("x") if confirms is not None else nullcontext()
    with output as stream:

        def record(count: int) -> None:
            if stream is not None:
                stream.write(f"{time():.6f},{count}\n")

        async with create_broker(settings) as broker:
            result = await publish_file(source, run_id, broker, settings, record)
    logger.info(
        "Batch completed",
        extra={"fields": {"event": "batch_completed", **result.model_dump()}},
    )


async def run(
    source: Path, run_id: str, settings: PipelineSettings, confirms: Path | None = None
) -> None:
    """Отправить файл в очередь и вывести статистику публикации."""
    version = get_version(Path(__file__).resolve().parents[1] / "pyproject.toml")
    telemetry = setup_telemetry(
        "source",
        version.version,
        os.getenv("ENVIRONMENT", "development"),
        settings.inference_seconds,
        settings.queue,
        settings.queue_capacity,
    )
    try:
        await _publish_batch(source, run_id, settings, confirms)
    finally:
        shutdown_telemetry(telemetry)


def main() -> None:
    """Запустить источник пакетных задач генерации."""
    parser = argparse.ArgumentParser(
        description="Publish generation requests from JSONL"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run-id", default=uuid4().hex)
    parser.add_argument("--confirms", type=Path, help="CSV времени publisher confirms")
    args = parser.parse_args()
    setup_logging(
        os.getenv("LOG_LEVEL", "INFO"),
        "source",
        os.getenv("ENVIRONMENT", "development"),
    )
    settings = PipelineSettings()
    try:
        asyncio.run(run(args.input, args.run_id, settings, args.confirms))
    except Exception as exc:
        logger.exception("Source failed", extra={"fields": {"event": "source_failed"}})
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
