from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from faststream.rabbit import RabbitBroker

from src.api import api_router
from src.config import AgentSettings, DatabaseSettings, PipelineSettings, Settings
from src.logs import log_requests, setup_logging
from src.services.pipeline import create_broker, task_queue
from src.services.version import get_version
from src.telemetry import setup_telemetry, shutdown_telemetry


def create_app() -> FastAPI:
    settings = Settings()
    setup_logging(settings.log_level, "api", settings.environment)
    version = get_version(Path(__file__).resolve().parents[1] / "pyproject.toml")

    @asynccontextmanager
    async def lifespan(
        application: FastAPI,
    ) -> AsyncIterator[
        dict[str, RabbitBroker | PipelineSettings | DatabaseSettings | AgentSettings]
    ]:
        pipeline = PipelineSettings()
        telemetry = setup_telemetry(
            "api",
            version.version,
            settings.environment,
            pipeline.inference_seconds,
            pipeline.queue,
            pipeline.queue_capacity,
        )
        try:
            async with create_broker(pipeline) as broker:
                await broker.declare_queue(task_queue(pipeline))
                yield {
                    "broker": broker,
                    "pipeline": pipeline,
                    "database": settings.database,
                    "agent": AgentSettings(),
                }
        finally:
            shutdown_telemetry(telemetry)

    app = FastAPI(
        title=settings.app.name,
        version=version.version,
        description=settings.app.description,
        lifespan=lifespan,
    )

    app.middleware("http")(log_requests)
    app.include_router(api_router)
    return app


app = create_app()
