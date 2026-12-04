from opentelemetry.trace import SpanKind
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from src.config import DatabaseSettings
from src.schemas import (
    StoredTaskResult,
    TaskResult,
    TrainingFeedbackInput,
    TrainingFeedbackList,
    TrainingFeedbackRecord,
)
from src.telemetry import get_tracer


async def connect(settings: DatabaseSettings) -> AsyncConnection:
    return await AsyncConnection.connect(
        host=settings.host,
        port=settings.port,
        user=settings.username,
        password=settings.password,
        dbname=settings.database_name,
        connect_timeout=5,
    )


async def initialize_tables(settings: DatabaseSettings) -> None:
    async with await connect(settings) as conn:
        # Несколько воркеров могут одновременно стартовать на пустой базе.
        await conn.execute("SELECT pg_advisory_xact_lock(5278004)")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS inference_results (
                task_id text PRIMARY KEY,
                prompt text NOT NULL DEFAULT '',
                outcome jsonb NOT NULL,
                processing_seconds double precision NOT NULL,
                submitted_at timestamptz NOT NULL,
                completed_at timestamptz NOT NULL DEFAULT clock_timestamp()
            )
        """)
        await conn.execute("""
            ALTER TABLE inference_results
            ADD COLUMN IF NOT EXISTS prompt text NOT NULL DEFAULT ''
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS inference_failures (
                message_id text PRIMARY KEY, attempts integer NOT NULL
            )
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS training_feedback (
                task_id text PRIMARY KEY,
                prompt text NOT NULL,
                model_response text NOT NULL,
                corrected_response text NOT NULL,
                text text NOT NULL,
                comment text NOT NULL DEFAULT '',
                created_at timestamptz NOT NULL DEFAULT clock_timestamp()
            )
        """)


async def save_result(
    settings: DatabaseSettings,
    result: TaskResult,
    submitted_at: float,
    prompt: str = "",
) -> None:
    with get_tracer().start_as_current_span(
        "db.save_result",
        kind=SpanKind.CLIENT,
        attributes={
            "db.system": "postgresql",
            "mallm.task_id": result.task_id,
        },
    ):
        async with await connect(settings) as conn:
            await conn.execute(
                """INSERT INTO inference_results
                       (task_id, prompt, outcome, processing_seconds, submitted_at)
                   VALUES (%s, %s, %s, %s, to_timestamp(%s))
                   ON CONFLICT (task_id) DO NOTHING""",
                (
                    result.task_id,
                    prompt,
                    Jsonb(result.outcome.model_dump()),
                    result.processing_seconds,
                    submitted_at,
                ),
            )


async def get_task_result(
    settings: DatabaseSettings, task_id: str
) -> StoredTaskResult | None:
    """Вернуть сохранённый результат инференса по идентификатору задачи."""
    with get_tracer().start_as_current_span(
        "db.get_task_result",
        kind=SpanKind.CLIENT,
        attributes={"db.system": "postgresql", "mallm.task_id": task_id},
    ):
        async with await connect(settings) as conn:
            cur = await conn.execute(
                """SELECT task_id, prompt, outcome->>'text',
                          processing_seconds, completed_at::text
                   FROM inference_results
                   WHERE task_id = %s""",
                (task_id,),
            )
            row = await cur.fetchone()
    if row is None:
        return None
    return StoredTaskResult(
        task_id=str(row[0]),
        prompt=str(row[1]),
        text=str(row[2]),
        processing_seconds=float(row[3]),
        completed_at=str(row[4]),
    )


async def save_training_sample(
    settings: DatabaseSettings, sample: TrainingFeedbackInput
) -> TrainingFeedbackRecord:
    """Сохранить или обновить исправленный пример в таблице training_feedback."""
    full_text = f"{sample.prompt.rstrip()}\n{sample.corrected_response}"
    with get_tracer().start_as_current_span(
        "db.save_training_sample",
        kind=SpanKind.CLIENT,
        attributes={"db.system": "postgresql", "mallm.task_id": sample.task_id},
    ):
        async with await connect(settings) as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS training_feedback (
                    task_id text PRIMARY KEY,
                    prompt text NOT NULL,
                    model_response text NOT NULL,
                    corrected_response text NOT NULL,
                    text text NOT NULL,
                    comment text NOT NULL DEFAULT '',
                    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
                )
            """)
            cur = await conn.execute(
                """INSERT INTO training_feedback
                       (task_id, prompt, model_response,
                        corrected_response, text, comment)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (task_id) DO UPDATE SET
                       corrected_response = EXCLUDED.corrected_response,
                       text = EXCLUDED.text,
                       comment = EXCLUDED.comment
                   RETURNING task_id, prompt, model_response,
                             corrected_response, text, comment, created_at::text""",
                (
                    sample.task_id,
                    sample.prompt,
                    sample.model_response,
                    sample.corrected_response,
                    full_text,
                    sample.comment,
                ),
            )
            row = await cur.fetchone()
    assert row is not None
    return TrainingFeedbackRecord(
        task_id=str(row[0]),
        prompt=str(row[1]),
        model_response=str(row[2]),
        corrected_response=str(row[3]),
        text=str(row[4]),
        comment=str(row[5]),
        created_at=str(row[6]),
    )


async def list_training_samples(
    settings: DatabaseSettings, limit: int = 10
) -> TrainingFeedbackList:
    """Вернуть последние сохранённые примеры для дообучения и их общее число."""
    with get_tracer().start_as_current_span(
        "db.list_training_samples",
        kind=SpanKind.CLIENT,
        attributes={"db.system": "postgresql"},
    ):
        async with await connect(settings) as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS training_feedback (
                    task_id text PRIMARY KEY,
                    prompt text NOT NULL,
                    model_response text NOT NULL,
                    corrected_response text NOT NULL,
                    text text NOT NULL,
                    comment text NOT NULL DEFAULT '',
                    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
                )
            """)
            count_cur = await conn.execute("SELECT count(*) FROM training_feedback")
            count_row = await count_cur.fetchone()
            cur = await conn.execute(
                """SELECT task_id, prompt, model_response,
                          corrected_response, text, comment, created_at::text
                   FROM training_feedback
                   ORDER BY created_at DESC
                   LIMIT %s""",
                (limit,),
            )
            rows = await cur.fetchall()
    assert count_row is not None
    samples = [
        TrainingFeedbackRecord(
            task_id=str(row[0]),
            prompt=str(row[1]),
            model_response=str(row[2]),
            corrected_response=str(row[3]),
            text=str(row[4]),
            comment=str(row[5]),
            created_at=str(row[6]),
        )
        for row in rows
    ]
    return TrainingFeedbackList(total=int(count_row[0]), samples=samples)


async def list_recent_inference_results(
    settings: DatabaseSettings, limit: int = 100
) -> list[StoredTaskResult]:
    """Вернуть последние выполненные задачи из inference_results с непустым prompt."""
    with get_tracer().start_as_current_span(
        "db.list_recent_inference_results",
        kind=SpanKind.CLIENT,
        attributes={"db.system": "postgresql"},
    ):
        async with await connect(settings) as conn:
            await conn.execute(
                """ALTER TABLE inference_results
                   ADD COLUMN IF NOT EXISTS prompt text NOT NULL DEFAULT ''"""
            )
            cur = await conn.execute(
                """SELECT task_id, prompt, outcome->>'text',
                          processing_seconds, completed_at::text
                   FROM inference_results
                   WHERE prompt <> ''
                   ORDER BY completed_at DESC
                   LIMIT %s""",
                (limit,),
            )
            rows = await cur.fetchall()
    return [
        StoredTaskResult(
            task_id=str(row[0]),
            prompt=str(row[1]),
            text=str(row[2]),
            processing_seconds=float(row[3]),
            completed_at=str(row[4]),
        )
        for row in rows
    ]


async def record_failure(settings: DatabaseSettings, message_id: str) -> int:
    with get_tracer().start_as_current_span(
        "db.record_failure",
        kind=SpanKind.CLIENT,
        attributes={"db.system": "postgresql"},
    ):
        async with await connect(settings) as conn:
            cur = await conn.execute(
                """INSERT INTO inference_failures VALUES (%s, 1)
                   ON CONFLICT (message_id) DO UPDATE
                   SET attempts = inference_failures.attempts + 1 RETURNING attempts""",
                (message_id,),
            )
            row = await cur.fetchone()
            assert row is not None
            return int(row[0])
