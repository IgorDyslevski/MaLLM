from opentelemetry.trace import SpanKind
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from src.config import DatabaseSettings
from src.schemas import (
    SimilarTaskMatch,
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


async def _ensure_vector_store(conn: AsyncConnection) -> None:
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    await conn.execute("""
        CREATE TABLE IF NOT EXISTS task_embeddings (
            task_id text PRIMARY KEY REFERENCES inference_results(task_id)
                ON DELETE CASCADE,
            prompt text NOT NULL,
            model text NOT NULL,
            embedding vector NOT NULL,
            created_at timestamptz NOT NULL DEFAULT clock_timestamp()
        )
    """)


def format_vector(values: list[float]) -> str:
    """Отформатировать вектор в строковый литерал pgvector."""
    return "[" + ",".join(f"{value:.8g}" for value in values) + "]"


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
        await _ensure_vector_store(conn)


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


async def list_unembedded_tasks(
    settings: DatabaseSettings, model: str, limit: int = 100
) -> list[StoredTaskResult]:
    """Вернуть последние задачи без сохранённого эмбеддинга для заданной модели."""
    with get_tracer().start_as_current_span(
        "db.list_unembedded_tasks",
        kind=SpanKind.CLIENT,
        attributes={"db.system": "postgresql"},
    ):
        async with await connect(settings) as conn:
            await conn.execute(
                """ALTER TABLE inference_results
                   ADD COLUMN IF NOT EXISTS prompt text NOT NULL DEFAULT ''"""
            )
            await _ensure_vector_store(conn)
            cur = await conn.execute(
                """SELECT r.task_id, r.prompt, r.outcome->>'text',
                          r.processing_seconds, r.completed_at::text
                   FROM inference_results r
                   LEFT JOIN task_embeddings e
                       ON e.task_id = r.task_id AND e.model = %s
                   WHERE r.prompt <> '' AND e.task_id IS NULL
                   ORDER BY r.completed_at DESC
                   LIMIT %s""",
                (model, limit),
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


async def save_task_embeddings(
    settings: DatabaseSettings,
    items: list[tuple[str, str, list[float]]],
    model: str,
) -> None:
    """Сохранить или обновить эмбеддинги задач в таблице task_embeddings."""
    if not items:
        return
    with get_tracer().start_as_current_span(
        "db.save_task_embeddings",
        kind=SpanKind.CLIENT,
        attributes={"db.system": "postgresql", "db.batch.size": len(items)},
    ):
        async with await connect(settings) as conn:
            await _ensure_vector_store(conn)
            for task_id, prompt, embedding in items:
                await conn.execute(
                    """INSERT INTO task_embeddings (task_id, prompt, model, embedding)
                       VALUES (%s, %s, %s, %s::vector)
                       ON CONFLICT (task_id) DO UPDATE SET
                           prompt = EXCLUDED.prompt,
                           model = EXCLUDED.model,
                           embedding = EXCLUDED.embedding,
                           created_at = clock_timestamp()""",
                    (task_id, prompt, model, format_vector(embedding)),
                )


async def search_task_embeddings(
    settings: DatabaseSettings,
    query_embedding: list[float],
    model: str,
    exclude_task_id: str | None = None,
    top_k: int = 5,
) -> list[SimilarTaskMatch]:
    """Найти ближайшие задачи по косинусному сходству в pgvector."""
    if top_k <= 0:
        return []
    vector_literal = format_vector(query_embedding)
    with get_tracer().start_as_current_span(
        "db.search_task_embeddings",
        kind=SpanKind.CLIENT,
        attributes={"db.system": "postgresql"},
    ):
        async with await connect(settings) as conn:
            await _ensure_vector_store(conn)
            cur = await conn.execute(
                """SELECT r.task_id,
                          r.prompt,
                          r.outcome->>'text',
                          f.corrected_response,
                          1 - (e.embedding <=> %s::vector) AS score
                   FROM task_embeddings e
                   JOIN inference_results r ON r.task_id = e.task_id
                   LEFT JOIN training_feedback f ON f.task_id = r.task_id
                   WHERE e.model = %s
                     AND (%s::text IS NULL OR r.task_id <> %s::text)
                   ORDER BY e.embedding <=> %s::vector ASC
                   LIMIT %s""",
                (
                    vector_literal,
                    model,
                    exclude_task_id,
                    exclude_task_id,
                    vector_literal,
                    top_k,
                ),
            )
            rows = await cur.fetchall()
    return [
        SimilarTaskMatch(
            task_id=str(row[0]),
            prompt=str(row[1]),
            model_response=str(row[2]),
            corrected_response=None if row[3] is None else str(row[3]),
            score=max(0.0, round(float(row[4]), 4)),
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
