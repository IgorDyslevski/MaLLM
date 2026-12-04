from psycopg import Error as DatabaseError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import DatabaseSettings
from src.schemas import SimilarTaskMatch, SimilarTasksResult, StoredTaskResult
from src.services.task_store import list_recent_inference_results, list_training_samples
from src.telemetry import get_tracer


def rank_similar_tasks(
    query: str,
    tasks: list[StoredTaskResult],
    corrected_by_task: dict[str, str],
    exclude_task_id: str | None = None,
    top_k: int = 5,
) -> list[SimilarTaskMatch]:
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    candidates = [
        task
        for task in tasks
        if task.prompt.strip() and task.task_id != exclude_task_id
    ]
    if not candidates:
        return []

    corpus = [task.prompt for task in candidates]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    try:
        doc_matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return []

    query_vector = vectorizer.transform([cleaned_query])
    scores = cosine_similarity(query_vector, doc_matrix).ravel()
    ranked_indices = scores.argsort()[::-1]

    matches: list[SimilarTaskMatch] = []
    for index in ranked_indices:
        score = float(scores[index])
        if score <= 0.0:
            break
        task = candidates[int(index)]
        matches.append(
            SimilarTaskMatch(
                task_id=task.task_id,
                prompt=task.prompt,
                model_response=task.text,
                corrected_response=corrected_by_task.get(task.task_id),
                score=round(score, 4),
            )
        )
        if len(matches) >= top_k:
            break
    return matches


async def _load_recent_tasks(database: DatabaseSettings) -> list[StoredTaskResult]:
    try:
        return await list_recent_inference_results(database, limit=100)
    except DatabaseError:
        return []


async def _load_corrected_map(database: DatabaseSettings) -> dict[str, str]:
    try:
        listing = await list_training_samples(database, limit=200)
    except DatabaseError:
        return {}
    return {sample.task_id: sample.corrected_response for sample in listing.samples}


async def find_similar_tasks(
    query: str,
    database: DatabaseSettings,
    exclude_task_id: str | None = None,
    top_k: int = 5,
) -> SimilarTasksResult:
    with get_tracer().start_as_current_span("agent.rag.search_similar_tasks") as span:
        span.set_attribute("rag.top_k", top_k)
        tasks = await _load_recent_tasks(database)
        corrected_by_task = await _load_corrected_map(database)
        matches = rank_similar_tasks(
            query=query,
            tasks=tasks,
            corrected_by_task=corrected_by_task,
            exclude_task_id=exclude_task_id,
            top_k=top_k,
        )
        span.set_attribute("rag.candidates", len(tasks))
        span.set_attribute("rag.hits", len(matches))
        return SimilarTasksResult(query=query, matches=matches)
