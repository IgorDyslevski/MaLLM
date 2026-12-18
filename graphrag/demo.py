import argparse
import json
import urllib.request

from graphrag.index import GRAPHRAG_DIR
from graphrag.retrievers import (
    GraphRAGStore,
    QuerySignals,
    RetrievalResult,
    load_queries,
)
from src.config import AgentSettings


def _generate_answer(query: str, context: str, settings: AgentSettings) -> str:
    if not settings.api_key:
        return "AGENT_API_KEY не задан — пропуск генерации ответа."
    url = f"{settings.base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": settings.model,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer concisely using ONLY the provided context. "
                    "If the context is empty or does not contain the answer, "
                    "reply strictly: Insufficient information."
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {settings.api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=settings.timeout_seconds) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data["choices"][0]["message"].get("content") or "").strip()


def _print_answer(query: str, res: RetrievalResult, settings: AgentSettings) -> None:
    if res.abstained:
        print("  llm_answer: Insufficient information.")
        return
    context = "\n\n---\n\n".join(h.text for h in res.hits)
    print(f"  llm_answer: {_generate_answer(query, context, settings)}")


def _print_single(
    store: GraphRAGStore,
    signals: QuerySignals,
    query: str,
    method: str,
    top_k: int,
    threshold: float,
    gold_urls: frozenset[str] = frozenset(),
) -> RetrievalResult:
    res = store.retrieve_from_signals(
        query, method, top_k, signals, null_vec_threshold=threshold
    )
    print(
        f"  [{method}] tokens={res.tokens} "
        f"max_vec={res.max_raw_score} abstained={res.abstained}"
    )
    print(f"  seed_entities: {res.seed_entities[:8]}")
    if res.abstained:
        print("  -> Ранний выход (null_query): контекст не отправляется в LLM.")
    else:
        for rank, hit in enumerate(res.hits, start=1):
            mark = " [GOLD]" if hit.url in gold_urls else ""
            print(
                f"  {rank}. ({hit.score:.4f}) "
                f"[{hit.source} | {hit.published_at[:10]}] {hit.title[:70]}{mark}"
            )
    return res


def _run_preset(
    store: GraphRAGStore,
    threshold: float,
    top_k: int,
    settings: AgentSettings | None,
) -> None:
    items = load_queries()
    samples = [
        next(item for item in items if item.question_type == q_type)
        for q_type in ("comparison_query", "temporal_query", "null_query")
    ]
    all_signals = store.prepare_signals([s.query for s in samples])
    for sample, signals in zip(samples, all_signals, strict=True):
        print(f"\n=== {sample.question_type} ===")
        print(f"Q: {sample.query}")
        print(f"gold_answer: {sample.answer}")
        _print_single(
            store, signals, sample.query, "vector", top_k, 0.0, sample.gold_urls
        )
        res = _print_single(
            store,
            signals,
            sample.query,
            "hybrid_opt",
            top_k,
            threshold,
            sample.gold_urls,
        )
        if settings is not None:
            _print_answer(sample.query, res, settings)


def main() -> None:
    """CLI для живой демонстрации графа знаний и GraphRAG на защите ДЗ 7."""
    parser = argparse.ArgumentParser(description="MultiHopRAG GraphRAG demo CLI")
    parser.add_argument(
        "--mode", choices=("stats", "preset", "query"), default="preset"
    )
    parser.add_argument("--query", default="")
    parser.add_argument("--method", default="hybrid_opt")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--answer", choices=("yes", "no"), default="no")
    args = parser.parse_args()

    if args.mode == "stats":
        print((GRAPHRAG_DIR / "index_stats.json").read_text("utf-8"))
        return
    if args.mode == "query" and not args.query.strip():
        raise SystemExit("Укажите --query для режима --mode query")

    store = GraphRAGStore()
    results = json.loads((GRAPHRAG_DIR / "results.json").read_text("utf-8"))
    threshold = float(results["null_vec_threshold"])
    settings = AgentSettings() if args.answer == "yes" else None

    if args.mode == "preset":
        _run_preset(store, threshold, args.top_k, settings)
        return
    query = args.query.strip()
    signals = store.prepare_signals([query])[0]
    res = _print_single(store, signals, query, args.method, args.top_k, threshold)
    if settings is not None:
        _print_answer(query, res, settings)


if __name__ == "__main__":
    main()
