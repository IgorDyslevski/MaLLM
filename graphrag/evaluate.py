import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Literal, NamedTuple, TypedDict

import matplotlib.pyplot as plt
import numpy as np

from graphrag.index import GRAPHRAG_DIR, write_json
from graphrag.retrievers import GraphRAGStore, QueryItem, QuerySignals, load_queries

plt.switch_backend("Agg")


class MethodSpec(NamedTuple):
    label: str
    color: str
    marker: str


METHOD_STYLES: dict[str, MethodSpec] = {
    "vector": MethodSpec("Vector RAG (baseline)", "#64748b", "o"),
    "vector_diverse": MethodSpec("Vector RAG (unique docs)", "#0ea5e9", "s"),
    "bm25": MethodSpec("BM25", "#f59e0b", "^"),
    "graph_ppr": MethodSpec("GraphRAG (PPR)", "#8b5cf6", "D"),
    "hybrid_vec_graph": MethodSpec("Hybrid (Vector + PPR)", "#10b981", "P"),
    "hybrid_full": MethodSpec("Hybrid (Vec + BM25 + PPR)", "#2563eb", "X"),
    "hybrid_opt": MethodSpec("Hybrid + Opt (compress + null-exit)", "#dc2626", "*"),
}
K_VALUES = (2, 4, 6, 10)
PRIMARY_K = 6


class EvalPoint(TypedDict):
    method: str
    label: str
    k: int
    recall: float
    mrr: float
    hit: float
    full_hit: float
    avg_tokens: float
    null_abstain_rate: float
    false_abstain_rate: float


class ParetoPoint(TypedDict):
    method: str
    k: int
    recall: float
    tokens: float


class EvalSummary(TypedDict):
    total_queries: int
    primary_k: int
    null_vec_threshold: float
    eval_seconds: float
    points: list[EvalPoint]
    by_query_type_at_primary_k: dict[str, dict[str, float]]
    pareto_frontier_recall: list[ParetoPoint]


def _calibrate_null_threshold(
    items: list[QueryItem], all_signals: list[QuerySignals]
) -> float:
    scores = np.array([sig.max_vec for sig in all_signals], dtype=np.float32)
    is_null = np.array([not item.gold_urls for item in items], dtype=bool)
    null_scores = scores[is_null]
    pos_scores = scores[~is_null]
    best_thr = 0.0
    best_j = -1.0
    for thr in np.linspace(0.15, 0.85, 141):
        fpr = float((pos_scores < thr).mean())
        if fpr > 0.12:
            continue
        score = float((null_scores < thr).mean()) - fpr
        if score > best_j:
            best_j = score
            best_thr = float(thr)
    return round(best_thr, 4)


def _pareto_frontier(
    points: list[EvalPoint], metric: Literal["recall", "mrr"]
) -> list[EvalPoint]:
    sorted_pts = sorted(points, key=lambda p: (p["avg_tokens"], -p[metric]))
    frontier: list[EvalPoint] = []
    best_val = -1.0
    for pt in sorted_pts:
        if pt[metric] > best_val:
            frontier.append(pt)
            best_val = pt[metric]
    return frontier


def _plot_pareto(points: list[EvalPoint], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=170)
    panels: tuple[tuple[Literal["recall", "mrr"], str], ...] = (
        ("recall", "Recall@k vs средний расход токенов"),
        ("mrr", "MRR@k vs средний расход токенов"),
    )
    for ax, (metric, title) in zip(axes, panels, strict=True):
        for method, spec in METHOD_STYLES.items():
            m_pts = sorted(
                (p for p in points if p["method"] == method), key=lambda p: p["k"]
            )
            xs = [p["avg_tokens"] for p in m_pts]
            ys = [p[metric] for p in m_pts]
            ax.plot(xs, ys, color=spec.color, alpha=0.55, linewidth=1.6)
            ax.scatter(
                xs,
                ys,
                color=spec.color,
                marker=spec.marker,
                s=170 if method == "hybrid_opt" else 70,
                label=spec.label,
                zorder=4,
                edgecolors="#0f172a",
                linewidths=0.6,
            )
            for p in m_pts:
                if p["k"] in (2, 6, 10) and method in {
                    "vector",
                    "hybrid_full",
                    "hybrid_opt",
                }:
                    ax.annotate(
                        f"k={p['k']}",
                        (p["avg_tokens"], p[metric]),
                        textcoords="offset points",
                        xytext=(5, 4),
                        fontsize=7.2,
                        color="#1e293b",
                    )
        frontier = _pareto_frontier(points, metric)
        ax.plot(
            [p["avg_tokens"] for p in frontier],
            [p[metric] for p in frontier],
            linestyle="--",
            color="#0f172a",
            linewidth=2.0,
            label="Фронт Парето",
            zorder=5,
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Среднее число токенов контекста на запрос")
        ax.set_ylabel(metric.upper())
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "MultiHopRAG (2 556 вопросов): кривая Парето-оптимальности",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.98))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_by_query_type(
    breakdown: dict[str, dict[str, float]], output_path: Path
) -> None:
    selected = [m for m in METHOD_STYLES if m != "vector_diverse"]
    q_types = ("comparison_query", "inference_query", "temporal_query")
    pretty = {
        "comparison_query": "Comparison\n(856)",
        "inference_query": "Inference\n(816)",
        "temporal_query": "Temporal\n(583)",
    }
    x = np.arange(len(q_types))
    width = 0.13
    fig, ax = plt.subplots(figsize=(11.5, 5.5), dpi=160)
    for idx, method in enumerate(selected):
        spec = METHOD_STYLES[method]
        vals = [breakdown[method].get(qt, 0.0) for qt in q_types]
        offset = (idx - (len(selected) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=spec.label, color=spec.color)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty[qt] for qt in q_types], fontsize=10)
    ax.set_ylabel(f"Recall@{PRIMARY_K}")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Качество поиска (Recall@{PRIMARY_K}) по типам вопросов MultiHopRAG",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=3, fontsize=8.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _evaluate_pair(
    store: GraphRAGStore,
    items: list[QueryItem],
    all_signals: list[QuerySignals],
    method: str,
    k: int,
    threshold: float,
) -> tuple[EvalPoint, dict[str, float]]:
    recalls: list[float] = []
    mrrs: list[float] = []
    hits: list[float] = []
    full_hits: list[float] = []
    tokens_list: list[int] = []
    null_abstain = 0
    null_total = 0
    false_abstain = 0
    by_type: dict[str, list[float]] = defaultdict(list)

    for item, sig in zip(items, all_signals, strict=True):
        res = store.retrieve_from_signals(
            item.query, method, k, sig, null_vec_threshold=threshold
        )
        tokens_list.append(res.tokens)
        if not item.gold_urls:
            null_total += 1
            null_abstain += int(res.abstained)
            continue
        false_abstain += int(res.abstained)
        retrieved_urls = list(dict.fromkeys(h.url for h in res.hits))
        found = item.gold_urls & set(retrieved_urls)
        recall = len(found) / len(item.gold_urls)
        recalls.append(recall)
        hits.append(1.0 if found else 0.0)
        full_hits.append(1.0 if len(found) == len(item.gold_urls) else 0.0)
        mrrs.append(
            next(
                (
                    1.0 / rank
                    for rank, url in enumerate(retrieved_urls, start=1)
                    if url in item.gold_urls
                ),
                0.0,
            )
        )
        by_type[item.question_type].append(recall)

    null_rate = round(null_abstain / max(1, null_total), 4)
    point = EvalPoint(
        method=method,
        label=METHOD_STYLES[method].label,
        k=k,
        recall=round(fmean(recalls), 4),
        mrr=round(fmean(mrrs), 4),
        hit=round(fmean(hits), 4),
        full_hit=round(fmean(full_hits), 4),
        avg_tokens=round(fmean(tokens_list), 1),
        null_abstain_rate=null_rate,
        false_abstain_rate=round(false_abstain / max(1, len(recalls)), 4),
    )
    breakdown = {qt: round(fmean(vals), 4) for qt, vals in by_type.items()}
    breakdown["null_abstain_rate"] = null_rate
    return point, breakdown


def run_evaluation() -> EvalSummary:
    """Оценить все ретриверы на полном датасете MultiHopRAG и построить графики."""
    started = time.perf_counter()
    items = load_queries()
    store = GraphRAGStore()
    all_signals = store.prepare_signals([item.query for item in items])
    null_threshold = _calibrate_null_threshold(items, all_signals)

    points: list[EvalPoint] = []
    breakdown_primary: dict[str, dict[str, float]] = {}
    for method in METHOD_STYLES:
        for k in K_VALUES:
            point, breakdown = _evaluate_pair(
                store, items, all_signals, method, k, null_threshold
            )
            points.append(point)
            if k == PRIMARY_K:
                breakdown_primary[method] = breakdown

    pareto_recall = [
        ParetoPoint(
            method=p["method"], k=p["k"], recall=p["recall"], tokens=p["avg_tokens"]
        )
        for p in _pareto_frontier(points, "recall")
    ]
    _plot_pareto(points, GRAPHRAG_DIR / "pareto.png")
    _plot_by_query_type(breakdown_primary, GRAPHRAG_DIR / "by_query_type.png")

    summary = EvalSummary(
        total_queries=len(items),
        primary_k=PRIMARY_K,
        null_vec_threshold=null_threshold,
        eval_seconds=round(time.perf_counter() - started, 2),
        points=points,
        by_query_type_at_primary_k=breakdown_primary,
        pareto_frontier_recall=pareto_recall,
    )
    write_json(GRAPHRAG_DIR / "results.json", summary, indent=2)
    return summary


if __name__ == "__main__":
    data = run_evaluation()
    print(
        f"Done in {data['eval_seconds']}s | null_threshold={data['null_vec_threshold']}"
    )
    for pt in data["points"]:
        if pt["k"] == PRIMARY_K:
            print(
                f"{pt['method']:18s} R@{PRIMARY_K}={pt['recall']:.4f} "
                f"MRR={pt['mrr']:.4f} Hit={pt['hit']:.4f} Full={pt['full_hit']:.4f} "
                f"Tok={pt['avg_tokens']:6.1f} NullAbs={pt['null_abstain_rate']:.2%}"
            )
