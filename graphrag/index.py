import json
import re
import time
import urllib.request
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer

GRAPHRAG_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = GRAPHRAG_DIR / "artifacts"
CORPUS_URL = (
    "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json"
)
QUERIES_URL = (
    "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/MultiHopRAG.json"
)
EMBEDDING_MODEL = "microsoft/harrier-oss-v1-270m"
CHUNK_WORDS = 300
CHUNK_OVERLAP = 48
MAX_ENTITY_DF_RATIO = 0.35
MIN_COOCCUR_WEIGHT = 2

KEEP_LABELS = frozenset(
    {
        "PERSON",
        "ORG",
        "GPE",
        "LOC",
        "PRODUCT",
        "EVENT",
        "WORK_OF_ART",
        "LAW",
        "NORP",
        "FAC",
        "DATE",
    }
)
STOP_ENTITIES = frozenset(
    {
        "today",
        "yesterday",
        "tomorrow",
        "tonight",
        "this year",
        "last year",
        "next year",
        "this month",
        "last month",
        "next month",
        "this week",
        "last week",
        "next week",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "one",
        "two",
        "three",
        "first",
        "second",
        "third",
        "us",
        "years",
        "days",
        "months",
        "weeks",
        "recent years",
        "daily",
        "weekly",
        "monthly",
        "annual",
        "earlier this year",
        "earlier this month",
        "earlier this week",
        "past year",
        "past few years",
        "a year",
        "a few days",
        "a week",
        "a month",
        "2023",
        "2024",
        "2022",
    }
)
POSSESSIVE_RE = re.compile(r"['’]s$")
WHITESPACE_RE = re.compile(r"\s+")
PUNCT_EDGE_RE = re.compile(r"^[\W_]+|[\W_]+$")
YEAR_RE = re.compile(r"^(19|20)\d{2}$")


class ChunkRecord(TypedDict):
    chunk_idx: int
    article_idx: int
    url: str
    title: str
    source: str
    published_at: str
    category: str
    text: str
    body: str


class EntityRecord(TypedDict):
    entity_idx: int
    name: str
    label: str
    df: int
    mentions: int


def normalize_entity(raw: str) -> str:
    """Нормализовать упоминание сущности для дедупликации узлов графа."""
    cleaned = raw.strip().lower()
    cleaned = POSSESSIVE_RE.sub("", cleaned)
    cleaned = PUNCT_EDGE_RE.sub("", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).removeprefix("the ")
    if cleaned in {"u.s", "united states of america"}:
        return "united states"
    if len(cleaned) < 2:
        return ""
    if cleaned.isdigit() and not YEAR_RE.match(cleaned):
        return ""
    if cleaned in STOP_ENTITIES:
        return ""
    return cleaned


def write_json(path: Path, payload: object, indent: int | None = None) -> None:
    """Записать объект в JSON-файл в кодировке UTF-8."""
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=indent), encoding="utf-8"
    )


def encode_texts(
    model: SentenceTransformer,
    texts: list[str],
    batch_size: int = 32,
    prompt_name: str | None = None,
) -> np.ndarray:
    """Закодировать список текстов в L2-нормированные векторы float32."""
    return model.encode(
        texts,
        batch_size=batch_size,
        prompt_name=prompt_name,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)


def _download_if_missing(url: str, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, destination)


def _split_chunks(
    article: dict[str, object], article_idx: int, start_idx: int
) -> list[ChunkRecord]:
    title = str(article.get("title") or "").strip()
    source = str(article.get("source") or "").strip()
    published_at = str(article.get("published_at") or "").strip()
    category = str(article.get("category") or "").strip()
    url = str(article.get("url") or "").strip()
    body = str(article.get("body") or "").strip()
    header = f"[{source} | {published_at[:10]} | {title}]"
    words = body.split()
    if not words:
        return []
    step = CHUNK_WORDS - CHUNK_OVERLAP
    chunks: list[ChunkRecord] = []
    for start in range(0, len(words), step):
        segment = " ".join(words[start : start + CHUNK_WORDS])
        chunks.append(
            ChunkRecord(
                chunk_idx=start_idx + len(chunks),
                article_idx=article_idx,
                url=url,
                title=title,
                source=source,
                published_at=published_at,
                category=category,
                text=f"{header}\n{segment}",
                body=segment,
            )
        )
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def _save_subgraph_plot(
    graph: nx.Graph,
    entities: list[EntityRecord],
    chunks: list[ChunkRecord],
    center_name: str,
    output_path: Path,
) -> None:
    plt.switch_backend("Agg")
    center = next((e for e in entities if e["name"] == center_name), None)
    if center is None:
        center = max(
            (e for e in entities if e["label"] in {"PERSON", "ORG"}),
            key=lambda e: e["df"],
        )
    center_node = f"E::{center['entity_idx']}"
    neighbors = sorted(
        (
            n
            for n in graph.neighbors(center_node)
            if graph.nodes[n].get("kind") == "entity"
        ),
        key=lambda n: float(graph[center_node][n].get("weight", 1.0)),
        reverse=True,
    )[:14]
    chunk_neighbors = [
        n for n in graph.neighbors(center_node) if graph.nodes[n].get("kind") == "chunk"
    ][:6]
    selected = [center_node, *neighbors, *chunk_neighbors]
    sub = graph.subgraph(selected)

    pos = nx.spring_layout(sub, seed=42, k=1.15)
    color_map = {
        "PERSON": "#2563eb",
        "ORG": "#0d9488",
        "GPE": "#7c3aed",
        "PRODUCT": "#d97706",
        "SOURCE": "#dc2626",
        "DATE": "#4f46e5",
    }
    colors: list[str] = []
    sizes: list[int] = []
    labels: dict[str, str] = {}
    for node in sub.nodes:
        data = sub.nodes[node]
        if node == center_node:
            colors.append("#ef4444")
            sizes.append(1200)
            labels[node] = center["name"].title()
        elif data.get("kind") == "entity":
            colors.append(color_map.get(str(data.get("label")), "#64748b"))
            sizes.append(620)
            labels[node] = str(data.get("name"))[:22]
        else:
            c_idx = int(str(node).split("::", 1)[1])
            colors.append("#cbd5e1")
            sizes.append(360)
            labels[node] = f"chunk #{c_idx}\n({chunks[c_idx]['source'][:12]})"

    fig, ax = plt.subplots(figsize=(11, 7), dpi=160)
    nx.draw_networkx_edges(sub, pos, ax=ax, alpha=0.35, edge_color="#64748b", width=1.1)
    nx.draw_networkx_nodes(
        sub, pos, ax=ax, node_color=colors, node_size=sizes, edgecolors="#0f172a"
    )
    nx.draw_networkx_labels(sub, pos, labels=labels, ax=ax, font_size=7.5)
    ax.set_title(
        f"Фрагмент графа знаний вокруг сущности «{center['name'].title()}» "
        f"(MultiHopRAG, 0 LLM-токенов на индексацию)",
        fontsize=11,
        pad=12,
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def build_index() -> dict[str, object]:
    """Скачать MultiHopRAG, построить граф знаний NetworkX и посчитать эмбеддинги."""
    started = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    corpus_path = ARTIFACTS_DIR / "corpus.json"
    queries_path = ARTIFACTS_DIR / "MultiHopRAG.json"
    _download_if_missing(CORPUS_URL, corpus_path)
    _download_if_missing(QUERIES_URL, queries_path)

    corpus: list[dict[str, object]] = json.loads(corpus_path.read_text("utf-8"))
    chunks: list[ChunkRecord] = []
    for article_idx, article in enumerate(corpus):
        chunks.extend(_split_chunks(article, article_idx, len(chunks)))

    total_words = sum(len(str(a.get("body") or "").split()) for a in corpus)
    nlp = spacy.load("en_core_web_sm", disable=["tagger", "parser", "lemmatizer"])
    if "sentencizer" not in nlp.pipe_names:
        nlp.add_pipe("sentencizer")

    raw_mentions = 0
    raw_unique: set[str] = set()
    label_votes: dict[str, Counter[str]] = defaultdict(Counter)
    mention_counts: Counter[str] = Counter()
    entity_chunks: dict[str, set[int]] = defaultdict(set)
    cooccur_counts: Counter[tuple[str, str]] = Counter()
    chunk_texts = [c["text"] for c in chunks]

    for chunk, doc in zip(chunks, nlp.pipe(chunk_texts, batch_size=64), strict=True):
        c_idx = chunk["chunk_idx"]
        for sent in doc.sents:
            sent_entities: set[str] = set()
            for ent in sent.ents:
                if ent.label_ not in KEEP_LABELS:
                    continue
                raw_mentions += 1
                raw_unique.add(ent.text.strip())
                norm = normalize_entity(ent.text)
                if not norm:
                    continue
                mention_counts[norm] += 1
                label_votes[norm][ent.label_] += 1
                entity_chunks[norm].add(c_idx)
                sent_entities.add(norm)
            if len(sent_entities) <= 12:
                cooccur_counts.update(combinations(sorted(sent_entities), 2))
        source_norm = normalize_entity(chunk["source"])
        if source_norm:
            key = f"source:{source_norm}"
            mention_counts[key] += 1
            label_votes[key]["SOURCE"] += 1
            entity_chunks[key].add(c_idx)

    unique_after_dedup = len(entity_chunks)
    max_df = max(2, int(len(chunks) * MAX_ENTITY_DF_RATIO))
    kept_names = sorted(
        name
        for name, c_set in entity_chunks.items()
        if name.startswith("source:") or len(c_set) <= max_df
    )
    pruned_high_df = unique_after_dedup - len(kept_names)
    name_to_idx = {name: idx for idx, name in enumerate(kept_names)}

    entities: list[EntityRecord] = [
        EntityRecord(
            entity_idx=idx,
            name=name,
            label=label_votes[name].most_common(1)[0][0],
            df=len(entity_chunks[name]),
            mentions=mention_counts[name],
        )
        for idx, name in enumerate(kept_names)
    ]

    graph: nx.Graph = nx.Graph()
    for ent in entities:
        graph.add_node(
            f"E::{ent['entity_idx']}",
            kind="entity",
            name=ent["name"],
            label=ent["label"],
            df=ent["df"],
        )
    for chunk in chunks:
        graph.add_node(
            f"C::{chunk['chunk_idx']}",
            kind="chunk",
            article_idx=chunk["article_idx"],
            url=chunk["url"],
            source=chunk["source"],
        )

    for ent in entities:
        e_node = f"E::{ent['entity_idx']}"
        for c_idx in entity_chunks[ent["name"]]:
            graph.add_edge(e_node, f"C::{c_idx}", kind="mentions", weight=1.0)
    mention_edges = graph.number_of_edges()

    for (left, right), weight in cooccur_counts.items():
        if weight < MIN_COOCCUR_WEIGHT:
            continue
        l_idx = name_to_idx.get(left)
        r_idx = name_to_idx.get(right)
        if l_idx is None or r_idx is None:
            continue
        graph.add_edge(
            f"E::{l_idx}", f"E::{r_idx}", kind="cooccurs", weight=float(weight)
        )
    cooccur_edges = graph.number_of_edges() - mention_edges

    embed_started = time.perf_counter()
    model = SentenceTransformer(EMBEDDING_MODEL)
    chunk_embs = encode_texts(model, chunk_texts, batch_size=32)
    entity_embs = encode_texts(
        model, [e["name"].removeprefix("source:") for e in entities], batch_size=128
    )
    embed_seconds = round(time.perf_counter() - embed_started, 2)

    np.save(ARTIFACTS_DIR / "chunk_embeddings.npy", chunk_embs)
    np.save(ARTIFACTS_DIR / "entity_embeddings.npy", entity_embs)
    write_json(ARTIFACTS_DIR / "chunks.json", chunks)
    write_json(ARTIFACTS_DIR / "entities.json", entities)
    write_json(ARTIFACTS_DIR / "graph.json", nx.node_link_data(graph))
    _save_subgraph_plot(
        graph,
        entities,
        chunks,
        "sam bankman-fried",
        GRAPHRAG_DIR / "sample_subgraph.png",
    )

    label_distribution = dict(Counter(e["label"] for e in entities).most_common())
    top_entities = [
        {"name": e["name"], "label": e["label"], "df": e["df"]}
        for e in sorted(
            (e for e in entities if not e["name"].startswith("source:")),
            key=lambda e: e["df"],
            reverse=True,
        )[:15]
    ]
    est_corpus_tokens = round(total_words * 1.3)
    stats: dict[str, object] = {
        "articles": len(corpus),
        "chunks": len(chunks),
        "chunk_words": CHUNK_WORDS,
        "chunk_overlap": CHUNK_OVERLAP,
        "total_corpus_words": total_words,
        "estimated_corpus_tokens": est_corpus_tokens,
        "llm_tokens_indexing": 0,
        "estimated_llm_graphrag_tokens": round(est_corpus_tokens * 2.5),
        "raw_entity_mentions": raw_mentions,
        "unique_entities_before_dedup": len(raw_unique),
        "unique_entities_after_dedup": unique_after_dedup,
        "pruned_high_df_entities": pruned_high_df,
        "final_entities": len(entities),
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "mention_edges": mention_edges,
        "cooccur_edges": cooccur_edges,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": int(chunk_embs.shape[1]),
        "storage_format": "NetworkX node-link JSON + float32 NumPy",
        "embed_seconds": embed_seconds,
        "total_index_seconds": round(time.perf_counter() - started, 2),
        "label_distribution": label_distribution,
        "top_entities": top_entities,
    }
    write_json(GRAPHRAG_DIR / "index_stats.json", stats, indent=2)
    return stats


if __name__ == "__main__":
    result = build_index()
    print(json.dumps(result, ensure_ascii=False, indent=2))
