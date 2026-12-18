import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import spacy
from rank_bm25 import BM25Okapi
from scipy import sparse
from sentence_transformers import SentenceTransformer

from graphrag.index import (
    ARTIFACTS_DIR,
    EMBEDDING_MODEL,
    KEEP_LABELS,
    ChunkRecord,
    EntityRecord,
    encode_texts,
    normalize_entity,
)

type Ranked = list[tuple[int, float]]

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
QUERY_PROMPT_NAME = "web_search_query"
RRF_K = 60.0
PPR_DAMPING = 0.85
PPR_ITERATIONS = 16
DENSE_ENTITY_TOP = 8
MAX_COMPRESSED_SENTENCES = 3
SIGNAL_POOL_SIZE = 80


class QueryItem(NamedTuple):
    query: str
    question_type: str
    answer: str
    gold_urls: frozenset[str]


def load_queries(path: Path = ARTIFACTS_DIR / "MultiHopRAG.json") -> list[QueryItem]:
    """Загрузить вопросы MultiHopRAG и извлечь множество gold URL."""
    raw: list[dict[str, object]] = json.loads(path.read_text("utf-8"))
    items: list[QueryItem] = []
    for row in raw:
        evidence = row.get("evidence_list")
        urls = (
            frozenset(
                str(ev["url"])
                for ev in evidence
                if isinstance(ev, dict) and ev.get("url")
            )
            if isinstance(evidence, list)
            else frozenset()
        )
        items.append(
            QueryItem(
                query=str(row["query"]),
                question_type=str(row["question_type"]),
                answer=str(row.get("answer") or ""),
                gold_urls=urls,
            )
        )
    return items


def estimate_tokens(text: str) -> int:
    """Оценить число токенов по словам (коэффициент 1.3 для английского текста)."""
    return round(len(text.split()) * 1.3)


def tokenize_bm25(text: str) -> list[str]:
    """Токенизировать текст для BM25Okapi."""
    return TOKEN_RE.findall(text.lower())


def compress_chunk(
    chunk: ChunkRecord, query_tokens: set[str], seed_terms: set[str]
) -> str:
    """Сжать чанк до заголовка и наиболее релевантных предложений."""
    header = chunk["text"].split("\n", 1)[0]
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(chunk["body"]) if s.strip()]
    if len(sentences) <= MAX_COMPRESSED_SENTENCES:
        return chunk["text"]
    scored: list[tuple[float, int, str]] = []
    for pos, sent in enumerate(sentences):
        lower = sent.lower()
        overlap = len(set(TOKEN_RE.findall(lower)) & query_tokens)
        ent_hits = sum(2.0 for term in seed_terms if term in lower)
        pos_bonus = 0.35 if pos == 0 else 0.0
        scored.append((overlap + ent_hits + pos_bonus, pos, sent))
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = sorted(scored[:MAX_COMPRESSED_SENTENCES], key=lambda item: item[1])
    return f"{header}\n{' ... '.join(item[2] for item in chosen)}"


def _top_ranked(scores: np.ndarray, limit: int) -> Ranked:
    if limit >= len(scores):
        order = np.argsort(scores)[::-1]
    else:
        part = np.argpartition(scores, -limit)[-limit:]
        order = part[np.argsort(scores[part])[::-1]]
    return [(int(i), float(scores[i])) for i in order]


def _rrf_fuse(rankings: list[tuple[Ranked, float]]) -> Ranked:
    fused: dict[int, float] = {}
    for ranked, weight in rankings:
        for rank, (idx, _) in enumerate(ranked, start=1):
            fused[idx] = fused.get(idx, 0.0) + weight / (RRF_K + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


@dataclass(frozen=True)
class RetrievalHit:
    url: str
    title: str
    source: str
    published_at: str
    text: str
    score: float


@dataclass(frozen=True)
class RetrievalResult:
    hits: list[RetrievalHit]
    tokens: int
    abstained: bool
    seed_entities: list[str]
    max_raw_score: float


@dataclass(frozen=True)
class QuerySignals:
    vec: Ranked
    bm25: Ranked
    ppr: Ranked
    seed_names: list[str]
    max_vec: float


class GraphRAGStore:
    """Загруженный индекс MultiHopRAG для быстрого векторного, BM25 и PPR-поиска."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.chunks: list[ChunkRecord] = json.loads(
            (artifacts_dir / "chunks.json").read_text("utf-8")
        )
        self.entities: list[EntityRecord] = json.loads(
            (artifacts_dir / "entities.json").read_text("utf-8")
        )
        self.chunk_embs: np.ndarray = np.load(artifacts_dir / "chunk_embeddings.npy")
        self.entity_embs: np.ndarray = np.load(artifacts_dir / "entity_embeddings.npy")
        raw_graph: dict[str, object] = json.loads(
            (artifacts_dir / "graph.json").read_text("utf-8")
        )
        edges = raw_graph["edges"]
        if not isinstance(edges, list):
            raise ValueError("graph.json не содержит список рёбер 'edges'")

        self.num_entities = len(self.entities)
        self.num_chunks = len(self.chunks)
        self.entity_name_to_idx = {e["name"]: e["entity_idx"] for e in self.entities}
        self.source_names = [
            e["name"].removeprefix("source:")
            for e in self.entities
            if e["name"].startswith("source:")
        ]
        self.entity_idf = np.array(
            [
                math.log((self.num_chunks + 1.0) / (e["df"] + 1.0)) + 1.0
                for e in self.entities
            ],
            dtype=np.float32,
        )
        self.transition = self._build_transition_matrix(edges)
        self.bm25 = BM25Okapi([tokenize_bm25(c["text"]) for c in self.chunks])
        self.nlp = spacy.load(
            "en_core_web_sm", disable=["tagger", "parser", "lemmatizer"]
        )
        self.encoder = SentenceTransformer(EMBEDDING_MODEL)

    def _build_transition_matrix(
        self, edges: list[dict[str, object]]
    ) -> sparse.csr_matrix:
        total = self.num_entities + self.num_chunks
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for edge in edges:
            ui = self._node_index(str(edge["source"]))
            vi = self._node_index(str(edge["target"]))
            if edge.get("kind") == "mentions":
                weight = float(self.entity_idf[min(ui, vi)])
            else:
                raw_w = edge.get("weight", 1.0)
                weight = 0.5 * math.log1p(
                    float(raw_w) if isinstance(raw_w, int | float) else 1.0
                )
            rows.extend((ui, vi))
            cols.extend((vi, ui))
            data.extend((weight, weight))
        mat = sparse.csr_matrix(
            (data, (rows, cols)), shape=(total, total), dtype=np.float32
        )
        col_sums = np.asarray(mat.sum(axis=0)).ravel()
        inv_sums = np.divide(
            1.0, col_sums, out=np.zeros_like(col_sums), where=col_sums > 0
        )
        return (mat @ sparse.diags(inv_sums, format="csr")).tocsr()

    def _node_index(self, node: str) -> int:
        prefix, raw_id = node.split("::", 1)
        idx = int(raw_id)
        return idx if prefix == "E" else self.num_entities + idx

    def _extract_entities_batch(self, queries: list[str]) -> list[list[str]]:
        results: list[list[str]] = []
        for query, doc in zip(
            queries, self.nlp.pipe(queries, batch_size=64), strict=True
        ):
            found: list[str] = []
            seen: set[str] = set()
            for ent in doc.ents:
                if ent.label_ not in KEEP_LABELS:
                    continue
                norm = normalize_entity(ent.text)
                if norm and norm not in seen:
                    seen.add(norm)
                    found.append(norm)
            q_lower = query.lower()
            for src in self.source_names:
                key = f"source:{src}"
                if src in q_lower and key not in seen:
                    seen.add(key)
                    found.append(key)
            results.append(found)
        return results

    def _link_seed_entities(
        self, query_entities: list[str], query_vec: np.ndarray
    ) -> dict[int, float]:
        seeds: dict[int, float] = {}
        for name in query_entities:
            idx = self.entity_name_to_idx.get(name)
            if idx is not None:
                boost = 0.8 if name.startswith("source:") else 2.5
                seeds[idx] = max(
                    seeds.get(idx, 0.0), boost * float(self.entity_idf[idx])
                )
        sims = self.entity_embs @ query_vec
        top_idx = np.argpartition(sims, -DENSE_ENTITY_TOP)[-DENSE_ENTITY_TOP:]
        for raw_idx in top_idx:
            idx = int(raw_idx)
            sim = float(sims[idx])
            if sim >= 0.62:
                seeds[idx] = max(seeds.get(idx, 0.0), sim * float(self.entity_idf[idx]))
        return seeds

    def _run_ppr(self, seeds: dict[int, float]) -> np.ndarray:
        if not seeds:
            return np.zeros(self.num_chunks, dtype=np.float32)
        personal = np.zeros(self.num_entities + self.num_chunks, dtype=np.float32)
        for idx, weight in seeds.items():
            personal[idx] = weight
        total_w = float(personal.sum())
        if total_w <= 0:
            return np.zeros(self.num_chunks, dtype=np.float32)
        personal /= total_w
        vec = personal.copy()
        teleport = (1.0 - PPR_DAMPING) * personal
        for _ in range(PPR_ITERATIONS):
            vec = PPR_DAMPING * (self.transition @ vec) + teleport
        return vec[self.num_entities :]

    def prepare_signals(self, queries: list[str]) -> list[QuerySignals]:
        """Посчитать эмбеддинги, NER и базовые ранжирования для пачки вопросов."""
        query_vecs = encode_texts(
            self.encoder, queries, batch_size=32, prompt_name=QUERY_PROMPT_NAME
        )
        query_entities = self._extract_entities_batch(queries)
        all_signals: list[QuerySignals] = []
        for query, vec, ents in zip(queries, query_vecs, query_entities, strict=True):
            vec_scores = self.chunk_embs @ vec
            bm25_scores = np.asarray(
                self.bm25.get_scores(tokenize_bm25(query)), dtype=np.float32
            )
            seeds = self._link_seed_entities(ents, vec)
            ppr_scores = self._run_ppr(seeds)
            vec_rank = _top_ranked(vec_scores, SIGNAL_POOL_SIZE)
            all_signals.append(
                QuerySignals(
                    vec=vec_rank,
                    bm25=_top_ranked(bm25_scores, SIGNAL_POOL_SIZE),
                    ppr=_top_ranked(ppr_scores, SIGNAL_POOL_SIZE),
                    seed_names=[self.entities[i]["name"] for i in seeds],
                    max_vec=vec_rank[0][1] if vec_rank else 0.0,
                )
            )
        return all_signals

    def _take_unique_urls(self, ranked: Ranked, top_k: int) -> Ranked:
        chosen: Ranked = []
        seen_urls: set[str] = set()
        for idx, score in ranked:
            url = self.chunks[idx]["url"]
            if url in seen_urls:
                continue
            seen_urls.add(url)
            chosen.append((idx, score))
            if len(chosen) >= top_k:
                break
        return chosen

    def _make_hit(self, idx: int, score: float, text: str) -> RetrievalHit:
        chunk = self.chunks[idx]
        return RetrievalHit(
            url=chunk["url"],
            title=chunk["title"],
            source=chunk["source"],
            published_at=chunk["published_at"],
            text=text,
            score=round(score, 6),
        )

    def retrieve_from_signals(
        self,
        query: str,
        method: str,
        top_k: int,
        signals: QuerySignals,
        null_vec_threshold: float = 0.0,
    ) -> RetrievalResult:
        """Выполнить поиск выбранным методом поверх предрасчитанных сигналов."""
        if method == "hybrid_opt" and signals.max_vec < null_vec_threshold:
            return RetrievalResult(
                hits=[],
                tokens=0,
                abstained=True,
                seed_entities=signals.seed_names,
                max_raw_score=round(signals.max_vec, 4),
            )

        if method == "vector":
            selected = signals.vec[:top_k]
        elif method == "vector_diverse":
            selected = self._take_unique_urls(signals.vec, top_k)
        elif method == "bm25":
            selected = signals.bm25[:top_k]
        elif method == "graph_ppr":
            selected = self._take_unique_urls(signals.ppr, top_k)
        elif method == "hybrid_vec_graph":
            selected = self._take_unique_urls(
                _rrf_fuse([(signals.vec, 1.0), (signals.ppr, 1.0)]), top_k
            )
        elif method in {"hybrid_full", "hybrid_opt"}:
            fused = _rrf_fuse(
                [(signals.vec, 1.0), (signals.bm25, 0.9), (signals.ppr, 1.0)]
            )
            selected = self._take_unique_urls(fused, top_k)
        else:
            raise ValueError(f"Неизвестный метод поиска: {method}")

        if method == "hybrid_opt":
            q_tokens = set(tokenize_bm25(query))
            seed_terms = {n.removeprefix("source:") for n in signals.seed_names}
            hits = [
                self._make_hit(
                    idx,
                    score,
                    compress_chunk(self.chunks[idx], q_tokens, seed_terms),
                )
                for idx, score in selected
            ]
        else:
            hits = [
                self._make_hit(idx, score, self.chunks[idx]["text"])
                for idx, score in selected
            ]

        return RetrievalResult(
            hits=hits,
            tokens=sum(estimate_tokens(h.text) for h in hits),
            abstained=False,
            seed_entities=signals.seed_names,
            max_raw_score=round(signals.max_vec, 4),
        )
