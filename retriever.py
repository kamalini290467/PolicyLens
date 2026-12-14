"""Retriever: dense vector search + lexical coverage, with a hard relevance gate.

Nothing below the relevance threshold is ever returned, so the answer stage can never be handed
irrelevant text and "answer anyway" from general knowledge.
"""
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import config
from chunker import Chunk
from embeddings import EmbeddingError
from textutils import terms, synonyms_of
from vector_store import VectorStore


@dataclass
class Hit:
    chunk: Chunk
    dense: float
    lexical: float
    relevance: float


@dataclass
class Retrieval:
    status: str                     # ok | low_relevance | no_overlap | empty | error
    hits: List[Hit] = field(default_factory=list)
    best_score: float = 0.0
    threshold: float = 0.0
    message: str = ""


class Retriever:
    def __init__(self, chunks: List[Chunk], embedder, store: Optional[VectorStore] = None):
        if not chunks:
            raise ValueError("No chunks to index.")
        self.chunks = chunks
        self.embedder = embedder
        self.store = store or VectorStore()
        embedder.fit([c.embed_text for c in chunks])
        self.store.build(embedder.embed_documents([c.embed_text for c in chunks]), chunks)
        # lexical statistics (term sets per chunk + IDF over the clause corpus)
        self._cterms = [set(terms(f"{c.clause_title} {c.section_title} {c.source_text}")) for c in chunks]
        df = Counter()
        for s in self._cterms:
            df.update(s)
        n = len(chunks)
        self._idf = {t: math.log((1 + n) / (1 + d)) + 1.0 for t, d in df.items()}
        self._oov_w = sorted(self._idf.values())[len(self._idf) // 2]      # median IDF for unseen words
        self.threshold = config.relevance_threshold(embedder.name)

    # ------------------------------------------------------------------ lexical
    COVERAGE_CAP = 8.0     # IDF mass that counts as "fully covered" (multi-topic questions only match part of a clause)

    def _known(self, t: str) -> bool:
        return t in self._idf or any(s in self._idf for s in synonyms_of(t))

    def unknown_terms(self, q_terms: Sequence[str]) -> List[str]:
        """Content words that appear nowhere in the loaded policies (and have no known synonym)."""
        return [t for t in q_terms if not t.isdigit() and not self._known(t)]

    def lexical_coverage(self, q_terms: Sequence[str], ci: int) -> float:
        """IDF-weighted share of the question's known content terms (or synonyms) present in the clause."""
        num = den = 0.0
        ct = self._cterms[ci]
        for t in q_terms:
            if t.isdigit() or not self._known(t):
                continue
            w = self._idf.get(t, self._oov_w)
            den += w
            if t in ct or (synonyms_of(t) & ct):
                num += w
        if den == 0:
            return 0.0
        return min(1.0, num / min(den, self.COVERAGE_CAP))

    def _relevance(self, dense: float, lex: float) -> float:
        if self.embedder.name == "local":
            return 0.4 * dense + 0.6 * lex
        return dense                                   # semantic backend: cosine is the gate

    # ------------------------------------------------------------------ main
    def retrieve(self, question: str, policy_ids: Optional[Sequence[str]] = None,
                 top_k: int = config.TOP_K, max_sources: int = config.MAX_SOURCES,
                 threshold: Optional[float] = None,
                 category_boost: Optional[dict] = None) -> Retrieval:
        thr = self.threshold if threshold is None else threshold
        try:
            qvec = self.embedder.embed_query(question)
            cand = self.store.search(qvec, len(self.chunks), allowed=policy_ids)
        except (EmbeddingError, Exception) as e:   # embedding / index failure -> fail safe
            return Retrieval("error", threshold=thr, message=f"{type(e).__name__}: {e}")
        if not cand:
            return Retrieval("empty", threshold=thr, message="No chunks available for the selected policies.")

        q_terms = list(dict.fromkeys(terms(question)))
        unknown = self.unknown_terms(q_terms) if self.embedder.name == "local" else []
        scored = []
        for ci, dense in cand:
            lex = self.lexical_coverage(q_terms, ci)
            rel = self._relevance(dense, lex)
            if category_boost and lex > 0:                   # metadata-aware boost (never lifts off-topic clauses)
                rel += category_boost.get(self.chunks[ci].category, 0.0)
            if self.chunks[ci].category == "header":
                rel *= 0.9                                   # headers only win when clearly asked for
            if unknown:                                      # offline guard: question asks about something the
                rel *= 0.5                                   # policies never mention -> push below the gate
            scored.append(Hit(self.chunks[ci], dense, lex, rel))
        scored.sort(key=lambda h: -h.relevance)
        scored = scored[:top_k]
        best = scored[0].relevance if scored else 0.0

        if best < thr:
            status = "no_overlap" if max(h.lexical for h in scored) == 0 and best < thr * 0.6 else "low_relevance"
            return Retrieval(status, [], best, thr, "No clause scored above the relevance threshold.")

        kept = [h for h in scored if h.relevance >= thr and h.relevance >= best * config.SCORE_MARGIN]
        return Retrieval("ok", kept[:max_sources], best, thr)
