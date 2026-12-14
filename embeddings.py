"""Embedding backends.

SentenceTransformerEmbedder : real dense semantic embeddings (recommended).
LocalEmbedder               : offline TF-IDF (unigrams + bigrams) vectors fitted on the loaded policies.
                              Used automatically when sentence-transformers / the model is unavailable,
                              so the app and tests run with zero downloads.
"""
import math
from collections import Counter
from typing import List

import numpy as np

import config
from textutils import terms, synonyms_of


class EmbeddingError(Exception):
    pass


class SentenceTransformerEmbedder:
    name = "st"

    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
        except Exception as e:  # ImportError, network failure, etc.
            raise EmbeddingError(f"sentence-transformers unavailable: {e}") from e
        self.label = f"Sentence-Transformers ({model_name.split('/')[-1]})"

    def fit(self, texts: List[str]):
        pass

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        try:
            v = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(v, dtype="float32")
        except Exception as e:
            raise EmbeddingError(f"Embedding failed: {e}") from e

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class LocalEmbedder:
    name = "local"
    label = "Offline TF-IDF embedder (fallback)"

    def __init__(self):
        self.vocab = {}
        self.idf = np.zeros(0, dtype="float32")

    @staticmethod
    def _features(text: str) -> List[str]:
        t = terms(text)
        return t + [f"{a}_{b}" for a, b in zip(t, t[1:])]

    def fit(self, texts: List[str]):
        df = Counter()
        for x in texts:
            df.update(set(self._features(x)))
        self.vocab = {w: i for i, w in enumerate(sorted(df))}
        n = len(texts)
        self.idf = np.zeros(len(self.vocab), dtype="float32")
        for w, i in self.vocab.items():
            self.idf[i] = math.log((1 + n) / (1 + df[w])) + 1.0

    def _vec(self, feats: List[str], expand: bool) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype="float32")
        for f, c in Counter(feats).items():
            if f in self.vocab:
                v[self.vocab[f]] += (1 + math.log(c)) * self.idf[self.vocab[f]]
            if expand and "_" not in f:
                for s in synonyms_of(f):
                    if s in self.vocab:
                        v[self.vocab[s]] += 0.8 * self.idf[self.vocab[s]]
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not self.vocab:
            raise EmbeddingError("Local embedder has not been fitted.")
        return np.vstack([self._vec(self._features(t), False) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        if not self.vocab:
            raise EmbeddingError("Local embedder has not been fitted.")
        return self._vec(self._features(text), True)


def get_embedder(preference: str = None):
    pref = (preference or config.EMBEDDER).lower()
    if pref == "local":
        return LocalEmbedder()
    if pref == "st":
        return SentenceTransformerEmbedder(config.ST_MODEL)
    try:
        return SentenceTransformerEmbedder(config.ST_MODEL)
    except EmbeddingError:
        return LocalEmbedder()
