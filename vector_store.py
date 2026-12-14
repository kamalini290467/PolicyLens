"""Vector index. Uses FAISS (inner product on normalised vectors = cosine) when installed, else NumPy."""
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import faiss  # type: ignore
    HAVE_FAISS = True
except Exception:
    HAVE_FAISS = False


class VectorStore:
    def __init__(self):
        self.vectors: Optional[np.ndarray] = None
        self.items: list = []
        self._index = None

    @property
    def backend(self) -> str:
        return "FAISS" if HAVE_FAISS else "NumPy cosine"

    def build(self, vectors: np.ndarray, items: list):
        if len(items) == 0 or vectors.shape[0] != len(items):
            raise ValueError("Cannot build an index from zero vectors / mismatched items.")
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.items = list(items)
        if HAVE_FAISS:
            self._index = faiss.IndexFlatIP(self.vectors.shape[1])
            self._index.add(self.vectors)

    def search(self, qvec: np.ndarray, k: int, allowed: Optional[Sequence[str]] = None,
               key=lambda item: item.policy_id) -> List[Tuple[int, float]]:
        """Return [(item_index, score)] sorted best-first, restricted to `allowed` policy ids if given."""
        if self.vectors is None:
            return []
        q = np.ascontiguousarray(qvec.reshape(1, -1), dtype="float32")
        if HAVE_FAISS and self._index is not None:
            scores, idx = self._index.search(q, len(self.items))
            pairs = [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        else:
            sims = (self.vectors @ q[0]).tolist()
            pairs = sorted(enumerate(sims), key=lambda p: -p[1])
        if allowed is not None:
            allowed = set(allowed)
            pairs = [(i, s) for i, s in pairs if key(self.items[i]) in allowed]
        return pairs[:k]
