import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np


@dataclass
class SearchResult:
    cell_id: str
    distance: float
    score: float


def _as_float_matrix(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2D matrix")
    return matrix


def pairwise_distance(query: np.ndarray, vectors: np.ndarray, metric: str) -> np.ndarray:
    query = np.asarray(query, dtype=float)
    vectors = _as_float_matrix(vectors)

    if metric == "euclidean":
        return np.linalg.norm(vectors - query, axis=1)
    if metric == "cosine":
        query_norm = np.linalg.norm(query) + 1e-12
        vector_norm = np.linalg.norm(vectors, axis=1) + 1e-12
        similarity = (vectors @ query) / (vector_norm * query_norm)
        return 1.0 - similarity
    raise ValueError(f"unsupported metric: {metric}")


class ExactIndex:
    def __init__(self, metric: str = "cosine"):
        self.metric = metric
        self.ids: List[str] = []
        self.vectors: np.ndarray | None = None

    def build(self, ids: Iterable[str], vectors: np.ndarray) -> None:
        self.ids = list(ids)
        self.vectors = _as_float_matrix(vectors)
        if len(self.ids) != len(self.vectors):
            raise ValueError("ids and vectors must have the same length")

    @property
    def ready(self) -> bool:
        return self.vectors is not None and len(self.ids) > 0

    def search(self, query: np.ndarray, k: int) -> Tuple[List[SearchResult], float]:
        if not self.ready:
            raise RuntimeError("exact index has not been built")

        started = time.perf_counter()
        distances = pairwise_distance(query, self.vectors, self.metric)
        top_idx = np.argsort(distances)[:k]
        elapsed_ms = (time.perf_counter() - started) * 1000
        return [self._to_result(int(i), float(distances[i])) for i in top_idx], elapsed_ms

    def _to_result(self, idx: int, distance: float) -> SearchResult:
        return SearchResult(
            cell_id=self.ids[idx],
            distance=distance,
            score=1.0 / (1.0 + max(distance, 0.0)),
        )


class LSHIndex:
    """Random-hyperplane LSH for small and medium high-dimensional vectors."""

    def __init__(self, metric: str = "cosine", planes: int = 12, tables: int = 6, seed: int = 42):
        self.metric = metric
        self.planes = planes
        self.tables = tables
        self.seed = seed
        self.ids: List[str] = []
        self.vectors: np.ndarray | None = None
        self.hyperplanes: np.ndarray | None = None
        self.buckets: List[Dict[str, List[int]]] = []

    def build(self, ids: Iterable[str], vectors: np.ndarray) -> None:
        self.ids = list(ids)
        self.vectors = _as_float_matrix(vectors)
        if len(self.ids) != len(self.vectors):
            raise ValueError("ids and vectors must have the same length")

        rng = np.random.default_rng(self.seed)
        dim = self.vectors.shape[1]
        self.hyperplanes = rng.normal(size=(self.tables, self.planes, dim))
        self.buckets = []
        for table_id in range(self.tables):
            table: Dict[str, List[int]] = {}
            signatures = self._hash_many(self.vectors, table_id)
            for row, signature in enumerate(signatures):
                table.setdefault(signature, []).append(row)
            self.buckets.append(table)

    @property
    def ready(self) -> bool:
        return self.vectors is not None and self.hyperplanes is not None and len(self.ids) > 0

    def search(self, query: np.ndarray, k: int, candidate_multiplier: int = 8) -> Tuple[List[SearchResult], float, int]:
        if not self.ready:
            raise RuntimeError("LSH index has not been built")

        started = time.perf_counter()
        candidate_ids = set()
        for table_id, table in enumerate(self.buckets):
            signature = self._hash_one(query, table_id)
            candidate_ids.update(table.get(signature, []))

        if len(candidate_ids) < k:
            # Fall back to a bounded random sample so approximate search still returns enough items.
            rng = np.random.default_rng(self.seed + len(candidate_ids))
            needed = min(len(self.ids), max(k * candidate_multiplier, k))
            sample = rng.choice(len(self.ids), size=needed, replace=False)
            candidate_ids.update(int(i) for i in sample)

        candidates = np.array(sorted(candidate_ids), dtype=int)
        distances = pairwise_distance(query, self.vectors[candidates], self.metric)
        top_local_idx = np.argsort(distances)[:k]
        elapsed_ms = (time.perf_counter() - started) * 1000

        results = []
        for local_idx in top_local_idx:
            row = int(candidates[int(local_idx)])
            distance = float(distances[int(local_idx)])
            results.append(SearchResult(self.ids[row], distance, 1.0 / (1.0 + max(distance, 0.0))))
        return results, elapsed_ms, int(len(candidates))

    def _hash_many(self, vectors: np.ndarray, table_id: int) -> List[str]:
        projections = vectors @ self.hyperplanes[table_id].T
        return ["".join("1" if bit else "0" for bit in row) for row in projections >= 0]

    def _hash_one(self, query: np.ndarray, table_id: int) -> str:
        projection = np.asarray(query) @ self.hyperplanes[table_id].T
        return "".join("1" if bit else "0" for bit in projection >= 0)


class ANNService:
    def __init__(self):
        self.metric = "cosine"
        self.ids: List[str] = []
        self.vectors: np.ndarray | None = None
        self.exact = ExactIndex(self.metric)
        self.lsh = LSHIndex(self.metric)

    @property
    def ready(self) -> bool:
        return self.vectors is not None and len(self.ids) > 0

    def build(self, ids: Iterable[str], vectors: np.ndarray, metric: str = "cosine") -> None:
        self.metric = metric
        self.ids = list(ids)
        self.vectors = _as_float_matrix(vectors)
        self.exact = ExactIndex(metric)
        self.lsh = LSHIndex(metric)
        self.exact.build(self.ids, self.vectors)
        self.lsh.build(self.ids, self.vectors)

    def search(self, query: np.ndarray, k: int, index_type: str) -> dict:
        if index_type == "exact":
            results, elapsed_ms = self.exact.search(query, k)
            return {"results": results, "elapsed_ms": elapsed_ms, "candidates": len(self.ids)}
        if index_type == "lsh":
            results, elapsed_ms, candidates = self.lsh.search(query, k)
            return {"results": results, "elapsed_ms": elapsed_ms, "candidates": candidates}
        raise ValueError(f"unsupported index type: {index_type}")

    def evaluate(self, sample_size: int = 20, k: int = 5) -> dict:
        if not self.ready:
            raise RuntimeError("index has not been built")

        sample_size = min(sample_size, len(self.ids))
        rng = np.random.default_rng(7)
        rows = rng.choice(len(self.ids), size=sample_size, replace=False)
        recalls = []
        exact_times = []
        lsh_times = []

        for row in rows:
            query = self.vectors[int(row)]
            exact = self.search(query, k, "exact")
            approx = self.search(query, k, "lsh")
            exact_set = {item.cell_id for item in exact["results"]}
            approx_set = {item.cell_id for item in approx["results"]}
            recalls.append(len(exact_set & approx_set) / max(k, 1))
            exact_times.append(exact["elapsed_ms"])
            lsh_times.append(approx["elapsed_ms"])

        return {
            "sample_size": sample_size,
            "k": k,
            "recall": float(np.mean(recalls)),
            "exact_ms": float(np.mean(exact_times)),
            "lsh_ms": float(np.mean(lsh_times)),
        }
