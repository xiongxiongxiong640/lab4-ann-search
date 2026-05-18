import csv
from io import TextIOWrapper
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np


def generate_demo_dataset(cells: int = 800, genes: int = 64, seed: int = 12) -> Tuple[list[str], np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    clusters = 5
    centers = rng.gamma(shape=2.0, scale=1.4, size=(clusters, genes))
    ids = []
    rows = []

    for i in range(cells):
        cluster = i % clusters
        expression = rng.poisson(lam=centers[cluster] + rng.random(genes) * 0.8)
        ids.append(f"cell_{i + 1:04d}")
        rows.append(expression)

    gene_names = [f"gene_{i + 1:02d}" for i in range(genes)]
    return ids, preprocess(np.asarray(rows, dtype=float)), gene_names


def load_csv(file_storage) -> Tuple[list[str], np.ndarray, list[str]]:
    stream = TextIOWrapper(file_storage.stream, encoding="utf-8-sig")
    reader = csv.reader(stream)
    rows = [row for row in reader if row]
    if not rows:
        raise ValueError("CSV 文件为空")

    header = rows[0]
    has_header = not _is_number(header[1] if len(header) > 1 else header[0])
    data_rows = rows[1:] if has_header else rows
    gene_names = header[1:] if has_header and len(header) > 1 else [f"gene_{i + 1}" for i in range(len(data_rows[0]) - 1)]

    ids = []
    vectors = []
    for line_no, row in enumerate(data_rows, start=2 if has_header else 1):
        if len(row) < 2:
            raise ValueError(f"第 {line_no} 行至少需要细胞编号和一个特征值")
        ids.append(row[0].strip() or f"cell_{line_no}")
        try:
            vectors.append([float(value) for value in row[1:]])
        except ValueError as exc:
            raise ValueError(f"第 {line_no} 行包含非数值特征") from exc

    return ids, preprocess(np.asarray(vectors, dtype=float)), gene_names


def parse_query_vector(text: str, expected_dim: int) -> np.ndarray:
    values = [item.strip() for item in text.replace("\n", ",").split(",") if item.strip()]
    if len(values) != expected_dim:
        raise ValueError(f"查询向量维度应为 {expected_dim}，当前为 {len(values)}")
    try:
        return preprocess(np.asarray([[float(item) for item in values]], dtype=float))[0]
    except ValueError as exc:
        raise ValueError("查询向量只能包含数字，并用逗号分隔") from exc


def save_dataset_csv(path: Path, ids: Iterable[str], vectors: np.ndarray, gene_names: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cell_id", *gene_names])
        for cell_id, vector in zip(ids, vectors):
            writer.writerow([cell_id, *[f"{value:.6f}" for value in vector]])


def preprocess(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=float)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix[matrix < 0] = 0
    matrix = np.log1p(matrix)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False
