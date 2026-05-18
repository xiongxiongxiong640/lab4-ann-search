import numpy as np


def build_visualization_payload(ids, vectors, gene_names, limit=200, heatmap_rows=20, heatmap_cols=16):
    matrix = np.asarray(vectors, dtype=float)
    if matrix.size == 0:
        return {"points": [], "heatmap": [], "genes": [], "summary": {}}

    limit = min(limit, len(ids))
    sample = matrix[:limit]
    centered = sample - sample.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T if vt.shape[0] >= 2 else np.column_stack([centered[:, 0], np.zeros(limit)])

    x = _scale(coords[:, 0], 40, 760)
    y = _scale(coords[:, 1], 360, 40)
    points = [
        {"id": ids[i], "x": float(x[i]), "y": float(y[i]), "group": int(i % 5)}
        for i in range(limit)
    ]

    rows = min(heatmap_rows, matrix.shape[0])
    cols = min(heatmap_cols, matrix.shape[1])
    heat = matrix[:rows, :cols]
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-12)
    heatmap = [
        {"cell_id": ids[row], "expr": [float(value) for value in heat[row]]}
        for row in range(rows)
    ]

    return {
        "points": points,
        "heatmap": heatmap,
        "genes": list(gene_names[:cols]),
        "summary": {
            "cell_count": int(matrix.shape[0]),
            "gene_count": int(matrix.shape[1]),
            "mean_expression": float(matrix.mean()),
            "max_expression": float(matrix.max()),
            "shown_points": int(limit),
        },
    }


def _scale(values, low, high):
    values = np.asarray(values, dtype=float)
    span = values.max() - values.min()
    if span < 1e-12:
        return np.full_like(values, (low + high) / 2)
    return low + (values - values.min()) / span * (high - low)
