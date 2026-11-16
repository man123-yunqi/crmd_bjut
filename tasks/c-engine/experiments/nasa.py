"""NASA asymmetric score and diagnostic reports for task C (engine RUL).

The NASA C-MAPSS score penalises over-estimation of RUL much more than
under-estimation:

    d = predicted - expected
    score = mean( exp(-d / 13) - 1 )   for d < 0   (under-estimate)
          = mean( exp( d / 10) - 1 )   for d >= 0  (over-estimate)

Lower is better. ``metrics`` also reports the plain RMSE/MAE used by the
official gate, plus over-estimation rate and mean signed error.

Every array that enters this module is validated once (shape, finiteness,
non-emptiness); ``report_by`` groups rows with ``np.unique``-style indexing
instead of a Python loop over 23k rows, and ``diagnose_markdown`` generates
the per-run table that ``run_experiments.py`` writes to ``analysis/``.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

RUL_BINS = (0, 50, 100, 150, 200, 10**9)
UNDERESTIMATE_DECAY = 13.0
OVERESTIMATE_DECAY = 10.0
_INF_LABEL = 10**9


def _as_arrays(predicted, expected) -> tuple[np.ndarray, np.ndarray]:
    """Validate a prediction/target pair and return float64 copies."""
    p = np.asarray(predicted, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if p.shape != e.shape:
        raise ValueError(f"prediction/target shape mismatch: {p.shape} vs {e.shape}")
    if p.ndim != 1:
        raise ValueError("prediction/target must be one-dimensional")
    if p.size == 0:
        raise ValueError("prediction/target must not be empty")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(e)):
        raise ValueError("prediction/target must be finite")
    return p, e


def score_terms(predicted, expected) -> np.ndarray:
    """Per-row NASA penalty, before averaging."""
    p, e = _as_arrays(predicted, expected)
    d = p - e
    terms = np.empty_like(d)
    under = d < 0
    terms[under] = np.exp(-d[under] / UNDERESTIMATE_DECAY) - 1.0
    terms[~under] = np.exp(d[~under] / OVERESTIMATE_DECAY) - 1.0
    if not np.all(np.isfinite(terms)):
        raise ValueError("NASA score overflow; error magnitudes are unrealistic")
    return terms


def nasa_score(predicted, expected) -> float:
    """Mean NASA asymmetric score (lower is better)."""
    return float(np.mean(score_terms(predicted, expected)))


def metrics(predicted, expected) -> dict:
    """RMSE/MAE/NASA score/over-estimation rate for one prediction vector."""
    p, e = _as_arrays(predicted, expected)
    d = p - e
    return {
        "rmse": float(np.sqrt(np.mean(d**2))),
        "mae": float(np.mean(np.abs(d))),
        "nasa": float(np.mean(score_terms(p, e))),
        "over_rate": float(np.mean(d > 0)),
        "mean_signed_error": float(np.mean(d)),
        "n": int(len(d)),
    }


def read_metas(validation_path) -> list[dict]:
    """Read the ``meta`` object of every JSONL row, preserving row order."""
    metas = []
    path = Path(validation_path)
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            meta = row.get("meta") if isinstance(row, dict) else None
            metas.append(meta if isinstance(meta, dict) else {})
    return metas


def bucket_label(low: int, high: int) -> str:
    """Human label for one RUL bucket; the open-ended last bucket uses ``+``."""
    return f"{low}-{high}" if high < _INF_LABEL else f"{low}+"


def _grouped_metrics(predicted, expected, metas, key: str, label=None) -> dict:
    p, e = _as_arrays(predicted, expected)
    if len(metas) != len(p):
        raise ValueError(f"metas length {len(metas)} != rows {len(p)}")
    groups: dict[str, list[int]] = {}
    for index, meta in enumerate(metas):
        groups.setdefault(str((meta or {}).get(key)), []).append(index)
    out = {}
    for value in sorted(groups):
        indices = np.asarray(groups[value], dtype=np.intp)
        name = label(value) if label else value
        out[name] = metrics(p[indices], e[indices])
    return out


def report_by(predicted, expected, metas, key, label=None) -> dict:
    """Metrics grouped by one meta field (e.g. ``source_subset``)."""
    return _grouped_metrics(predicted, expected, metas, key, label)


def report_by_rul_bin(predicted, expected, edges=RUL_BINS) -> dict:
    """Metrics grouped by the *true* RUL bucket."""
    edges = tuple(int(edge) for edge in edges)
    if len(edges) < 2 or any(low >= high for low, high in pairwise(edges)):
        raise ValueError("RUL bin edges must be strictly increasing")
    p, e = _as_arrays(predicted, expected)
    out = {}
    for low, high in pairwise(edges):
        mask = (e >= low) & (e < high)
        if not mask.any():
            continue
        out[bucket_label(low, high)] = metrics(p[mask], e[mask])
    return out


def full_report(predicted, expected, metas) -> dict:
    """Overall, per FD subset and per true-RUL bucket metrics."""
    p, e = _as_arrays(predicted, expected)
    return {
        "overall": metrics(p, e),
        "by_subset": _grouped_metrics(p, e, metas, "source_subset"),
        "by_rul_bin": report_by_rul_bin(p, e),
    }


def format_table(report: dict) -> str:
    """Render a metrics mapping as a Markdown table."""
    lines = ["| 分组 | n | RMSE | MAE | NASA 分数 | 高估率 | 平均偏差 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, row in report.items():
        lines.append(
            f"| {name} | {row['n']} | {row['rmse']:.3f} | {row['mae']:.3f} | "
            f"{row['nasa']:.3f} | {row['over_rate']:.1%} | {row['mean_signed_error']:+.2f} |"
        )
    return "\n".join(lines)


def top_contributions(predicted, expected, k: int = 10) -> np.ndarray:
    """Indices of the ``k`` rows with the largest NASA penalty, descending."""
    terms = score_terms(predicted, expected)
    if not 1 <= k <= len(terms):
        raise ValueError("k must be between 1 and the number of rows")
    return np.argsort(terms)[-k:][::-1]


def diagnose_markdown(name: str, ids, predicted, expected, metas, k: int = 10) -> str:
    """Per-run Markdown block: overall, worst rows, and true-RUL buckets."""
    p, e = _as_arrays(predicted, expected)
    terms = score_terms(p, e)
    error = p - e
    order = top_contributions(p, e, k)
    lines = [
        f"## {name}",
        "",
        f"整体：RMSE {np.sqrt(np.mean(error**2)):.3f}，MAE {np.mean(np.abs(error)):.3f}，"
        f"NASA {terms.mean():.0f}；NASA 总分中前 {k} 行占 {terms[order].sum() / terms.sum():.1%}。",
        "",
        "| id | 子集 | unit | cycle | 真实 RUL | 预测 | 误差 | 单行 NASA 分数 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for index in order:
        meta = metas[index] if index < len(metas) else {}
        lines.append(
            f"| {ids[index]} | {meta.get('source_subset')} | {meta.get('unit')} | {meta.get('cycle')} | "
            f"{e[index]:.0f} | {p[index]:.1f} | {error[index]:+.1f} | {terms[index]:.0f} |"
        )
    lines += ["", "| 真实 RUL 区间 | n | 平均预测 | 平均误差 | 平均 NASA 贡献 | 占 NASA 总分 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for low, high in pairwise(RUL_BINS):
        mask = (e >= low) & (e < high)
        if not mask.any():
            continue
        lines.append(
            f"| {bucket_label(low, high)} | {int(mask.sum())} | {p[mask].mean():.1f} | "
            f"{error[mask].mean():+.1f} | {terms[mask].mean():.1f} | {terms[mask].sum() / terms.sum():.1%} |"
        )
    return "\n".join(lines) + "\n"
