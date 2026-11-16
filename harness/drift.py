"""Distribution-shift detection with NumPy only (no embedding models).

PSI uses reference decile bins; an approximate two-sample KS statistic is
computed from reference quantiles.  Both are cheap and offline-friendly.
"""

from __future__ import annotations

from typing import Any

import numpy as np

QUANTILE_GRID = np.linspace(0.0, 1.0, 101)
BIN_QUANTILES = np.linspace(0.1, 0.9, 9)
EPS = 1e-6


def _feature_stats(values: np.ndarray) -> dict[str, Any]:
    sorted_values = np.sort(values)
    quantile_values = np.quantile(sorted_values, QUANTILE_GRID)
    cdf = np.searchsorted(sorted_values, quantile_values, side="right") / sorted_values.size
    edges = np.unique(np.quantile(values, BIN_QUANTILES))
    if edges.size < 2:
        edges = np.asarray([], dtype=np.float64)
        props = [1.0]
    else:
        counts, _ = np.histogram(values, bins=np.concatenate(([-np.inf], edges, [np.inf])))
        props = (counts / max(counts.sum(), 1)).tolist()
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "quantiles": quantile_values.tolist(),
        "cdf": cdf.tolist(),
        "bin_edges": edges.tolist(),
        "bin_props": props,
    }


def reference_stats(dataset: dict[str, Any], task: str, classes: list[str]) -> dict[str, Any]:
    x = dataset["x"]
    feature_stats = [_feature_stats(x[:, index]) for index in range(x.shape[1])]
    stats: dict[str, Any] = {
        "rows": int(x.shape[0]),
        "features": feature_stats,
        "paths": dataset["paths"],
        "task": task,
    }
    if task == "classification":
        counts = np.bincount(dataset["y"].astype(int), minlength=len(classes))
        total = max(int(counts.sum()), 1)
        stats["label_props"] = {name: float(counts[i] / total) for i, name in enumerate(classes)}
    else:
        y = dataset["y"]
        sorted_y = np.sort(y)
        quantile_values = np.quantile(sorted_y, QUANTILE_GRID)
        stats["target"] = {
            "mean": float(np.mean(y)),
            "std": float(np.std(y)),
            "quantiles": quantile_values.tolist(),
            "cdf": (np.searchsorted(sorted_y, quantile_values, side="right") / sorted_y.size).tolist(),
        }
    return stats


def _psi(observed: np.ndarray, reference: np.ndarray) -> float:
    p = np.asarray(observed, dtype=np.float64) + EPS
    q = np.asarray(reference, dtype=np.float64) + EPS
    return float(np.sum((p - q) * np.log(p / q)))


def _approx_ks(
    sorted_values: np.ndarray,
    reference_quantiles: list[float],
    reference_cdf: list[float] | None = None,
) -> float:
    if sorted_values.size == 0:
        return 0.0
    ref = np.asarray(reference_quantiles, dtype=np.float64)
    if ref.size == 0:
        return 0.0
    scale = max(1.0, float(np.max(np.abs(ref))))
    if float(np.ptp(ref)) <= 1e-9 * scale:
        # Constant or numerically flat feature: KS is not meaningful.
        return 0.0
    empirical = np.searchsorted(sorted_values, ref, side="right") / sorted_values.size
    expected = (
        np.asarray(reference_cdf, dtype=np.float64)
        if reference_cdf is not None and len(reference_cdf) == ref.size
        else QUANTILE_GRID
    )
    return float(np.max(np.abs(empirical - expected)))


def compare(
    stats: dict[str, Any],
    dataset: dict[str, Any],
    config: dict[str, Any],
    classes: list[str],
) -> dict[str, Any]:
    thresholds = config["drift"]
    psi_threshold = float(thresholds.get("psi_threshold", 0.2))
    ks_threshold = float(thresholds.get("ks_threshold", 0.2))

    x = dataset["x"]
    paths = dataset["paths"]
    feature_stats = stats.get("features", [])
    schema_changed = len(paths) != len(feature_stats) or list(paths) != list(stats.get("paths", []))

    per_feature: list[dict[str, Any]] = []
    if not schema_changed:
        for index, (values, meta) in enumerate(zip(x.T, feature_stats)):
            edges = np.asarray(meta.get("bin_edges", []), dtype=np.float64)
            if edges.size == 0:
                observed = np.asarray([1.0])
            else:
                counts, _ = np.histogram(values, bins=np.concatenate(([-np.inf], edges, [np.inf])))
                observed = counts / max(counts.sum(), 1)
            psi = _psi(observed, np.asarray(meta.get("bin_props", [1.0])))
            ks = _approx_ks(np.sort(values), meta.get("quantiles", []), meta.get("cdf"))
            per_feature.append(
                {
                    "index": index,
                    "name": paths[index] if index < len(paths) else f"feature_{index}",
                    "psi": psi,
                    "ks": ks,
                }
            )

    flagged = [row for row in per_feature if row["psi"] > psi_threshold or row["ks"] > ks_threshold]
    top = sorted(per_feature, key=lambda row: (row["psi"], row["ks"]), reverse=True)[:5]

    report: dict[str, Any] = {
        "schema_changed": schema_changed,
        "feature_count": len(paths),
        "flagged_features": len(flagged),
        "max_psi": max((row["psi"] for row in per_feature), default=0.0),
        "max_ks": max((row["ks"] for row in per_feature), default=0.0),
        "top_features": top,
        "thresholds": {"psi": psi_threshold, "ks": ks_threshold},
    }

    label_shift = None
    target_shift = None
    if stats.get("task") == "classification" and "label_props" in stats:
        counts = np.bincount(dataset["y"].astype(int), minlength=len(classes)).astype(np.float64)
        total = max(counts.sum(), 1.0)
        observed_props = {name: float(counts[i] / total) for i, name in enumerate(classes)}
        reference_props = stats["label_props"]
        tv = 0.5 * sum(
            abs(observed_props.get(name, 0.0) - reference_props.get(name, 0.0)) for name in classes
        )
        label_shift = {
            "tv": float(tv),
            "drifted": bool(tv > float(thresholds.get("label_shift_threshold", 0.1))),
            "reference": reference_props,
            "observed": observed_props,
        }
    elif "target" in stats:
        y = dataset["y"]
        ref = stats["target"]
        std = max(float(ref.get("std", 0.0)), EPS)
        mean_shift = abs(float(np.mean(y)) - float(ref.get("mean", 0.0))) / std
        ks = _approx_ks(np.sort(y), ref.get("quantiles", []), ref.get("cdf"))
        target_shift = {
            "mean_shift_std": float(mean_shift),
            "ks": float(ks),
            "drifted": bool(mean_shift > 1.0 or ks > ks_threshold),
        }

    report["label_shift"] = label_shift
    report["target_shift"] = target_shift
    report["drifted"] = bool(
        schema_changed
        or flagged
        or (label_shift and label_shift["drifted"])
        or (target_shift and target_shift["drifted"])
    )
    return report
