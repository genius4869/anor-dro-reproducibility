"""Adopted paired statistical analysis; no plotting or local filesystem dependencies."""
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
MODELS=('AD','W-Single','W-Dual')
PAIRS=(('AD','W-Single'),('AD','W-Dual'))
BOOTSTRAP_REPS=10000
BOOTSTRAP_SEED=20261116
def bootstrap(values: np.ndarray, strata: np.ndarray, key: str) -> np.ndarray:
    """每行是一条信息实例；四列同时抽样以保持成本与regret配对关系。"""
    if not len(values) or not np.isfinite(values).all():
        return np.full((2, values.shape[1]), np.nan)
    seed = int.from_bytes(hashlib.sha256(f"r24:{BOOTSTRAP_SEED}:{key}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    draws = np.zeros((BOOTSTRAP_REPS, values.shape[1]))
    for label in np.unique(strata):
        group = values[strata == label]
        if np.ptp(group, axis=0).max() == 0:
            draws += group[0] * len(group) / len(values)
            continue
        for start in range(0, BOOTSTRAP_REPS, 128):
            stop = min(start + 128, BOOTSTRAP_REPS)
            indices = rng.integers(0, len(group), size=(stop - start, len(group)))
            draws[start:stop] += group[indices].sum(axis=1) / len(values)
    return np.quantile(draws, [.025, .975], axis=0)


def _holm_two(values: np.ndarray) -> np.ndarray:
    if len(values) != 2 or not np.isfinite(values).all():
        return np.full(len(values), np.nan)
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(2)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * np.array([2., 1.])))
    return adjusted


def _subsets(data: pd.DataFrame):
    yield {"level": "overall"}, data
    for level, columns in (("alpha", ["alpha"]), ("family", ["distribution"]), ("alpha_family", ["alpha", "distribution"])):
        for key, rows in data.groupby(columns, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            yield {"level": level, **dict(zip(columns, key))}, rows


def _statistics(rows: pd.DataFrame, labels: dict) -> tuple[list[dict], list[dict]]:
    n = rows["instance_id"].nunique()
    inference = bool(n and rows["inference_enabled"].all())
    summary = []
    for model in MODELS:
        part = rows[rows["model"].eq(model)]
        good = part[part["valid"]]
        summary.append({**labels, "model": model, "n": n, "n_valid": len(good), "n_failed_or_missing": len(part) - len(good),
                        "inference_enabled": inference, "mean_scope": "all_instances" if inference else "successful_records_diagnostic_only",
                        "mean_cost": good["obj"].mean(), "mean_regret": good["regret"].mean(), "q95_regret": good["regret"].quantile(.95),
                        "mean_y": good["y"].mean(), "repair_rate": good["conflict"].mean(), "mean_budget": good["budget"].mean(),
                        "mean_budget_repaired": good.loc[good["conflict"].eq(1), "budget"].mean(), "mean_elapsed_seconds": good["elapsed_seconds"].mean()})
    costs = rows.pivot(index="instance_id", columns="model", values="obj").reindex(columns=MODELS)
    regrets = rows.pivot(index="instance_id", columns="model", values="regret").reindex(index=costs.index, columns=MODELS)
    valid = rows.pivot(index="instance_id", columns="model", values="valid").reindex(index=costs.index, columns=MODELS)
    metadata = rows.drop_duplicates("instance_id").set_index("instance_id").reindex(costs.index)
    strata = metadata[["alpha", "distribution", "direction"]].astype(str).agg("|".join, axis=1).to_numpy()
    values = np.column_stack([(frame[a] - frame[b]).to_numpy() for frame in (costs, regrets) for a, b in PAIRS])
    intervals = bootstrap(values, strata, json.dumps(labels, sort_keys=True, default=str)) if inference else np.full((2, 4), np.nan)
    paired = []
    for index, (a, b) in enumerate(PAIRS):
        ok = valid[a].eq(True) & valid[b].eq(True)
        av, bv = costs.loc[ok, a].to_numpy(), costs.loc[ok, b].to_numpy()
        delta = av - bv
        regret_delta = (regrets.loc[ok, a] - regrets.loc[ok, b]).to_numpy()
        tolerance = 1e-7 + 1e-9 * np.maximum(np.abs(av), np.abs(bv))
        wins, losses = int((delta < -tolerance).sum()), int((delta > tolerance).sum())
        test = inference and labels["level"] == "overall"
        p = float(binomtest(wins, wins + losses, .5).pvalue) if test and wins + losses else 1. if test else np.nan
        paired.append({**labels, "model_a": a, "model_b": b, "n": n, "n_valid_pairs": len(delta), "inference_enabled": inference,
                       "mean_cost_difference": delta.mean() if len(delta) else np.nan, "cost_ci_low": intervals[0, index], "cost_ci_high": intervals[1, index],
                       "mean_regret_difference": regret_delta.mean() if len(regret_delta) else np.nan,
                       "regret_ci_low": intervals[0, index + 2], "regret_ci_high": intervals[1, index + 2],
                       "mean_abs_cost_difference": np.abs(delta).mean() if len(delta) else np.nan,
                       "max_abs_cost_difference": np.abs(delta).max() if len(delta) else np.nan,
                       "wins": wins, "ties": len(delta) - wins - losses, "losses": losses,
                       "sign_p_two_sided": p, "sign_p_holm": np.nan,
                       "difference_definition": "AD minus Wasserstein; negative favors AD; regret differences are fractions, not percentage points",
                       "inference_status": "complete" if inference else "suspended_due_to_any_failed_invalid_or_missing_result"})
    if labels["level"] == "overall":
        for row, p in zip(paired, _holm_two(np.array([row["sign_p_two_sided"] for row in paired]))):
            row["sign_p_holm"] = p
    return summary, paired

