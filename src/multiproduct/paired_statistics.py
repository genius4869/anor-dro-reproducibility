"""Original paired bootstrap used for the robust and fixed-radius comparisons."""
import hashlib
import numpy as np
import pandas as pd
BOOTSTRAP_REPS=10000
BOOTSTRAP_SEED=20261112
def _stable_seed(key: str) -> int:
    token = hashlib.sha256(f"{BOOTSTRAP_SEED}:{key}".encode("utf-8")).digest()
    return int.from_bytes(token[:8], "little")


def stratified_bootstrap(values: np.ndarray, strata: np.ndarray, key: str,
                         repetitions: int = BOOTSTRAP_REPS) -> tuple[float, float]:
    """以实例为单位，在情景×方向层内保持原样本量抽样。"""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return np.nan, np.nan
    rng = np.random.default_rng(_stable_seed(key))
    boot = np.zeros(repetitions)
    for stratum in np.unique(strata):
        group = values[strata == stratum]
        if np.ptp(group) == 0:
            boot += group[0] * len(group) / len(values)
            continue
        for start in range(0, repetitions, 256):
            stop = min(start + 256, repetitions)
            indices = rng.integers(0, len(group), size=(stop - start, len(group)))
            boot[start:stop] += group[indices].sum(axis=1) / len(values)
    low, high = np.quantile(boot, [0.025, 0.975])
    return float(low), float(high)

