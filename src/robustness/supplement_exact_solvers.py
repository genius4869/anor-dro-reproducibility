"""Exact continuous-support Kolmogorov newsvendor solvers for the supplement.

On each interval between reference CDF jumps, replace an interior outcome by
the lottery on its two endpoints having the same mean.  The projected CDF is
between the original CDF at the left endpoint and its left limit at the right
endpoint.  All reference CDFs are constant there, so their bands are preserved.
The projection preserves means and increases a convex newsvendor loss.
Consequently its worst expectation is exactly a finite-node problem on
{0, upper, every relevant empirical jump}, including atoms at 0 and upper.

This argument restricts the *worst distribution* to nodes; it does not replace
the continuous ambiguity set by the weaker node-only CDF restrictions on an
otherwise arbitrary continuous distribution.
"""

import numpy as np
from scipy.optimize import linprog


TIE_ABS_TOL = 1e-8
TIE_REL_TOL = 1e-10
HIGHS_OPTIONS = {
    "primal_feasibility_tolerance": 1e-9,
    "dual_feasibility_tolerance": 1e-9,
}


def _samples(data, upper):
    values = np.asarray(data, dtype=float)
    if not np.isfinite(upper) or upper <= 0:
        raise ValueError("upper must be finite and positive")
    if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
        raise ValueError("samples must be a nonempty finite one-dimensional array")
    if np.any(values < 0) or np.any(values > upper):
        raise ValueError("every sample must belong to [0, upper]")
    return np.sort(values)


def _nonnegative(value, name):
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _weights_kappa(weights, kappa):
    if any(not np.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("repair weights must be finite and positive")
    if not np.isfinite(kappa) or kappa < 1:
        raise ValueError("kappa must be finite and at least one")


def _nodes(upper, *samples):
    return np.unique(np.concatenate(([0.0, float(upper)], *samples)))


def _cdf(samples, nodes):
    return np.searchsorted(samples, nodes, side="right") / samples.size


def mean_range(retailer, upper, eps):
    """Attained minimum and maximum means in the full retailer CDF ball."""
    retailer = _samples(retailer, upper)
    eps = _nonnegative(eps, "eps")
    nodes = _nodes(upper, retailer)
    left_cdf = _cdf(retailer, nodes[:-1])
    widths = np.diff(nodes)
    minimum = np.dot(widths, 1 - np.minimum(left_cdf + eps, 1))
    maximum = np.dot(widths, 1 - np.maximum(left_cdf - eps, 0))
    return float(minimum), float(maximum)


def _ad_parameters(platform, retailer, upper, eps_p, eps_r,
                   rho_p=3, rho_r=1, kappa=1.1, gamma=None):
    platform = _samples(platform, upper)
    retailer = _samples(retailer, upper)
    eps_p = _nonnegative(eps_p, "eps_p")
    eps_r = _nonnegative(eps_r, "eps_r")
    _weights_kappa((rho_p, rho_r), kappa)
    nodes = _nodes(upper, platform, retailer)
    cdfs = [_cdf(platform, nodes), _cdf(retailer, nodes)]
    distance = float(np.max(np.abs(cdfs[0] - cdfs[1])))
    gap = max(distance - eps_p - eps_r, 0.0)
    gamma_min = min(rho_p, rho_r) * gap
    gamma = kappa * gamma_min if gamma is None else _nonnegative(gamma, "gamma")
    return {
        "nodes": nodes, "cdfs": cdfs, "epsilons": [eps_p, eps_r],
        "weights": [rho_p, rho_r],
        "metadata": {
            "gamma": float(gamma), "gamma_min": float(gamma_min),
            "conflict_gap": float(gap), "reference_distance": distance,
            "eps_p": eps_p, "eps_r": eps_r,
            "rho_p": float(rho_p), "rho_r": float(rho_r),
            "kappa": float(kappa), "upper": float(upper),
            "hard_feasible": bool(gap == 0), "support_size": int(nodes.size),
        },
    }


def _am_parameters(platform, retailer, upper, eps_r, width,
                   rho_plus=.5, rho_minus=1, kappa=1, gamma=None):
    platform = _samples(platform, upper)
    retailer = _samples(retailer, upper)
    eps_r = _nonnegative(eps_r, "eps_r")
    width = _nonnegative(width, "width")
    _weights_kappa((rho_plus, rho_minus), kappa)
    nodes = _nodes(upper, retailer)
    u = float(np.mean(platform))
    lower, upper_mean = u - width, u + width
    attainable_min, attainable_max = mean_range(retailer, upper, eps_r)
    gap_plus = max(attainable_min - upper_mean, 0.0)
    gap_minus = max(lower - attainable_max, 0.0)
    gamma_min = rho_plus * gap_plus + rho_minus * gap_minus
    gamma = kappa * gamma_min if gamma is None else _nonnegative(gamma, "gamma")
    widened_lower = lower - gamma / rho_minus
    widened_upper = upper_mean + gamma / rho_plus
    return {
        "nodes": nodes, "cdfs": [_cdf(retailer, nodes)],
        "epsilons": [eps_r], "weights": [rho_plus, rho_minus],
        "metadata": {
            "gamma": float(gamma), "gamma_min": float(gamma_min),
            "attainable_min": attainable_min, "attainable_max": attainable_max,
            "gap_plus": float(gap_plus), "gap_minus": float(gap_minus),
            "u": u, "width": width, "mean_lower": lower,
            "mean_upper": upper_mean, "widened_mean_lower": widened_lower,
            "widened_mean_upper": widened_upper,
            "eps_r": eps_r, "rho_plus": float(rho_plus),
            "rho_minus": float(rho_minus), "kappa": float(kappa),
            "upper": float(upper), "hard_feasible": bool(gamma_min == 0),
            "support_size": int(nodes.size),
        },
    }


def _linprog(c, a_ub, b_ub, bounds, a_eq=None, b_eq=None):
    result = linprog(c, A_ub=np.asarray(a_ub), b_ub=np.asarray(b_ub),
                     A_eq=a_eq, b_eq=b_eq, bounds=bounds,
                     method="highs", options=HIGHS_OPTIONS)
    if not result.success:
        raise RuntimeError(f"HiGHS failed (status {result.status}): {result.message}")
    return result


def _dual_problem(params, h, s, mode):
    h = _nonnegative(h, "h")
    s = _nonnegative(s, "s")
    nodes, cdfs, epsilons = params["nodes"], params["cdfs"], params["epsilons"]
    metadata = params["metadata"]
    m = nodes.size
    offset = 3 if mode == "ad" else 4
    n_vars = offset + 2 * m * len(cdfs)
    c = np.zeros(n_vars)
    c[1] = 1  # free normalization multiplier beta
    if mode == "ad":
        c[2] = metadata["gamma"]
    else:
        c[2] = metadata["widened_mean_upper"]
        c[3] = -metadata["widened_mean_lower"]
    for i, (cdf, eps) in enumerate(zip(cdfs, epsilons)):
        start = offset + 2 * m * i
        c[start:start + m] = cdf + eps
        c[start + m:start + 2 * m] = eps - cdf

    rows, rhs = [], []
    for j, x in enumerate(nodes):
        row = np.zeros(n_vars)
        row[1] = -1
        if mode == "am":
            row[2], row[3] = -x, x
        for i in range(len(cdfs)):
            start = offset + 2 * m * i
            row[start + j:start + m] = -1
            row[start + m + j:start + 2 * m] = 1
        holding, shortage = row.copy(), row.copy()
        holding[0], shortage[0] = h, -s
        rows.extend([holding, shortage])
        rhs.extend([h * x, -s * x])
    if mode == "ad":
        for i, weight in enumerate(params["weights"]):
            row = np.zeros(n_vars)
            row[2] = -weight
            start = offset + 2 * m * i
            row[start:start + 2 * m] = 1
            rows.append(row)
            rhs.append(0.0)
    bounds = [(0, metadata["upper"]), (None, None)] + [(0, None)] * (n_vars - 2)
    return c, rows, rhs, bounds


def _solve_dual(problem, metadata, fixed_q=None):
    c, rows, rhs, bounds = problem
    if fixed_q is not None:
        if not np.isfinite(fixed_q) or not 0 <= fixed_q <= metadata["upper"]:
            raise ValueError("q must belong to [0, upper]")
        bounds[0] = (float(fixed_q), float(fixed_q))
    primary = _linprog(c, rows, rhs, bounds)
    optimum = float(primary.fun)
    tolerance = TIE_ABS_TOL + TIE_REL_TOL * abs(optimum)
    q_objective = np.zeros_like(c)
    q_objective[0] = 1
    secondary = _linprog(q_objective, [*rows, c],
                         [*rhs, optimum + tolerance], bounds)
    return {
        **metadata, "q": float(secondary.x[0]), "robust_cost": optimum,
        "selected_robust_cost": float(np.dot(c, secondary.x)),
        "tie_tolerance": tolerance, "status": "optimal",
    }


def solve_ad(platform, retailer, upper, h, s, eps_p, eps_r,
             rho_p=3, rho_r=1, kappa=1.1, gamma=None):
    """Minimize robust cost, then minimize q within the reported cost tolerance."""
    params = _ad_parameters(platform, retailer, upper, eps_p, eps_r,
                            rho_p, rho_r, kappa, gamma)
    return _solve_dual(_dual_problem(params, h, s, "ad"), params["metadata"])


def solve_am(platform, retailer, upper, h, s, eps_r, width,
             rho_plus=.5, rho_minus=1, kappa=1, gamma=None):
    """Exact AM using its equivalent explicitly widened mean interval."""
    params = _am_parameters(platform, retailer, upper, eps_r, width,
                            rho_plus, rho_minus, kappa, gamma)
    return _solve_dual(_dual_problem(params, h, s, "am"), params["metadata"])


def fixed_q_dual_ad(q, platform, retailer, upper, h, s, eps_p, eps_r, **kwargs):
    """Fixed-order dual certificate, independent of the primal below."""
    params = _ad_parameters(platform, retailer, upper, eps_p, eps_r, **kwargs)
    return _solve_dual(_dual_problem(params, h, s, "ad"), params["metadata"], q)


def fixed_q_dual_am(q, platform, retailer, upper, h, s, eps_r, width, **kwargs):
    params = _am_parameters(platform, retailer, upper, eps_r, width, **kwargs)
    return _solve_dual(_dual_problem(params, h, s, "am"), params["metadata"], q)


def _primal_problem(q, params, h, s, mode):
    h = _nonnegative(h, "h")
    s = _nonnegative(s, "s")
    nodes = params["nodes"]
    metadata = params["metadata"]
    if not np.isfinite(q) or not 0 <= q <= metadata["upper"]:
        raise ValueError("q must belong to [0, upper]")
    m = nodes.size
    c = np.zeros(m + 2)
    c[:m] = -(h * np.maximum(q - nodes, 0) + s * np.maximum(nodes - q, 0))
    cumulative = np.tri(m)
    rows, rhs = [], []
    for i, (cdf, eps) in enumerate(zip(params["cdfs"], params["epsilons"])):
        for j in range(m):
            for sign, bound in ((1, cdf[j] + eps), (-1, eps - cdf[j])):
                row = np.zeros(m + 2)
                row[:m] = sign * cumulative[j]
                if mode == "ad":
                    row[m + i] = -1
                rows.append(row)
                rhs.append(bound)
    if mode == "am":
        row = np.zeros(m + 2)
        row[:m], row[m] = nodes, -1
        rows.append(row)
        rhs.append(metadata["mean_upper"])
        row = np.zeros(m + 2)
        row[:m], row[m + 1] = -nodes, -1
        rows.append(row)
        rhs.append(-metadata["mean_lower"])
    row = np.zeros(m + 2)
    row[m:] = params["weights"]
    rows.append(row)
    rhs.append(metadata["gamma"])
    normalization = np.zeros((1, m + 2))
    normalization[0, :m] = 1
    result = _linprog(c, rows, rhs, [(0, None)] * (m + 2), normalization, [1.0])
    return {
        **metadata, "q": float(q), "worst_cost": float(-result.fun),
        "nodes": nodes.copy(), "probabilities": result.x[:m].copy(),
        "relaxations": result.x[m:].copy(), "status": "optimal",
    }


def fixed_q_primal_ad(q, platform, retailer, upper, h, s, eps_p, eps_r, **kwargs):
    """Maximize fixed-q cost with two original CDF relaxation variables."""
    params = _ad_parameters(platform, retailer, upper, eps_p, eps_r, **kwargs)
    return _primal_problem(q, params, h, s, "ad")


def fixed_q_primal_am(q, platform, retailer, upper, h, s, eps_r, width, **kwargs):
    """Maximize fixed-q cost with the original two mean slacks and budget."""
    params = _am_parameters(platform, retailer, upper, eps_r, width, **kwargs)
    return _primal_problem(q, params, h, s, "am")
