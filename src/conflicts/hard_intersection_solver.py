"""Exact hard intersection of two fixed Kolmogorov balls.

This module has no radius-relaxation variables, source weights, or repair
budget. The caller supplies the two final radii. For convex newsvendor loss,
the worst distribution can be projected onto empirical jumps and endpoints.
"""
import numpy as np
from scipy.optimize import linprog


OPTIONS = {"primal_feasibility_tolerance": 1e-9,
           "dual_feasibility_tolerance": 1e-9}
TIE_ABS_TOL, TIE_REL_TOL = 1e-8, 1e-10


def hard_bands(platform, retailer, upper, radius_p, radius_r):
    if not np.isfinite(upper) or upper <= 0:
        raise ValueError("upper must be finite and positive")
    samples = [np.asarray(a, dtype=float) for a in (platform, retailer)]
    for a in samples:
        if a.ndim != 1 or not a.size or not np.isfinite(a).all():
            raise ValueError("samples must be nonempty finite vectors")
        if np.any(a < 0) or np.any(a > upper):
            raise ValueError("samples must be on the stated support")
    if not all(np.isfinite(r) and r >= 0 for r in (radius_p, radius_r)):
        raise ValueError("radii must be finite and nonnegative")
    nodes = np.unique(np.r_[0., upper, *samples])
    cdfs = np.array([np.searchsorted(np.sort(a), nodes, side="right") / a.size
                     for a in samples])
    radii = np.array([radius_p, radius_r])[:, None]
    lower = np.maximum(0., np.max(cdfs - radii, axis=0))
    upper_band = np.minimum(1., np.min(cdfs + radii, axis=0))
    if np.any(lower > upper_band + 1e-10):
        raise ValueError("fixed-radius hard intersection is empty")
    return nodes, lower, upper_band


def build_hard_lp(platform, retailer, upper, h, s, radius_p, radius_r):
    if not all(np.isfinite(v) and v >= 0 for v in (h, s)) or h + s <= 0:
        raise ValueError("cost coefficients must be nonnegative and not both zero")
    nodes, lower, upper_band = hard_bands(platform, retailer, upper, radius_p, radius_r)
    n = len(nodes)
    # Variables: q, free normalization multiplier beta, lambda[0:n], mu[0:n].
    objective = np.r_[0., 1., upper_band, -lower]
    matrix = np.zeros((2*n, 2+2*n))
    rhs = np.zeros(2*n)
    for j, x in enumerate(nodes):
        for k in (2*j, 2*j+1):
            matrix[k, 1] = -1
            matrix[k, 2+j:2+n] = -1
            matrix[k, 2+n+j:2+2*n] = 1
        matrix[2*j, 0], rhs[2*j] = h, h*x
        matrix[2*j+1, 0], rhs[2*j+1] = -s, -s*x
    bounds = [(0, upper), (None, None)] + [(0, None)]*(2*n)
    return objective, matrix, rhs, bounds, nodes


def _solve(c, a, b, bounds):
    result = linprog(c, A_ub=a, b_ub=b, bounds=bounds, method="highs", options=OPTIONS)
    if not result.success:
        raise RuntimeError(f"Hard LP failed: {result.status}: {result.message}")
    return result


def solve_hard_intersection(platform, retailer, upper, h, s, radius_p, radius_r):
    c, a, b, bounds, nodes = build_hard_lp(platform, retailer, upper, h, s, radius_p, radius_r)
    primary = _solve(c, a, b, bounds)
    optimum = float(primary.fun)
    tolerance = TIE_ABS_TOL + TIE_REL_TOL*abs(optimum)
    q_objective = np.zeros_like(c)
    q_objective[0] = 1
    selected = _solve(q_objective, np.vstack([a, c]), np.r_[b, optimum+tolerance], bounds)
    return {"q": float(selected.x[0]), "robust_cost": optimum,
            "selected_robust_cost": float(c@selected.x), "tie_tolerance": tolerance,
            "status": "optimal", "radius_p": float(radius_p), "radius_r": float(radius_r),
            "node_count": len(nodes), "lp_variables": len(c), "lp_constraints": len(b)}


def fixed_q_hard_primal(q, platform, retailer, upper, h, s, radius_p, radius_r):
    """Independent probability LP: only node probabilities are optimized."""
    if not np.isfinite(q) or not 0 <= q <= upper:
        raise ValueError("q must belong to the demand support")
    nodes, lower, upper_band = hard_bands(platform, retailer, upper, radius_p, radius_r)
    cumulative = np.tri(len(nodes))
    losses = h*np.maximum(q-nodes, 0) + s*np.maximum(nodes-q, 0)
    result = linprog(-losses, A_ub=np.vstack([cumulative, -cumulative]),
                     b_ub=np.r_[upper_band, -lower],
                     A_eq=np.ones((1,len(nodes))), b_eq=[1.], bounds=(0,None),
                     method="highs", options=OPTIONS)
    if not result.success:
        raise RuntimeError(f"Hard probability LP failed: {result.message}")
    return {"worst_cost": float(-result.fun), "nodes": nodes,
            "probabilities": result.x, "probability_variables": len(nodes)}
