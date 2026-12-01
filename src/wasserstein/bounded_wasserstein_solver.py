"""Exact 1-Wasserstein newsvendor LP on [0, xi_max].

The empirical center gives equal mass to every supplied observation, including
repeated observations. On either side of an observation xi, the function
loss(q, z) - lambda * abs(z - xi) is convex in z. Its supremum is therefore
attained at 0, xi, or xi_max. No demand grid approximation is used.
"""

import numpy as np
from scipy.optimize import linprog


TIE_ABS_TOL = 1e-8
TIE_REL_TOL = 1e-10
HIGHS_OPTIONS = {
    "primal_feasibility_tolerance": 1e-9,
    "dual_feasibility_tolerance": 1e-9,
}


def wasserstein_problem(data, h, s, epsilon, xi_max):
    """Return c, A_ub, b_ub, bounds; variables are (q, lambda, t_1, ..., t_N)."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 1 or data.size == 0 or not np.all(np.isfinite(data)):
        raise ValueError("data must be a nonempty finite one-dimensional array")
    h, s, epsilon, xi_max = map(float, (h, s, epsilon, xi_max))
    if not np.all(np.isfinite([h, s, epsilon, xi_max])):
        raise ValueError("costs, radius, and support bound must be finite")
    if h <= 0 or s <= 0 or xi_max <= 0 or epsilon < 0:
        raise ValueError("costs and xi_max must be positive; epsilon must be nonnegative")
    if np.any(data < 0) or np.any(data > xi_max):
        raise ValueError("all observations must belong to [0, xi_max]")

    n = data.size
    c = np.zeros(n + 2)
    c[1] = epsilon
    c[2:] = 1.0 / n
    rows, rhs = [], []
    for i, xi in enumerate(data):
        for z in (0.0, float(xi), xi_max):
            row = np.zeros(n + 2)
            row[0] = h
            row[1] = -abs(z - xi)
            row[2 + i] = -1.0
            rows.append(row)
            rhs.append(h * z)
            row = row.copy()
            row[0] = -s
            rows.append(row)
            rhs.append(-s * z)
    bounds = [(0.0, xi_max), (0.0, None)] + [(None, None)] * n
    return c, np.asarray(rows), np.asarray(rhs), bounds


def solve_wasserstein_newsvendor(data, h, s, epsilon, xi_max):
    """Minimize robust cost, then q within the stated objective tolerance.

    robust_obj is the primary optimum. selected_robust_obj is the feasible
    dual objective at the selected solution and bounds its worst-case cost.
    """
    c, rows, rhs, bounds = wasserstein_problem(data, h, s, epsilon, xi_max)
    primary = linprog(c, A_ub=rows, b_ub=rhs, bounds=bounds,
                      method="highs", options=HIGHS_OPTIONS)
    if not primary.success:
        raise RuntimeError(f"Bounded Wasserstein primary LP failed: {primary.message}")
    optimum = float(primary.fun)
    tolerance = TIE_ABS_TOL + TIE_REL_TOL * abs(optimum)
    q_objective = np.zeros_like(c)
    q_objective[0] = 1.0
    secondary = linprog(
        q_objective, A_ub=np.vstack([rows, c]),
        b_ub=np.append(rhs, optimum + tolerance), bounds=bounds,
        method="highs", options=HIGHS_OPTIONS,
    )
    if not secondary.success:
        raise RuntimeError(f"Bounded Wasserstein tie LP failed: {secondary.message}")
    return {
        "y": float(secondary.x[0]),
        "lambda": float(secondary.x[1]),
        "robust_obj": optimum,
        "selected_robust_obj": float(c @ secondary.x),
        "primary_y": float(primary.x[0]),
        "primary_lambda": float(primary.x[1]),
        "tie_tolerance": tolerance,
        "max_constraint_violation": float(max(0.0, np.max(rows @ secondary.x - rhs))),
        "status": "optimal",
    }
