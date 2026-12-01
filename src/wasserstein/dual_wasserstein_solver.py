"""Exact repaired two-center 1-Wasserstein newsvendor LP on [0, upper].

The inner problem optimizes both the common demand distribution and its two
radius increments under a weighted budget. Repeated observations retain their
empirical mass. Four nodes per sample pair give an exact finite formulation.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.stats import wasserstein_distance


TIE_ABS_TOL = 1e-8
TIE_REL_TOL = 1e-10
HIGHS_OPTIONS = {
    "primal_feasibility_tolerance": 1e-9,
    "dual_feasibility_tolerance": 1e-9,
}


@dataclass(frozen=True)
class DualWassersteinTemplate:
    """Sample- and cost-specific LP; radii only change its objective."""

    rows: csr_matrix
    rhs: np.ndarray
    bounds: tuple
    objective: np.ndarray
    y_objective: np.ndarray
    center_distance: float
    weights: tuple
    upper: float
    n_platform: int
    n_retailer: int


def build_template(platform, retailer, h, s, upper=200.0, weights=(3.0, 1.0)):
    """Build reusable sparse constraints, with variables (y, lp, lr, a, b, tau)."""
    xp, xr = np.asarray(platform, dtype=float), np.asarray(retailer, dtype=float)
    for name, data in (("platform", xp), ("retailer", xr)):
        if data.ndim != 1 or not data.size or not np.all(np.isfinite(data)):
            raise ValueError(f"{name} must be a nonempty finite one-dimensional array")
    h, s, upper = map(float, (h, s, upper))
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (2,) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("weights must contain two finite positive values")
    if not np.all(np.isfinite([h, s, upper])) or min(h, s, upper) <= 0:
        raise ValueError("costs and upper must be finite and positive")
    if np.any(xp < 0) or np.any(xr < 0) or np.any(xp > upper) or np.any(xr > upper):
        raise ValueError("all observations must belong to [0, upper]")

    n, m = xp.size, xr.size
    nv = n + m + 4
    pair_i, pair_j = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
    nodes = np.column_stack((np.zeros(n*m), xp[pair_i], xr[pair_j],
                             np.full(n*m, upper))).ravel()
    node_i, node_j = np.repeat(pair_i, 4), np.repeat(pair_j, 4)
    z = np.repeat(nodes, 2)
    ii, jj = np.repeat(node_i, 2), np.repeat(node_j, 2)
    count = z.size
    row_ids = np.repeat(np.arange(count), 5)
    columns = np.column_stack((np.zeros(count, dtype=int),
                               np.ones(count, dtype=int),
                               np.full(count, 2), 3+ii, 3+n+jj)).ravel()
    slopes = np.tile([h, -s], count//2)
    values = np.column_stack((slopes, -np.abs(z-xp[ii]), -np.abs(z-xr[jj]),
                              -np.ones(count), -np.ones(count))).ravel()
    row_ids = np.r_[row_ids, count, count, count+1, count+1]
    columns = np.r_[columns, 1, nv-1, 2, nv-1]
    values = np.r_[values, 1.0, -weights[0], 1.0, -weights[1]]
    rows = coo_matrix((values, (row_ids, columns)), shape=(count+2, nv)).tocsr()
    rows.eliminate_zeros()
    rhs = np.r_[slopes*z, 0.0, 0.0]
    objective = np.zeros(nv)
    objective[3:3+n], objective[3+n:3+n+m] = 1.0/n, 1.0/m
    y_objective = np.zeros(nv)
    y_objective[0] = 1.0
    bounds = tuple([(0.0, upper), (0.0, None), (0.0, None)] +
                   [(None, None)]*(n+m) + [(0.0, None)])
    return DualWassersteinTemplate(
        rows, rhs, bounds, objective, y_objective,
        float(wasserstein_distance(xp, xr)), tuple(map(float, weights)),
        upper, n, m,
    )


def solve_template(template, eps_p, eps_r, kappa=1.1):
    """Minimize robust cost, then y within 1e-8 + 1e-10*abs(optimum)."""
    eps_p, eps_r, kappa = map(float, (eps_p, eps_r, kappa))
    if not np.all(np.isfinite([eps_p, eps_r, kappa])):
        raise ValueError("radii and kappa must be finite")
    if min(eps_p, eps_r) < 0 or kappa < 1:
        raise ValueError("radii must be nonnegative and kappa must be at least one")
    gap = max(0.0, template.center_distance-eps_p-eps_r)
    budget = kappa * min(template.weights) * gap
    objective = template.objective.copy()
    objective[1], objective[2], objective[-1] = eps_p, eps_r, budget
    primary = linprog(objective, A_ub=template.rows, b_ub=template.rhs,
                      bounds=template.bounds, method="highs", options=HIGHS_OPTIONS)
    if not primary.success:
        raise RuntimeError(f"Dual Wasserstein primary LP failed: {primary.message}")
    optimum = float(primary.fun)
    tolerance = TIE_ABS_TOL + TIE_REL_TOL*abs(optimum)
    secondary_rows = vstack((template.rows, csr_matrix(objective.reshape(1, -1))),
                            format="csr")
    secondary_rhs = np.r_[template.rhs, optimum+tolerance]
    secondary = linprog(template.y_objective, A_ub=secondary_rows,
                        b_ub=secondary_rhs, bounds=template.bounds,
                        method="highs", options=HIGHS_OPTIONS)
    if not secondary.success:
        raise RuntimeError(f"Dual Wasserstein tie LP failed: {secondary.message}")
    x = secondary.x
    violation = max(0.0, float(np.max(secondary_rows @ x-secondary_rhs)),
                    -x[0], x[0]-template.upper, -x[1], -x[2], -x[-1])
    return {
        "y": float(x[0]), "robust_obj": optimum,
        "selected_robust_obj": float(objective @ x),
        "primary_y": float(primary.x[0]),
        "lambda_p": float(x[1]), "lambda_r": float(x[2]), "tau": float(x[-1]),
        "center_distance": template.center_distance, "gap": gap,
        "budget": budget, "conflict": bool(gap > 1e-10),
        "tie_tolerance": tolerance, "max_constraint_violation": float(violation),
        "status": "optimal",
    }


def solve_dual_wasserstein(platform, retailer, h, s, eps_p, eps_r,
                           upper=200.0, weights=(3.0, 1.0), kappa=1.1):
    """Solve the exact two-center model, without modifying the supplied samples."""
    template = build_template(platform, retailer, h, s, upper, weights)
    return solve_template(template, eps_p, eps_r, kappa)
