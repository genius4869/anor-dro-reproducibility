"""Compact exact LP for the repaired two-center 1-Wasserstein model.

On the union grid z, W1(P, Pi) = sum_k width_k * abs(F_k - Fi_k).
Dualizing this finite probability LP and eliminating cumulative potentials
gives variables V_l and q_k with |q_k| <= lambda_P * width_k and
|V_k - V_(k+1) - q_k| <= lambda_R * width_k. The remaining objective is
sum_l pR_l * V_l + sum_k (FP_k-FR_k) * q_k plus radius and repair terms.
The union grid is exact for bounded-support convex newsvendor losses.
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
class DualWassersteinCDFTemplate:
    rows: csr_matrix
    rhs: np.ndarray
    bounds: tuple
    objective: np.ndarray
    y_objective: np.ndarray
    center_distance: float
    weights: tuple
    upper: float
    nodes: np.ndarray
    n_platform: int
    n_retailer: int


def build_template(platform, retailer, h, s, upper=200.0, weights=(3.0, 1.0)):
    """Build reusable sparse constraints; radii only change the objective."""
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

    z = np.unique(np.r_[0.0, xp, xr, upper])
    count, intervals = len(z), len(z)-1
    width = np.diff(z)
    mass_p = np.bincount(np.searchsorted(z, xp), minlength=count)/xp.size
    mass_r = np.bincount(np.searchsorted(z, xr), minlength=count)/xr.size
    cdf_p, cdf_r = np.cumsum(mass_p)[:-1], np.cumsum(mass_r)[:-1]
    # Variables: y, lambda_P, lambda_R, tau, V_0,...,V_(K-1), q_0,...,q_(K-2).
    nv = 4+count+intervals
    row_ids, columns, values, rhs = [], [], [], []

    def add_row(terms, bound=0.0):
        row = len(rhs)
        for col, value in terms:
            row_ids.append(row)
            columns.append(col)
            values.append(value)
        rhs.append(bound)

    for j, node in enumerate(z):
        add_row(((0, h), (4+j, -1)), h*node)
        add_row(((0, -s), (4+j, -1)), -s*node)
    for j, w in enumerate(width):
        q = 4+count+j
        add_row(((q, 1), (1, -w)))
        add_row(((q, -1), (1, -w)))
        add_row(((4+j, 1), (5+j, -1), (q, -1), (2, -w)))
        add_row(((4+j, -1), (5+j, 1), (q, 1), (2, -w)))
    add_row(((1, 1), (3, -weights[0])))
    add_row(((2, 1), (3, -weights[1])))
    rows = coo_matrix((values, (row_ids, columns)), shape=(len(rhs), nv)).tocsr()
    objective = np.zeros(nv)
    objective[4:4+count] = mass_r
    objective[4+count:] = cdf_p-cdf_r
    y_objective = np.zeros(nv)
    y_objective[0] = 1
    bounds = tuple([(0.0, upper)] + [(0.0, None)]*3 +
                   [(None, None)]*(count+intervals))
    return DualWassersteinCDFTemplate(
        rows, np.asarray(rhs), bounds, objective, y_objective,
        float(wasserstein_distance(xp, xr)), tuple(map(float, weights)), upper,
        z, xp.size, xr.size,
    )


def solve_template(template, eps_p, eps_r, kappa=1.1):
    """Minimize robust cost, then y within 1e-8 + 1e-10*abs(optimum)."""
    eps_p, eps_r, kappa = map(float, (eps_p, eps_r, kappa))
    if not np.all(np.isfinite([eps_p, eps_r, kappa])):
        raise ValueError("radii and kappa must be finite")
    if min(eps_p, eps_r) < 0 or kappa < 1:
        raise ValueError("radii must be nonnegative and kappa must be at least one")
    gap = max(0.0, template.center_distance-eps_p-eps_r)
    budget = kappa*min(template.weights)*gap
    objective = template.objective.copy()
    objective[1:4] = eps_p, eps_r, budget
    primary = linprog(objective, A_ub=template.rows, b_ub=template.rhs,
                      bounds=template.bounds, method="highs", options=HIGHS_OPTIONS)
    if not primary.success:
        raise RuntimeError(f"CDF Wasserstein primary LP failed: {primary.message}")
    optimum = float(primary.fun)
    tolerance = TIE_ABS_TOL + TIE_REL_TOL*abs(optimum)
    secondary_rows = vstack((template.rows, csr_matrix(objective.reshape(1, -1))),
                            format="csr")
    secondary_rhs = np.r_[template.rhs, optimum+tolerance]
    secondary = linprog(template.y_objective, A_ub=secondary_rows,
                        b_ub=secondary_rhs, bounds=template.bounds,
                        method="highs", options=HIGHS_OPTIONS)
    if not secondary.success:
        secondary = linprog(
            template.y_objective, A_ub=secondary_rows, b_ub=secondary_rhs,
            bounds=template.bounds, method="highs",
            options={**HIGHS_OPTIONS, "presolve": False},
        )
    if not secondary.success:
        raise RuntimeError(f"CDF Wasserstein tie LP failed: {secondary.message}")
    x = secondary.x
    violation = max(0.0, float(np.max(secondary_rows @ x-secondary_rhs)),
                    -x[0], x[0]-template.upper, -x[1], -x[2], -x[3])
    return {
        "y": float(x[0]), "robust_obj": optimum,
        "selected_robust_obj": float(objective @ x),
        "primary_y": float(primary.x[0]),
        "lambda_p": float(x[1]), "lambda_r": float(x[2]), "tau": float(x[3]),
        "center_distance": template.center_distance, "gap": gap,
        "budget": budget, "conflict": bool(gap > 1e-10),
        "tie_tolerance": tolerance, "max_constraint_violation": float(violation),
        "status": "optimal",
    }


def solve_dual_wasserstein(platform, retailer, h, s, eps_p, eps_r,
                           upper=200.0, weights=(3.0, 1.0), kappa=1.1):
    template = build_template(platform, retailer, h, s, upper, weights)
    return solve_template(template, eps_p, eps_r, kappa)
