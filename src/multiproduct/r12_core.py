"""Shared-resource, two-product experiment: distributions and exact LPs.

All source laws are truncated parent laws, never clipped samples.  The finite
LP blocks are the previously verified continuous-support formulations.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product as cartesian_product
import math
import time

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.optimize._highspy import _core as highs_core
from scipy.sparse import csc_matrix
from scipy.special import ndtr, ndtri
from scipy.stats import t

import supplement_exact_solvers as exact
import hard_intersection_solver as hard


PRODUCTS = [
    dict(family="normal", parent_mean=50., parent_sd=20., upper=200.,
         h=1.6, s=2.4, v=1.),
    dict(family="lognormal", parent_mean=80., parent_sd=30., upper=200.,
         h=2., s=6., v=1.5),
]
CAPACITIES = [100., 160., 500.]
SCENARIOS = {"A": (0., 0.), "B": (0., .30),
             "C": (.30, 0.), "D": (.30, .30)}
N_PLATFORM, N_RETAILER = 15, 10
SEED = 20261111
TIE_ABS_TOL, TIE_REL_TOL = 1e-8, 1e-10
LP_OPTIONS = dict(primal_feasibility_tolerance=1e-9,
                  dual_feasibility_tolerance=1e-9)
_DIRECT_HIGHS_INITIALIZED = False


def radius_base(n, delta):
    return math.sqrt(math.log((n + 1) / delta) / (2 * n))


R_P = radius_base(N_PLATFORM, .025)
R_R_AD = radius_base(N_RETAILER, .025)
R_R = radius_base(N_RETAILER, .05)
T_CRITICAL = float(t.ppf(.975, N_PLATFORM - 1))
BOUNDS = {"AD": [1 / R_P, 1 / R_R_AD] * 2,
          "AM": [1 / R_R, 3.] * 2,
          "DRO_S": [1 / R_R] * 2}
STARTS = {"AD": [.08, .32, .08, .32],
          "AM": [.21, .75, .21, .75], "DRO_S": [.2, .2]}


def _scalar_or_array(value):
    return float(value) if np.ndim(value) == 0 else value


@dataclass(frozen=True)
class Law:
    """A normal/lognormal parent conditioned on 0 <= demand <= upper."""
    family: str
    parent_mean: float
    parent_sd: float
    upper: float = 200.

    def __post_init__(self):
        if self.family not in ("normal", "lognormal"):
            raise ValueError("family must be normal or lognormal")
        if self.parent_sd <= 0 or self.upper <= 0:
            raise ValueError("parent_sd and upper must be positive")
        if self.family == "lognormal" and self.parent_mean <= 0:
            raise ValueError("lognormal mean must be positive")
        if self.family == "normal":
            loc, scale = self.parent_mean, self.parent_sd
            left = float(ndtr(-loc / scale))
            right = float(ndtr((self.upper - loc) / scale))
        else:
            scale = math.sqrt(math.log1p((self.parent_sd / self.parent_mean) ** 2))
            loc = math.log(self.parent_mean) - .5 * scale * scale
            left, right = 0., float(ndtr((math.log(self.upper) - loc) / scale))
        object.__setattr__(self, "loc", loc)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "cdf_left", left)
        object.__setattr__(self, "cdf_right", right)
        object.__setattr__(self, "normalizer", right - left)
        mean = float(self.partial_moment(self.upper, 1))
        variance = float(self.partial_moment(self.upper, 2)) - mean * mean
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "sd", math.sqrt(max(variance, 0.)))

    def _base_cdf(self, x):
        values = np.asarray(x, dtype=float)
        if self.family == "normal":
            return ndtr((values - self.loc) / self.scale)
        return ndtr((np.log(np.maximum(values, np.finfo(float).tiny))
                     - self.loc) / self.scale)

    def cdf(self, x):
        values = np.asarray(x, dtype=float)
        result = (self._base_cdf(np.clip(values, 0., self.upper))
                  - self.cdf_left) / self.normalizer
        return _scalar_or_array(np.clip(result, 0., 1.))

    def ppf(self, probabilities):
        probabilities = np.asarray(probabilities, dtype=float)
        if np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("probabilities must be in [0,1]")
        z = ndtri(self.cdf_left + probabilities * self.normalizer)
        value = self.loc + self.scale * z
        if self.family == "lognormal":
            value = np.exp(value)
        value = np.where(probabilities == 0, 0., value)
        value = np.where(probabilities == 1, self.upper, value)
        return _scalar_or_array(np.clip(value, 0., self.upper))

    def pdf(self, x):
        values = np.asarray(x, dtype=float)
        if self.family == "normal":
            z = (values - self.loc) / self.scale
            density = np.exp(-.5 * z * z) / (math.sqrt(2 * math.pi) * self.scale)
        else:
            positive = np.maximum(values, np.finfo(float).tiny)
            z = (np.log(positive) - self.loc) / self.scale
            density = np.exp(-.5 * z * z) / (math.sqrt(2 * math.pi) * self.scale * positive)
        result = np.where((values >= 0) & (values <= self.upper),
                          density / self.normalizer, 0.)
        return _scalar_or_array(result)

    def partial_moment(self, x, order=1):
        """E[D**order 1{D<=x}] for order 0, 1 or 2."""
        if order == 0:
            return self.cdf(x)
        if order not in (1, 2):
            raise ValueError("only moments of orders 0, 1 and 2 are used")
        values = np.clip(np.asarray(x, dtype=float), 0., self.upper)
        if self.family == "lognormal":
            z = ((np.log(np.maximum(values, np.finfo(float).tiny)) - self.loc
                  - order * self.scale ** 2) / self.scale)
            moment = math.exp(order * self.loc + .5 * order ** 2 * self.scale ** 2) * ndtr(z)
        else:
            a, b = -self.loc / self.scale, (values - self.loc) / self.scale
            phi_a = math.exp(-.5 * a * a) / math.sqrt(2 * math.pi)
            phi_b = np.exp(-.5 * b * b) / math.sqrt(2 * math.pi)
            mass = ndtr(b) - self.cdf_left
            if order == 1:
                moment = self.loc * mass + self.scale * (phi_a - phi_b)
            else:
                moment = ((self.loc ** 2 + self.scale ** 2) * mass
                          + self.scale * (self.loc * phi_a
                                          - (values + self.loc) * phi_b))
        return _scalar_or_array(moment / self.normalizer)

    def cost(self, q, h, s):
        """Exact expected piecewise-linear loss, with product-specific costs."""
        q = np.asarray(q, dtype=float)
        cumulative, partial_mean = self.cdf(q), self.partial_moment(q)
        overage = q * cumulative - partial_mean
        shortage = self.mean - partial_mean - q * (1 - cumulative)
        return _scalar_or_array(h * overage + s * shortage)

    def sample(self, rng, size):
        return self.ppf(rng.random(size))

    def summary(self):
        return dict(family=self.family, parent_mean=self.parent_mean,
                    parent_sd=self.parent_sd, upper=self.upper,
                    actual_mean=self.mean, actual_sd=self.sd)


@lru_cache(maxsize=1)
def target_laws():
    return tuple(Law(p["family"], p["parent_mean"], p["parent_sd"], p["upper"])
                 for p in PRODUCTS)


def source_law(product, theta, direction, source):
    p = product
    if source == "platform":
        mean = p["parent_mean"] * (1 - .25 * direction * theta)
        sd = p["parent_sd"] * (1 + .2 * theta)
    elif source == "retailer":
        mean = p["parent_mean"] * (1 - direction * theta)
        sd = p["parent_sd"] * (1 + .5 * theta)
    else:
        raise ValueError("source must be platform or retailer")
    return Law(p["family"], mean, sd, p["upper"])


def make_instances(split, n_per_scenario, seed=SEED):
    split_codes = {"calibration": 1, "calibrate": 1, "test": 2,
                   "evaluation": 2, "evaluate": 2, "verify": 3}
    if split not in split_codes or n_per_scenario % 4:
        raise ValueError("known split and per-scenario count divisible by four required")
    canonical_split = {1: "calibration", 2: "test", 3: "verify"}[split_codes[split]]
    instances = []
    for scenario_index, (scenario, thetas) in enumerate(SCENARIOS.items()):
        directions = list(cartesian_product(*[(-1, 1) if v else (0,) for v in thetas]))
        per_direction = n_per_scenario // len(directions)
        for directions_pair in directions:
            for trial in range(per_direction):
                record = dict(instance_id=(f"{canonical_split}_{scenario}_"
                              f"{directions_pair[0]:+d}_{directions_pair[1]:+d}_{trial:04d}"),
                              scenario=scenario, direction1=directions_pair[0],
                              direction2=directions_pair[1], trial=trial,
                              platform=[], retailer=[])
                for j, p in enumerate(PRODUCTS):
                    for source_index, (source, size) in enumerate(
                            (("platform", N_PLATFORM), ("retailer", N_RETAILER))):
                        stream = np.random.SeedSequence([seed, split_codes[split], scenario_index,
                                  directions_pair[0] + 1, directions_pair[1] + 1,
                                  trial, j, source_index])
                        law = source_law(p, thetas[j], directions_pair[j], source)
                        record[source].append(law.sample(np.random.default_rng(stream), size).tolist())
                instances.append(record)
    return instances


def coarse_subset(instances):
    selected = []
    for scenario, thetas in SCENARIOS.items():
        n_directions = 2 ** sum(v > 0 for v in thetas)
        selected.extend(x for x in instances if x["scenario"] == scenario
                        and x["trial"] < 40 // n_directions)
    return selected


@lru_cache(maxsize=16)
def oracle(capacity):
    laws = target_laws()
    def orders(multiplier):
        return np.array([law.ppf(np.clip((p["s"] - multiplier * p["v"])
                                       / (p["h"] + p["s"]), 0., 1.))
                         for law, p in zip(laws, PRODUCTS)])
    v = np.array([p["v"] for p in PRODUCTS])
    q = orders(0.)
    multiplier = 0.
    if v @ q > capacity:
        upper = max(p["s"] / p["v"] for p in PRODUCTS)
        multiplier = brentq(lambda z: float(v @ orders(z)) - capacity,
                            0., upper, xtol=1e-13, rtol=1e-14)
        q = orders(multiplier)
    costs = [law.cost(z, p["h"], p["s"]) for law, z, p in zip(laws, q, PRODUCTS)]
    return dict(q=q.tolist(), cost=float(sum(costs)), resource=float(v @ q),
                multiplier=float(multiplier), product_costs=costs)


@lru_cache(maxsize=4096)
def _skeleton(mode, platform, retailer, upper, h, s):
    """Cache static matrices only; every call creates its own objective."""
    if mode in ("AD", "AM"):
        parameters = (exact._ad_parameters(platform, retailer, upper, 0., 0.)
                      if mode == "AD" else
                      exact._am_parameters(platform, retailer, upper, 0., 0.))
        c, a, b, bounds = exact._dual_problem(parameters, h, s, mode.lower())
        return np.asarray(a), np.asarray(b), bounds
    # Calling the original constructor ensures the online LP has no repair variables.
    _, a, b, bounds, _ = hard.build_hard_lp(platform, retailer, upper, h, s, 1., 1.)
    return a, b, bounds


def product_problem(method, platform, retailer, product, params):
    """Return a product LP block, diagnostics and independent primal parameters."""
    p = product
    platform, retailer = tuple(platform), tuple(retailer)
    upper, h, s = p["upper"], p["h"], p["s"]
    diagnostics = dict(eps_p=None, eps_r=None, width=None, gap=0.,
                       repair_budget=0., repair_triggered=False)
    parameters = None
    if method == "AD":
        eps_p, eps_r = float(params[0] * R_P), float(params[1] * R_R_AD)
        parameters = exact._ad_parameters(platform, retailer, upper, eps_p, eps_r,
                                          rho_p=3., rho_r=1., kappa=1.1)
        m = len(parameters["nodes"])
        c = np.zeros(3 + 4 * m)
        c[1], c[2] = 1., parameters["metadata"]["gamma"]
        for i, (cdf, eps) in enumerate(zip(parameters["cdfs"], (eps_p, eps_r))):
            c[3 + 2*m*i:3 + 2*m*i + m] = cdf + eps
            c[3 + 2*m*i + m:3 + 2*m*(i+1)] = eps - cdf
        a, b, bounds = _skeleton(method, platform, retailer, upper, h, s)
        diagnostics.update(parameters["metadata"])
        diagnostics.update(gap=parameters["metadata"]["conflict_gap"],
                           repair_budget=parameters["metadata"]["gamma"],
                           repair_triggered=parameters["metadata"]["conflict_gap"] > 1e-10)
    elif method == "AM":
        eps_r = float(params[0] * R_R)
        width = float(params[1] * T_CRITICAL * np.std(platform, ddof=1) / math.sqrt(N_PLATFORM))
        parameters = exact._am_parameters(platform, retailer, upper, eps_r, width,
                                          rho_plus=.5, rho_minus=1., kappa=1.)
        meta = parameters["metadata"]
        c = np.r_[0., 1., meta["widened_mean_upper"], -meta["widened_mean_lower"],
                  parameters["cdfs"][0] + eps_r, eps_r - parameters["cdfs"][0]]
        a, b, bounds = _skeleton(method, platform, retailer, upper, h, s)
        diagnostics.update(meta)
        gap = max(meta["gap_plus"], meta["gap_minus"])
        diagnostics.update(gap=gap, repair_budget=meta["gamma"], repair_triggered=gap > 1e-8)
    elif method in ("ONLINE", "DRO_S"):
        if method == "ONLINE":
            eps_p, eps_r = float(params[0] * R_P), float(params[1] * R_R_AD)
            parameters = exact._ad_parameters(platform, retailer, upper, eps_p, eps_r)
            gap = parameters["metadata"]["conflict_gap"]
            radius_p, radius_r = eps_p + .55 * gap, eps_r + .55 * gap
            diagnostics.update(eps_p=eps_p, eps_r=eps_r, gap=gap,
                               repair_triggered=gap > 1e-10,
                               reference_distance=parameters["metadata"]["reference_distance"])
        else:
            platform = retailer
            eps_r = float(params[0] * R_R)
            radius_p = radius_r = eps_r
            diagnostics.update(eps_r=eps_r)
        nodes, lower, upper_band = hard.hard_bands(platform, retailer, upper, radius_p, radius_r)
        c = np.r_[0., 1., upper_band, -lower]
        a, b, bounds = _skeleton("HARD", platform, retailer, upper, h, s)
        diagnostics.update(radius_p=radius_p, radius_r=radius_r, support_size=len(nodes),
                           radius_increment_p=radius_p - (diagnostics["eps_p"] or radius_p)
                           if method == "ONLINE" else 0.,
                           radius_increment_r=radius_r - eps_r)
        if method == "ONLINE":
            diagnostics["radius_increment_p"] = .55 * diagnostics["gap"]
    elif method == "SAA_D":
        samples = np.r_[platform, retailer]
        n = len(samples)
        c = np.r_[0., np.full(n, 1. / n)]
        a = np.zeros((2*n, n+1))
        a[::2, 0], a[1::2, 0] = h, -s
        a[np.arange(2*n), 1 + np.repeat(np.arange(n), 2)] = -1.
        b = np.empty(2*n)
        b[::2], b[1::2] = h*samples, -s*samples
        bounds = [(0., upper)] + [(0., None)] * n
    else:
        raise ValueError(f"unknown method {method}")
    return dict(problem=(c, a, b, bounds), diagnostics=diagnostics, parameters=parameters)


def joint_problem(blocks, coefficients, capacity):
    """Combine any number of LP blocks, whose first variable is order quantity."""
    offsets = np.cumsum([0] + [len(block[0]) for block in blocks])
    nrows = sum(len(block[2]) for block in blocks)
    matrix = np.zeros((nrows + 1, offsets[-1]))
    rhs = np.empty(nrows + 1)
    bounds, row = [], 0
    for j, (_, a, b, block_bounds) in enumerate(blocks):
        matrix[row:row+len(b), offsets[j]:offsets[j+1]] = a
        rhs[row:row+len(b)] = b
        bounds.extend(block_bounds)
        row += len(b)
    matrix[-1, offsets[:-1]] = coefficients
    rhs[-1] = capacity
    return (np.concatenate([block[0] for block in blocks]), matrix, rhs,
            bounds, offsets[:-1])


def _lp(c, a, b, bounds):
    result = linprog(c, A_ub=a, b_ub=b, bounds=bounds, method="highs", options=LP_OPTIONS)
    if not result.success:
        raise RuntimeError(f"HiGHS {result.status}: {result.message}")
    return result


def solve_blocks_scipy(blocks, coefficients, capacity):
    """Independent cold-start wrapper, retained for backend cross-checks."""
    c, a, b, bounds, q_indices = joint_problem(blocks, coefficients, capacity)
    primary = _lp(c, a, b, bounds)
    optimum = float(primary.fun)
    tolerance = TIE_ABS_TOL + TIE_REL_TOL * abs(optimum)
    a_tie, b_tie = np.vstack((a, c)), np.r_[b, optimum + tolerance]
    for q_index in q_indices:
        objective = np.zeros(len(c))
        objective[q_index] = 1.
        selected = _lp(objective, a_tie, b_tie, bounds)
        q_value = float(np.clip(selected.x[q_index], *bounds[q_index]))
        bounds[q_index] = (q_value, q_value)
    q = selected.x[q_indices]
    return dict(q=q.tolist(), robust_cost=optimum,
                selected_robust_cost=float(c @ selected.x),
                resource=float(np.dot(coefficients, q)), tie_tolerance=tolerance,
                status="optimal")


def _solve_blocks_highs(blocks, coefficients, capacity, extra_options):
    """Exact joint LP, reusing one HiGHS model through all lexicographic stages.

    The backend is the HiGHS bundled with SciPy 1.15.3, also used by linprog.
    Retaining its basis avoids rebuilding the full model for each tie-break.
    """
    global _DIRECT_HIGHS_INITIALIZED
    if not _DIRECT_HIGHS_INITIALIZED:
        # Independent verification may have initialized linprog's automatic
        # thread pool first. Reset it once before selecting one thread/process.
        highs_core._Highs.resetGlobalScheduler(True)
        _DIRECT_HIGHS_INITIALIZED = True
    c, a, b, bounds, q_indices = joint_problem(blocks, coefficients, capacity)
    solver = highs_core._Highs()
    for name, value in {**LP_OPTIONS, "output_flag": False,
                        "threads": 1, "solver": "simplex", **extra_options}.items():
        solver.setOptionValue(name, value)
    lp = highs_core.HighsLp()
    lp.num_col_, lp.num_row_ = len(c), len(b)
    lp.col_cost_ = c
    lp.col_lower_ = np.array([-highs_core.kHighsInf if x[0] is None else x[0] for x in bounds])
    lp.col_upper_ = np.array([highs_core.kHighsInf if x[1] is None else x[1] for x in bounds])
    lp.row_lower_ = np.full(len(b), -highs_core.kHighsInf)
    lp.row_upper_ = b
    matrix = csc_matrix(a)
    lp.a_matrix_.format_ = highs_core.MatrixFormat.kColwise
    lp.a_matrix_.start_ = matrix.indptr
    lp.a_matrix_.index_ = matrix.indices
    lp.a_matrix_.value_ = matrix.data
    solver.passModel(lp)

    def optimize(stage):
        run_status = solver.run()
        status = solver.getModelStatus()
        if (run_status == highs_core.HighsStatus.kError
                or status != highs_core.HighsModelStatus.kOptimal):
            raise RuntimeError(f"HiGHS direct: {solver.modelStatusToString(status)}; "
                               f"run_status={run_status}; stage={stage}")

    optimize("primary")
    optimum = float(solver.getObjectiveValue())
    tolerance = TIE_ABS_TOL + TIE_REL_TOL * abs(optimum)
    nonzero = np.flatnonzero(c).astype(np.int32)
    solver.addRow(-highs_core.kHighsInf, optimum + tolerance,
                  len(nonzero), nonzero, c[nonzero])
    solver.changeColsCost(len(c), np.arange(len(c), dtype=np.int32), np.zeros(len(c)))
    for q_index in q_indices:
        qi = int(q_index)
        solver.changeColCost(qi, 1.)
        optimize(f"lex_q{qi}")
        q_value = float(np.clip(solver.getSolution().col_value[qi], *bounds[qi]))
        solver.changeColBounds(qi, q_value, q_value)
        solver.changeColCost(qi, 0.)
    selected = np.asarray(solver.getSolution().col_value)
    q = selected[q_indices]
    row_violation = float(np.max(a @ selected - b))
    cost_violation = float(c @ selected - optimum - tolerance)
    if row_violation > 1e-7 or cost_violation > 1e-8:
        raise RuntimeError(f"HiGHS selected solution residual: rows={row_violation}; "
                           f"cost={cost_violation}")
    return dict(q=q.tolist(), robust_cost=optimum,
                selected_robust_cost=float(c @ selected),
                resource=float(np.dot(coefficients, q)), tie_tolerance=tolerance,
                status="optimal")


def solve_blocks(blocks, coefficients, capacity):
    """Solve the unchanged LP; retry numerical failures with documented options."""
    retries = []
    options = ({}, {"simplex_scale_strategy": 0},
               {"simplex_strategy": 4, "simplex_scale_strategy": 0},
               {"simplex_strategy": 4})
    for settings in options:
        try:
            result = _solve_blocks_highs(blocks, coefficients, capacity, settings)
            result.update(numerical_retry_count=len(retries),
                          numerical_retry_log=retries, solver_options=settings)
            return result
        except RuntimeError as error:
            retries.append(dict(options=settings, error=str(error)))
    raise RuntimeError(f"HiGHS retries exhausted: {retries}")


def solve_instance(method, instance, capacity, params=None):
    started = time.perf_counter()
    params = [] if params is None else params
    width = 1 if method == "DRO_S" else 2
    products = [product_problem(method, instance["platform"][j], instance["retailer"][j],
                                p, params[j*width:(j+1)*width])
                for j, p in enumerate(PRODUCTS)]
    result = solve_blocks([entry["problem"] for entry in products],
                          [p["v"] for p in PRODUCTS], capacity)
    costs = [law.cost(q, p["h"], p["s"])
             for law, p, q in zip(target_laws(), PRODUCTS, result["q"])]
    cost = float(sum(costs))
    result.update(cost=cost, regret=(cost - oracle(float(capacity))["cost"])
                  / oracle(float(capacity))["cost"], product_costs=costs,
                  diagnostics=[entry["diagnostics"] for entry in products],
                  elapsed_seconds=time.perf_counter() - started)
    return result
