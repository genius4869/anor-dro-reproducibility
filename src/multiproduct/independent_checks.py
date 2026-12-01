"""Independent probability LP with both sides of each CDF jump."""
import math
import numpy as np
from scipy.optimize import linprog
from scipy.stats import t
OPTIONS={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9}
R_P=math.sqrt(math.log(16/.025)/30)
R_R=math.sqrt(math.log(11/.025)/20)
R_SINGLE=math.sqrt(math.log(11/.05)/20)
V=np.array([1.,1.5]); H=np.array([1.6,2.]); S=np.array([2.4,6.]); UPPER=200.
def _lp(c, rows, rhs, bounds, a_eq=None, b_eq=None):
    result = linprog(c, A_ub=np.asarray(rows) if len(rows) else None,
                     b_ub=np.asarray(rhs) if len(rhs) else None,
                     A_eq=a_eq, b_eq=b_eq, bounds=bounds,
                     method="highs", options=OPTIONS)
    if not result.success:
        raise RuntimeError(f"Independent probability/master LP: {result.status}: {result.message}")
    return result


def _cdf(samples, nodes, side):
    return np.searchsorted(np.sort(samples), nodes, side=side) / len(samples)


def _independent_spec(method, instance, j, pars):
    """Recompute all radii, gaps and budgets without calling core helpers."""
    platform = np.asarray(instance["platform"][j], float)
    retailer = np.asarray(instance["retailer"][j], float)
    result = dict(platform=platform, retailer=retailer, upper=UPPER,
                  h=float(H[j]), s=float(S[j]), mode=method)
    if method in ("AD", "ONLINE"):
        ep, er = float(pars[2*j]*R_P), float(pars[2*j+1]*R_R)
        nodes = np.unique(np.r_[0., UPPER, platform, retailer])
        distance = max(np.max(np.abs(_cdf(platform, nodes, side) -
                                    _cdf(retailer, nodes, side)))
                       for side in ("left", "right"))
        gap = max(float(distance) - ep - er, 0.)
        if method == "ONLINE":
            ep += .55*gap
            er += .55*gap
        result.update(eps_p=ep, eps_r=er, gamma=1.1*gap,
                      rho_p=3., rho_r=1., kappa=1.1, conflict_gap=gap)
    elif method == "AM":
        er = float(pars[2*j]*R_SINGLE)
        width = float(pars[2*j+1]*t.ppf(.975, 14)*np.std(platform, ddof=1)/math.sqrt(15))
        nodes = np.unique(np.r_[0., UPPER, retailer])
        ref = _cdf(retailer, nodes[:-1], "right")
        amin = float(np.diff(nodes) @ (1-np.minimum(ref+er, 1)))
        amax = float(np.diff(nodes) @ (1-np.maximum(ref-er, 0)))
        mean = float(np.mean(platform))
        gp = max(amin-(mean+width), 0.)
        gm = max((mean-width)-amax, 0.)
        result.update(eps_r=er, width=width, gamma=.5*gp+gm,
                      rho_plus=.5, rho_minus=1., kappa=1.,
                      attainable_min=amin, attainable_max=amax,
                      mean_lower=mean-width, mean_upper=mean+width)
    elif method == "DRO_S":
        result.update(eps_r=float(pars[j]*R_SINGLE))
    return result


def _probability_lp(q, spec, objective_nodes=None):
    """Return an independent worst distribution; include both CDF jump sides."""
    mode, p, r = spec["mode"], spec["platform"], spec["retailer"]
    nodes = np.unique(np.r_[0., spec["upper"], p if mode in ("AD", "ONLINE") else [], r])
    m = len(nodes)
    relaxed = mode in ("AD", "AM")
    size = m+2 if relaxed else m
    losses = spec["h"]*np.maximum(q-nodes, 0)+spec["s"]*np.maximum(nodes-q, 0)
    objective = np.zeros(size)
    objective[:m] = -losses if objective_nodes is None else objective_nodes(nodes)
    refs = [(p, spec["eps_p"]), (r, spec["eps_r"])] if mode in ("AD", "ONLINE") else [(r, spec["eps_r"])]
    rows, rhs = [], []
    for source, (sample, radius) in enumerate(refs):
        for side in ("left", "right"):
            empirical = _cdf(sample, nodes, side)
            for k, x in enumerate(nodes):
                mask = nodes < x if side == "left" else nodes <= x
                for sign in (1., -1.):
                    row = np.zeros(size)
                    row[:m] = sign*mask
                    if mode == "AD":
                        row[m+source] = -1.
                    rows.append(row)
                    rhs.append(radius+sign*empirical[k])
    if mode == "AM":
        row = np.zeros(size)
        row[:m], row[m] = nodes, -1.
        rows.append(row)
        rhs.append(spec["mean_upper"])
        row = np.zeros(size)
        row[:m], row[m+1] = -nodes, -1.
        rows.append(row)
        rhs.append(-spec["mean_lower"])
    if relaxed:
        row = np.zeros(size)
        row[m:] = [3., 1.] if mode == "AD" else [.5, 1.]
        rows.append(row)
        rhs.append(spec["gamma"])
    norm = np.zeros((1, size))
    norm[0, :m] = 1.
    out = _lp(objective, rows, rhs, [(0., None)]*size, norm, [1.])
    return float(-out.fun), nodes, out.x[:m], out.x[m:]


def _cutting_planes(specs, capacity, coefficients=V):
    """Independent outer minimization, with original primal LP separation."""
    count = len(specs)
    objective = np.r_[np.zeros(count), np.ones(count)]
    rows = [np.r_[coefficients, np.zeros(count)]]
    rhs = [capacity]
    bounds = [(0., s["upper"]) for s in specs]+[(0., None)]*count

    def add_cut(j, q):
        value, nodes, probability, _ = _probability_lp(float(q), specs[j])
        gradients = np.where(q > nodes, specs[j]["h"],
                             np.where(q < nodes, -specs[j]["s"], 0.))
        gradient = float(probability @ gradients)
        row = np.zeros(2*count)
        row[j], row[count+j] = gradient, -1.
        rows.append(row)
        rhs.append(gradient*q-value)
        return value

    for j in range(count):
        add_cut(j, 0.)
        add_cut(j, specs[j]["upper"])
    incumbent, incumbent_q = float("inf"), None
    for iteration in range(1, 501):
        master = _lp(objective, rows, rhs, bounds)
        q = master.x[:count]
        candidate = sum(add_cut(j, q[j]) for j in range(count))
        if candidate < incumbent:
            incumbent, incumbent_q = candidate, q.copy()
        if incumbent-master.fun <= 2e-7:
            return dict(lower=float(master.fun), upper=float(incumbent),
                        q=incumbent_q.tolist(), iterations=iteration)
    raise RuntimeError("Independent cutting-plane limit (500) reached")

