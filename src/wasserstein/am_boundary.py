import numpy as np
from scipy.optimize import linprog
import supplement_exact_solvers as exact
def boundary_lp(data, h, s):
    """CDF extremum is the unique law at the attainable mean endpoint."""
    meta = data['metadata']
    assert meta['kappa'] == 1.
    assert meta['gamma_min'] > 0.
    assert abs(meta['gamma']-meta['gamma_min']) < 1e-12
    plus, minus = meta['gap_plus'], meta['gap_minus']
    assert (plus > 0) != (minus > 0)
    nodes = data['nodes']
    cdf = data['cdfs'][0]
    eps = data['epsilons'][0]
    if plus > 0:
        cumulative = np.minimum(cdf+eps, 1.)
        endpoint = meta['attainable_min']
        contact = meta['widened_mean_upper']
    else:
        cumulative = np.maximum(cdf-eps, 0.)
        endpoint = meta['attainable_max']
        contact = meta['widened_mean_lower']
    cumulative[-1] = 1.
    probabilities = np.diff(np.r_[0., cumulative])
    assert probabilities.min() >= -1e-14
    assert abs(probabilities.sum()-1) < 1e-12
    mean = float(probabilities@nodes)
    assert abs(mean-endpoint) < 1e-10 and abs(endpoint-contact) < 1e-10
    # Standard finite-distribution newsvendor epigraph; no repair or support change.
    m = len(nodes)
    objective = np.r_[0., probabilities]
    a = []; b = []
    for j, node in enumerate(nodes):
        row = np.zeros(m+1); row[0] = h; row[1+j] = -1.
        a.append(row); b.append(h*node)
        row = np.zeros(m+1); row[0] = -s; row[1+j] = -1.
        a.append(row); b.append(-s*node)
    bounds = [(0., meta['upper'])]+[(0., None)]*m
    primary = linprog(objective, A_ub=np.array(a), b_ub=np.array(b), bounds=bounds,
                      method='highs', options=exact.HIGHS_OPTIONS)
    assert primary.success, primary.message
    optimum = float(primary.fun)
    tolerance = exact.TIE_ABS_TOL+exact.TIE_REL_TOL*abs(optimum)
    q_objective = np.zeros(m+1); q_objective[0] = 1.
    secondary = linprog(q_objective, A_ub=np.vstack([a, objective]), b_ub=np.r_[b, optimum+tolerance],
                        bounds=bounds, method='highs', options=exact.HIGHS_OPTIONS)
    assert secondary.success, secondary.message
    solution = dict(meta, q=float(secondary.x[0]), robust_cost=optimum,
                    selected_robust_cost=float(objective@secondary.x), tie_tolerance=tolerance,
                    status='optimal', numerical_method='unique_boundary_distribution_epigraph')
    proof = dict(nodes=nodes.tolist(), probabilities=probabilities.tolist(),
                 distribution_mean=mean, attainable_endpoint=endpoint, interval_contact=contact,
                 gamma=meta['gamma'], original_primary_q=float(primary.x[0]),
                 q_lower_bound=0., q_upper_bound=meta['upper'])
    return solution, proof

