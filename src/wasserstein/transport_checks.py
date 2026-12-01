import numpy as np
from scipy.optimize import linprog
OPTIONS={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9}
def single_transport_primal(case, y, radius):
    x = case["retailer"]
    grid = np.unique(np.r_[0., x, case["upper"]])
    count = len(grid)
    costs = np.tile(-np.maximum(case["h"]*(y-grid), case["s"]*(grid-y)), len(x))
    equality = np.kron(np.eye(len(x)), np.ones((1, count)))
    distance = np.abs(x[:, None]-grid).reshape(1, -1)
    result = linprog(costs, A_eq=equality, b_eq=np.full(len(x), 1/len(x)),
                     A_ub=distance, b_ub=[radius], bounds=(0, None), method="highs",
                     options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    if not result.success:
        raise RuntimeError(result.message)
    return float(-result.fun)

def loss(y, z, h, s):
    return np.maximum(h * (y - z), s * (z - y))


def common_target_primal(case, y, extra_grid=()):
    """Independent transport LP using two couplings with equal target marginals."""
    xp, xr = np.array(case["xp"]), np.array(case["xr"])
    n, m = len(xp), len(xr)
    grid = np.unique(np.r_[0, case["U"], xp, xr, extra_grid])
    k = len(grid)
    repaired = "gamma" in case
    nr = n*k
    nv = (n+m)*k + 2*int(repaired)
    c = np.zeros(nv)
    c[:nr] = np.tile(-loss(y, grid, case["h"], case["s"]), n)
    eq, rhs = [], []
    for i in range(n):
        row = np.zeros(nv)
        row[i*k:(i+1)*k] = 1
        eq.append(row)
        rhs.append(1/n)
    for j in range(m):
        row = np.zeros(nv)
        row[nr+j*k:nr+(j+1)*k] = 1
        eq.append(row)
        rhs.append(1/m)
    for t in range(k):
        row = np.zeros(nv)
        row[t:nr:k], row[nr+t:(n+m)*k:k] = 1, -1
        eq.append(row)
        rhs.append(0)
    ub = np.zeros((3 if repaired else 2, nv))
    ub[0, :nr] = np.abs(xp[:, None] - grid).ravel()
    ub[1, nr:(n+m)*k] = np.abs(xr[:, None] - grid).ravel()
    ub_rhs = list(case["eps"])
    if repaired:
        ub[0, -2], ub[1, -1] = -1, -1
        ub[2, -2:] = case["rho"]
        ub_rhs.append(case["gamma"])
    result = linprog(c, A_ub=ub, b_ub=ub_rhs,
                     A_eq=eq, b_eq=rhs, bounds=(0, None),
                     method="highs", options=OPTIONS)
    return result

