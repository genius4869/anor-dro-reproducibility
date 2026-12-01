"""Calibrated two-product empirical model: exact piecewise-linear solver."""
import numpy as np
import r12_core as core
CAPACITIES=(100.,160.,500.)

def sample_cost(nodes, sample, h, s):
    delta = np.asarray(nodes)[:, None] - np.asarray(sample)[None, :]
    return np.mean(h * np.maximum(delta, 0) + s * np.maximum(-delta, 0), axis=1)


class InstanceProblem:
    """Exact piecewise-linear reduction of the shared-capacity two-product LP.

    For fixed q1, q2 is its lower empirical quantile capped by remaining
    resource. Its value function has breakpoints at product-1 samples and
    capacity-transformed product-2 samples. Linear interpolation of the first
    sublevel crossing implements the original lexicographic objective tolerance.
    """
    def __init__(self, instance):
        self.instance = instance
        self.nodes, self.cp, self.cr = [], [], []
        for j, product in enumerate(core.PRODUCTS):
            nodes = np.unique(np.r_[0., instance['platform'][j], instance['retailer'][j], 200.])
            self.nodes.append(nodes)
            self.cp.append(sample_cost(nodes, instance['platform'][j], product['h'], product['s']))
            self.cr.append(sample_cost(nodes, instance['retailer'][j], product['h'], product['s']))
        self.cap_data = {}
        for cap in CAPACITIES:
            nodes = np.unique(np.r_[0., min(200., cap), self.nodes[0], cap - 1.5*self.nodes[1]])
            nodes = nodes[(nodes >= 0.) & (nodes <= min(200., cap))]
            q2cap = np.minimum(200., (cap - nodes) / 1.5)
            self.cap_data[cap] = (nodes, q2cap,
                np.interp(nodes, self.nodes[0], self.cp[0]),
                np.interp(nodes, self.nodes[0], self.cr[0]),
                np.interp(q2cap, self.nodes[1], self.cp[1]),
                np.interp(q2cap, self.nodes[1], self.cr[1]))

    def solve(self, weights, capacity):
        weights = np.atleast_2d(weights)
        w1, w2 = weights[:, 0], weights[:, 1]
        f2 = w2[:, None]*self.cp[1] + (1.-w2[:, None])*self.cr[1]
        i2 = np.argmin(f2, axis=1)
        f2min = f2[np.arange(len(weights)), i2]
        q2star = self.nodes[1][i2]
        x, q2cap, c1p, c1r, c2p, c2r = self.cap_data[float(capacity)]
        g = w1[:, None]*c1p + (1.-w1[:, None])*c1r
        g += np.where(q2star[:, None] <= q2cap,
                      f2min[:, None], w2[:, None]*c2p + (1.-w2[:, None])*c2r)
        optimum = np.min(g, axis=1)
        threshold = optimum + 1e-8 + 1e-10*np.abs(optimum)
        right = np.argmax(g <= threshold[:, None], axis=1)
        left = np.maximum(right-1, 0)
        gl, gr = g[np.arange(len(weights)), left], g[np.arange(len(weights)), right]
        fraction = np.divide(gl-threshold, gl-gr, out=np.zeros(len(weights)), where=left != right)
        q1 = x[left] + np.clip(fraction, 0., 1.)*(x[right]-x[left])
        f1 = w1*np.interp(q1, self.nodes[0], self.cp[0]) + (1.-w1)*np.interp(q1, self.nodes[0], self.cr[0])
        threshold2 = np.maximum(threshold-f1, f2min)
        right2 = np.argmax(f2 <= threshold2[:, None] + 1e-11, axis=1)
        left2 = np.maximum(right2-1, 0)
        fl, fr = f2[np.arange(len(weights)), left2], f2[np.arange(len(weights)), right2]
        fraction2 = np.divide(fl-threshold2, fl-fr, out=np.zeros(len(weights)), where=left2 != right2)
        q2 = self.nodes[1][left2] + np.clip(fraction2, 0., 1.)*(self.nodes[1][right2]-self.nodes[1][left2])
        # Roundoff at the resource boundary can be a few ulps after interpolation.
        assert np.max(q1+1.5*q2-capacity) < 1e-7
        q2 = np.minimum(q2, (capacity-q1)/1.5)
        chosen = f1 + w2*np.interp(q2, self.nodes[1], self.cp[1]) + (1.-w2)*np.interp(q2, self.nodes[1], self.cr[1])
        assert np.max(chosen-threshold) < 1e-7
        return q1, q2, optimum, chosen


def costs(q1, q2):
    laws = core.target_laws()
    return laws[0].cost(q1, 1.6, 2.4) + laws[1].cost(q2, 2., 6.)


def lp_solve(instance, weights, capacity):
    blocks = []
    for j, (product, weight) in enumerate(zip(core.PRODUCTS, weights)):
        block = core.product_problem('SAA_D', instance['platform'][j], instance['retailer'][j], product, [])['problem']
        c, a, b, bounds = block
        c = c.copy()
        c[1:16], c[16:] = weight/15., (1.-weight)/10.
        blocks.append((c, a, b, bounds))
    return core.solve_blocks_scipy(blocks, (1., 1.5), capacity)


def bootstrap(diffs, labels, seed):
    rng = np.random.default_rng(seed)
    draws = np.zeros((10000, diffs.shape[1]))
    for label in np.unique(labels):
        block = diffs[labels == label]
        for start in range(0, 10000, 500):
            idx = rng.integers(0, len(block), size=(min(500,10000-start),len(block)))
            draws[start:start+len(idx)] += block[idx].sum(axis=1)/len(diffs)
    return np.quantile(draws, [.025,.975], axis=0)

