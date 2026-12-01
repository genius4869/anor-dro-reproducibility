"""Exact conditional laws and bias calculations extracted without mathematical changes."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import norm
H, S = 1.6, 2.4

@dataclass
class Law:
    family: str
    parent_mean: float
    parent_sd: float
    lower: float = 0.
    upper: float = 200.

    def __post_init__(self):
        if self.family == "normal":
            self.mu, self.sd = self.parent_mean, self.parent_sd
            self.a, self.b = self.lower, self.upper
        else:
            self.sd = math.sqrt(math.log1p((self.parent_sd / self.parent_mean) ** 2))
            self.mu = math.log(self.parent_mean) - self.sd ** 2 / 2
            self.a = -np.inf if self.lower <= 0 else math.log(self.lower)
            self.b = math.log(self.upper)
        self.pa = ndtr((self.a - self.mu) / self.sd)
        self.pb = ndtr((self.b - self.mu) / self.sd)
        self.z = self.pb - self.pa
        self.mean = float(self.partial_moment(self.upper))

    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        z = x if self.family == "normal" else np.log(np.maximum(x, 1e-300))
        f = (ndtr((z - self.mu) / self.sd) - self.pa) / self.z
        return np.where(x <= self.lower, 0., np.where(x >= self.upper, 1., f))

    def ppf(self, p):
        z = self.mu + self.sd * ndtri(self.pa + np.asarray(p) * self.z)
        return z if self.family == "normal" else np.exp(z)

    def partial_moment(self, x):
        x = min(max(float(x), self.lower), self.upper)
        z = x if self.family == "normal" else (math.log(x) if x > 0 else -np.inf)
        a, b = (self.a - self.mu) / self.sd, (z - self.mu) / self.sd
        if self.family == "normal":
            return (self.mu * (ndtr(b) - ndtr(a)) +
                    self.sd * (norm.pdf(a) - norm.pdf(b))) / self.z
        return math.exp(self.mu + self.sd ** 2 / 2) * (
            ndtr(b - self.sd) - ndtr(a - self.sd)) / self.z

    def cost(self, q):
        f, m = float(self.cdf(q)), self.partial_moment(q)
        return H * (q * f - m) + S * (self.mean - m - q * (1 - f))

    def pdf(self, x):
        if x <= self.lower or x >= self.upper:
            return 0.
        z = x if self.family == "normal" else math.log(x)
        density = norm.pdf((z - self.mu) / self.sd) / self.sd / self.z
        return density if self.family == "normal" else density / x

def source_law(family, theta, direction, source):
    fraction, sd_factor = (.25, .2) if source == "platform" else (1., .5)
    return Law(family, 50 * (1 - fraction * direction * theta),
               20 * (1 + sd_factor * theta))

def discrepancy(p, q):
    if (p.mu, p.sd, p.lower, p.upper) == (q.mu, q.sd, q.lower, q.upper):
        return 0., 0., 0., 0.
    coefficients = np.trim_zeros(np.array([
        .5 / p.sd ** 2 - .5 / q.sd ** 2,
        q.mu / q.sd ** 2 - p.mu / p.sd ** 2,
        p.mu ** 2 / (2 * p.sd ** 2) - q.mu ** 2 / (2 * q.sd ** 2)
        + math.log(p.sd / q.sd) + math.log(p.z / q.z)]), "f")
    candidates = [0., 200.]
    for root in np.roots(coefficients):
        if abs(root.imag) < 1e-10:
            x = float(root.real) if p.family == "normal" else math.exp(float(root.real))
            if 0 < x < 200:
                candidates.append(x)
    beta = max(abs(float(p.cdf(x) - q.cdf(x))) for x in candidates)
    bmean = abs(p.mean - q.mean)
    # All stationary points have been checked. Upward rounding leaves a margin
    # much larger than floating-point CDF/closed-form moment error.
    upper = math.ceil((beta + 1e-12) * 10000) / 10000
    mean_upper = math.ceil((bmean + 1e-10) * 10000) / 10000
    dense = np.linspace(0, 200, 20001)
    assert np.max(np.abs(p.cdf(dense) - q.cdf(dense))) <= upper
    return beta, upper, bmean, mean_upper

def ks(p, r):
    nodes = np.unique(np.r_[p, r])
    return float(np.max(np.abs(np.searchsorted(np.sort(p), nodes, side="right") / len(p)
                              - np.searchsorted(np.sort(r), nodes, side="right") / len(r))))
