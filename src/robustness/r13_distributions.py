"""Conditional and mixed demand laws for the approved Reviewer 1.3 design.

All parents are conditioned on [0, 200], never clipped.  The shape experiment
matches actual first and second moments and calibrates population KS distances.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import comb, exp, log, pi, sqrt
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, root
from scipy.special import ndtr, ndtri


UPPER = 200.0


def _output(value):
    return float(value) if np.ndim(value) == 0 else value


class Distribution:
    upper = UPPER
    breakpoints = (0.0, UPPER)

    @property
    def mean(self):
        return float(self.partial_moment(self.upper, 1))

    @property
    def sd(self):
        return sqrt(max(0.0, self.partial_moment(self.upper, 2) - self.mean**2))

    def cost(self, q, h, s):
        q = np.asarray(q, dtype=float)
        cdf, moment = self.cdf(q), self.partial_moment(q, 1)
        overage = q * cdf - moment
        shortage = self.mean - moment - q * (1.0 - cdf)
        return _output(h * overage + s * shortage)

    def sample(self, rng, n):
        return self.ppf(rng.random(n))

    def summary(self):
        m = self.mean
        v = self.sd**2
        m2, m3, m4 = [self.partial_moment(self.upper, k) for k in (2, 3, 4)]
        return dict(family=self.family, actual_mean=m, actual_sd=sqrt(v),
                    skewness=(m3 - 3*m*m2 + 2*m**3) / v**1.5,
                    excess_kurtosis=(m4 - 4*m*m3 + 6*m*m*m2 - 3*m**4) / v**2 - 3,
                    tail_gt_120=1.0-self.cdf(120.0),
                    q95=self.ppf(.95), q99=self.ppf(.99))


@dataclass(frozen=True)
class Law(Distribution):
    family: str
    parent_mean: float
    parent_sd: float
    upper: float = UPPER

    def __post_init__(self):
        if self.family not in ("normal", "lognormal"):
            raise ValueError("Unsupported parent family")
        if self.parent_sd <= 0 or self.upper <= 0:
            raise ValueError("Standard deviation and support must be positive")
        if self.family == "normal":
            loc, scale = self.parent_mean, self.parent_sd
            left = ndtr(-loc / scale)
        else:
            if self.parent_mean <= 0:
                raise ValueError("Lognormal mean must be positive")
            scale = sqrt(np.log1p((self.parent_sd/self.parent_mean)**2))
            loc = log(self.parent_mean) - .5*scale**2
            left = 0.0
        right = ndtr(((self.upper if self.family == "normal" else log(self.upper))-loc)/scale)
        object.__setattr__(self, "loc", loc)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "left", float(left))
        object.__setattr__(self, "normalizer", float(right-left))
        object.__setattr__(self, "breakpoints", (0.0, self.upper))

    def cdf(self, x):
        x = np.clip(np.asarray(x, dtype=float), 0.0, self.upper)
        if self.family == "normal":
            value = ndtr((x-self.loc)/self.scale)
        else:
            value = ndtr((np.log(np.maximum(x, np.finfo(float).tiny))-self.loc)/self.scale)
        return _output(np.clip((value-self.left)/self.normalizer, 0.0, 1.0))

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        safe_x = np.maximum(x, np.finfo(float).tiny)
        z = ((x if self.family == "normal" else np.log(safe_x))-self.loc)/self.scale
        density = np.exp(-.5*z*z)/(sqrt(2*pi)*self.scale*self.normalizer)
        if self.family == "lognormal":
            density = density/safe_x
        return _output(np.where((x >= 0) & (x <= self.upper), density, 0.0))

    def ppf(self, p):
        p = np.asarray(p, dtype=float)
        if np.any((p < 0) | (p > 1)):
            raise ValueError("Quantile probabilities must lie in [0,1]")
        z = ndtri(self.left+p*self.normalizer)
        value = self.loc+self.scale*z
        if self.family == "lognormal":
            value = np.exp(value)
        value = np.where(p == 0, 0.0, np.where(p == 1, self.upper, value))
        return _output(np.clip(value, 0.0, self.upper))

    def partial_moment(self, x, order=1):
        if order not in range(5):
            raise ValueError("Supported moment orders are 0 through 4")
        if order == 0:
            return self.cdf(x)
        x = np.clip(np.asarray(x, dtype=float), 0.0, self.upper)
        if self.family == "lognormal":
            z = ((np.log(np.maximum(x, np.finfo(float).tiny))-self.loc
                  - order*self.scale**2)/self.scale)
            value = exp(order*self.loc+.5*order**2*self.scale**2)*ndtr(z)
        else:
            a, b = -self.loc/self.scale, (x-self.loc)/self.scale
            phi_a, phi_b = exp(-.5*a*a)/sqrt(2*pi), np.exp(-.5*b*b)/sqrt(2*pi)
            standardized = [ndtr(b)-self.left, phi_a-phi_b]
            for k in range(2, order+1):
                standardized.append(a**(k-1)*phi_a-b**(k-1)*phi_b
                                    +(k-1)*standardized[k-2])
            value = sum(comb(order,k)*self.loc**(order-k)*self.scale**k*standardized[k]
                        for k in range(order+1))
        return _output(value/self.normalizer)

    def summary(self):
        return dict(super().summary(), parent_mean=self.parent_mean,
                    parent_sd=self.parent_sd, upper=self.upper)


@dataclass(frozen=True)
class UniformLaw(Distribution):
    lower: float = 140.0
    high: float = 160.0
    family: str = "uniform"

    @property
    def breakpoints(self):
        return (0.0, self.lower, self.high, self.upper)

    def cdf(self, x):
        return _output(np.clip((np.asarray(x)-self.lower)/(self.high-self.lower), 0.0, 1.0))

    def pdf(self, x):
        x = np.asarray(x)
        return _output(np.where((x >= self.lower) & (x <= self.high),
                                1.0/(self.high-self.lower), 0.0))

    def ppf(self, p):
        p = np.asarray(p)
        if np.any((p < 0) | (p > 1)):
            raise ValueError("Quantile probabilities must lie in [0,1]")
        return _output(self.lower+(self.high-self.lower)*p)

    def partial_moment(self, x, order=1):
        z = np.clip(np.asarray(x), self.lower, self.high)
        return _output((z**(order+1)-self.lower**(order+1))
                       /((order+1)*(self.high-self.lower)))


@dataclass(frozen=True)
class MixtureLaw(Distribution):
    laws: tuple
    weights: tuple
    family: str = "mixture"

    def __post_init__(self):
        if len(self.laws) != len(self.weights) or min(self.weights) < 0:
            raise ValueError("Invalid mixture")
        if abs(sum(self.weights)-1.0) > 1e-12:
            raise ValueError("Mixture weights must sum to one")

    @property
    def breakpoints(self):
        return tuple(sorted(set(x for law in self.laws for x in law.breakpoints)))

    def cdf(self, x):
        return _output(sum(w*law.cdf(x) for w,law in zip(self.weights,self.laws)))

    def pdf(self, x):
        return _output(sum(w*law.pdf(x) for w,law in zip(self.weights,self.laws)))

    def partial_moment(self, x, order=1):
        return _output(sum(w*law.partial_moment(x,order) for w,law in zip(self.weights,self.laws)))

    def ppf(self, p):
        p = np.asarray(p, dtype=float)
        if np.any((p < 0) | (p > 1)):
            raise ValueError("Quantile probabilities must lie in [0,1]")
        def single(v):
            if v == 0:
                return 0.0
            if v == 1:
                return self.upper
            return brentq(lambda x:self.cdf(x)-v, 0.0, self.upper, xtol=1e-12)
        return _output(np.array([single(float(v)) for v in p.ravel()]).reshape(p.shape))

    def sample(self, rng, n):
        component = np.searchsorted(np.cumsum(self.weights), rng.random(n), side="right")
        result = np.empty(n)
        for k,law in enumerate(self.laws):
            selected = component == k
            result[selected] = law.sample(rng, int(selected.sum()))
        return result


@lru_cache(maxsize=None)
def ks_distance(first, second):
    """CDF supremum over endpoints, density discontinuities and crossing roots."""
    if first == second:
        return 0.0
    breaks = sorted(set(first.breakpoints+second.breakpoints))
    candidates = list(breaks)
    for a,b in zip(breaks[:-1],breaks[1:]):
        # One-sided values avoid treating uniform-density jumps as smooth roots.
        grid = np.linspace(np.nextafter(a,b), np.nextafter(b,a),
                           max(101,int((b-a)*40)+1))
        derivative = first.pdf(grid)-second.pdf(grid)
        crossings = np.flatnonzero(np.signbit(derivative[:-1]) != np.signbit(derivative[1:]))
        for k in crossings:
            candidates.append(brentq(lambda x:first.pdf(x)-second.pdf(x),
                                      grid[k],grid[k+1],xtol=1e-12))
    return float(np.max(np.abs(first.cdf(candidates)-second.cdf(candidates))))


@lru_cache(maxsize=1)
def shape_laws():
    target = Law("normal",50.0,20.0)
    def log_law(x):
        loc,scale = x[0],exp(x[1])
        mean = exp(loc+.5*scale**2)
        sd = mean*sqrt(np.expm1(scale**2))
        return Law("lognormal",mean,sd)
    def residual(x, maker, mean, sd):
        law = maker(x)
        return [(law.mean-mean)/sd,(law.sd-sd)/sd]
    solution = root(residual,[3.848780742968318,log(.3753970367821288)],
                    args=(log_law,target.mean,target.sd),tol=1e-11)
    if np.max(np.abs(solution.fun)) > 1e-10:
        raise RuntimeError("Lognormal moment matching failed")
    skew = log_law(solution.x)
    high = UniformLaw()
    weight = .02
    bulk_mean = (target.mean-weight*high.mean)/(1-weight)
    bulk_second = (target.partial_moment(UPPER,2)-weight*high.partial_moment(UPPER,2))/(1-weight)
    bulk_sd = sqrt(bulk_second-bulk_mean**2)
    normal_law = lambda x:Law("normal",float(x[0]),exp(x[1]))
    solution = root(residual,[48.309950996160914,log(13.528571892467284)],
                    args=(normal_law,bulk_mean,bulk_sd),tol=1e-11)
    if np.max(np.abs(solution.fun)) > 1e-10:
        raise RuntimeError("Tail bulk moment matching failed")
    tail = MixtureLaw((normal_law(solution.x),high),(.98,.02),"tail_mixture")
    return target,skew,tail


@lru_cache(maxsize=1)
def design_cells():
    cells = []
    coefficients = {"A":(.25,1.0,.2,.5),"B":(1.0,.25,.5,.2),
                    "C":(.625,.625,.35,.35),"D":(.625,.625,.35,.35)}
    for family in ("normal","lognormal"):
        target = Law(family,50.0,20.0)
        cells.append(dict(cell_id=f"I_{family}_baseline",experiment="I",family=family,
                          shape="none",scenario="baseline",intensity=0.0,
                          direction_p=0,direction_r=0,n=200,target=target,
                          platform=target,retailer=target,mixture_eta_p=None,mixture_eta_r=None))
        for theta in (.15,.30,.45):
            for scenario,(ap,ar,bp,br) in coefficients.items():
                for dp in (-1,1):
                    dr = -dp if scenario == "D" else dp
                    platform = Law(family,50*(1-ap*dp*theta),20*(1+bp*theta))
                    retailer = Law(family,50*(1-ar*dr*theta),20*(1+br*theta))
                    tag = f"dp{'m' if dp < 0 else 'p'}_dr{'m' if dr < 0 else 'p'}"
                    cells.append(dict(cell_id=f"I_{family}_{scenario}_t{round(theta*100):02d}_{tag}",
                                      experiment="I",family=family,shape="none",scenario=scenario,
                                      intensity=theta,direction_p=dp,direction_r=dr,n=100,
                                      target=target,platform=platform,retailer=retailer,
                                      mixture_eta_p=None,mixture_eta_r=None))
    target,skew,tail = shape_laws()
    for shape,extreme in (("skew",skew),("tail",tail)):
        base_distance = ks_distance(extreme,target)
        for beta in (.02,.05):
            for scenario in ("Pbetter","Rbetter"):
                ep,er = ((beta/4/base_distance,beta/base_distance) if scenario == "Pbetter"
                         else (beta/base_distance,beta/4/base_distance))
                if not (0 <= ep <= 1 and 0 <= er <= 1):
                    raise ValueError("Requested shape distance exceeds available distance")
                platform = MixtureLaw((target,extreme),(1-ep,ep),f"{shape}_source")
                retailer = MixtureLaw((target,extreme),(1-er,er),f"{shape}_source")
                cells.append(dict(cell_id=f"II_{shape}_b{round(beta*100):02d}_{scenario}",
                                  experiment="II",family="normal",shape=shape,scenario=scenario,
                                  intensity=beta,direction_p=0,direction_r=0,n=200,
                                  target=target,platform=platform,retailer=retailer,
                                  mixture_eta_p=ep,mixture_eta_r=er))
    return cells


def diagnostics(cells):
    rows = []
    summaries = {}
    for cell in cells:
        row = {key:value for key,value in cell.items() if key not in ("target","platform","retailer")}
        for label in ("target","platform","retailer"):
            law = cell[label]
            if law not in summaries:
                summaries[law] = law.summary()
            row.update({f"{label}_{key}":value for key,value in summaries[law].items()})
        row.update(ks_p_target=ks_distance(cell["platform"],cell["target"]),
                   ks_r_target=ks_distance(cell["retailer"],cell["target"]),
                   ks_p_r=ks_distance(cell["platform"],cell["retailer"]))
        rows.append(row)
    return rows


def curve_rows(cells=None):
    """Saved plotting data: target, shape endpoints, and beta=.05 sources."""
    target,skew,tail = shape_laws()
    curves = [("none","target",0.0,target),
              ("skew","G_skew",ks_distance(skew,target),skew),
              ("tail","G_tail",ks_distance(tail,target),tail)]
    for cell in (design_cells() if cells is None else cells):
        if cell["experiment"] == "II" and cell["intensity"] == .05 and cell["scenario"] == "Pbetter":
            curves.extend((cell["shape"],f"Q_{cell['shape']}_ks{distance:.4f}",distance,cell[source])
                          for source,distance in (("platform",.0125),("retailer",.05)))
    x = np.linspace(0.0,UPPER,2001)
    rows = []
    for shape,name,intensity,law in curves:
        cdf = law.cdf(x)
        rows.extend(dict(shape=shape,distribution=name,intensity=intensity,
                         x=float(xx),cdf=float(ff),survival=float(1.0-ff))
                    for xx,ff in zip(x,cdf))
    return rows


def verify_distributions(cells, expected_counts=(5200, 1600)):
    checks = []
    def check(name, actual, expected, tolerance):
        error = abs(float(actual)-float(expected))
        checks.append(dict(check=name,actual=float(actual),expected=float(expected),
                           tolerance=tolerance,error=error,passed=bool(error <= tolerance)))
    def integrate(law, function):
        return sum(quad(lambda x:function(x)*law.pdf(x),a,b,
                        epsabs=1e-9,epsrel=2e-11,limit=150)[0]
                   for a,b in zip(law.breakpoints[:-1],law.breakpoints[1:]))
    target,skew,tail = shape_laws()
    laws = list(dict.fromkeys([cell[label] for cell in cells
                              for label in ("target","platform","retailer")]+[skew,tail]))
    for index,law in enumerate(laws):
        check(f"law_{index}:normalization",integrate(law,lambda x:1.0),1.0,1e-9)
        for order in (1,2,3,4):
            moment = law.partial_moment(UPPER,order)
            check(f"law_{index}:moment_{order}",moment,
                  integrate(law,lambda x:x**order),1e-8*max(1.0,abs(moment)))
        for q in (10.0,50.0,120.0):
            for h,s in ((1.6,2.4),(.4,3.6)):
                points = sorted(set(law.breakpoints+(q,)))
                actual = sum(quad(lambda x:(h*max(q-x,0)+s*max(x-q,0))*law.pdf(x),a,b,
                                  epsabs=1e-9,epsrel=2e-11)[0]
                             for a,b in zip(points[:-1],points[1:]))
                check(f"law_{index}:cost_q{q}_s{s}",law.cost(q,h,s),actual,1e-7)
        p = np.array([.001,.05,.25,.5,.75,.95,.999])
        check(f"law_{index}:cdf_ppf",np.max(np.abs(law.cdf(law.ppf(p))-p)),0.0,2e-11)
    for label,law in (("skew",skew),("tail",tail)):
        check(f"{label}:mean_matching",law.mean,target.mean,1e-9)
        check(f"{label}:sd_matching",law.sd,target.sd,1e-9)
    grid = np.linspace(0,UPPER,200001)
    seen_pairs = set()
    for cell in cells:
        p,r,t = cell["platform"],cell["retailer"],cell["target"]
        for label,first,second in (("p_target",p,t),("r_target",r,t),("p_r",p,r)):
            if (first,second) not in seen_pairs:
                seen_pairs.add((first,second))
                grid_distance = np.max(np.abs(first.cdf(grid)-second.cdf(grid)))
                check(f"{cell['cell_id']}:{label}_grid",ks_distance(first,second),grid_distance,2e-8)
        if cell["experiment"] == "II":
            expected_p,expected_r = ((cell["intensity"]/4,cell["intensity"])
                                     if cell["scenario"] == "Pbetter"
                                     else (cell["intensity"],cell["intensity"]/4))
            check(cell["cell_id"]+":ks_p",ks_distance(p,t),expected_p,1e-11)
            check(cell["cell_id"]+":ks_r",ks_distance(r,t),expected_r,1e-11)
            for label,law in (("p",p),("r",r)):
                check(cell["cell_id"]+f":{label}_mean",law.mean,t.mean,1e-9)
                check(cell["cell_id"]+f":{label}_sd",law.sd,t.sd,1e-9)
    check("experiment_I_count",sum(c["n"] for c in cells if c["experiment"] == "I"),expected_counts[0],0)
    check("experiment_II_count",sum(c["n"] for c in cells if c["experiment"] == "II"),expected_counts[1],0)
    check("unique_cell_ids",len(set(c["cell_id"] for c in cells)),len(cells),0)
    return dict(passed=all(x["passed"] for x in checks),check_count=len(checks),checks=checks,
                target_summary=target.summary(),skew_summary=skew.summary(),tail_summary=tail.summary(),
                ks_skew_target=ks_distance(skew,target),ks_tail_target=ks_distance(tail,target),
                tail_bulk_parameters=tail.laws[0].summary())


