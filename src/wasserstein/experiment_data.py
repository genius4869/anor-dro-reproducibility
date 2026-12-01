"""Saved observations and target costs for the current Wasserstein comparison."""
from pathlib import Path
import json,math
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm,lognorm
PACKAGE=Path(__file__).resolve().parents[2]/'experiments/02_wasserstein'
DATA=PACKAGE/'data'
STAGES=('validation','confirmation','test')
def expected_cost(y, distribution, h, s, mean=50.0, std=20.0, x_hat=200.0):
    """Closed-form target expected cost, for a scalar or NumPy array of orders."""
    orders = np.asarray(y, dtype=float)
    if distribution == "normal":
        a, z = -mean/std, (orders-mean)/std
        mass=norm.sf(a)
        excess=((orders-mean)*(norm.cdf(z)-norm.cdf(a))+std*(norm.pdf(z)-norm.pdf(a)))/mass
        shortage=((mean-orders)*norm.sf(z)+std*norm.pdf(z))/mass
    elif distribution == "lognormal":
        sigma2 = np.log1p((std / mean) ** 2)
        sigma = np.sqrt(sigma2)
        mu = np.log(mean) - 0.5 * sigma2
        log_order = np.log(np.maximum(orders, np.finfo(float).tiny))
        excess = np.where(
            orders > 0,
            orders * ndtr((log_order - mu) / sigma)
            - mean * ndtr((log_order - mu - sigma2) / sigma),
            0.0,
        )
        shortage = mean - orders + excess
    elif distribution == "uniform":
        excess = np.where(
            orders <= 0, 0.0,
            np.where(orders >= x_hat, orders - x_hat / 2.0,
                     orders * orders / (2.0 * x_hat)),
        )
        shortage = np.where(
            orders >= x_hat, 0.0,
            np.where(orders <= 0, x_hat / 2.0 - orders,
                     (x_hat - orders) ** 2 / (2.0 * x_hat)),
        )
    else:
        raise ValueError(f"Unknown demand distribution: {distribution}")
    result = h * excess + s * shortage
    return float(result) if result.ndim == 0 else result


def _true_order(distribution, alpha):
    if distribution == "uniform":
        return 200.0 * alpha
    if distribution == "normal":
        return float(norm.ppf(norm.cdf(-2.5)+alpha*norm.sf(-2.5), loc=50.0, scale=20.0))
    sigma2 = np.log1p((20.0 / 50.0) ** 2)
    return float(lognorm.ppf(alpha, s=np.sqrt(sigma2),
                            scale=np.exp(np.log(50.0) - sigma2 / 2.0)))


def _load():
    metadata = json.loads((DATA / "data_metadata.json").read_text(encoding="utf-8"))
    stages = {}
    for stage in STAGES:
        with np.load(DATA / f"data_{stage}.npz", allow_pickle=False) as samples:
            platform = samples["platform"]
            retailer = samples["retailer"]
            stages[stage] = [
                {**record, "platform": platform[i].copy(),
                 "retailer": retailer[i].copy()}
                for i, record in enumerate(metadata["stages"][stage])
            ]
    return stages


def load_or_prepare():
    return _load()
def positive_normal(rng, size, mean, std):
    values = []
    scale = max(float(std), 1e-8)
    while len(values) < size:
        needed = size - len(values)
        draw = rng.normal(loc=mean, scale=scale, size=max(needed * 2, 16))
        values.extend(draw[draw >= 0.0].tolist())
    return np.asarray(values[:size], dtype=float)


def lognormal_parameters(mean, std):
    variance_ratio = (std / mean) ** 2
    sigma2 = math.log(1.0 + variance_ratio)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - sigma2 / 2.0
    return mu, sigma


def base_sample(rng, size, distribution, mean, std, x_hat):
    if distribution == "normal":
        return positive_normal(rng, size, mean, std)
    if distribution == "uniform":
        return rng.uniform(0.0, x_hat, size=size)
    if distribution == "lognormal":
        mu, sigma = lognormal_parameters(mean, std)
        return rng.lognormal(mean=mu, sigma=sigma, size=size)
    raise ValueError(f"Unsupported distribution: {distribution}")


def reconstruct(stage):
    """Rebuild every saved observation from the recorded generator seed."""
    meta=json.loads((DATA/'data_metadata.json').read_text('utf8'))
    rebuilt={}
    for seed_record in meta['seed_records'][stage]:
        condition=seed_record['condition_id']
        cases=[c for c in meta['stages'][stage] if c['condition_id']==condition]
        first=cases[0]; theta=first['theta']; direction=first['direction']; family=first['distribution']
        rng=np.random.default_rng(seed_record['generator_seed'])
        for case in cases:
            platform=base_sample(rng,15,family,max(50*(1-direction*.25*theta),1e-6),max(20*(1+.2*theta),1e-6),200.)
            retailer=base_sample(rng,10,family,max(50*(1-direction*theta),1e-6),max(20*(1+.5*theta),1e-6),200.)
            rebuilt[case['instance_id']]=(platform,retailer)
    return rebuilt
