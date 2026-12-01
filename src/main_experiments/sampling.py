"""Original sampling algorithms; integer seeds are saved with every condition."""
import math, hashlib
import numpy as np
def stable_seed(base_seed, *parts):
    text = "|".join(str(part) for part in parts)
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(base_seed + int(digest[:8], 16) % 1_000_000_000)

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

def source_parameters(mean, std, source, conflict_level, direction):
    if source == "platform":
        mean_shift = 0.35 * conflict_level * direction
        std_shift = 0.15 * conflict_level
    else:
        mean_shift = -0.35 * conflict_level * direction
        std_shift = 0.25 * conflict_level
    adjusted_mean = max(mean * (1.0 + mean_shift), 1e-6)
    adjusted_std = max(std * (1.0 + std_shift), 1e-6)
    return adjusted_mean, adjusted_std

def source_sample(
    rng,
    size,
    distribution,
    mean,
    std,
    x_hat,
    source,
    profile,
    conflict_level,
    direction,
    platform_mean_width=None,
    platform_std_width=None,
    retailer_mean_width=None,
    retailer_std_width=None,
):
    if profile == "baseline":
        return base_sample(rng, size, distribution, mean, std, x_hat)

    if profile in {"paper_perturbed", "paper_main", "quality_grid"}:
        level = conflict_level if conflict_level > 0 else 1.0
        if profile == "paper_main" and distribution == "uniform":
            return base_sample(rng, size, distribution, mean, std, x_hat)
        if source == "platform":
            mean_width = (
                float(platform_mean_width)
                if platform_mean_width is not None
                else 0.10 * level
            )
            std_width = (
                float(platform_std_width)
                if platform_std_width is not None
                else 0.20 * level
            )
        elif profile == "paper_main":
            mean_width = (
                float(retailer_mean_width)
                if retailer_mean_width is not None
                else 0.20 * level
            )
            std_width = (
                float(retailer_std_width)
                if retailer_std_width is not None
                else 0.50 * level
            )
        elif profile == "quality_grid":
            mean_width = (
                float(retailer_mean_width)
                if retailer_mean_width is not None
                else 0.20 * level
            )
            std_width = (
                float(retailer_std_width)
                if retailer_std_width is not None
                else 0.50 * level
            )
        else:
            mean_width = 0.35 * level
            std_width = 0.50 * level
        mean_shock = rng.uniform(-1.0, 1.0)
        std_shock = rng.uniform(-1.0, 1.0)
        adjusted_mean = max(mean * (1.0 + mean_width * mean_shock), 1e-6)
        adjusted_std = max(std * (1.0 + std_width * std_shock), 1e-6)
        if distribution in {"normal", "lognormal"}:
            return base_sample(rng, size, distribution, adjusted_mean, adjusted_std, x_hat)
        adjusted_x_hat = max(x_hat * (adjusted_mean / mean), 1e-6)
        return rng.uniform(0.0, adjusted_x_hat, size=size)

    if conflict_level <= 0:
        return base_sample(rng, size, distribution, mean, std, x_hat)

    adjusted_mean, adjusted_std = source_parameters(mean, std, source, conflict_level, direction)
    if distribution in {"normal", "lognormal"}:
        return base_sample(rng, size, distribution, adjusted_mean, adjusted_std, x_hat)

    raw = base_sample(rng, size, distribution, mean, std, x_hat)
    if source == "platform":
        shifted = raw * (1.0 + 0.50 * conflict_level * direction)
    else:
        shifted = raw * (1.0 - 0.50 * conflict_level * direction)
    return np.clip(shifted, 0.0, x_hat)

def generate_from_seed(c, seed, count):
    rng=np.random.default_rng(int(seed)); pp=[]; rr=[]
    for _ in range(int(count)):
        for source, out, n in [('platform',pp,c['n_platform']),('retailer',rr,c['n_retailer'])]:
            if c.get('profile')=='quality':
                sample=source_sample(rng,n,c['distribution'],50.,c['std'],200.,source,
                    'quality_grid',1.,1.,c['platform_noise'],2*c['platform_noise'],
                    c['retailer_noise'],2.5*c['retailer_noise'])
            else:
                theta=c['shift_level']; direction=c['direction']
                mean=50.*(1-direction*theta*(.25 if source=='platform' else 1.))
                std=c['std']*(1+theta*(.2 if source=='platform' else .5))
                sample=base_sample(rng,n,c['distribution'],max(mean,1e-6),max(std,1e-6),200.)
            out.append(sample)
    return np.asarray(pp),np.asarray(rr)
