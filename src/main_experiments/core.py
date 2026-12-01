"""Exact solvers and lower-truncated target evaluation used in the paper."""
import warnings
import numpy as np
from scipy.stats import norm, t
from scipy.optimize import linprog
from . import exact_solvers as exact
exact.HIGHS_OPTIONS['threads']=1
warnings.filterwarnings('ignore',message='Unrecognized options detected:.*threads.*')
def target_cost(q,family,mean,std,h,s,x_hat=200.):
    q=np.asarray(q,dtype=float)
    if family=='normal':
        z=(q-mean)/std; p0=norm.cdf(-mean/std);mass=norm.cdf(mean/std)
        p=(norm.cdf(z)-p0)/mass
        partial=(mean*(norm.cdf(z)-p0)+std*(norm.pdf(mean/std)-norm.pdf(z)))/mass
        average=mean+std*norm.pdf(mean/std)/mass
    elif family=='lognormal':
        sig2=np.log1p((std/mean)**2);sig=np.sqrt(sig2)
        z=(np.log(np.maximum(q,1e-300))-(np.log(mean)-sig2/2))/sig
        p=norm.cdf(z);partial=mean*norm.cdf(z-sig);average=mean
    elif family=='uniform':
        v=np.clip(q,0,x_hat);p=v/x_hat;partial=v*v/(2*x_hat);average=x_hat/2
    else:
        raise ValueError(family)
    return h*(q*p-partial)+s*(average-partial-q*(1-p))

def target_oracle(family,mean,std,h,s,x_hat=200.):
    a=s/(h+s)
    if family=='normal':
        q=mean+std*norm.ppf(norm.cdf(-mean/std)+a*norm.cdf(mean/std))
    elif family=='lognormal':
        sig2=np.log1p((std/mean)**2)
        q=np.exp(np.log(mean)-sig2/2+np.sqrt(sig2)*norm.ppf(a))
    elif family=='uniform':
        q=a*x_hat
    else:
        raise ValueError(family)
    return float(q),float(target_cost(q,family,mean,std,h,s,x_hat))

def solve_exact_model(model,platform,retailer,upper,h,s,params,confidence=.95,
                      total_delta=.05,am_delta=.05,single_delta=.05):
    p=np.asarray(platform,dtype=float);r=np.asarray(retailer,dtype=float)
    radius=lambda n,d:np.sqrt(np.log((n+1)/d)/(2*n))
    if model=='DRO_AD':
        ep=params['platform_radius_scale']*radius(len(p),total_delta/2)
        er=params['retailer_radius_scale']*radius(len(r),total_delta/2)
        return exact.solve_ad(p,r,upper,h,s,ep,er,rho_p=params['rho_platform'],
                              rho_r=params['rho_retailer'],kappa=params['kappa'])
    if model=='DRO_AM':
        er=params['retailer_radius_scale']*radius(len(r),am_delta)
        width=params['sigma_scale']*t.ppf(.5+confidence/2,len(p)-1)*np.std(p,ddof=1)/np.sqrt(len(p)) if len(p)>1 else 0.
        return exact.solve_am(p,r,upper,h,s,er,width,rho_plus=params['rho_plus'],
                              rho_minus=params['rho_minus'],kappa=params['kappa'])
    if model=='DRO_S':
        er=params['single_radius_scale']*radius(len(r),single_delta)
        return exact.solve_ad(r,r,upper,h,s,er,er,gamma=0.)
    raise ValueError(model)

def orders(p,r,alpha,weights):
    joined=np.concatenate([p,r],axis=1)
    sort=np.argsort(joined,axis=1,kind='stable')
    xs=np.take_along_axis(joined,sort,axis=1)
    fp=np.cumsum(sort<p.shape[1],axis=1)/p.shape[1]
    fr=np.cumsum(sort>=p.shape[1],axis=1)/r.shape[1]
    yy=np.empty((len(p),len(weights)))
    for j,w in enumerate(weights):
        idx=np.argmax(w*fp+(1-w)*fr>=alpha-1e-12,axis=1)
        yy[:,j]=xs[np.arange(len(p)),idx]
    return yy

def select(aggregate):
    selected={}
    for group,gg in aggregate.groupby('group'):
        vv=gg[gg.stage=='validation']
        remaining=vv.to_dict('records'); ordered=[]
        while remaining:
            best=min(x['mean_regret'] for x in remaining)
            tied=[x for x in remaining if x['mean_regret']<=best+1e-10]
            win=min(tied,key=lambda x:x['omega'])
            ordered.append(win);remaining.remove(win)
        shortlist=[x['omega'] for x in ordered[:5]]
        cc=gg[(gg.stage=='confirmation') & gg.omega.isin(shortlist)]
        best=cc.mean_regret.min()
        chosen=cc[cc.mean_regret<=best+1e-10].sort_values('omega').iloc[0]
        selected[group]={'omega':float(chosen.omega),'validation_top5':shortlist,
                         'confirmation_mean_regret':float(chosen.mean_regret),
                         'validation_mean_regret':float(vv[vv.omega==chosen.omega].mean_regret.iloc[0])}
    return selected

def independent_probability(q, platform, retailer, upper, h, s, model, kw):
    """Build a probability LP with both jump sides, independent of dual matrices."""
    samples = (platform, retailer) if model == 'DRO_AD' else (retailer,)
    nodes = np.unique(np.concatenate(([0., upper], *samples)))
    m = len(nodes)
    has_slacks = model in ('DRO_AD', 'DRO_AM')
    n = m+2 if has_slacks else m
    rows, rhs = [], []
    epsilons = (kw['eps_p'], kw['eps_r']) if model == 'DRO_AD' else (kw['eps_r'],)
    for source, (sample, epsilon) in enumerate(zip(samples, epsilons)):
        sample = np.sort(sample)
        for node in nodes:
            for side in ('left', 'right'):
                indicator = (nodes < node if side == 'left' else nodes <= node).astype(float)
                f = np.searchsorted(sample, node, side=side)/len(sample)
                for sign, bound in ((1., f+epsilon), (-1., epsilon-f)):
                    row = np.zeros(n)
                    row[:m] = sign*indicator
                    if model == 'DRO_AD':
                        row[m+source] = -1.
                    rows.append(row)
                    rhs.append(bound)
    if model == 'DRO_AD':
        distance = max(abs(np.searchsorted(np.sort(platform), nodes, side='right')/len(platform)
                           - np.searchsorted(np.sort(retailer), nodes, side='right')/len(retailer)))
        gamma = kw['kappa']*min(kw['rho_p'], kw['rho_r'])*max(distance-kw['eps_p']-kw['eps_r'], 0.)
        row = np.zeros(n)
        row[m:] = (kw['rho_p'], kw['rho_r'])
        rows.append(row); rhs.append(gamma)
    elif model == 'DRO_AM':
        sorted_r = np.sort(retailer)
        left = np.searchsorted(sorted_r, nodes[:-1], side='right')/len(sorted_r)
        low = float(np.diff(nodes) @ (1-np.minimum(left+kw['eps_r'], 1.)))
        high = float(np.diff(nodes) @ (1-np.maximum(left-kw['eps_r'], 0.)))
        center, width = float(np.mean(platform)), kw['width']
        gamma = kw['kappa']*(kw['rho_plus']*max(low-center-width, 0.)
                              +kw['rho_minus']*max(center-width-high, 0.))
        row = np.zeros(n); row[:m] = nodes; row[m] = -1.
        rows.append(row); rhs.append(center+width)
        row = np.zeros(n); row[:m] = -nodes; row[m+1] = -1.
        rows.append(row); rhs.append(-center+width)
        row = np.zeros(n); row[m:] = (kw['rho_plus'], kw['rho_minus'])
        rows.append(row); rhs.append(gamma)
    loss = h*np.maximum(q-nodes, 0)+s*np.maximum(nodes-q, 0)
    objective = np.r_[-loss, np.zeros(n-m)]
    result = linprog(objective, A_ub=np.array(rows), b_ub=np.array(rhs),
                     A_eq=np.array([np.r_[np.ones(m), np.zeros(n-m)]]), b_eq=[1.],
                     bounds=[(0, None)]*n, method='highs', options=exact.HIGHS_OPTIONS)
    if not result.success:
        raise RuntimeError('independent probability LP: '+result.message)
    return float(-result.fun), float(abs(result.x[:m].sum()-1))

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
