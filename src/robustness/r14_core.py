"""Reviewer 1.4: nested retailer sample sizes, independent calibration/test."""


import argparse


from concurrent.futures import ProcessPoolExecutor, as_completed


from datetime import datetime, timezone


from functools import lru_cache


import hashlib


import json


from pathlib import Path


import time


import numpy as np


import pandas as pd


import r12_core as solver


from r13_distributions import Law


ROOT = Path(__file__).resolve().parents[2] / "experiments" / "11_retailer_samples" / "outputs" / "calibration_run"


SIZES = (10, 20, 50, 100)


METHODS = ('AD', 'AM', 'DRO_S', 'SAA_D', 'SAA_S', 'WSAA_D')


SEED, ALPHA = 20261115, .6


SOURCE_FILES = ('r14_core.py', 'r12_core.py', 'r13_distributions.py',
                'supplement_exact_solvers.py', 'hard_intersection_solver.py')


radius_base = solver.radius_base


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')
    temporary.replace(path)


@lru_cache(maxsize=1)
def design_cells():
    cells = []
    for family in ('normal', 'lognormal'):
        for theta, direction in ((0., 0), (.3, -1), (.3, 1)):
            cells.append(dict(cell_id=f'{family}_t{round(theta*100):02d}_d{direction}',
                              cell_index=len(cells), family=family, theta=theta,
                              direction=direction, target=Law(family, 50., 20.),
                              platform=Law(family, 50*(1-.25*direction*theta), 20*(1+.2*theta)),
                              retailer=Law(family, 50*(1-direction*theta), 20*(1+.5*theta))))
    return cells


def sample_rng(split, cell_index, trial, source):
    return np.random.default_rng(np.random.SeedSequence(
        [SEED, 14, {'calibration': 1, 'test': 2}[split], cell_index, trial, source]))


def sample_digest(p, r):
    return hashlib.sha256(np.asarray([*p, *r], dtype='<f8').tobytes()).hexdigest()


def actual_parameters(method, p, r, params):
    """Translate variable-N multipliers to the unchanged legacy LP interface."""
    out = list(map(float, params))
    if method == 'AD':
        out[0] *= radius_base(len(p), .025)/solver.R_P
        out[1] *= radius_base(len(r), .025)/solver.R_R_AD
    elif method in ('AM', 'DRO_S'):
        out[0] *= radius_base(len(r), .05)/solver.R_R
    return out


def weighted_saa_solution(p, r, alpha, omega):
    started = time.perf_counter()
    p, r = np.asarray(p), np.asarray(r)
    samples = np.r_[p, r]
    weights = np.r_[np.full(len(p), omega/len(p)), np.full(len(r), (1-omega)/len(r))]
    h, s = 4*(1-alpha), 4*alpha
    nodes = np.unique(np.r_[0., samples, 200.])
    values = (h*np.maximum(nodes[:,None]-samples,0)+s*np.maximum(samples-nodes[:,None],0)) @ weights
    optimum = float(values.min())
    tolerance = 1e-8+1e-10*abs(optimum)
    right = int(np.flatnonzero(values <= optimum+tolerance)[0])
    q = float(nodes[right]) if right == 0 else float(nodes[right-1]+
        (values[right-1]-optimum-tolerance)/(values[right-1]-values[right])*(nodes[right]-nodes[right-1]))
    selected = float((h*np.maximum(q-samples,0)+s*np.maximum(samples-q,0)) @ weights)
    return dict(status='optimal', q=q, robust_cost=optimum, selected_robust_cost=selected,
                tie_tolerance=tolerance, numerical_retry_count=0, numerical_retry_log=[],
                diagnostics=dict(omega_platform=float(omega), repair_budget=0., repair_triggered=False, gap=0.),
                elapsed_seconds=time.perf_counter()-started)


def solve_one(method, p, r, alpha, params):
    if method in ('SAA_D', 'SAA_S', 'WSAA_D'):
        omega = len(p)/(len(p)+len(r)) if method == 'SAA_D' else 0. if method == 'SAA_S' else float(params[0])
        return weighted_saa_solution(p, r, alpha, omega)
    started = time.perf_counter()
    entry = solver.product_problem(method, p, r, dict(upper=200., h=4*(1-alpha), s=4*alpha),
                                   actual_parameters(method,p,r,params))
    result = solver.solve_blocks([entry['problem']], [1.], 200.)
    result.update(q=float(result['q'][0]), diagnostics=entry['diagnostics'],
                  elapsed_seconds=time.perf_counter()-started)
    return result

