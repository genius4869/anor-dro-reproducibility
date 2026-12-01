"""Source-reliability-conditioned calibration and independent evaluation."""


import argparse


from concurrent.futures import ProcessPoolExecutor, as_completed


from datetime import datetime, timezone


import hashlib


import json


from pathlib import Path


import time


import numpy as np


import pandas as pd


import r12_core as core


import r13_distributions as distributions


import r13_tuned_core as previous_core


ROOT = Path(__file__).resolve().parents[2] / "experiments" / "09_source_reliability" / "outputs" / "calibration_run"


METHODS = ['AD', 'AM', 'DRO_S', 'SAA_D', 'SAA_S', 'WSAA_D', 'AD_POOLED']


COPIED_SOURCES = ['r12_core.py', 'r13_distributions.py', 'r13_tuned_core.py',
                  'supplement_exact_solvers.py', 'hard_intersection_solver.py']


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding='utf-8')


def design_cells():
    return [cell for cell in previous_core.design_cells()
            if cell['experiment'] == 'I' and cell['scenario'] in ('A', 'B', 'C')]


def calibration_groups():
    return [dict(group_id=scenario, scenario=scenario, experiment='I', alpha=.6,
                 cell_ids=[c['cell_id'] for c in design_cells() if c['scenario'] == scenario],
                 full_per_cell=50, coarse_per_cell=20) for scenario in 'ABC']


def weighted_saa_solution(platform, retailer, alpha, omega):
    """Exact piecewise-linear optimum, then smallest q within original tolerance."""
    started = time.perf_counter()
    if not 0 <= omega <= 1:
        raise ValueError('Platform mixture weight must be in [0,1]')
    p, r = np.asarray(platform, dtype=float), np.asarray(retailer, dtype=float)
    samples = np.r_[p, r]
    weights = np.r_[np.full(len(p), omega/len(p)), np.full(len(r), (1-omega)/len(r))]
    h, s = 4*(1-alpha), 4*alpha
    nodes = np.unique(np.r_[0., samples, 200.])
    loss = h*np.maximum(nodes[:, None]-samples, 0)+s*np.maximum(samples-nodes[:, None], 0)
    values = loss @ weights
    optimum = float(values.min())
    tolerance = 1e-8+1e-10*abs(optimum)
    level = optimum+tolerance
    right = int(np.flatnonzero(values <= level)[0])
    if right == 0:
        q = float(nodes[0])
    else:
        left = right-1
        q = float(nodes[left]+(values[left]-level)/(values[left]-values[right])
                  *(nodes[right]-nodes[left]))
    selected = float((h*np.maximum(q-samples, 0)+s*np.maximum(samples-q, 0)) @ weights)
    return dict(status='optimal', q=q, robust_cost=optimum,
                selected_robust_cost=selected, tie_tolerance=tolerance,
                numerical_retry_count=0, numerical_retry_log=[],
                diagnostics=dict(omega_platform=float(omega), repair_budget=0.,
                                 repair_triggered=False, gap=0.),
                elapsed_seconds=time.perf_counter()-started)


def solve_one(model, platform, retailer, alpha, params):
    if model == 'WSAA_D':
        return weighted_saa_solution(platform, retailer, alpha, float(params[0]))
    return previous_core.solve_one(model, platform, retailer, alpha, params)

