"""Reviewer 1.3: joint AD radius, weight and budget calibration."""


import argparse


from concurrent.futures import ProcessPoolExecutor, as_completed


import hashlib


import json


from pathlib import Path


import platform


import time


import numpy as np


import pandas as pd


import scipy


import r12_core as core


import r13_distributions as distributions


ROOT = Path(__file__).resolve().parents[2] / "experiments" / "10_distribution_shape" / "outputs" / "calibration_run"


SEED = 20261112


METHODS = ['AD', 'AM', 'SAA_D', 'SAA_S', 'DRO_S']


PARAMS = {'AD': [.08, .32, 3., 1.1], 'AM': [.21, .75], 'DRO_S': [.20],
          'SAA_D': [], 'SAA_S': []}


META = ['cell_id', 'experiment', 'family', 'shape', 'scenario', 'intensity',
        'direction_p', 'direction_r', 'cell_index']


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_digest(p, r):
    return hashlib.sha256(np.asarray([*p, *r], dtype='<f8').tobytes()).hexdigest()


def sample_rng(purpose, cell_index, trial, source):
    return np.random.default_rng(np.random.SeedSequence(
        [SEED, 13, purpose, cell_index, trial, source]))


def design_cells():
    original = distributions.design_cells()
    cells = [dict(cell, cell_index=index) for index, cell in enumerate(original)
             if cell['experiment'] == 'II' or cell['scenario'] != 'D']
    baseline = next(cell for cell in cells if cell['cell_id'] == 'I_normal_baseline')
    cells.append(dict(baseline, cell_id='II_normal_baseline', experiment='II',
                      cell_index=len(original)))
    return cells


def calibration_groups():
    cells = design_cells()
    source = [cell['cell_id'] for cell in cells
              if cell['experiment'] == 'I' and cell['scenario'] in ('A', 'B', 'C')]
    shape = [cell['cell_id'] for cell in cells
             if cell['experiment'] == 'II' and cell['scenario'] != 'baseline']
    return [dict(group_id='I_reliability', experiment='I', alpha=.6,
                 cell_ids=source, full_per_cell=50, coarse_per_cell=20),
            *[dict(group_id=f'II_shape_a{round(alpha*100)}', experiment='II', alpha=alpha,
                   cell_ids=shape, full_per_cell=100, coarse_per_cell=40)
              for alpha in (.6, .9)]]


def evaluation_groups(cell):
    return ['I_reliability'] if cell['experiment'] == 'I' else ['II_shape_a60', 'II_shape_a90']


def solve_one(method, p, r, alpha, params):
    started = time.perf_counter()
    product = dict(upper=200., h=4*(1-alpha), s=4*alpha)
    entry = core.product_problem('SAA_D' if method == 'SAA_S' else method,
                                 [] if method == 'SAA_S' else p, r, product, params)
    result = core.solve_blocks([entry['problem']], [1.], 200.)
    result['q'] = float(result['q'][0])
    result['diagnostics'] = entry['diagnostics']
    result['elapsed_seconds'] = time.perf_counter()-started
    return result

