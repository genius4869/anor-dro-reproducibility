"""Solve one published information instance and check the archived AD decision."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from main_experiments.runner import solve,read_json

if __name__=='__main__':
    data=ROOT/'data/main'
    condition_id='cost_alpha0p6_normal_shift0p3_upward'
    condition=next(c for c in read_json(data/'conditions.json') if c['condition_id']==condition_id)
    with np.load(data/'samples'/f'test_{condition_id}.npz') as arrays:
        platform,retailer=arrays['platform'][0],arrays['retailer'][0]
    result=solve('DRO_AD',platform,retailer,condition,read_json(data/'frozen_dro_parameters.json'),
                 read_json(data/'frozen_saa_weights.json'),verify_primal=True)
    saved=pd.read_csv(data/'final_results.csv.gz',low_memory=False)
    row=saved[saved.condition_id.eq(condition_id)&saved.trial.eq(0)&saved.model.eq('DRO_AD')].iloc[0]
    assert abs(result['q']-row.y)<1e-7 and abs(result['obj']-row.obj)<1e-7
    print(json.dumps({'instance':condition_id+'|trial=0000','platform':platform.tolist(),
        'retailer':retailer.tolist(),'order':result['q'],'target_cost':result['obj'],
        'regret':result['regret'],'repair_budget':result['gamma'],
        'primal_dual_error':result['primal_dual_error'],'matches_archived_result':True},indent=2))
