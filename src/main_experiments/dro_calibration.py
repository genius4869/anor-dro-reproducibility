"""Original targeted AD/AM/DRO-S calibration with exact node LPs.

The saved coarse/fine calibration samples and final scores are immutable inputs.
New candidate decisions, scores and parameters are written only to outputs.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import t
from .core import solve_exact_model, target_cost, target_oracle, exact
from .sampling import stable_seed, base_sample

REPO=Path(__file__).resolve().parents[2]
MODULE=REPO/'experiments/01_main'
INPUT=MODULE/'calibration'
MODELS=('DRO_AD','DRO_AM','DRO_S')
TIE=1e-10
FIELDS={
    'DRO_AD':('platform_radius_scale','retailer_radius_scale','kappa','rho_platform','rho_retailer'),
    'DRO_AM':('retailer_radius_scale','sigma_scale','kappa','rho_plus','rho_minus'),
    'DRO_S':('single_radius_scale',),
}

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')

def cases():
    return [(.6,'uniform',0.,1)]+[(.6,f,.3,d) for f in ['normal','lognormal'] for d in [-1,1]]

def params_from_row(row):
    return {name:float(row[name]) for name in FIELDS[row['model']]}

def candidate_grid(model,stage,center=None):
    """The original targeted grid, with the original candidate enumeration order."""
    if model=='DRO_S':
        values=[0,.05,.10,.20,.30,.50,.80,1.00] if stage=='coarse' else np.round(np.arange(max(0.,center['single_radius_scale']-.05),min(1.,center['single_radius_scale']+.05)+.0001,.01),4)
        for v in values:yield dict(single_radius_scale=float(v))
    elif model=='DRO_AD':
        if stage=='coarse':
            grids=[[0,.05,.10],[.15,.20,.25,.30],[1.1,1.2,1.5],[3.]]
        else:
            p0,r0,k0,rho0=[center[k] for k in ['platform_radius_scale','retailer_radius_scale','kappa','rho_platform']]
            grids=[np.round(np.arange(max(0,p0-.02),p0+.0201,.01),4),
                   np.round(np.arange(max(0,r0-.03),r0+.0301,.01),4),
                   sorted(set([round(max(1.,k0-.1),4),round(k0,4),round(k0+.1,4)])),[rho0]]
        for p,r,k,rho in itertools.product(*grids):
            yield dict(platform_radius_scale=float(p),retailer_radius_scale=float(r),kappa=float(k),rho_platform=float(rho),rho_retailer=1.)
    elif model=='DRO_AM':
        if stage=='coarse':
            grids=[[.05,.10,.20],[.25,.50,1.],[1.,1.1],[.5,1.]]
        else:
            r0,s0,k0,rho0=[center[k] for k in ['retailer_radius_scale','sigma_scale','kappa','rho_plus']]
            grids=[np.round(np.arange(max(0,r0-.04),r0+.0401,.01),4),
                   sorted(set([max(0,s0-.25),s0,s0+.25])),
                   sorted(set([round(max(1.,k0-.1),4),round(k0,4),round(k0+.1,4)])),
                   sorted(set([max(.5,rho0-.5),rho0,rho0+.5]))]
        for r,s,k,rho in itertools.product(*grids):
            yield dict(retailer_radius_scale=float(r),sigma_scale=float(s),kappa=float(k),rho_plus=float(rho),rho_minus=1.)
    else:raise ValueError(model)

def candidate_frame(stage,centers=None):
    return pd.DataFrame([dict(params,stage=stage,model=model,candidate_id=i)
        for model in MODELS for i,params in enumerate(candidate_grid(model,stage,None if centers is None else centers[model]))])

def select_candidates(scores):
    """Repeat the predeclared score ordering and original-configuration tie rule."""
    cols=['pooled_mean_regret','max_case_mean_regret','pooled_q95_regret','max_trial_regret']
    ranked=scores[scores.total_failures.eq(0)].sort_values(cols,kind='stable')
    references=read_json(INPUT/'tie_reference_parameters.json');selected=[]
    for model in MODELS:
        candidates=ranked[ranked.model.eq(model)]
        if candidates.empty:raise RuntimeError(f'No failure-free candidate for {model}.')
        best=candidates.iloc[0].copy();ties=candidates[candidates.pooled_mean_regret-best.pooled_mean_regret<=TIE]
        original=ties
        for name,value in references[model].items():original=original[np.isclose(original[name],value,rtol=0,atol=1e-12)]
        if len(original)==1:
            best=original.iloc[0].copy();best['selection_reason']='original configuration in numerical optimum set'
        else:best['selection_reason']='original score ordering'
        best['score_tie_tolerance']=TIE;best['tied_candidate_count']=len(ties);selected.append(best)
    chosen=pd.DataFrame(selected)
    return chosen,{r['model']:params_from_row(r) for r in chosen.to_dict('records')}

def regenerate(stage,index,design):
    _,family,theta,direction=cases()[index];n=int(design['calibration_trials'])
    seed=stable_seed(design['seed'],'shift_stress',f'calibration_{stage}',family,theta,direction,15,10,n,design['mean'],design['std'])
    rng=np.random.default_rng(seed);p=[];r=[]
    for _ in range(n):
        for source,destination,size in [('platform',p,15),('retailer',r,10)]:
            fraction=design['platform_bias_fraction'] if source=='platform' else 1.
            factor=design['platform_std_shift_factor'] if source=='platform' else design['retailer_std_shift_factor']
            mean=max(design['mean']*(1-direction*fraction*theta),1e-6)
            sd=max(design['std']*(1+factor*theta),1e-6)
            destination.append(base_sample(rng,size,family,mean,sd,design['x_hat']))
    return np.array(p),np.array(r),seed

def load_cases(stage):
    design=read_json(INPUT/'design.json');loaded=[]
    for index,(alpha,family,theta,direction) in enumerate(cases()):
        path=INPUT/'samples'/f'{stage}_{index}_{family}_{direction}.npz'
        with np.load(path) as data:p,r=data['platform'].copy(),data['retailer'].copy()
        h=design['cost_total']*(1-alpha);s=design['cost_total']*alpha
        qstar,vstar=target_oracle(family,design['mean'],design['std'],h,s,design['x_hat'])
        loaded.append(dict(case=index,distribution=family,direction=direction,theta=theta,platform=p,retailer=r,h=h,s=s,
                           mean=design['mean'],std=design['std'],true_y=qstar,true_cost=vstar))
    return loaded

def initialize_worker(stage):
    global CASES
    CASES=load_cases(stage)

def evaluate_candidate(task):
    stage,index,model,params,destination=task;rows=[]
    for case in CASES:
        for trial,(p,r) in enumerate(zip(case['platform'],case['retailer'])):
            upper=float(max(200,np.max(p),np.max(r)));start=time.perf_counter()
            try:
                sol=solve_exact_model(model,p,r,upper,case['h'],case['s'],params)
                q=sol['q'];value=float(target_cost(q,case['distribution'],case['mean'],case['std'],case['h'],case['s']))
                status,error='optimal',''
            except Exception as exc:
                sol={};q=value=np.nan;status,error='failed',repr(exc)
            rows.append(dict(stage=stage,candidate_id=index,model=model,case=case['case'],distribution=case['distribution'],direction=case['direction'],trial=trial,
                             y=q,cost=value,regret=(value-case['true_cost'])/case['true_cost'],true_y=case['true_y'],true_cost=case['true_cost'],upper=upper,
                             robust_cost=sol.get('robust_cost',np.nan),selected_robust_cost=sol.get('selected_robust_cost',np.nan),gamma=sol.get('gamma',0.),gamma_min=sol.get('gamma_min',0.),status=status,error=error,seconds=time.perf_counter()-start))
    df=pd.DataFrame(rows);df.to_csv(Path(destination)/'candidate_trials'/stage/f'{model}_{index:04d}.csv',index=False)
    grouped=df.groupby('case').regret
    return dict(params,stage=stage,candidate_id=index,model=model,pooled_mean_regret=float(grouped.mean().mean()),
                max_case_mean_regret=float(grouped.mean().max()),pooled_q95_regret=float(grouped.quantile(.95).mean()),max_trial_regret=float(df.regret.max()),
                total_failures=int((df.status!='optimal').sum()),case_count=5,seconds=float(df.seconds.sum()))

def verify(output):
    design=read_json(INPUT/'design.json');assert design['calibration_profile']=='targeted'
    checks=[];centers=None;counts={}
    for stage in ['coarse','fine']:
        frame=candidate_frame(stage,centers);saved=pd.read_csv(INPUT/f'{stage}_candidates.csv',float_precision='round_trip')
        for model in MODELS:
            new=frame[frame.model.eq(model)].sort_values('candidate_id');old=saved[saved.model.eq(model)].sort_values('candidate_id')
            assert len(new)==len(old)
            assert new.candidate_id.tolist()==old.candidate_id.tolist()
            for field in FIELDS[model]:assert np.max(abs(new[field].to_numpy()-old[field].to_numpy()))<1e-12
        scores=pd.read_csv(INPUT/f'{stage}_scores.csv',float_precision='round_trip')
        assert len(scores)==len(frame) and scores.total_failures.eq(0).all()
        chosen,centers=select_candidates(scores);selected=pd.read_csv(INPUT/f'{stage}_selected.csv',float_precision='round_trip')
        for model in MODELS:
            a=chosen[chosen.model.eq(model)].iloc[0];b=selected[selected.model.eq(model)].iloc[0]
            assert int(a.candidate_id)==int(b.candidate_id)
            assert params_from_row(a)==params_from_row(b)
        counts[stage]=frame.groupby('model').size().to_dict()
        for index,(_,family,_,direction) in enumerate(cases()):
            p,r,seed=regenerate(stage,index,design)
            with np.load(INPUT/'samples'/f'{stage}_{index}_{family}_{direction}.npz') as data:
                ep=float(np.max(abs(p-data['platform'])));er=float(np.max(abs(r-data['retailer'])))
                assert np.array_equal(p,data['platform']) and np.array_equal(r,data['retailer'])
            checks.append(dict(stage=stage,case=index,seed=seed,platform_max_error=ep,retailer_max_error=er,trials=len(p)))
    frozen=read_json(REPO/'data/main/frozen_dro_parameters.json');assert centers==frozen
    pd.DataFrame(checks).to_csv(output/'sample_regeneration_check.csv',index=False)
    summary=dict(status='passed',sample_arrays_exactly_reconstructed=20,sample_files=10,calibration_cases_per_stage=5,trials_per_case=30,
                 candidate_counts=counts,archived_selection_matches=True,frozen_parameters=centers,
                 selection='Equal mean of five case regrets; mean-regret tie tolerance 1e-10; retain original reference if in tied set and current grid; otherwise original score ordering.')
    dump(output/'verification.json',summary);print(json.dumps(summary,indent=2));return summary

def primal_check(model,params,case,p,r,upper,sol):
    radius=lambda n,d:np.sqrt(np.log((n+1)/d)/(2*n))
    if model=='DRO_AD':
        ep=params['platform_radius_scale']*radius(len(p),.025);er=params['retailer_radius_scale']*radius(len(r),.025)
        primal=exact.fixed_q_primal_ad(sol['q'],p,r,upper,case['h'],case['s'],ep,er,rho_p=params['rho_platform'],rho_r=params['rho_retailer'],kappa=params['kappa'])
    elif model=='DRO_AM':
        er=params['retailer_radius_scale']*radius(len(r),.05);width=params['sigma_scale']*t.ppf(.975,len(p)-1)*np.std(p,ddof=1)/np.sqrt(len(p))
        primal=exact.fixed_q_primal_am(sol['q'],p,r,upper,case['h'],case['s'],er,width,rho_plus=params['rho_plus'],rho_minus=params['rho_minus'],kappa=params['kappa'])
    else:
        er=params['single_radius_scale']*radius(len(r),.05)
        primal=exact.fixed_q_primal_ad(sol['q'],r,r,upper,case['h'],case['s'],er,er,gamma=0.)
    return abs(primal['worst_cost']-sol['selected_robust_cost'])

def smoke(output):
    frozen=read_json(REPO/'data/main/frozen_dro_parameters.json');selected=pd.read_csv(INPUT/'fine_selected.csv');checks=[]
    for model in MODELS:
        params=frozen[model];candidate=int(selected[selected.model.eq(model)].iloc[0].candidate_id)
        saved=pd.read_csv(INPUT/'selected_trials'/f'{model}_{candidate:04d}.csv',float_precision='round_trip')
        for case in load_cases('fine'):
            for trial in [0,29]:
                p,r=case['platform'][trial],case['retailer'][trial];upper=max(200.,float(max(p)),float(max(r)))
                sol=solve_exact_model(model,p,r,upper,case['h'],case['s'],params)
                cost=float(target_cost(sol['q'],case['distribution'],case['mean'],case['std'],case['h'],case['s']))
                ref=saved[saved.case.eq(case['case'])&saved.trial.eq(trial)].iloc[0]
                checks.append(dict(model=model,case=case['case'],trial=trial,q=sol['q'],stored_q_error=abs(sol['q']-ref.y),stored_cost_error=abs(cost-ref.cost),
                                   stored_robust_cost_error=abs(sol['robust_cost']-ref.robust_cost),primal_dual_error=primal_check(model,params,case,p,r,upper,sol)))
    frame=pd.DataFrame(checks);assert frame.stored_q_error.max()<1e-7 and frame.stored_cost_error.max()<1e-7 and frame.stored_robust_cost_error.max()<1e-6 and frame.primal_dual_error.max()<1e-6
    frame.to_csv(output/'smoke_cases.csv',index=False)
    summary=dict(status='passed',checks=len(frame),per_model=10,maximum_stored_order_error=float(frame.stored_q_error.max()),maximum_stored_cost_error=float(frame.stored_cost_error.max()),maximum_primal_dual_error=float(frame.primal_dual_error.max()))
    dump(output/'smoke_verification.json',summary);print(json.dumps(summary,indent=2));return summary

def calibrate(output,workers):
    centers=None
    for stage in ['coarse','fine']:
        (output/'candidate_trials'/stage).mkdir(parents=True,exist_ok=True)
        candidates=candidate_frame(stage,centers);candidates.to_csv(output/f'{stage}_candidates.csv',index=False)
        tasks=[(stage,int(row['candidate_id']),row['model'],params_from_row(row),str(output)) for row in candidates.to_dict('records')]
        scores=[];started=time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers,initializer=initialize_worker,initargs=(stage,)) as pool:
            futures=[pool.submit(evaluate_candidate,task) for task in tasks]
            for number,future in enumerate(as_completed(futures),1):
                scores.append(future.result())
                if number%10==0 or number==len(tasks):print(f'{stage}: {number}/{len(tasks)} candidates, {time.perf_counter()-started:.1f}s',flush=True)
        frame=pd.DataFrame(scores).sort_values(['model','candidate_id']);frame.to_csv(output/f'{stage}_scores.csv',index=False)
        chosen,centers=select_candidates(frame);chosen.to_csv(output/f'{stage}_selected.csv',index=False)
    dump(output/'recalibrated_parameters.json',centers)
    archived=read_json(REPO/'data/main/frozen_dro_parameters.json')
    dump(output/'calibration_status.json',dict(status='completed',matches_archived_parameters=centers==archived,parameters=centers,
         note='Numerical score ties may be sensitive to solver/library versions; archived manuscript parameters are never overwritten.'))
    print(json.dumps(centers,indent=2))

def run(stage,output=None,workers=4):
    """Adapter used by the main experiment's unified runner."""
    if stage not in ('verify','smoke','calibrate'):raise ValueError(stage)
    out=Path(output or MODULE/'outputs/dro_calibration').resolve()
    for protected in [INPUT,REPO/'data',MODULE/'results',MODULE/'reference']:
        if out==protected or protected in out.parents:raise ValueError('Output must not overwrite archived inputs/results.')
    out.mkdir(parents=True,exist_ok=True)
    if stage=='verify':return verify(out)
    if stage=='smoke':return smoke(out)
    return calibrate(out,workers)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['verify','smoke','calibrate'])
    parser.add_argument('--output',type=Path,default=MODULE/'outputs/dro_calibration');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();run(args.stage,args.output,args.workers)

if __name__=='__main__':main()
