"""Reproduce the current manuscript's calibrated Wasserstein comparison."""
from pathlib import Path
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'src/wasserstein'))
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import norm,t
import experiment_data as data
import search
import supplement_exact_solvers as exact
import transport_checks as transport
import paired_statistics as stats
from am_boundary import boundary_lp

MODELS=('AD','AM','W-Single','W-Dual')


def read_json(path):
    return json.loads(Path(path).read_text('utf8'))


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2),encoding='utf8')


def frozen(path=None):
    return read_json(path or HERE/'configs/frozen_parameters.json')


def solve_case(case,configuration):
    rows=[]
    for model in MODELS:
        row={k:v for k,v in case.items() if k not in ('platform','retailer')}
        row['model']=model
        started=time.perf_counter()
        try:
            settings=configuration['models'][model]
            if model=='AM':
                epsilon=settings['retailer_radius_scale']*np.sqrt(np.log(11/.05)/20)
                width=settings['sigma_scale']*t.ppf(.975,14)*np.std(case['platform'],ddof=1)/np.sqrt(15)
                spec=exact._am_parameters(case['platform'],case['retailer'],case['upper'],epsilon,width,
                    rho_plus=settings['rho_plus'],rho_minus=settings['rho_minus'],kappa=settings['kappa'])
                try: answer=exact._solve_dual(exact._dual_problem(spec,case['h'],case['s'],'am'),spec['metadata'])
                except RuntimeError:
                    answer,_=boundary_lp(spec,case['h'],case['s'])
                answer.update(y=answer['q'],robust_obj=answer['robust_cost'],
                              selected_robust_obj=answer['selected_robust_cost'],budget=answer['gamma'])
            else:
                params=[] if model=='AD' else [settings['eps_r']] if model=='W-Single' else [settings['eps_p'],settings['eps_r']]
                if model=='AD': search.AD_RADII=settings['radii']
                answer=search.solve(model,case,params,('test',case['instance_id']))
            cost=data.expected_cost(answer['y'],case['distribution'],case['h'],case['s'])
            row.update(answer,obj=cost,regret=(cost-case['true_obj'])/case['true_obj'],status='optimal',error='')
        except Exception as exc:
            row.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        row['elapsed_seconds']=time.perf_counter()-started
        rows.append(row)
    return rows


def worker(task):
    return solve_case(*task)


def reference():
    return pd.concat([pd.read_csv(HERE/'results/test_results.csv'),
                      pd.read_csv(HERE/'results/am_results.csv',low_memory=False)],ignore_index=True)


def compare(frame):
    merged=frame.merge(reference(),on=['instance_id','model'],suffixes=('_new','_saved'),validate='one_to_one')
    gaps={f:float(np.max(abs(merged[f+'_new']-merged[f+'_saved']))) for f in ('y','obj','regret','robust_obj')}
    assert len(merged)==len(frame)
    assert gaps['y']<2e-5 and gaps['obj']<1e-4 and gaps['robust_obj']<1e-6,gaps
    return dict(status='passed',compared_rows=len(frame),maximum_absolute_differences=gaps)


def evaluate(output,workers=1,smoke=False,config=None):
    cases=data.load_or_prepare()['test']
    if smoke:
        chosen={}
        for case in cases:chosen.setdefault(case['condition_id'],case)
        cases=list(chosen.values())
    tasks=[(case,frozen(config)) for case in cases]
    if workers==1: rows=[r for task in tasks for r in worker(task)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=[r for answer in pool.map(worker,tasks,chunksize=10) for r in answer]
    frame=pd.DataFrame(rows)
    stem='smoke' if smoke else 'evaluation'
    frame.to_csv(output/f'{stem}_results.csv',index=False)
    if not frame.status.eq('optimal').all():
        raise RuntimeError('Failed results were saved; statistical inference must be suspended.')
    checks=compare(frame) if config is None else dict(rows=len(frame),status='completed')
    dump(output/f'{stem}_verification.json',checks)
    return checks


def report(output):
    frame=pd.read_csv(HERE/'results/test_results.csv')
    assert len(frame)==5400 and frame.instance_id.nunique()==1800 and frame.status.eq('optimal').all()
    frame['valid']=True
    frame['inference_enabled']=True
    frame['conflict']=frame.conflict.astype(str).str.lower().map({'true':1.,'false':0.,'1':1.,'0':0.})
    summaries=[];pairs=[]
    for labels,group in stats._subsets(frame):
        summary,paired=stats._statistics(group,labels)
        summaries.extend(summary);pairs.extend(paired)
    summary=pd.DataFrame(summaries);paired=pd.DataFrame(pairs)
    summary.to_csv(output/'wasserstein_summary.csv',index=False)
    paired.to_csv(output/'paired_comparisons.csv',index=False)
    combined=reference()
    table=combined.groupby(['alpha','model']).regret.mean().unstack('model').reindex(columns=MODELS)*100
    table.loc['Overall']=combined.groupby('model').regret.mean().reindex(MODELS)*100
    table.to_csv(output/'table6_mean_regret_percent.csv',float_format='%.8f')
    expected=np.array([[6.073,22.095,26.912,6.592],[6.271,21.705,28.304,6.572],
                       [6.354,19.916,29.068,7.400],[6.233,21.239,28.095,6.855]])
    assert np.array_equal(np.round(table.to_numpy(),3),expected)
    expected_pairs=pd.read_csv(HERE/'reference/paired_all.csv')
    keys=['level','alpha','distribution','model_a','model_b']
    z=paired.merge(expected_pairs,on=keys,suffixes=('_new','_saved'),validate='one_to_one')
    errors={f:float(np.max(abs(z[f+'_new']-z[f+'_saved']))) for f in
            ('mean_cost_difference','cost_ci_low','cost_ci_high','wins','mean_regret_difference')}
    assert len(z)==32 and max(errors.values())<1e-10,errors
    overall=paired[(paired.level=='overall')&(paired.model_b=='W-Dual')].iloc[0]
    assert overall.wins==980
    assert [f'{v:.4f}' for v in [overall.mean_cost_difference,overall.cost_ci_low,overall.cost_ci_high]]==['-0.3866','-0.5072','-0.2706']
    result=dict(status='passed',table6_cells_matched=16,paired_rows_matched=len(z),max_paired_difference=max(errors.values()),ad_wins_vs_dual=int(overall.wins))
    dump(output/'paper_result_check.json',result)
    return result


def verify(output):
    stages=data.load_or_prepare();checks={};sample_error=0.
    for stage,cases in stages.items():
        regenerated=data.reconstruct(stage)
        for case in cases:
            p,r=regenerated[case['instance_id']]
            sample_error=max(sample_error,float(np.max(abs(p-case['platform']))),float(np.max(abs(r-case['retailer']))))
            assert case['upper']==max(200.,max(p),max(r))
            assert min(p)>=0 and min(r)>=0
            cost=data.expected_cost(case['true_y'],case['distribution'],case['h'],case['s'])
            assert abs(cost-case['true_obj'])<1e-10
        checks[stage+'_instances']=len(cases)
    assert sample_error==0.
    checks['sample_regeneration_max_difference']=sample_error
    # The target normal is lower truncated only; integrate over the unbounded tail.
    errors=[]
    for alpha in (.4,.5,.6):
        h,s=4*(1-alpha),4*alpha
        for y in (0.,50.,100.,200.):
            value=quad(lambda d:h*(y-d)*norm.pdf(d,50,20)/norm.sf(-2.5),0,y,epsabs=1e-9)[0]
            value+=quad(lambda d:s*(d-y)*norm.pdf(d,50,20)/norm.sf(-2.5),y,np.inf,epsabs=1e-9)[0]
            errors.append(abs(value-data.expected_cost(y,'normal',h,s)))
    assert max(errors)<1e-8
    checks['max_normal_cost_integral_error']=max(errors)
    cfg=frozen()['models'];first={}
    for case in stages['test']:first.setdefault((case['alpha'],case['distribution']),case)
    frame=reference().set_index(['instance_id','model'])
    gaps=[]
    for case in first.values():
        for model in ('AD','W-Single','W-Dual'):
            row=frame.loc[(case['instance_id'],model)]
            if model=='AD':
                value=exact.fixed_q_primal_ad(row.y,case['platform'],case['retailer'],case['upper'],case['h'],case['s'],
                                             *cfg['AD']['radii'],rho_p=3.,rho_r=1.,kappa=1.1)['worst_cost']
            elif model=='W-Single':
                value=transport.single_transport_primal(case,row.y,cfg[model]['eps_r'])
            else:
                spec=dict(xp=case['platform'],xr=case['retailer'],U=case['upper'],h=case['h'],s=case['s'],
                          eps=[cfg[model]['eps_p'],cfg[model]['eps_r']],rho=[3.,1.],gamma=row.budget)
                primal=transport.common_target_primal(spec,row.y)
                assert primal.success
                value=-primal.fun
            gap=abs(float(value)-row.selected_robust_obj)
            assert gap<1e-6*max(1.,abs(row.robust_obj)),(model,gap)
            gaps.append(gap)
    checks.update(status='passed',independent_probability_and_transport_cases=len(gaps),max_primal_dual_gap=max(gaps))
    dump(output/'verification.json',checks)
    return checks


def export_search(output):
    rows=[dict(model=model,parameters=json.dumps(params)) for model in ('W-Single','W-Dual')
          for params in search.initial_candidates(model)]
    pd.DataFrame(rows).to_csv(output/'initial_search_candidates.csv',index=False)
    dump(output/'search_configuration.json',frozen()['configuration'])
    return dict(status='completed',initial_candidates=len(rows),single=18,dual=145)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['search','calibrate','evaluate','report','smoke','verify'])
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--output',type=Path,default=HERE/'outputs')
    parser.add_argument('--parameters',type=Path)
    args=parser.parse_args();output=args.output.resolve()
    for name in ('data','configs','results','calibration','reference'):
        if output==HERE/name or HERE/name in output.parents:raise ValueError('Archived inputs are read-only.')
    output.mkdir(parents=True,exist_ok=True)
    if args.stage=='report':result=report(output)
    elif args.stage=='verify':result=verify(output)
    elif args.stage in ('evaluate','smoke'):result=evaluate(output,args.workers,args.stage=='smoke',args.parameters)
    elif args.stage=='search':result=export_search(output)
    else:
        os.environ['ANOR_WASSERSTEIN_OUTPUT']=str(output)
        search.ROOT=output
        search.calibrate(args.workers)
        path=output/'calibration/frozen_parameters.json'
        selected=read_json(path)
        selected['models']['AM']=frozen()['models']['AM']
        dump(path,selected)
        result=dict(status='completed',configuration=str(path))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
