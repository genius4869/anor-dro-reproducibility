"""Reproduce the current manuscript's shared-storage two-product experiment."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import re
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'src' / 'multiproduct'))
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import binomtest
import r12_core as core
import weighted_saa as saa
import calibration as calibration_code
import independent_checks as independent
from paired_statistics import stratified_bootstrap

METHODS = ('AD', 'AM', 'SAA_D', 'DRO_S', 'ONLINE_SHARED')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, obj):
    calibration_code.save_json(path, obj)


def samples(split):
    return read_json(HERE / 'data' / f'{split}_instances.json')


def parameters(path=None):
    return read_json(path or HERE / 'configs' / 'frozen_parameters.json')['parameters']


def weighted_result(instance, capacity, weights):
    started = time.perf_counter()
    q1, q2, value, selected = saa.InstanceProblem(instance).solve(weights, capacity)
    orders = [float(q1[0]), float(q2[0])]
    costs = [float(law.cost(q, p['h'], p['s']))
             for law, q, p in zip(core.target_laws(), orders, core.PRODUCTS)]
    cost = sum(costs)
    optimum = core.oracle(capacity)['cost']
    return dict(q=orders, robust_cost=float(value[0]),
                selected_robust_cost=float(selected[0]), resource=orders[0]+1.5*orders[1],
                cost=cost, regret=(cost-optimum)/optimum, product_costs=costs,
                diagnostics=[dict(repair_triggered=False, repair_budget=0., gap=0.)]*2,
                status='optimal', elapsed_seconds=time.perf_counter()-started)


def evaluate_instance(task):
    instance, params = task
    rows = []
    for capacity in core.CAPACITIES:
        outputs, errors = {}, {}
        for method in METHODS:
            try:
                if method == 'SAA_D':
                    outputs[method] = weighted_result(instance, capacity, params['SAA_D'])
                else:
                    actual = 'ONLINE' if method == 'ONLINE_SHARED' else method
                    pars = params['AD'] if method == 'ONLINE_SHARED' else params[method]
                    outputs[method] = core.solve_instance(actual, instance, capacity, pars)
            except Exception as exc:
                errors[method] = f'{type(exc).__name__}: {exc}'
        conflict = (any(d['gap'] > 1e-10 for d in outputs['AD']['diagnostics'])
                    if 'AD' in outputs else None)
        for method in METHODS:
            row = calibration_code.flatten_solution(instance, capacity, method,
                outputs.get(method), conflict, errors.get(method, ''))
            if method == 'SAA_D':
                row.update(omega1=params['SAA_D'][0], omega2=params['SAA_D'][1])
            rows.append(row)
    return rows


def evaluate(output, workers=1, limit=None, config=None):
    instances = samples('test')
    if limit:
        instances = [x for s in 'ABCD' for x in instances if x['scenario'] == s and x['trial'] < limit]
    tasks = [(x, parameters(config)) for x in instances]
    if workers == 1:
        rows = [r for task in tasks for r in evaluate_instance(task)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = [r for result in pool.map(evaluate_instance, tasks) for r in result]
    frame = pd.DataFrame(rows).sort_values(['scenario', 'instance_id', 'capacity', 'method'])
    frame.to_csv(output / 'evaluated_results.csv', index=False)
    summary = dict(instances=len(instances), rows=len(frame),
                   failures=int(frame.status.ne('optimal').sum()))
    save_json(output / 'evaluation_status.json', summary)
    if summary['failures']:
        raise RuntimeError('Failures were saved; inference is suspended for the affected run.')
    return frame


def compare_solutions(frame):
    archived = pd.read_csv(HERE / 'results' / 'results.csv')
    keys = ['instance_id', 'capacity', 'method']
    joined = frame.merge(archived, on=keys, suffixes=('_new', '_saved'), validate='one_to_one')
    gaps = {field:float(np.max(np.abs(joined[field+'_new']-joined[field+'_saved'])))
            for field in ('q1', 'q2', 'cost', 'regret', 'robust_cost')}
    assert len(joined) == len(frame)
    assert max(gaps['q1'], gaps['q2']) < 2e-5, gaps
    assert gaps['cost'] < 1e-4 and gaps['robust_cost'] < 1e-6, gaps
    return dict(compared_rows=len(joined), maximum_absolute_differences=gaps)


def smoke(output, config=None):
    # First test case for every setting, all capacities and adopted methods.
    instances = [next(x for x in samples('test') if x['scenario']==s) for s in 'ABCD']
    frame = pd.DataFrame([r for x in instances for r in evaluate_instance((x, parameters(config)))])
    frame.to_csv(output / 'smoke_results.csv', index=False)
    assert frame.status.eq('optimal').all()
    result = compare_solutions(frame)
    result['status'] = 'passed'
    save_json(output / 'smoke_verification.json', result)
    return result


def verify(output):
    checks = {}
    for split, count in [('calibration',100), ('test',200)]:
        saved = samples(split)
        assert saved == core.make_instances(split, count, seed=20261111)
        checks[split+'_instances'] = len(saved)
        flat = pd.read_csv(HERE/'data'/f'{split}_samples.csv')
        assert len(flat) == len(saved)*50
        lookup = {x['instance_id']:x for x in saved}
        maximum = max(abs(row.value-lookup[row.instance_id][row.source][row.product-1][row.sample_index])
                      for row in flat.itertuples())
        assert maximum < 1e-12
        checks[split+'_sample_max_difference'] = maximum
    frame = pd.read_csv(HERE/'results/results.csv')
    assert len(frame)==12000 and frame.instance_id.nunique()==800
    assert set(frame.method)==set(METHODS) and frame.status.eq('optimal').all()
    assert not frame.duplicated(['instance_id','capacity','method']).any()
    assert (frame.groupby('instance_id').size()==15).all()
    assert np.max(frame.resource-frame.capacity) <= 1e-7
    assert frame.drop_duplicates('instance_id').ad_conflict.sum()==729
    checks['formal_rows'] = len(frame)
    checks['conflict_instances'] = 729
    # Direct numerical integration is independent of the analytic cost formula.
    integration_errors=[]
    for law, p in zip(core.target_laws(), core.PRODUCTS):
        integral=quad(lambda d: d*law.pdf(d),0,200,epsabs=1e-9)[0]
        integration_errors.append(abs(integral-law.mean))
        for q in (0.,50.,100.,200.):
            value=quad(lambda d:(p['h']*max(q-d,0)+p['s']*max(d-q,0))*law.pdf(d),
                       0,200,points=[q] if 0<q<200 else None,epsabs=1e-8)[0]
            integration_errors.append(abs(value-law.cost(q,p['h'],p['s'])))
    assert max(integration_errors)<1e-6
    checks['max_integration_error']=max(integration_errors)
    params=parameters()
    probability_gaps=[]; cutting_gaps=[]; saa_gaps=[]; separable_gaps=[]
    for scenario in 'ABCD':
        instance=next(x for x in samples('test') if x['scenario']==scenario)
        for cap in core.CAPACITIES:
            for method in ('AD','AM','DRO_S','ONLINE'):
                pars=params['AD'] if method=='ONLINE' else params[method]
                result=core.solve_instance(method,instance,cap,pars)
                specs=[independent._independent_spec(method,instance,j,pars) for j in range(2)]
                worst=sum(independent._probability_lp(q,spec)[0] for q,spec in zip(result['q'],specs))
                probability_gaps.append(abs(worst-result['selected_robust_cost']))
                if method in ('AD','AM'):
                    independent_value=independent._cutting_planes(specs,cap)
                    cutting_gaps.append(abs(independent_value['lower']-result['robust_cost']))
                if cap==500:
                    blocks=[core.product_problem(method,instance['platform'][j],instance['retailer'][j],
                        p,pars[j*(1 if method=='DRO_S' else 2):(j+1)*(1 if method=='DRO_S' else 2)])['problem']
                        for j,p in enumerate(core.PRODUCTS)]
                    value=sum(core.solve_blocks([block],[p['v']],500)['robust_cost']
                              for block,p in zip(blocks,core.PRODUCTS))
                    separable_gaps.append(abs(value-result['robust_cost']))
            selected=weighted_result(instance,cap,params['SAA_D'])
            lp=saa.lp_solve(instance,params['SAA_D'],cap)
            saa_gaps.append(max(abs(np.array(selected['q'])-lp['q'])))
    assert max(probability_gaps)<1e-5 and max(cutting_gaps)<1e-5
    assert max(saa_gaps)<2e-5 and max(separable_gaps)<1e-6
    checks.update(independent_probability_cases=len(probability_gaps),max_probability_gap=max(probability_gaps),
        independent_cutting_plane_cases=len(cutting_gaps),max_cutting_plane_gap=max(cutting_gaps),
        weighted_saa_lp_cases=len(saa_gaps),max_weighted_saa_order_gap=max(saa_gaps),
        redundant_capacity_cases=len(separable_gaps),max_redundant_capacity_gap=max(separable_gaps))
    checks['status']='passed'
    save_json(output/'verification.json',checks)
    return checks


def report(output, input_results=None):
    frame=pd.read_csv(input_results or HERE/'results/results.csv')
    assert len(frame)==12000 and frame.status.eq('optimal').all()
    groups=frame.groupby(['scenario','capacity','method'])
    summary=groups.agg(n=('cost','size'),mean_cost=('cost','mean'),mean_regret=('regret','mean'),
        mean_q1=('q1','mean'),mean_q2=('q2','mean'),mean_resource=('resource','mean'),
        regret_p95=('regret',lambda x:x.quantile(.95)),
        mean_budget1=('repair_budget1','mean'),mean_budget2=('repair_budget2','mean')).reset_index()
    summary.to_csv(output/'full_cost_and_orders.csv',index=False)
    table=summary.pivot(index=['scenario','capacity'],columns='method',values='mean_regret')[list(METHODS)]*100
    table.to_csv(output/'table9_mean_regret_percent.csv',float_format='%.8f')
    tex=(HERE/'reference/manuscript_section.tex').read_text('utf8')
    expected=[(s,int(c),[float(v) for v in rest.split('&')])
              for s,c,rest in re.findall(r'^([ABCD]) & (100|160|500) & (.+?) \\\\$',tex,re.M)]
    assert len(expected)==12
    for s,c,values in expected:
        assert [f'{v:.2f}' for v in table.loc[(s,c)]]==[f'{v:.2f}' for v in values]
    pairs=[]
    seeds=read_json(HERE/'configs/saa_bootstrap_seeds.json')
    for subset in ('all','ad_conflict','no_conflict'):
        base=frame if subset=='all' else frame[frame.ad_conflict.eq(subset=='ad_conflict')]
        for scenario in ('all',*'ABCD'):
            for cap in ('all',100,160,500):
                group=base if scenario=='all' else base[base.scenario.eq(scenario)]
                if cap!='all':group=group[group.capacity.eq(cap)]
                level='overall' if scenario=='all' and cap=='all' else 'capacity' if scenario=='all' else 'scenario' if cap=='all' else 'cell'
                pivot=group.groupby(['instance_id','method'])[['cost','regret']].mean().unstack('method')
                meta=group.drop_duplicates('instance_id').set_index('instance_id').reindex(pivot.index)
                for left,right in [('AD','SAA_D'),('AM','SAA_D'),('DRO_S','SAA_D'),('ONLINE_SHARED','SAA_D'),
                                   ('AD','DRO_S'),('AM','DRO_S'),('AD','ONLINE_SHARED')]:
                    if not len(pivot):continue
                    a,b=pivot['cost'][left].to_numpy(),pivot['cost'][right].to_numpy()
                    diff=a-b
                    if right=='SAA_D' and subset!='no_conflict':
                        labels=(meta.scenario.astype(str)+'_'+meta.direction1.astype(str)+'_'+meta.direction2.astype(str)).to_numpy()
                        seed=seeds[f'{subset}|{level}|{scenario}|{cap}|{left}']
                        diffs=np.column_stack((diff,(pivot['regret'][left]-pivot['regret'][right]).to_numpy()))
                        ci=saa.bootstrap(diffs,labels,seed)[:,0]
                    else:
                        labels=meta[['scenario','direction1','direction2']].astype(str).agg('|'.join,axis=1).to_numpy()
                        cohort={'all':'all','ad_conflict':'conflict','no_conflict':'no_conflict'}[subset]
                        key=f'{cohort}:{scenario.upper()}:{str(cap).upper()}:ALL:{left}:{right}'
                        ci=stratified_bootstrap(diff,labels,key)
                    tol=1e-7+1e-9*np.maximum(abs(a),abs(b))
                    wins,losses=int(np.sum(diff < -tol)),int(np.sum(diff > tol))
                    pairs.append(dict(subset=subset,scenario=scenario,capacity=cap,left=left,right=right,n=len(a),
                        mean_difference=float(diff.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),wins=wins,
                        ties=len(a)-wins-losses,losses=losses,sign_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.))
    paired=pd.DataFrame(pairs)
    paired.to_csv(output/'paired_comparisons.csv',index=False)
    # Match the actual numbers quoted next to Table 9, including their bootstrap draws.
    expected_pairs=[('all','SAA_D',[-.0323,-.2058,.1467]),
                    ('all','ONLINE_SHARED',[-4.1988,-4.8389,-3.5901]),
                    ('ad_conflict','ONLINE_SHARED',[-4.6078,-5.3036,-3.9494])]
    for subset,right,expected_values in expected_pairs:
        row=paired[(paired.subset==subset)&(paired.scenario=='all')&(paired.capacity=='all')&
                   (paired.left=='AD')&(paired.right==right)].iloc[0]
        actual=[row.mean_difference,row.ci_low,row.ci_high]
        assert [f'{v:.4f}' for v in actual]==[f'{v:.4f}' for v in expected_values],(right,actual)
    orders=summary[(summary.scenario=='A')&(summary.method=='AD')][['capacity','mean_q1','mean_q2']]
    assert [[f'{v:.2f}' for v in row] for row in orders[['mean_q1','mean_q2']].to_numpy()]==[['6.03','62.64'],['41.16','79.14'],['56.49','96.12']]
    overall=frame.groupby('method').regret.mean().reindex(METHODS)*100
    result=dict(status='passed',table9_cells_matched=60,manuscript_paired_intervals_matched=3,
                manuscript_order_pairs_matched=3,overall_mean_regret_percent=overall.to_dict(),
                conflict_instances=int(frame.drop_duplicates('instance_id').ad_conflict.sum()))
    save_json(output/'paper_result_check.json',result)
    return result


def calibrate_saa(output):
    grid=np.arange(101,dtype=float)/100
    weights=np.array([(a,b) for a in grid for b in grid])
    sums=np.zeros((len(weights),4,3))
    instances=samples('calibration')
    for number,instance in enumerate(instances,1):
        problem=saa.InstanceProblem(instance)
        for k,cap in enumerate(core.CAPACITIES):
            q1,q2,_,_=problem.solve(weights,cap)
            truth=core.oracle(cap)['cost']
            sums[:,'ABCD'.index(instance['scenario']),k]+=(saa.costs(q1,q2)-truth)/truth
        if number%40==0: print(f'SAA-D calibration {number}/{len(instances)}',flush=True)
    means=sums/100
    scores=means.mean(axis=(1,2))
    chosen=int(np.flatnonzero(scores<=scores.min()+1e-10)[0])
    frame=pd.DataFrame(dict(omega1=weights[:,0],omega2=weights[:,1],mean_regret=scores))
    for j,s in enumerate('ABCD'):
        for k,cap in enumerate(core.CAPACITIES):frame[f'regret_{s}_{int(cap)}']=means[:,j,k]
    frame.to_csv(output/'calibration/SAA_D_candidates.csv',index=False)
    return weights[chosen].tolist(),float(scores[chosen])


def calibrate(output,workers=1,models=('AD','AM','DRO_S','SAA_D')):
    (output/'calibration').mkdir(exist_ok=True)
    params=parameters()
    scores={}
    with ProcessPoolExecutor(max_workers=workers,initializer=calibration_code.initialize_worker,
                             initargs=(samples('calibration'),[])) as pool:
        for model in models:
            if model!='SAA_D':
                selected=calibration_code.calibrate_model(output,model,pool)
                params[model],scores[model]=selected['params'],selected['score']
    if 'SAA_D' in models:
        params['SAA_D'],scores['SAA_D']=calibrate_saa(output)
    save_json(output/'recalibrated_parameters.json',dict(parameters=params,scores=scores,
        recalibrated_models=models,remaining_models='copied from frozen manuscript configuration'))
    return dict(status='completed',parameters=params,scores=scores)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['report','verify','smoke','evaluate','calibrate'])
    parser.add_argument('--output',type=Path,default=HERE/'outputs')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--parameters',type=Path)
    parser.add_argument('--input-results',type=Path)
    parser.add_argument('--models',nargs='+',choices=['AD','AM','DRO_S','SAA_D'],default=['AD','AM','DRO_S','SAA_D'])
    args=parser.parse_args()
    output=args.output.resolve()
    for protected in ('results','reference','data','configs','calibration'):
        if output==HERE/protected or HERE/protected in output.parents:
            raise ValueError('Output must not overwrite archived inputs.')
    output.mkdir(parents=True,exist_ok=True)
    if args.stage=='report':result=report(output,args.input_results)
    elif args.stage=='verify':result=verify(output)
    elif args.stage=='smoke':result=smoke(output,args.parameters)
    elif args.stage=='evaluate':
        frame=evaluate(output,args.workers,config=args.parameters)
        result=compare_solutions(frame) if args.parameters is None else dict(rows=len(frame))
        save_json(output/'evaluation_comparison.json',result)
    else:result=calibrate(output,args.workers,args.models)
    print(json.dumps(calibration_code.clean(result),indent=2))


if __name__=='__main__':
    main()
