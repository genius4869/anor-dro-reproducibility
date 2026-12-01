"""Portable runner for the three robustness experiments in Figures 6--8."""
from pathlib import Path
import argparse, hashlib, json, shutil, time
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import r13_tuned_core as shape_core
import r13_conditional_core as reliability_core
import r14_core as size_core

METHODS=['AD','AM','DRO_S','SAA_D','SAA_S']

def read_json(p): return json.loads(Path(p).read_text(encoding='utf8'))
def save_json(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def read_lines(p): return [json.loads(s) for s in Path(p).read_text(encoding='utf8').splitlines() if s.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cells_for(kind):
 values=size_core.design_cells() if kind=='size' else reliability_core.design_cells() if kind=='reliability' else [c for c in shape_core.design_cells() if c['experiment']=='II']
 return {c['cell_id']:c for c in values}
def group_for(row,alpha,kind): return row['group_id'] if kind=='size' else row['scenario'] if kind=='reliability' else f'II_shape_a{round(alpha*100)}'
def solve_one(method,row,alpha,params,kind):
 internal='WSAA_D' if method=='SAA_D' else method
 if kind=='size':return size_core.solve_one(internal,row['platform'],row['retailer'],alpha,params)
 return reliability_core.solve_one(internal,row['platform'],row['retailer'],alpha,params)
def regenerate(row,kind,cells):
 c=cells[row['cell_id']]
 if kind=='size':
  p=c['platform'].sample(size_core.sample_rng(row['split'],row['cell_index'],row['trial'],0),15)
  r=c['retailer'].sample(size_core.sample_rng(row['split'],row['cell_index'],row['trial'],1),100)[:row['nr']]
 else:
  p=c['platform'].sample(shape_core.sample_rng(row['purpose'],row['cell_index'],row['trial'],0),15)
  r=c['retailer'].sample(shape_core.sample_rng(row['purpose'],row['cell_index'],row['trial'],1),10)
 return np.asarray(p),np.asarray(r)

def verify(root,kind):
 config=read_json(root/'config.json');d=pd.read_csv(root/'results/results.csv');cells=cells_for(kind)
 test=read_lines(root/'data/instances.jsonl');cal=read_lines(root/'data/calibration_instances.jsonl')
 assert len(test)==config['test_information_rows'] and len(cal)==config['calibration_rows'] and len(d)==config['results_rows']
 assert set(d.method)==set(METHODS) and (d.status=='optimal').all()
 assert not d.duplicated(['instance_id','alpha','method']).any()
 assert not {r['sample_sha256'] for r in test}&{r['sample_sha256'] for r in cal}
 max_sample_error=0.
 for row in test+cal:
  p,r=regenerate(row,kind,cells);x=np.r_[p,r];expected=np.r_[row['platform'],row['retailer']]
  max_sample_error=max(max_sample_error,float(np.max(abs(x-expected))))
  assert np.all(x>=0) and np.all(x<=200)
  assert shape_core.sample_digest(row['platform'],row['retailer'])==row['sample_sha256']
 assert max_sample_error<1e-10
 max_cost_error=max_regret_error=0.
 for (cid,a),g in d.groupby(['cell_id','alpha']):
  law=cells[cid]['target'];cost=law.cost(g.q.to_numpy(),4*(1-a),4*a);oracle=float(law.cost(law.ppf(a),4*(1-a),4*a))
  max_cost_error=max(max_cost_error,float(np.max(abs(cost-g.cost))))
  max_regret_error=max(max_regret_error,float(np.max(abs((cost-oracle)/oracle-g.regret))))
 assert max_cost_error<1e-6 and max_regret_error<1e-7
 config.update(passed=True,regenerated_calibration_and_test=True,calibration_test_disjoint=True,max_sample_error=max_sample_error,max_cost_error=max_cost_error,max_regret_error=max_regret_error)
 save_json(root/'outputs/verification.json',config);print(json.dumps(config))

def evaluate(root,kind,smoke=False,limit=None):
 samples=read_lines(root/'data/instances.jsonl');cells=cells_for(kind);frozen=read_json(root/'calibration/frozen_parameters.json')['parameters']
 if smoke:
  selected={}
  for r in samples:selected.setdefault((r['cell_id'],r.get('nr')),r)
  samples=list(selected.values())
 if limit:samples=samples[:limit]
 rows=[]
 for row in samples:
  for alpha in ((.6,.9) if kind=='shape' else (.6,)):
   group=group_for(row,alpha,kind);law=cells[row['cell_id']]['target'];oq=float(law.ppf(alpha));oc=float(law.cost(oq,4*(1-alpha),4*alpha))
   for method in METHODS:
    base={k:v for k,v in row.items() if k not in ('platform','retailer','evaluation_groups')};base.update(alpha=alpha,method=method,calibration_group=group,parameters=json.dumps(frozen[group][method]),oracle_q=oq,oracle_cost=oc)
    try:
     out=solve_one(method,row,alpha,frozen[group][method],kind)
     q=float(out['q']);cost=float(law.cost(q,4*(1-alpha),4*alpha));diag=out.get('diagnostics',{})
     base.update(status=out['status'],q=q,cost=cost,regret=(cost-oc)/oc,robust_cost=out['robust_cost'],selected_robust_cost=out['selected_robust_cost'],repair_budget=diag.get('repair_budget',0),repair_triggered=diag.get('repair_triggered',False),diagnostics=json.dumps(diag),error='',elapsed_seconds=out.get('elapsed_seconds'))
    except Exception as e:base.update(status='failed',error=f'{type(e).__name__}: {e}')
    rows.append(base)
 result=pd.DataFrame(rows);path=root/'outputs'/('smoke_results.csv' if smoke else 'evaluated_results.csv');result.to_csv(path,index=False)
 assert (result.status=='optimal').all(),str(result[result.status!='optimal'][['instance_id','method','error']])
 expected=pd.read_csv(root/'results/results.csv');joined=result.merge(expected,on=['instance_id','alpha','method'],suffixes=('_new','_saved'),validate='one_to_one')
 errors={c:float(abs(joined[c+'_new']-joined[c+'_saved']).max()) for c in ['q','cost','regret','robust_cost']}
 assert len(joined)==len(result) and errors['q']<1e-5 and errors['cost']<1e-5 and errors['robust_cost']<1e-5,errors
 report=dict(passed=True,rows=len(result),sample_instances=len(samples),max_absolute_errors=errors)
 save_json(root/'outputs'/('smoke_verification.json' if smoke else 'evaluation_verification.json'),report);print(json.dumps(report))

def subsets(kind,d):
 if kind=='reliability':
  yield 'Overall',d,'总体'
  for s,g in d.groupby('scenario'):
   yield s,g,s
   for f,h in g.groupby('family'):yield s+'_'+f,h,s+'_'+f
   for t,h in g.groupby('intensity'):yield f'{s}_theta{t}',h,f'{s}_theta{t}'
  for c,g in d.groupby('cell_id'):yield 'cell_'+c,g,'明细_'+c
 elif kind=='shape':
  yield 'Across-alpha overall',d,'跨alpha_总体'
  for a,g in d.groupby('alpha'):
   yield f'alpha{a}_overall',g,f'alpha{a}_总体'
   for s,h in g.groupby('shape'):yield f'alpha{a}_{s}',h,f'alpha{a}_{s}'
   for c,h in g.groupby('cell_id'):yield f'alpha{a}_cell_'+c,h,f'alpha{a}_明细_'+c
 else:
  for nr,g in d.groupby('nr'):
   yield f'NR{nr}_overall',g,f'NR{nr}_总体'
   for t,h in g.groupby('theta'):
    yield f'NR{nr}_theta{t}',h,f'NR{nr}_theta{t}'
    for f,z in h.groupby('family'):yield f'NR{nr}_theta{t}_{f}',z,f'NR{nr}_theta{t}_{f}'

def bootstrap(values,strata,key):
 rng=np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16],16));boot=np.zeros((10000,values.shape[1]));n=len(values)
 for s in np.unique(strata):
  x=values[strata==s];k=len(x)
  for start in range(0,10000,200):
   ix=rng.integers(k,size=(min(200,10000-start),k));boot[start:start+len(ix)]+=x[ix].sum(axis=1)/n
 return boot

def report(root,kind):
 d=pd.read_csv(root/'results/results.csv');summaries=[];paired=[];keyprefix={'reliability':'1.3_来源可靠性','shape':'1.3_分布形态','size':'1.4_样本量'}[kind]
 for label,rows,seedlabel in subsets(kind,d):
  agg=rows.groupby(['instance_id','method'])[['cost','regret']].mean().reset_index();meta=rows.groupby('instance_id').cell_id.first();ids=sorted(agg.instance_id.unique());methods=sorted(METHODS)
  cost=agg.pivot(index='instance_id',columns='method',values='cost').loc[ids,methods];regret=agg.pivot(index='instance_id',columns='method',values='regret').loc[ids,methods]
  assert not cost.isna().any().any();boots=bootstrap(np.c_[cost.to_numpy(),regret.to_numpy()],meta.loc[ids].to_numpy(),keyprefix+seedlabel);m=len(methods)
  for model in methods:
   v=rows[rows.method==model];summaries.append(dict(cohort=label,method=model,n_information=len(ids),n_cases=len(v),mean_cost=v.cost.mean(),mean_regret=v.regret.mean(),q95_regret=v.regret.quantile(.95)))
  for a,b in [(a,b) for a in ['AD','AM','DRO_S'] for b in ['SAA_D','SAA_S']]:
   ia,ib=methods.index(a),methods.index(b);diff=cost[a]-cost[b];tol=1e-7+1e-9*np.maximum(abs(cost[a]),abs(cost[b]));win=int((diff < -tol).sum());loss=int((diff>tol).sum());ties=len(ids)-win-loss
   ci=np.quantile(boots[:,ia]-boots[:,ib],[.025,.975]);ri=np.quantile(boots[:,m+ia]-boots[:,m+ib],[.025,.975]);paired.append(dict(cohort=label,method=a,reference=b,n_information=len(ids),mean_cost_difference=float(diff.mean()),cost_ci_lower=ci[0],cost_ci_upper=ci[1],mean_regret_difference=float((regret[a]-regret[b]).mean()),regret_ci_lower=ri[0],regret_ci_upper=ri[1],win=win,tie=ties,loss=loss,sign_p=binomtest(win,win+loss).pvalue if win+loss else 1.))
 pd.DataFrame(summaries).to_csv(root/'outputs/summary.csv',index=False);pd.DataFrame(paired).to_csv(root/'outputs/paired.csv',index=False)
 from plots import draw
 plotted=draw(root,kind,pd.DataFrame(summaries))
 reference=pd.read_csv(root/'reference/figure_data.csv');assert list(plotted.columns)==list(reference.columns)
 for c in reference:
  if pd.api.types.is_numeric_dtype(reference[c]):assert np.max(abs(plotted[c]-reference[c]))<1e-8,(c,plotted[c],reference[c])
  else:assert (plotted[c]==reference[c]).all(),c
 save_json(root/'outputs/report_verification.json',dict(passed=True,figure_values=len(reference),max_figure_error=float(abs(plotted.mean_regret_pct-reference.mean_regret_pct).max()),bootstrap_replicates=10000,bootstrap_unit='information instance; alpha paired before resampling',strata='original simulation cell',sign_test='two-sided; unadjusted descriptive p-values'))
 print('Report and figure match:',kind,len(reference),'values')

def calibrate(root,kind,workers,prepare_only):
 work=root/'outputs/calibration_run';(work/'data').mkdir(parents=True,exist_ok=True);(work/'calibration').mkdir(exist_ok=True)
 shutil.copy2(root/'data/calibration_instances.jsonl',work/'data/calibration_instances.jsonl');shutil.copy2(root/'calibration/groups.json',work/'calibration/groups.json')
 if kind=='reliability':
  import r13_conditional_search as search
  for p in (root/'calibration/anchors').glob('*.json'):shutil.copy2(p,work/'calibration'/p.name)
  search.prepare(work);search.initialize_worker(work)
  if not prepare_only:search.search(work,workers)
 elif kind=='size':
  import r14_search as search
  search.prepare(work);search.initialize_worker(work)
  if not prepare_only:search.search(work,workers)
 else:
  import r13_radius_calibration as radius
  import r13_calibration as joint
  radius.initialize_worker(work/'data/calibration_instances.jsonl')
  groups=read_json(work/'calibration/groups.json')
  for group in groups:radius.group_samples(group,radius.WORKER_ROWS)
  if not prepare_only:
   radius.calibrate(work,workers)
   previous=read_json(work/'calibration/selected_parameters.json')
   jointwork=root/'outputs/joint_calibration_run';(jointwork/'data').mkdir(parents=True,exist_ok=True);(jointwork/'calibration').mkdir(exist_ok=True)
   shutil.copy2(work/'data/calibration_instances.jsonl',jointwork/'data/calibration_instances.jsonl');shutil.copy2(work/'calibration/groups.json',jointwork/'calibration/groups.json');save_json(jointwork/'calibration/previous_parameters.json',previous)
   joint.calibrate(jointwork,workers);frozen=read_json(jointwork/'calibration/selected_parameters.json');samples=read_lines(work/'data/calibration_instances.jsonl');cells=cells_for(kind);scores=[]
   for group in groups:
    a=group['alpha'];best=None
    for omega in np.linspace(0,1,101):
     regret=[]
     for row in samples:
      law=cells[row['cell_id']]['target'];oc=float(law.cost(law.ppf(a),4*(1-a),4*a));q=reliability_core.weighted_saa_solution(row['platform'],row['retailer'],a,float(omega))['q'];regret.append((float(law.cost(q,4*(1-a),4*a))-oc)/oc)
     score=float(np.mean(regret));scores.append(dict(group=group['group_id'],omega=omega,score=score))
     if best is None or score<best[0]-1e-10:best=(score,float(omega))
    frozen['parameters'][group['group_id']]['WSAA_D']=[best[1]]
   pd.DataFrame(scores).to_csv(jointwork/'calibration/saa_candidates.csv',index=False);save_json(work/'calibration/selected_parameters.json',frozen)
 if not prepare_only:
  frozen=read_json(work/'calibration/selected_parameters.json')['parameters']
  for p in frozen.values():p['SAA_D']=p.pop('WSAA_D');p['SAA_S']=[]
  save_json(root/'outputs/recalibrated_parameters.json',dict(parameters=frozen,note='Fresh calibration output; archived manuscript parameters are unchanged.'))
 save_json(root/'outputs/calibration_preflight.json',dict(passed=True,prepare_only=prepare_only,calibration_rows=len(read_lines(work/'data/calibration_instances.jsonl')),output=str(work.relative_to(root))))
 print('Calibration preflight passed' if prepare_only else 'Calibration completed')

def main(root,kind):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['report','verify','smoke','evaluate','calibrate','generate']);p.add_argument('--workers',type=int,default=4);p.add_argument('--prepare-only',action='store_true');p.add_argument('--limit',type=int)
 a=p.parse_args();root=Path(root);(root/'outputs').mkdir(exist_ok=True)
 if a.stage=='verify':verify(root,kind)
 elif a.stage in ('smoke','evaluate'):evaluate(root,kind,a.stage=='smoke',a.limit)
 elif a.stage=='report':report(root,kind)
 elif a.stage=='calibrate':calibrate(root,kind,a.workers,a.prepare_only)
 else:
  cells=cells_for(kind)
  for name in ['calibration_instances.jsonl','instances.jsonl']:
   rows=read_lines(root/'data'/name)
   for row in rows:
    p,r=regenerate(row,kind,cells);row['platform']=p.tolist();row['retailer']=r.tolist();row['sample_sha256']=shape_core.sample_digest(p,r)
   (root/'outputs'/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
  print('Regenerated samples under outputs')
