"""Portable reproduction of manuscript Tables 7 and 8.

Frozen data/results are read only. All commands write into the module's outputs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import time
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import t, binomtest
from .laws import Law, source_law, discrepancy, ks
from .supplement_exact_solvers import (solve_ad, solve_am, mean_range,
    fixed_q_primal_ad, fixed_q_primal_am)
from .hard_intersection_solver import solve_hard_intersection, fixed_q_hard_primal

EP=.08*math.sqrt(math.log(16/.025)/30)
ER=.32*math.sqrt(math.log(11/.025)/20)
EM=.21*math.sqrt(math.log(11/.05)/20)

def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')

def target(experiment,family):
    return Law(family,50,20,0.,np.inf if experiment=='original' else 200.)

def quantiles(p,r,weights):
    x=np.r_[p,r]; order=np.argsort(x,kind='stable'); w=np.asarray(weights)[:,None]
    mass=np.where(order[None,:]<len(p),w/len(p),(1-w)/len(r))
    return x[order][np.argmax(np.cumsum(mass,axis=1)>=.6-1e-12,axis=1)]

def sample_arrays(g):
    return tuple(g[g.source==s].sort_values('sample_index').value.to_numpy() for s in ['platform','retailer'])

def stable_seed(base,*parts):
    digest=hashlib.md5('|'.join(str(x) for x in parts).encode()).hexdigest()
    return int(base+int(digest[:8],16)%1_000_000_000)

def positive_normal(rng,n,mu,sd):
    values=[]
    while len(values)<n:
        draw=rng.normal(mu,sd,size=max((n-len(values))*2,16))
        values.extend(draw[draw>=0].tolist())
    return np.asarray(values[:n])

def base_sample(rng,n,family,mu,sd):
    if family=='normal':return positive_normal(rng,n,mu,sd)
    sig2=math.log(1+(sd/mu)**2)
    return rng.lognormal(math.log(mu)-sig2/2,math.sqrt(sig2),size=n)

def regenerate_samples(experiment,calibration=False):
    """Reproduce the saved random streams, including the historical rejection sampler."""
    rows=[]; ci=0
    for theta in [0.,.3]:
        for family in ['normal','lognormal']:
            for direction in ([1] if theta==0 else [-1,1]):
                n=200 if theta==0 else 100
                if experiment=='original':
                    split='r25_r11_wsaa_calibration' if calibration else 'shift_sensitivity'
                    seed0=20261117 if calibration else 20260806
                    seed1=stable_seed(seed0,split,family,.6,theta,direction,15,10,20.,None,None,'shift',theta)
                    seed=stable_seed(seed1,'shift_stress',split,family,theta,direction,15,10,n,50.,20.)
                    rng=np.random.default_rng(seed)
                    ps=[];rs=[]
                    for _ in range(n):
                        ps.append(base_sample(rng,15,family,50*(1-.25*direction*theta),20*(1+.2*theta)))
                        rs.append(base_sample(rng,10,family,50*(1-direction*theta),20*(1+.5*theta)))
                else:
                    pl=source_law(family,theta,direction,'platform');rl=source_law(family,theta,direction,'retailer')
                    if calibration:
                        rng=np.random.default_rng(np.random.SeedSequence([20261117,25,11,1,ci]))
                        ps=pl.ppf(rng.random((n,15)));rs=rl.ppf(rng.random((n,10)))
                    else:
                        rng=np.random.default_rng(stable_seed(20261108,'r1_bounded',family,theta,direction))
                        ps=[];rs=[]
                        for _ in range(n):
                            ps.append(pl.ppf(rng.random(15)));rs.append(rl.ppf(rng.random(10)))
                for trial,(p,r) in enumerate(zip(ps,rs)):
                    ident=('calibration|' if calibration else '')+f'{experiment}|{family}|{theta}|{direction}|{trial:04d}'
                    for source,values in [('platform',p),('retailer',r)]:
                        rows.extend(dict(instance_id=ident,experiment=experiment,family=family,theta=theta,direction=direction,trial=trial,source=source,sample_index=j,value=float(v)) for j,v in enumerate(values))
                ci+=1
    return pd.DataFrame(rows)

def calibrate(folder,config,out):
    samples=pd.read_csv(folder/'data/calibration_samples.csv');grid=np.arange(101)/100
    losses=[];costs=[]
    for _,g in samples.groupby('instance_id',sort=False):
        p,r=sample_arrays(g);law=target(config['experiment'],g.family.iloc[0]);opt=law.cost(float(law.ppf(.6)))
        values=np.array([law.cost(q) for q in quantiles(p,r,grid)])
        costs.append(values);losses.append((values-opt)/opt)
    scores=pd.DataFrame(dict(omega=grid,mean_cost=np.mean(costs,axis=0),mean_regret=np.mean(losses,axis=0)))
    best=float(scores[scores.mean_regret<=scores.mean_regret.min()+1e-10].omega.min())
    scores['selected']=scores.omega==best;scores.to_csv(out/'calibration_scores.csv',index=False)
    assert abs(best-config['saa_platform_weight'])<1e-12
    dump(out/'calibration_check.json',dict(selected_omega=best,expected_omega=config['saa_platform_weight'],n=800,grid_points=101,status='passed'))
    print(f'Independent calibration reproduced omega={best:.2f} on 800 instances.')

def solve_instance(g,config):
    p,r=sample_arrays(g);meta=g.iloc[0];ex=config['experiment'];law=target(ex,meta.family)
    upper=max(200.,float(max(p.max(),r.max()))) if ex=='original' else 200.
    delta=max(ks(p,r)-EP-ER,0.);width=.75*t.ppf(.975,14)*np.std(p,ddof=1)/math.sqrt(15)
    lo,hi=mean_range(r,upper,EM);gp=max(lo-(p.mean()+width),0.);gm=max(p.mean()-width-hi,0.)
    common=dict(instance_id=meta.instance_id,experiment=ex,family=meta.family,theta=float(meta.theta),direction=int(meta.direction),trial=int(meta.trial),upper=upper,
                baseline_conflict_ad=delta>1e-10,baseline_conflict_am=max(gp,gm)>1e-8,
                baseline_ad_gap=delta,baseline_am_gap_plus=gp,baseline_am_gap_minus=gm,
                true_q=float(law.ppf(.6)),target_mean=law.mean)
    common['true_cost']=law.cost(common['true_q']);specs=[('AD_Tuned',EP,ER,np.nan)]
    if ex=='original':specs.append(('Online_Equal',EP+.55*delta,ER+.55*delta,np.nan))
    else:
        _,bp,_,bm=discrepancy(law,source_law(meta.family,float(meta.theta),int(meta.direction),'platform'))
        _,br,_,_=discrepancy(law,source_law(meta.family,float(meta.theta),int(meta.direction),'retailer'))
        specs += [('AD_Stat',min(1.,bp+math.sqrt(math.log(80)/30)),min(1.,br+math.sqrt(math.log(80)/20)),np.nan),
                  ('AM_Tuned',np.nan,EM,width),('AM_Stat',np.nan,min(1.,br+math.sqrt(math.log(80)/20)),bm+200*math.sqrt(math.log(80)/30))]
    rows=[]
    for method,ep,er,w in specs:
        start=time.perf_counter()
        if method.startswith('AD'):
            sol=solve_ad(p,r,upper,1.6,2.4,ep,er);budget=sol['gamma'];trigger=sol['conflict_gap']>1e-10
        elif method.startswith('AM'):
            sol=solve_am(p,r,upper,1.6,2.4,er,w);budget=sol['gamma'];trigger=max(sol['gap_plus'],sol['gap_minus'])>1e-8
        else:
            sol=solve_hard_intersection(p,r,upper,1.6,2.4,ep,er);budget=1.1*delta;trigger=delta>1e-10
        value=law.cost(sol['q'])
        rows.append(dict(common,method=method,eps_p=ep,eps_r=er,mean_width=w,q=sol['q'],robust_cost=sol['robust_cost'],selected_robust_cost=sol['selected_robust_cost'],
                         cost=value,regret=(value-common['true_cost'])/common['true_cost'],repair_budget=budget,repair_triggered=trigger,status='optimal',seconds=time.perf_counter()-start))
    q=float(quantiles(p,r,[config['saa_platform_weight']])[0]);value=law.cost(q)
    rows.append(dict(common,method='SAA-D',q=q,cost=value,regret=(value-common['true_cost'])/common['true_cost'],omega=config['saa_platform_weight'],repair_budget=0.,repair_triggered=False,status='optimal'))
    return rows

def evaluate(folder,config,out,smoke=False):
    samples=pd.read_csv(folder/'data/test_samples.csv');saved=pd.read_csv(folder/'results/trial_results.csv')
    if smoke:
        # First sample in each family/intensity/direction, plus each model's first conflict in every setting.
        meta=saved.drop_duplicates('instance_id');ids=set(meta.groupby(['family','theta','direction'],sort=False).head(1).instance_id)
        for col in ['baseline_conflict_ad','baseline_conflict_am']:
            ids.update(meta[meta[col]].groupby(['family','theta'],sort=False).head(1).instance_id)
        samples=samples[samples.instance_id.isin(ids)]
    rows=[];primal_errors=[]
    for number,(_,g) in enumerate(samples.groupby('instance_id',sort=False),1):
        instance_rows=solve_instance(g,config);rows.extend(instance_rows)
        if smoke:
            p,r=sample_arrays(g)
            for rr in instance_rows:
                if rr['method']=='SAA-D':continue
                if rr['method'].startswith('AD'):
                    independent=fixed_q_primal_ad(rr['q'],p,r,rr['upper'],1.6,2.4,rr['eps_p'],rr['eps_r'])
                elif rr['method'].startswith('AM'):
                    independent=fixed_q_primal_am(rr['q'],p,r,rr['upper'],1.6,2.4,rr['eps_r'],rr['mean_width'])
                else:
                    independent=fixed_q_hard_primal(rr['q'],p,r,rr['upper'],1.6,2.4,rr['eps_p'],rr['eps_r'])
                error=abs(independent['worst_cost']-rr['selected_robust_cost']);primal_errors.append(error)
                assert error<1e-6*max(1.,abs(rr['robust_cost'])),(rr['instance_id'],rr['method'],error)
        if number%100==0:print(f'Solved {number} information instances.',flush=True)
    result=pd.DataFrame(rows);result.to_csv(out/('smoke_results.csv' if smoke else 'evaluated_results.csv'),index=False)
    matched=result.merge(saved,on=['instance_id','method'],suffixes=('_new','_saved'),validate='one_to_one')
    errors={key:float((matched[key+'_new']-matched[key+'_saved']).abs().max()) for key in ['q','cost','regret','robust_cost']}
    assert errors['q']<1e-5 and errors['cost']<1e-5 and errors['regret']<1e-6,errors
    assert errors['robust_cost']<1e-6,errors
    audit=dict(stage='smoke' if smoke else 'evaluate',instances=result.instance_id.nunique(),decisions=len(result),maximum_errors=errors,status='passed')
    if smoke:audit.update(independent_probability_lp_checks=len(primal_errors),maximum_primal_dual_error=max(primal_errors))
    dump(out/('smoke_check.json' if smoke else 'evaluation_check.json'),audit);print(json.dumps(audit,indent=2))

def strata_ci(differences,meta,key):
    seed=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed);boot=np.zeros((10000,differences.shape[1]));meta=meta.reset_index(drop=True)
    for _,idx in meta.groupby(['family','theta','direction']).groups.items():
        vals=differences[np.asarray(idx)];n=len(vals)
        for start in range(0,10000,500):
            picks=rng.integers(n,size=(500,n));boot[start:start+500]+=vals[picks].sum(axis=1)
    return np.quantile(boot/len(differences),[.025,.975],axis=0)

def report(folder,config,out):
    df=pd.read_csv(folder/'results/trial_results.csv');base=df[df.method=='SAA-D'].set_index('instance_id')
    costs=df.pivot(index='instance_id',columns='method',values='cost').loc[base.index]
    summaries=[];pairs=[];paper=[];panels=['AD'] if config['experiment']=='original' else ['AD','AM']
    for panel in panels:
        methods=['AD_Tuned','Online_Equal','SAA-D'] if config['experiment']=='original' else [panel+'_Stat',panel+'_Tuned','SAA-D']
        for subset in ['all','conflict','nonconflict']:
            flags=base['baseline_conflict_'+panel.lower()].astype(bool)
            mask=pd.Series(True,index=base.index) if subset=='all' else flags if subset=='conflict' else ~flags
            for fam,theta in [('all','all'),('all',0.),('all',.3)]+[(f,t) for f in ['normal','lognormal'] for t in [0.,.3]]:
                selected=mask.copy()
                if fam!='all':selected&=base.family==fam
                if theta!='all':selected&=base.theta==theta
                ids=base.index[selected];n=len(ids)
                if not n:continue
                common=dict(subset=subset,family=fam,theta=str(theta),n=n)
                y=costs.loc[ids];truth=base.loc[ids,'true_cost'].to_numpy()
                for method in methods:
                    raw=df[(df.instance_id.isin(ids))&(df.method==method)];reg=(y[method].to_numpy()-truth)/truth
                    summaries.append(dict(common,panel=panel,method=method,mean_cost=y[method].mean(),mean_regret=reg.mean(),q95_regret=np.quantile(reg,.95),mean_q=raw.q.mean(),repair_rate=raw.repair_triggered.astype(float).mean(),mean_budget=raw.repair_budget.mean(),failures=int((raw.status!='optimal').sum())))
                comparisons=[(methods[0],methods[1]),(methods[0],'SAA-D'),(methods[1],'SAA-D')]
                differences=np.column_stack([y[a]-y[b] for a,b in comparisons])
                ci=strata_ci(np.c_[differences,differences/truth[:,None]],base.loc[ids],str(common))
                for j,(a,b) in enumerate(comparisons):
                    dd=differences[:,j];tol=1e-7+1e-9*np.maximum(abs(y[a]),abs(y[b]));win=int((dd < -tol).sum());loss=int((dd > tol).sum())
                    pairs.append(dict(common,panel=panel,method=a,reference=b,mean_cost_difference=dd.mean(),ci_low=ci[0,j],ci_high=ci[1,j],mean_regret_difference=np.mean(dd/truth),regret_ci_low=ci[0,j+3],regret_ci_high=ci[1,j+3],wins=win,ties=n-win-loss,losses=loss,sign_p=binomtest(win,win+loss,.5).pvalue if win+loss else 1.))
                if subset=='conflict' and fam!='all':
                    item=dict(panel=panel,family=fam,theta=theta,n=n)
                    for method in methods:item[method]=100*float(((y[method].to_numpy()-truth)/truth).mean())
                    if config['experiment']=='original':item.update(ci_low_pp=100*ci[0,3],ci_high_pp=100*ci[1,3])
                    paper.append(item)
    table=pd.DataFrame(paper);table.to_csv(out/'paper_table.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'summary_all_subsets.csv',index=False);pd.DataFrame(pairs).to_csv(out/'paired_statistics.csv',index=False)
    # Published two-decimal means and cohort sizes are the archival acceptance criteria.
    for expected in config['expected_table']:
        if config['experiment']=='original':
            family,theta,n,*numbers=expected;row=table[(table.family==family)&(table.theta==theta)].iloc[0];columns=['AD_Tuned','Online_Equal','SAA-D']
        else:
            panel,family,theta,n,*numbers=expected;row=table[(table.panel==panel)&(table.family==family)&(table.theta==theta)].iloc[0];columns=[panel+'_Stat',panel+'_Tuned','SAA-D']
        assert row.n==n
        for column,number in zip(columns,numbers):assert abs(round(float(row[column]),2)-number)<1e-8,(column,row[column],number)
    if config['experiment']=='original':
        reference=pd.read_csv(folder/'results/reference_paired_statistics.csv')
        published=reference[(reference.subset=='conflict')&(reference.family!='all')&(reference.method=='AD_Tuned')&(reference.reference=='Online_Equal')]
        for _,r in published.iterrows():
            q=table[(table.family==r.family)&(table.theta==float(r.theta))].iloc[0]
            assert abs(q.ci_low_pp-100*r.regret_ci_low)<1e-9 and abs(q.ci_high_pp-100*r.regret_ci_high)<1e-9
    dump(out/'report_check.json',dict(status='passed',paper_table=7 if config['experiment']=='original' else 8,rows=len(table),matches_published_rounded_means=True))
    print(table.to_string(index=False));print('Published table means and counts match.')

def verify(folder,config,out):
    df=pd.read_csv(folder/'results/trial_results.csv');samples=pd.read_csv(folder/'data/test_samples.csv');cal=pd.read_csv(folder/'data/calibration_samples.csv')
    assert df.instance_id.nunique()==samples.instance_id.nunique()==cal.instance_id.nunique()==800
    assert len(samples)==len(cal)==20000
    assert not df.duplicated(['instance_id','method']).any()
    assert (df.status=='optimal').all() and np.isfinite(df[['q','cost','regret']]).all().all()
    assert not set(samples.instance_id)&set(cal.instance_id)
    checks={}
    for stage,stored in [('test',samples),('calibration',cal)]:
        generated=regenerate_samples(config['experiment'],stage=='calibration');keys=['instance_id','source','sample_index']
        merged=stored.merge(generated,on=keys,suffixes=('_saved','_new'),validate='one_to_one')
        error=float((merged.value_saved-merged.value_new).abs().max());assert error<1e-10,(stage,error)
        checks[stage+'_sample_regeneration_error']=error
    cost_error=0.;gap_error=0.;conflicts={'AD':0,'AM':0}
    refs=df[df.method=='SAA-D'].set_index('instance_id')
    for ident,g in samples.groupby('instance_id',sort=False):
        p,r=sample_arrays(g);row=refs.loc[ident];gap=max(ks(p,r)-EP-ER,0.)
        gap_error=max(gap_error,abs(gap-row.baseline_ad_gap));conflicts['AD']+=int(gap>1e-10)
        width=.75*t.ppf(.975,14)*np.std(p,ddof=1)/math.sqrt(15);lo,hi=mean_range(r,row.upper,EM)
        conflict=max(lo-p.mean()-width,p.mean()-width-hi)>1e-8;conflicts['AM']+=int(conflict)
        assert conflict==bool(row.baseline_conflict_am)
        law=target(config['experiment'],row.family)
        for rr in df[df.instance_id==ident].itertuples():cost_error=max(cost_error,abs(law.cost(rr.q)-rr.cost))
    assert cost_error<1e-7 and gap_error<1e-10
    assert conflicts['AD']==(734 if config['experiment']=='original' else 717)
    if config['experiment']=='bounded':assert conflicts['AM']==46
    integral_error=0.
    for family in ['normal','lognormal']:
        law=target(config['experiment'],family)
        for q in [0.,float(law.ppf(.6)),100.,200.]:
            val=quad(lambda x:1.6*(q-x)*law.pdf(x),0,q,epsabs=1e-9)[0]+quad(lambda x:2.4*(x-q)*law.pdf(x),q,law.upper,epsabs=1e-9)[0]
            integral_error=max(integral_error,abs(val-law.cost(q)))
    assert integral_error<1e-6
    checks.update(status='passed',instances=800,test_observations=20000,calibration_observations=20000,decision_rows=len(df),conflict_counts=conflicts,maximum_cost_recalculation_error=cost_error,maximum_gap_error=gap_error,maximum_quadrature_error=integral_error)
    dump(out/'verification.json',checks);print(json.dumps(checks,indent=2))

def main(folder):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['report','verify','smoke','evaluate','calibrate','generate'])
    parser.add_argument('--output',type=Path,default=folder/'outputs')
    args=parser.parse_args();out=args.output.resolve()
    for name in ['results','data','config','verification']:
        protected=folder/name
        if out==protected or protected in out.parents:raise ValueError('Choose an output directory other than frozen inputs/results.')
    out.mkdir(parents=True,exist_ok=True)
    config=json.loads((folder/'config/frozen_parameters.json').read_text(encoding='utf-8'))
    if args.stage=='generate':
        for calibration in [False,True]:regenerate_samples(config['experiment'],calibration).to_csv(out/('calibration_samples.csv' if calibration else 'test_samples.csv'),index=False)
    elif args.stage=='report':report(folder,config,out)
    elif args.stage=='verify':verify(folder,config,out)
    elif args.stage=='calibrate':calibrate(folder,config,out)
    else:evaluate(folder,config,out,smoke=args.stage=='smoke')
