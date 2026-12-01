"""Reproduce the paper's main experiment and original sensitivity analyses.

Frozen inputs are read-only. Commands write only into each experiment's outputs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import quad
from . import core, plots, sampling
from wasserstein import bounded_wasserstein_solver as ws

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/main'
EXPERIMENTS={'main':'01_main','sensitivity':'06_original_sensitivity',
             'weight':'07_saa_weight','quality':'08_information_quality'}
MODELS=['DRO_AD','DRO_AM','DRO_S','SAA-D','SAA_S','DRO_W']

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def conditions(kind, calibration=False):
    allc=read_json(DATA/'conditions.json')
    if kind in ('main','weight'):
        return [c for c in allc if c['experiment']=='cost_ratio' and
                (calibration or round(c['alpha'],2) in (.4,.5,.6))]
    if kind=='sensitivity':
        return [c for c in allc if c['experiment']!='information_quality']
    return [c for c in allc if c['experiment']=='information_quality']

def records(kind):
    raw=pd.read_csv(DATA/'final_results.csv.gz',low_memory=False)
    ids={c['condition_id'] for c in conditions(kind)}
    if kind=='quality':
        ids|={c['condition_id'] for c in read_json(DATA/'budget_conditions.json')}
    return raw[raw.condition_id.isin(ids)].copy()

def mean_table(df, groups):
    return df.groupby(groups,as_index=False).agg(n=('regret','size'),mean_regret=('regret','mean'),
        mean_cost=('obj','mean'),p95_regret=('regret',lambda x:x.quantile(.95)),
        mean_order=('y','mean'),mean_absolute_order_error=('absolute_order_error','mean'))

def tests(diff,ca,cb):
    tol=1e-7+1e-9*np.maximum(abs(ca),abs(cb)); dc=ca-cb
    win,tie,loss=int((dc < -tol).sum()),int((abs(dc)<=tol).sum()),int((dc>tol).sum())
    dd=np.round(np.where(abs(dc)<=tol,0.,diff),12)
    p=float(stats.wilcoxon(dd,alternative='two-sided',zero_method='wilcox',
                          correction=False,method='approx').pvalue) if np.any(dd!=0) else 1.
    sign=float(stats.binomtest(win,win+loss,.5).pvalue) if win+loss else 1.
    return dict(win=win,tie=tie,loss=loss,wilcoxon_p=p,sign_p=sign)

def holm(p):
    p=np.asarray(p); order=np.argsort(p); out=np.empty(len(p))
    out[order]=np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out

def paired(part,pairs,seed,scope,level):
    pairs=[(a,b) for a,b in pairs if a in set(part.model) and b in set(part.model)]
    matrices={c:part.pivot(index='instance_id',columns='model',values=c).sort_index() for c in ['regret','obj']}
    ids=matrices['regret'].index
    meta=part.drop_duplicates('instance_id').set_index('instance_id').loc[ids]
    diffs=np.column_stack([(matrices[f][a]-matrices[f][b]).to_numpy() for f in ['regret','obj'] for a,b in pairs])
    assert np.isfinite(diffs).all()
    boot=np.zeros((10000,diffs.shape[1])); rng=np.random.default_rng(seed)
    for condition in sorted(set(meta.condition_id)):
        d=diffs[meta.condition_id.to_numpy()==condition]
        for start in range(0,10000,500):
            idx=rng.integers(0,len(d),size=(500,len(d)))
            boot[start:start+500]+=d[idx].sum(axis=1)/len(ids)
    ci=np.quantile(boot,[.025,.975],axis=0); output=[]
    for k,(a,b) in enumerate(pairs):
        row=dict(scope=scope,level=level,method=a,baseline=b,n=len(ids))
        for j,field in enumerate(['regret','obj']):
            col=j*len(pairs)+k
            row.update({f'{field}_difference':float(diffs[:,col].mean()),f'{field}_ci_low':float(ci[0,col]),
                        f'{field}_ci_high':float(ci[1,col]),f'{field}_method':float(matrices[field][a].mean()),
                        f'{field}_baseline':float(matrices[field][b].mean())})
        row.update(tests((matrices['regret'][a]-matrices['regret'][b]).to_numpy(),
                         matrices['obj'][a].to_numpy(),matrices['obj'][b].to_numpy()))
        output.append(row)
    return output

def weight_curve():
    grid=np.round(np.linspace(0,1,101),2); rows=[]
    for c in conditions('weight'):
        with np.load(DATA/'samples'/f'test_{c["condition_id"]}.npz') as a:
            q=core.orders(a['platform'],a['retailer'],c['alpha'],grid)
        h,s=4*(1-c['alpha']),4*c['alpha']
        cost=core.target_cost(q,c['distribution'],50.,c['std'],h,s)
        _,opt=core.target_oracle(c['distribution'],50.,c['std'],h,s)
        for j,w in enumerate(grid):
            rows.append(dict(alpha=c['alpha'],omega=w,condition_id=c['condition_id'],n=len(q),
                             total_cost=float(cost[:,j].sum()),total_regret=float(((cost[:,j]-opt)/opt).sum())))
    by=pd.DataFrame(rows);gg=by.groupby(['alpha','omega'],as_index=False)[['n','total_cost','total_regret']].sum()
    gg['mean_cost']=gg.total_cost/gg.n;gg['mean_regret']=gg.total_regret/gg.n
    return gg,by

def report(kind,out):
    df=records(kind);df['absolute_order_error']=abs(df.y-df.true_y)
    plots.configure(out/'figures')
    if kind=='main':
        means=mean_table(df,['alpha','model']);means.to_csv(out/'means.csv',index=False)
        mean_table(df,['alpha','distribution','model']).to_csv(out/'family_means.csv',index=False)
        pairlist=[(a,b) for a in ['DRO_AD','DRO_AM'] for b in ['SAA-D','SAA_S','DRO_S','DRO_W']]
        results=[]
        for alpha,g in df.groupby('alpha'):
            results+=paired(g,pairlist,np.random.SeedSequence([20261118,int(alpha*100)]),'main',alpha)
        pp=pd.DataFrame(results)
        for field in ['wilcoxon_p','sign_p']:pp[field+'_holm24']=holm(pp[field])
        pp.to_csv(out/'paired_tests.csv',index=False);plots.main_plot(df)
    elif kind=='sensitivity':
        results=[]
        for ex,var in [('sample_size','n_platform'),('cost_ratio','alpha'),('cv_sensitivity','cv'),('shift_sensitivity','shift_level')]:
            g=df[df.experiment.eq(ex)]
            mean_table(g,[var,'model']).to_csv(out/f'{ex}_summary.csv',index=False)
            mean_table(g,[var,'distribution','model']).to_csv(out/f'{ex}_family_summary.csv',index=False)
            for val,local in g.groupby(var):
                level=f'{var}={val}'
                seed=20261120+int.from_bytes(hashlib.sha256((ex+'|'+level).encode()).digest()[:4],'little')
                results+=paired(local,[('DRO_AD','SAA-D'),('DRO_AD','DRO_S'),('DRO_AM','DRO_S')],seed,ex,level)
        pd.DataFrame(results).to_csv(out/'paired_comparisons.csv',index=False)
        plots.sensitivity_plots(df)
    elif kind=='weight':
        curve,detail=weight_curve();curve.to_csv(out/'curve.csv',index=False);detail.to_csv(out/'condition_curve.csv',index=False)
        plots.weight_plot(curve,mean_table(df,['alpha','model']))
    else:
        qual=df[df.experiment.eq('information_quality')]
        mean_table(qual,['platform_noise','retailer_noise','model']).to_csv(out/'quality_summary.csv',index=False)
        plots.quality_plot(df)
        budget=df[df.experiment.eq('parameter_sensitivity')]
        mean_table(budget,['sensitivity_value','model']).to_csv(out/'budget_orders.csv',index=False)
        full=pd.read_csv(DATA/'final_results.csv.gz',low_memory=False);rr=[]
        for n in [10,30]:
            for model in ['DRO_AD','DRO_AM']:
                g=full[full.experiment.eq('sample_size')&full.n_platform.eq(n)&full.model.eq(model)]
                rr.append(dict(block='sample_size',condition=str(n),metric='mean_absolute_order_error',model=model,value=float(abs(g.y-g.true_y).mean()),n=len(g)))
        for k in [1.,1.2,1.3]:
            for model in ['DRO_AD','DRO_AM']:
                g=budget[budget.sensitivity_value.eq(k)&budget.model.eq(model)]
                rr.append(dict(block='budget',condition=str(k),metric='mean_order',model=model,value=float(g.y.mean()),n=len(g)))
        for theta,direction in [(0.,None),(.45,1),(.45,-1)]:
            for model in ['DRO_AD','DRO_AM']:
                g=full[full.experiment.eq('shift_sensitivity')&full.shift_level.eq(theta)&full.model.eq(model)]
                if direction is not None:g=g[g.direction.eq(direction)]
                rr.append(dict(block='shift',condition=f'{theta}/{direction}',metric='mean_order',model=model,value=float(g.y.mean()),n=len(g)))
        pd.DataFrame(rr).to_csv(out/'table10_ordering.csv',index=False)
    dump(out/'report_status.json',dict(status='passed',input_rows=len(df),source='data/main/final_results.csv.gz',calibration_rerun=False,optimization_rerun=False))
    print(kind,'report complete',flush=True)

def solve(model,p,r,c,params,weights,verify_primal=False):
    h,s=4*(1-c['alpha']),4*c['alpha'];upper=float(max(200.,max(p),max(r)));kw={}
    if model=='SAA-D':
        q=float(core.orders(p[None,:],r[None,:],c['alpha'],[weights[c['calibration_group']]['omega']])[0,0])
        sol=dict(q=q,status='optimal')
    elif model in ['SAA_S','DRO_W']:
        # Zero-radius W-S has precisely the retailer empirical distribution.
        # Replay the original SAA-S cumulative-mass comparison exactly, including
        # its floating-point choice at an empirical quantile boundary.
        if model=='SAA_S':
            values,counts=np.unique(np.sort(r),return_counts=True)
            cdf=np.cumsum(counts/len(r)); crossing=np.flatnonzero(cdf>=s/(s+h))
            q=float(values[crossing[0]]) if len(crossing) else float(values[-1])
            sol=dict(q=q,status='optimal')
        else:
            answer=ws.solve_wasserstein_newsvendor(r,h,s,0.,upper)
            q=float(answer['y'])
            sol=dict(answer,q=q,robust_cost=answer['robust_obj'],
                     selected_robust_cost=answer['selected_robust_obj'])
    else:
        par=dict(params[model])
        if c['experiment']=='parameter_sensitivity':par[c['param_name']]=float(c['sensitivity_value'])
        radius=lambda n,d:np.sqrt(np.log((n+1)/d)/(2*n))
        if model=='DRO_AD':
            kw=dict(eps_p=par['platform_radius_scale']*radius(len(p),.025),eps_r=par['retailer_radius_scale']*radius(len(r),.025),rho_p=par['rho_platform'],rho_r=par['rho_retailer'],kappa=par['kappa'])
        elif model=='DRO_AM':
            kw=dict(eps_r=par['retailer_radius_scale']*radius(len(r),.05),width=par['sigma_scale']*stats.t.ppf(.975,len(p)-1)*np.std(p,ddof=1)/np.sqrt(len(p)),rho_plus=par['rho_plus'],rho_minus=par['rho_minus'],kappa=par['kappa'])
        else:kw=dict(eps_r=par['single_radius_scale']*radius(len(r),.05))
        try:sol=core.solve_exact_model(model,p,r,upper,h,s,par)
        except RuntimeError as exc:
            if model!='DRO_AM':raise
            data=core.exact._am_parameters(p,r,upper,**kw)
            # For kappa=1 at an attainable mean endpoint, the law is unique.
            sol,_=core.boundary_lp(data,h,s);sol['initial_solver_error']=str(exc)
        q=sol['q']
        if verify_primal:
            val,mass=core.independent_probability(q,p,r,upper,h,s,model,kw)
            sol['primal_dual_error']=abs(val-sol['selected_robust_cost']);sol['primal_mass_error']=mass
            assert sol['primal_dual_error']<=1e-6*max(1,abs(val))
    cost=float(core.target_cost(q,c['distribution'],50.,c['std'],h,s))
    tq,tv=core.target_oracle(c['distribution'],50.,c['std'],h,s)
    return dict(sol,obj=cost,regret=(cost-tv)/tv,true_y=tq,true_obj=tv,support_upper=upper)

def evaluate(kind,out,smoke=False):
    source=records(kind);cs=conditions(kind)
    if kind=='quality':cs+=read_json(DATA/'budget_conditions.json')
    params=read_json(DATA/'frozen_dro_parameters.json');weights=read_json(DATA/'frozen_saa_weights.json')
    results=[];failures=[];start=time.perf_counter()
    for ci,c in enumerate(cs):
        old=source[source.condition_id.eq(c['condition_id'])]
        if old.empty:continue
        with np.load(DATA/'samples'/f'test_{c["condition_id"]}.npz') as a:p,r=a['platform'],a['retailer']
        trials=[0] if smoke else range(len(p))
        for j in trials:
            for model in old.model.unique():
                ref=old[old.model.eq(model)&old.trial.eq(j)].iloc[0]
                try:
                    sol=solve(model,p[j],r[j],c,params,weights,verify_primal=smoke)
                    results.append(dict(instance_id=ref.instance_id,condition_id=c['condition_id'],trial=j,model=model,
                        **sol,saved_q_error=abs(sol['q']-ref.y),saved_cost_error=abs(sol['obj']-ref.obj)))
                except Exception as exc:
                    failures.append(dict(condition_id=c['condition_id'],trial=j,model=model,error=repr(exc)))
        if (ci+1)%10==0:print(kind,'conditions',ci+1,'/',len(cs),flush=True)
    frame=pd.DataFrame(results);frame.to_csv(out/('smoke_results.csv' if smoke else 'evaluation.csv.gz'),index=False)
    pd.DataFrame(failures,columns=['condition_id','trial','model','error']).to_csv(out/'failures.csv',index=False)
    check=dict(status='passed' if not failures else 'failed',rows=len(frame),failures=len(failures),seconds=time.perf_counter()-start,
               max_saved_q_error=float(frame.saved_q_error.max()),max_saved_cost_error=float(frame.saved_cost_error.max()),
               max_primal_dual_error=float(frame.get('primal_dual_error',pd.Series([0.])).max()))
    check['matches_frozen']=check['max_saved_q_error']<2e-5 and check['max_saved_cost_error']<2e-5
    check['status']='passed' if not failures and check['matches_frozen'] else 'failed'
    dump(out/('smoke_verification.json' if smoke else 'evaluation_verification.json'),check)
    assert not failures and check['matches_frozen'],check
    print(kind,'smoke' if smoke else 'evaluate',check,flush=True)

def generate(kind,out):
    seed=pd.read_csv(DATA/'seeds.csv');rows=[]
    target=out/'generated_samples';target.mkdir(parents=True,exist_ok=True)
    for c in conditions(kind,calibration=True):
        for stage in ['validation','confirmation','test']:
            meta=seed[seed.stage.eq(stage)&seed.condition_id.eq(c['condition_id'])].iloc[0]
            p,r=sampling.generate_from_seed(c,int(meta.seed),int(meta.n))
            with np.load(DATA/'samples'/f'{stage}_{c["condition_id"]}.npz') as a:
                err=max(float(abs(p-a['platform']).max()),float(abs(r-a['retailer']).max()))
            np.savez_compressed(target/f'{stage}_{c["condition_id"]}.npz',platform=p,retailer=r)
            rows.append(dict(condition_id=c['condition_id'],stage=stage,seed=int(meta.seed),n=int(meta.n),max_error=err))
    if kind=='quality':
        fields=['experiment','distribution','alpha','shift_level','direction','n_platform',
                'n_retailer','std','platform_noise','retailer_noise','sensitivity_type','sensitivity_value']
        for c in read_json(DATA/'budget_conditions.json'):
            case_seed=sampling.stable_seed(20260806,*[c.get(field) for field in fields])
            final_seed=sampling.stable_seed(case_seed,'shift_stress',c['experiment'],c['distribution'],
                float(c['shift_level']),int(c['direction']),c['n_platform'],c['n_retailer'],
                c['trials'],50.,c['std'])
            p,r=sampling.generate_from_seed(c,final_seed,c['trials'])
            name=f'test_{c["condition_id"]}.npz'
            with np.load(DATA/'samples'/name) as saved:
                err=max(float(abs(p-saved['platform']).max()),float(abs(r-saved['retailer']).max()))
            np.savez_compressed(target/name,platform=p,retailer=r)
            rows.append(dict(condition_id=c['condition_id'],stage='test',seed=final_seed,
                             n=c['trials'],max_error=err))
    pd.DataFrame(rows).to_csv(out/'sample_reconstruction.csv',index=False)
    check=dict(status='passed',files=len(rows),max_error=max(x['max_error'] for x in rows))
    assert check['max_error']<1e-10,check
    dump(out/'generation_verification.json',check);print(kind,check,flush=True)

def calibrate_saa(kind,out):
    grid=np.round(np.linspace(0,1,101),2);rows=[]
    for c in conditions(kind,calibration=True):
        h,s=4*(1-c['alpha']),4*c['alpha'];_,opt=core.target_oracle(c['distribution'],50.,c['std'],h,s)
        for stage in ['validation','confirmation']:
            with np.load(DATA/'samples'/f'{stage}_{c["condition_id"]}.npz') as a:
                q=core.orders(a['platform'],a['retailer'],c['alpha'],grid)
            cost=core.target_cost(q,c['distribution'],50.,c['std'],h,s)
            for j,w in enumerate(grid):
                rows.append(dict(stage=stage,group=c['calibration_group'],condition_id=c['condition_id'],distribution=c['distribution'],omega=w,n=len(q),mean_cost=float(cost[:,j].mean()),mean_regret=float(((cost[:,j]-opt)/opt).mean())))
    scores=pd.DataFrame(rows)
    agg=(scores.groupby(['stage','group','distribution','omega'])[['mean_regret','mean_cost']].mean().groupby(['stage','group','omega']).mean().reset_index())
    selected=core.select(agg);frozen=read_json(DATA/'frozen_saa_weights.json')
    scores.to_csv(out/'saa_condition_scores.csv.gz',index=False);agg.to_csv(out/'saa_aggregate_scores.csv',index=False)
    dump(out/'saa_selected_weights.json',selected)
    reference=pd.read_csv(DATA/'saa_aggregate_scores.csv');keys=['stage','group','omega']
    merged=agg.merge(reference,on=keys,suffixes=('','_saved'),validate='one_to_one')
    err=float(abs(merged.mean_regret-merged.mean_regret_saved).max())
    check=dict(status='passed',groups=len(selected),max_score_error=err,weights_match=all(v['omega']==frozen[k]['omega'] for k,v in selected.items()))
    assert check['weights_match'] and err<1e-12,check
    dump(out/'saa_calibration_verification.json',check);print(kind,check,flush=True)

def compare_frames(current,reference,keys,columns):
    x=current.merge(reference,on=keys,suffixes=('','_reference'),validate='one_to_one')
    assert len(x)==len(current)==len(reference)
    return max(float(abs(x[c]-x[c+'_reference']).max()) for c in columns)

def verify(kind,out,folder):
    df=records(kind);checks={}
    assert not df.duplicated(['instance_id','model']).any()
    assert df.status.eq('optimal').all()
    assert np.isfinite(df[['y','obj','regret','true_obj','true_y']]).all().all()
    assert df.regret.min()>-1e-9
    checks['rows']=len(df);checks['instances']=df.instance_id.nunique()
    # Recompute analytical target costs for every final record.
    err=0.
    for (family,std,alpha),g in df.groupby(['distribution','std','alpha']):
        val=core.target_cost(g.y.to_numpy(),family,50.,std,4*(1-alpha),4*alpha)
        err=max(err,float(abs(val-g.obj.to_numpy()).max()))
    assert err<1e-8;checks['max_target_cost_error']=err
    # Independent quadrature covers the lower truncation and unbounded upper tail.
    integral_error=0.
    for family in ['normal','lognormal','uniform']:
        if family=='normal':density=lambda d:stats.norm.pdf(d,50,20)/stats.norm.cdf(2.5);end=np.inf
        elif family=='lognormal':
            sig=np.sqrt(np.log1p(.4**2));density=lambda d:stats.lognorm.pdf(d,s=sig,scale=np.exp(np.log(50)-sig*sig/2));end=np.inf
        else:density=lambda d:1/200.;end=200.
        for q in [0.,50.,160.]:
            v=quad(lambda d:1.6*(q-d)*density(d),0,q,epsabs=1e-9)[0]+quad(lambda d:2.4*(d-q)*density(d),q,end,epsabs=1e-9)[0]
            integral_error=max(integral_error,abs(v-float(core.target_cost(q,family,50.,20.,1.6,2.4))))
    assert integral_error<1e-7;checks['max_integral_error']=integral_error
    if kind=='main':
        if not (out/'means.csv').exists():report(kind,out)
        checks['mean_table_error']=compare_frames(pd.read_csv(out/'means.csv'),pd.read_csv(folder/'reference/means.csv'),['alpha','model'],['mean_regret','mean_cost','p95_regret'])
        checks['family_table_error']=compare_frames(pd.read_csv(out/'family_means.csv'),pd.read_csv(folder/'reference/family_means.csv'),['alpha','distribution','model'],['mean_regret','mean_cost'])
        cur=pd.read_csv(out/'paired_tests.csv');ref=pd.read_csv(folder/'reference/paired_tests.csv')
        cols=['regret_difference','regret_ci_low','regret_ci_high','obj_difference','obj_ci_low','obj_ci_high','win','tie','loss','wilcoxon_p_holm24','sign_p_holm24']
        checks['paired_statistics_error']=compare_frames(cur,ref,['scope','level','method','baseline'],cols)
        assert max(checks[k] for k in ['mean_table_error','family_table_error','paired_statistics_error'])<1e-10
    if kind=='weight':
        curve,_=weight_curve();ref=pd.read_csv(folder/'reference/curve.csv')
        checks['curve_error']=compare_frames(curve,ref,['alpha','omega'],['mean_regret'])
        assert checks['curve_error']<1e-12
    checks['status']='passed';dump(out/'verification.json',checks);print(kind,checks,flush=True)

def main(kind,folder):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['report','verify','smoke','generate','calibrate','evaluate','all'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--dro',action='store_true',help='Also rerun original AD/AM/DRO-S radius search (main only).')
    args=parser.parse_args();out=(args.output or folder/'outputs').resolve()
    # Frozen data and source files may not be used as output folders.
    if any(out==p.resolve() or p.resolve() in out.parents for p in [DATA,ROOT/'src',folder/'calibration',folder/'reference']):
        raise ValueError('Choose a separate output directory.')
    out.mkdir(parents=True,exist_ok=True)
    stages=['generate','calibrate','evaluate','report','verify'] if args.stage=='all' else [args.stage]
    for stage in stages:
        if stage=='generate':generate(kind,out)
        elif stage=='calibrate':
            calibrate_saa(kind,out)
            if args.dro:
                if kind!='main':raise ValueError('--dro is available only in 01_main; sensitivities reuse those parameters.')
                from . import dro_calibration
                dro_calibration.run('calibrate',out/'dro_calibration')
        elif stage in ['evaluate','smoke']:evaluate(kind,out,smoke=stage=='smoke')
        elif stage=='report':report(kind,out)
        elif stage=='verify':verify(kind,out,folder)
