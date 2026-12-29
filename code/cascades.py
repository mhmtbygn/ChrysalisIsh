"""Collision cascades of three debris populations: surviving relative speed, momentum sharing against merging, and sensitivity tests.
Usage: python cascades.py             writes ../results/cascades.pkl, cascades.csv and cascade_sensitivity.csv
       python cascades.py --extended  writes ../results/cascade_convergence.csv and cascade_preparations.csv"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import csv,json,pickle,time,numpy as np
from multiprocessing import Pool
import theorem as T, population as P
KAPPA=(0.,.02,.04,.05,.06,.07,.08,.09,.1,.15,.2,.3,.5)
def one(a):
    """one run; the random generator depends only on the run number, so all settings share their streams"""
    E,l,w,seed,kw=a; c=T.cascade(E,l,w,np.random.default_rng(100+seed),**kw); W=w.sum(); m=c['w'].sum()
    return dict(share=T.screened(c['l'],c['w'])/W,planet=c['planet']/W,escape=c['escape']/W,collisions=c['collisions'],trials=c['trials'],target=c['target'],reason=c['reason'],parcels=c['parcels'],mean2=float(((c['w']*c['l']).sum()/m)**2) if m else np.nan,hist=c['hist'])
def batch(pool,pop,nrun,k=20,**kw):
    E,l,w=P.split(*pop,k=k); W=w.sum(); R=pool.map(one,[(E,l,w,s,kw) for s in range(nrun)],chunksize=2)
    return dict(n=len(w),W=W,lo=T.lower(l,w)/W,up=T.upper(l,w)/W,sc=T.screened(l,w)/W,mean2=((w*l).sum()/W)**2,runs=R)
def interval(f,n=10000):
    """95% percentile bootstrap interval of the mean over independent runs"""
    f=np.asarray(f,float); g=np.random.default_rng(1); return np.quantile(np.concatenate([f[g.integers(0,len(f),(500,len(f)))].mean(1) for _ in range(n//500)]),(.025,.975))
def summary(b):
    f=np.array([r['share'] for r in b['runs']]); g=lambda k: np.array([r[k] for r in b['runs']],float); m=np.array([r['mean2'] for r in b['runs']]); ci=interval(f)
    return dict(parcels=b['n'],runs=len(f),mean=f.mean(),se=f.std(ddof=1)/len(f)**.5,ci_low=ci[0],ci_high=ci[1],median=np.median(f),minimum=f.min(),maximum=f.max(),above_90=(f>.9).mean(),below_20=(f<.2).mean(),planet=g('planet').mean(),escape=g('escape').mean(),collisions=g('collisions').mean(),collisions_min=g('collisions').min(),collisions_max=g('collisions').max(),target=g('target').mean(),stopped_by_trials=np.mean([r['reason']=='trials' for r in b['runs']]),final_parcels=g('parcels').mean(),mean2_final=np.nanmean(m),mean2_above=np.nanmean(m>T.UP))
def write(name,rows):
    with open(os.path.join(P.RES,name),'w',newline='') as f: w=csv.DictWriter(f,rows[0].keys()); w.writeheader(); w.writerows([{k:(f'{v:.6g}' if isinstance(v,float) else v) for k,v in r.items()} for r in rows])
def main(nrun=512,nsens=256):
    t0=time.time(); pops=P.reference(); out={}; rows=[]; sens=[]
    with Pool(int(os.environ.get('RING_PROCS','2'))) as p:
        for n,pop in pops.items():
            N=len(P.split(*pop)[2])
            for model,kp in [('sharing',k) for k in KAPPA]+[('merging',0.)]:
                b=batch(p,pop,nrun,kappa=kp,merge=model=='merging',rec=max(1,N//5)); out[n,model,kp]=b; s=summary(b); rows.append(dict(population=n,model=model,kappa=kp,lower=float(b['lo']),upper=float(b['up']),no_exchange=float(b['sc']),mean2=float(b['mean2']),**s)); print(n,model,kp,*(f'{k} {s[k]:.4g}' for k in ('mean','median','minimum','planet','escape','above_90','below_20','collisions','collisions_min','final_parcels','mean2_above')),'%.0fs'%(time.time()-t0),flush=True)
        pickle.dump(out,open(os.path.join(P.RES,'cascades.pkl'),'wb')); write('cascades.csv',rows)
        tests=[('splitting threshold',str(k),dict(k=k)) for k in (5,10,20,40,None)]+[('outer cut-off',str(r),dict(rmax=r)) for r in (50.,100.,200.,400.,1e9)]+[('target per parcel',str(x),dict(ntarget=x)) for x in (10,30,100)]+[('trial limit',str(x),dict(cap=x)) for x in (30,60,240)]+[('pair selection',x,dict(weighted=x=='rate')) for x in ('uniform','rate')]
        for n in 'ABC':
            for test,val,kw in tests:
                for model,kp in (('sharing',0.),('merging',0.),('sharing',.05),('sharing',.1)):
                    if model=='merging' and test in('target per parcel','trial limit'): continue
                    kw_=dict(kw); k=kw_.pop('k',20); b=batch(p,pops[n],nsens,k=k,kappa=kp,merge=model=='merging',**kw_); s=summary(b); sens.append(dict(population=n,test=test,value=val,model=model,kappa=kp,lower=float(b['lo']),upper=float(b['up']),**s)); print(n,test,val,model,kp,*(f'{k} {s[k]:.4g}' for k in ('parcels','mean','median','minimum','collisions')),'%.0fs'%(time.time()-t0),flush=True)
            write('cascade_sensitivity.csv',sens)
def extended(nconv=256,nprep=512):
    """longer runs with rate-weighted pairs, and the cascades of all three preparations of every population"""
    t0=time.time(); conv=[]; prep=[]; pops=P.reference(); say=lambda *a: print(*a,'%.0fs'%(time.time()-t0),flush=True)
    with Pool(int(os.environ.get('RING_PROCS','2'))) as p:
        for n in 'ABC':
            for kp in (0.,.05):
                for nt,cap in ((30,60),(30,240),(100,60),(100,240),(300,240),(1000,240)):
                    b=batch(p,pops[n],nconv,kappa=kp,weighted=True,ntarget=nt,cap=cap); s=summary(b); conv.append(dict(population=n,kappa=kp,target_per_parcel=nt,trial_limit=cap,lower=float(b['lo']),upper=float(b['up']),**s)); say(n,kp,nt,cap,*(f'{k} {s[k]:.4g}' for k in ('mean','ci_low','ci_high','median','minimum','collisions','stopped_by_trials')))
            write('cascade_convergence.csv',conv)
        for n,(q,s0) in P.SOURCE.items():
            for r in P.preparations(q,s0):
                pop=P.debris(r)
                for model,kp,wt in (('sharing',0.,False),('merging',0.,False),('sharing',.05,False),('sharing',.1,False),('sharing',0.,True),('sharing',.05,True)):
                    b=batch(p,pop,nprep,kappa=kp,merge=model=='merging',weighted=wt); s=summary(b); prep.append(dict(population=n,preparation=r['seed']+1,job=r['job'],model=model,kappa=kp,pairs='rate' if wt else 'uniform',lower=float(b['lo']),upper=float(b['up']),no_exchange=float(b['sc']),mean2=float(b['mean2']),**s)); say(n,r['seed']+1,model,kp,wt,'parcels',b['n'],'mean2 %.4f lo %.3f up %.3f sc %.3f'%(b['mean2'],b['lo'],b['up'],b['sc']),*(f'{k} {s[k]:.4g}' for k in ('mean','ci_low','ci_high','median','minimum','mean2_above')))
            write('cascade_preparations.csv',prep)
if __name__=='__main__': extended() if '--extended' in sys.argv else main()
