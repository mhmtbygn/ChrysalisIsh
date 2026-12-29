"""Symbolic grammar of the debris: composition rule, transition tables and words."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,json,csv,collections
import theorem as T, driver as D
from theorem import LET,S2,letter
def random_mergers(n,seed=11):
    """completely inelastic collisions of random coplanar pairs that cover all four bound letters"""
    rng=np.random.default_rng(seed); out=collections.Counter(); m=0
    def draw():
        while True:
            p=rng.uniform(1.02,3.2); e=rng.uniform(0,min(.985,p-1))
            if p/(1+e)>1: return p,e
    while m<n:
        (p1,e1),(p2,e2)=draw(),draw(); d=rng.uniform(0,2*np.pi); c=T.crossing(p1,e1,p2,e2,d)
        if c is None: continue
        t=c[0]+rng.choice([-1,1])*c[1]; r=p1/(1+e1*np.cos(t)); f=rng.random(); l1,l2=np.sqrt(p1),np.sqrt(p2)
        u=f*np.array([e1*np.sin(t)/l1,l1/r])+(1-f)*np.array([e2*np.sin(t-d)/l2,l2/r]); a,b=letter((e1*e1-1)/2/p1,l1),letter((e2*e2-1)/2/p2,l2)
        if LET.index(a)>LET.index(b): a,b=b,a
        out[a+b,letter(.5*u@u-1/r,r*u[1])]+=1; m+=1
    return out
def _job(a): E,l,w,k,sd,mg=a; c=T.cascade(E,l,w,np.random.default_rng(500+sd),k,merge=mg,letters=True); return c['tr'],c['prod'],c['word'],c['bad'],c['collisions']
def _rm(a): return random_mergers(*a)
def main():
    import population as F
    from multiprocessing import Pool
    g=F.first; pops=F.reference(); KAP=(0,.05,.1,.2,.3,.5); NR=32; out=dict(kappa=KAP,runs=NR,tr={},bad={},words={},prod={})
    with Pool(int(os.environ.get('RING_PROCS','2'))) as p:
        R=p.map(_rm,[(100000,11),(100000,12)]); comp=collections.Counter(); [comp.update(x) for x in R]; out['composition']={f'{a}>{b}':v for (a,b),v in comp.items()}
        for k in KAP+('merge',):
            tot=np.zeros((6,6),int)
            for n,r in pops.items():
                E,l,w=F.split(*r); X=p.map(_job,[(E,l,w,0. if k=='merge' else k,sd,k=='merge') for sd in range(NR)]); tr=sum(x[0] for x in X); tot+=tr; out['bad'][f'{n},{k}']=(sum(x[3] for x in X),sum(x[4] for x in X)); W=collections.Counter(); [W.update(x[2]) for x in X]; out['words'][f'{n},{k}']=W.most_common(12); out['tr'][f'{n},{k}']=tr.tolist()
                P=collections.Counter(); [P.update({a+'>'+b:v for (a,b),v in x[1].items()}) for x in X]; out['prod'][f'{n},{k}']=dict(P)
            print(k,'bad',{n:round(out['bad'][f'{n},{k}'][0]/out['bad'][f'{n},{k}'][1],5) for n in pops},'\n',tot,flush=True)
    sup=[]
    for s in (0.,.45):
        for q in (1.03,1.06,1.09,1.12,1.15,1.2,1.3,1.4):
            r=g(q,s); o=r['out'][-1]; E,l,w=F.debris(r); sh={'D':w[l<T.lL].sum(),'W':w[(l>=T.lL)&(l<S2)].sum(),'C':w[(l>=S2)&(l<=T.lU)].sum(),'O':w[l>T.lU].sum(),'P':o['returning_impact']+o['impact'],'E':o['escape'],'B':o['remnant']}; sup.append(dict(q=q,s=s,**{k:float(v) for k,v in sh.items()})); print(q,s,{k:round(100*v,2) for k,v in sh.items()},round(100*sum(sh.values()),3))
    out['supply']=sup; json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','grammar.json'),'w'),indent=1); print(sorted(out['composition'].items()))
if __name__=='__main__': main()
