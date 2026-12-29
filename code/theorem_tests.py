"""Random tests of the ring-mass bounds and of the protected corridor."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import os,json,numpy as np, theorem as T
def bracket_test(ntrial=4000,seed=7):
    rng=np.random.default_rng(seed); viol=0; tot=0; worst=-1
    for trial in range(ntrial):
        n=rng.integers(3,40); w=rng.dirichlet(np.ones(n)*rng.uniform(.3,3)); c=rng.uniform(1.2,1.7); l=np.maximum(T.lL,c+rng.normal(0,rng.uniform(.01,.25),n)); up,lo=T.upper(l,w),T.lower(l,w)
        for seq in range(5):
            L=l.copy();W=w.copy()
            for k in range(rng.integers(1,60)):
                if len(L)<2: break
                i,j=rng.choice(len(L),2,replace=False); m1,m2=W[i],W[j]; M=m1+m2; lm=(m1*L[i]+m2*L[j])/M
                if rng.random()<.5: keep=np.ones(len(L),bool); keep[[i,j]]=False; L=np.r_[L[keep],lm]; W=np.r_[W[keep],M]
                else:
                    a,b=min(L[i],L[j]),max(L[i],L[j]); f=rng.uniform(.05,.95); ma=f*M; mb=M-ma
                    x0=max(a,(M*lm-mb*b)/ma); x1=min(b,(M*lm-mb*a)/ma); la=x0+(x1-x0)*rng.random(); lb=(M*lm-ma*la)/mb; L[i],W[i],L[j],W[j]=la,ma,lb,mb
                r=T.screened(L,W); tot+=1; ex=max(r-up,lo-r); worst=max(worst,ex); viol+=ex>1e-9
    return tot,int(viol),float(worst)
def sharpness(ntrial=2000,seed=3):
    rng=np.random.default_rng(seed); bad=0
    for trial in range(ntrial):
        n=50; w=rng.dirichlet(np.ones(n)); l=np.maximum(T.lL,1.52+rng.normal(0,.08,n)); up=T.upper(l,w)
        if up==0: continue
        left=up; sub=np.zeros(n)
        for k in np.argsort(l): sub[k]=min(w[k],left); left-=sub[k]
        m=(sub*l).sum()/sub.sum(); bad+=not(T.lL-1e-9<=m<=T.lU+1e-9)
    return int(bad)
def corridor(ntrial=40,seed=5):
    rng=np.random.default_rng(seed); lost=0.; nc=0; fin=[]
    for trial in range(ntrial):
        n=150; l=rng.uniform(np.sqrt(2),T.lU,n); a=rng.uniform(6,60,n); w=rng.dirichlet(np.ones(n)); c=T.cascade(-.5/a,l,w,rng,ncol=2500); lost+=c['planet']+c['escape']; nc+=c['collisions']; fin.append((c['l'].min()**2,c['l'].max()**2))
    fin=np.array(fin); return dict(collisions=int(nc),lost=float(lost),pmin=float(fin[:,0].min()),pmax=float(fin[:,1].max()))
def coplanar(n=400000,seed=1):
    """random completely inelastic mergers of coplanar, prograde, bound parcels with periapses above the surface"""
    rng=np.random.default_rng(seed); r=1+10**rng.uniform(-2,1.6,n)
    def draw():
        vr=np.zeros(n); vt=np.zeros(n); ok=np.zeros(n,bool)
        while not ok.all():
            k=~ok; u=np.sqrt(2/r[k])*np.sqrt(rng.random(k.sum())); a=rng.uniform(-np.pi,np.pi,k.sum()); x,y=u*np.sin(a),u*np.cos(a); g=(y>0)&(y**2*(r[k]**2-1)>x**2+2*(1-1/r[k])); idx=np.where(k)[0]; vr[idx[g]]=x[g]; vt[idx[g]]=y[g]; ok[idx[g]]=True
        return vr,vt
    (a1,b1),(a2,b2)=draw(),draw(); f=rng.random(n); vr=f*a1+(1-f)*a2; vt=f*b1+(1-f)*b2; h=r*vt; E=.5*(vr**2+vt**2)-1/r; q=h**2/(1+np.sqrt(np.maximum(0,1+2*E*h**2)))
    return dict(mergers=n,impactors=int((q<=1).sum()),unbound=int((E>=0).sum()),min_periapsis=float(q.min()))
def edges():
    """special cases of the lower bound at the outer edge, and the joint three-parcel exchange that lies outside the pairwise class"""
    b=T.lU; w3=np.ones(3)/3; l3=np.array([1.20,1.35,1.60]); prod_l=np.array([1.20,(w3@l3-.41*1.20)/.59]); prod_w=np.array([.41,.59])
    return dict(all_on_edge=float(T.lower(np.full(5,b),np.ones(5)/5)),part_on_edge=float(T.lower(np.array([1.3,b,b]),w3)),edge_and_above=float(T.lower(np.array([b,b,1.6]),w3)),mean_on_edge=float(T.lower(np.array([b-.05,b+.05]),np.ones(2)/2)),
        counterexample=dict(lower_bound=float(T.lower(l3,w3)),upper_bound=float(T.upper(l3,w3)),product_l=prod_l.tolist(),product_w=prod_w.tolist(),inside=float(T.screened(prod_l,prod_w)),mean_before=float(w3@l3),mean_after=float(prod_w@prod_l)))
def mixing(ntrial=2000,seed=21):
    """simultaneous exchanges among 3 to 8 parcels whose products are mass-weighted mixtures of the participants (mixing representation)"""
    rng=np.random.default_rng(seed); viol=0
    for _ in range(ntrial):
        n=rng.integers(3,9); w=rng.dirichlet(np.ones(n)); l=np.maximum(T.lL,rng.uniform(1.3,1.6)+rng.normal(0,.12,n)); up,lo=T.upper(l,w),T.lower(l,w)
        for _ in range(20): S=rng.dirichlet(np.ones(rng.integers(1,9))*rng.uniform(.1,2),n)*w[:,None]; W=S.sum(0); k=W>1e-14; r=T.screened((S*l[:,None]).sum(0)[k]/W[k],W[k]); viol+=(r-up>1e-9)|(lo-r>1e-9)
    return dict(exchanges=ntrial*20,violations=int(viol))
if __name__=='__main__':
    A,B=bracket_test(),bracket_test(seed=99); out=dict(states=A[0]+B[0],violations=A[1]+B[1],worst=max(A[2],B[2]),sharpness_failures=sharpness(),corridor=corridor(),coplanar=coplanar(),edges=edges(),mixing=mixing()); print(out)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results'),exist_ok=True)
    json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','theorem_tests.json'),'w'))
