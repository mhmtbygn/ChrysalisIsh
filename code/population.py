"""Debris populations read from the saved parcels of the granular passages."""
import os,json,numpy as np
import driver as D
HERE=os.path.dirname(os.path.abspath(__file__)); RES=os.path.join(HERE,'..','results'); K=os.path.join(RES,'parcels')
ALL=[r for r in map(json.loads,open(os.path.join(RES,'granular_runs.jsonl'))) if 'error' not in r] if os.path.exists(os.path.join(RES,'granular_runs.jsonl')) else []
LATE=[r for r in ALL if r['set'].startswith('late')]; RUNS=[r for r in ALL if not r['set'].startswith('late')]   # LATE: passages continued to 20 travel times
def sel(st,**k): return [r for r in ALL if r['set'] in ((st,) if isinstance(st,str) else st) and all(abs(r[a]-v)<1e-9 if isinstance(v,float) else r.get(a)==v for a,v in k.items())]
def first(q,s): return [r for r in sel(('grid','conv'),q=float(q),s=float(s),N=8000) if r['seed']==0][0]
def load(r,t=4,p=None): z=np.load(f"{K}/{r['set']}_{r['job']}"+(f'_pass{p}.npz' if p else f'_t{t}.npz')); return z
def debris(r,t=4,p=None,zonal=False):
    """bound parcels that miss the planet: energy, axial angular momentum, share of the body"""
    z=load(r,t,p); P=z['P']; m=float(z['m'])
    if zonal: E,l,q=D.elements_zonal(P,zonal)
    else: E,l,_,_,q=D.elements(P)
    b=(P[:,7]!=0)&(E<0)&(q>1)&(l>0); return E[b],l[b],P[b,0]/m
def split(E,l,w,k=20):
    """divides every parcel into equal pieces of at most k times the mass of the lightest parcel; k=None keeps the parcels"""
    if k is None: return E,l,w
    n=np.maximum(1,np.ceil(w/w.min()/k).astype(int)); return np.repeat(E,n),np.repeat(l,n),np.repeat(w/n,n)
SOURCE={'A':(1.09,0.),'B':(1.15,0.),'C':(1.20,.45)}   # periapsis and spin of the passages that supply the cascades
def preparations(q,s): return sorted([r for r in sel(('grid','conv','edge'),q=float(q),s=float(s),N=8000)],key=lambda r:r['seed'])
def reference(): return {n:debris(first(*v)) for n,v in SOURCE.items()}
