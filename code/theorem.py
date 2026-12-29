"""Bounds on the ring mass under pairwise averaging exchanges, and Monte Carlo collision cascades of coplanar debris. Units R, mu, tau."""
import math, collections
import numpy as np
try: from numba import njit
except ImportError:                          # the cascades run without numba, but about 50 times more slowly
    def njit(*a,**k): return a[0] if a and callable(a[0]) else (lambda f: f)
LO,UP=74658/60268,136780/60268; lL,lU=np.sqrt(LO),np.sqrt(UP)

def upper(l,w,a=lL,b=lU):
    """largest mass that pairwise averaging exchanges can place in [a,b]"""
    W=w.sum(); mean=(w*l).sum()/W
    if a<=mean<=b: return W
    if mean>b: o=np.argsort(l); s=b-l[o]          # fill from below
    else: o=np.argsort(-l); s=l[o]-a              # fill from above
    c=0.; M=0.
    for wi,si in zip(w[o],s):
        if si>=0 or c+wi*si>=0: c+=wi*si; M+=wi
        else: M+=c/(-si); break
    return M
def lower(l,w,b=lU,tol=1e-12):
    """largest mass that is certain to stay in the window when nothing starts below its lower edge.
    Three cases: no mass above b (nothing can leave), mean below b (threshold filling), mean at or above b (everything can leave)."""
    W=w.sum()
    if not (l>b+tol).any(): return W              # includes parcels that lie exactly on the edge
    mean=(w*l).sum()/W
    if mean>=b: return 0.
    o=np.argsort(-l); c=0.; M=0.
    for wi,si in zip(w[o],l[o]-b):
        if si>=0 or c+wi*si>=0: c+=wi*si; M+=wi
        else: M+=c/(-si); break
    return W-M
def screened(l,w,a=lL,b=lU,tol=1e-12): return w[(l>=a-tol)&(l<=b+tol)].sum()   # tol: rounding of parcels that sit exactly on an edge

def crossing(p1,e1,p2,e2,d):
    """true anomalies on ellipse 1 at which two coplanar ellipses cross when their apsides differ by d: returns (centre, half-width) or None"""
    c=_cross(p1,e1,p2,e2,d); return None if c[1]<0 else c
@njit(cache=True)
def _cross(p1,e1,p2,e2,d):
    A=p1*e2*math.cos(d)-p2*e1; B=p1*e2*math.sin(d); C=p2-p1; H=math.hypot(A,B)
    if abs(C)>H or H==0: return 0.,-1.
    return math.atan2(B,A),math.acos(C/H)

LET='DWCOPE'; S2=math.sqrt(2)
@njit(cache=True)
def code(E,l):
    """index of the letter of a coplanar parcel in LET"""
    if E>=0: return 5
    p=l*l; q=p/(1+math.sqrt(max(0.,1+2*E*p)))
    if q<=1 or l<=0: return 4
    return 0 if l<lL else 1 if l<S2 else 2 if l<=lU else 3
def letter(E,l): return LET[code(E,l)]

@njit(cache=True)
def _can_cross(E,l,idx,m):
    """True if any two of the orbits cross for some orientation of their apsides"""
    for a in range(m):
        p=l[idx[a]]**2; e=math.sqrt(max(0.,1+2*E[idx[a]]*p))
        for b in range(a+1,m):
            P=l[idx[b]]**2; f=math.sqrt(max(0.,1+2*E[idx[b]]*P))
            if p*f+P*e>abs(p-P): return True
    return False
@njit(cache=True)
def _core(E,l,w,rng,kappa,ncol,merge,rmax,cap,weighted,rec):
    n=len(l); idx=np.arange(n); m=n; s=np.array([code(E[i],l[i]) for i in range(n)]); tr=np.zeros((6,6),np.int64); prod=np.zeros((6,6,6),np.int64); bad=0; log=[(0,0)]; log.pop()
    done=0; tries=0; planet=0.; escape=0.; H=[(0,0.)]; H.pop(); reason=0; last=0; pool=np.zeros(2000); npool=0; wcap=-1.; TWO=2*math.pi
    while done<ncol:
        if tries>=cap*ncol: reason=1; break
        if m<2: reason=3; break
        if tries-last>=2000 and (tries-last)%2000==0 and not _can_cross(E,l,idx,m): reason=2; break
        tries+=1; u0=rng.random(); u1=rng.random(); u2=rng.random(); u3=rng.random(); u4=rng.random(); u5=rng.random()
        a=int(u0*m); b=int(u1*m)
        if a==b: continue
        i=idx[a]; j=idx[b]; p1=l[i]*l[i]; p2=l[j]*l[j]; e1=math.sqrt(max(0.,1+2*E[i]*p1)); e2=math.sqrt(max(0.,1+2*E[j]*p2)); d=TWO*u2; c0,c1=_cross(p1,e1,p2,e2,d)
        if c1<0: continue
        t=c0+(c1 if u3<.5 else -c1); r=p1/(1+e1*math.cos(t))
        if r<=1 or r>rmax: continue
        x1=e1*math.sin(t)/l[i]; y1=l[i]/r; x2=e2*math.sin(t-d)/l[j]; y2=l[j]/r; dv=math.hypot(x1-x2,y1-y2)
        if weighted:
            W=(w[i]**(1/3)+w[j]**(1/3))*dv/max(abs(x1*y2-y1*x2),1e-12)*(4*E[i]*E[j])**1.5; pool[npool%2000]=W; npool+=1
            if npool>=200 and (wcap<0 or npool%2000==0): wcap=np.quantile(pool[:min(npool,2000)],.99)
            if wcap<0 or u5*wcap>W: continue
        M=w[i]+w[j]; X=(w[i]*x1+w[j]*x2)/M; Y=(w[i]*y1+w[j]*y2)/M; f1=w[j]/M; f2=w[i]/M; g=kappa*dv; cx=g*math.cos(TWO*u4); cy=g*math.sin(TWO*u4); lo=min(s[i],s[j]); hi=max(s[i],s[j]); br=False
        if merge: w[i]=M
        for k in range(1 if merge else 2):
            v,o,sg=(i,a,f1) if k==0 else (j,b,-f2)
            if merge: sg=0.
            vx=X+sg*cx; vy=Y+sg*cy; l[v]=r*vy; E[v]=.5*(vx*vx+vy*vy)-1/r; z=code(E[v],l[v]); tr[s[v],z]+=1; br|=not(lo<=z<=hi)
            if z!=s[v]: log.append((v,z)); s[v]=z
        prod[lo,hi,s[i]]+=1; bad+=br; done+=1; last=tries
        dead=(j,-1) if merge else (-1,-1)
        for v in ((i,j) if not merge else (i,i)):
            if s[v]>=4 and v!=dead[0]:
                q=0
                while q<m and idx[q]!=v: q+=1
                if q<m:
                    if s[v]==4: planet+=w[v]
                    else: escape+=w[v]
                    m-=1; idx[q:m]=idx[q+1:m+1].copy()
        if merge:
            q=0
            while q<m and idx[q]!=j: q+=1
            if q<m: m-=1; idx[q:m]=idx[q+1:m+1].copy()
        if rec and done%rec==0:
            q=0.
            for k in range(m):
                if lL-1e-12<=l[idx[k]]<=lU+1e-12: q+=w[idx[k]]
            H.append((done,q))
    return idx[:m].copy(),planet,escape,done,tries,reason,H,tr,prod,log,bad
def cascade(E,l,w,rng,kappa=0.,ncol=None,merge=False,rmax=200.,cap=60,weighted=False,rec=0,letters=False,ntarget=30):
    """Coplanar swarm with randomized apsides; collisions take place only where two ellipses cross.

    merge=False: momentum sharing at a constant number of parcels. The share kappa of the relative speed survives and is given a
                 random direction in the orbital plane (a planar unit vector); kappa=0 gives both parcels the centre-of-mass velocity.
    merge=True : the two parcels are replaced by one parcel of mass m1+m2 with the centre-of-mass velocity.
    ncol       : target number of pairwise collisions (default ntarget*N). Each collision involves two parcels.
    cap        : the run also ends after cap*ncol trial pairs. rmax: collisions beyond rmax are discarded.
    weighted   : pairs are accepted in proportion to (m1^(1/3)+m2^(1/3)) |v1-v2| / (|v1 x v2| T1 T2), the encounter rate of two crossing coplanar orbits.
    """
    n=len(l); ncol=ntarget*n if ncol is None else ncol; E=np.array(E,float); l=np.array(l,float); w=np.array(w,float); start=[letter(a,b) for a,b in zip(E,l)]
    idx,planet,escape,done,tries,reason,H,tr,prod,log,bad=_core(E,l,w,rng,float(kappa),ncol,merge,float(rmax),cap,weighted,rec)
    out=dict(E=E[idx],l=l[idx],w=w[idx],planet=planet,escape=escape,collisions=done,trials=tries,reason=('target','trials','no crossing','one parcel')[reason],target=ncol,parcels=len(idx),hist=np.array(H))
    if letters:
        word=start
        for v,z in log: word[v]+=LET[z]
        out.update(tr=tr,prod=collections.Counter({(LET[a]+LET[b],LET[c]):int(prod[a,b,c]) for a,b,c in zip(*np.nonzero(prod))}),word=word,bad=bad)
    return out
