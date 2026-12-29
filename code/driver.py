
import numpy as np, subprocess, os, json, time, hashlib
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
HERE=os.path.dirname(os.path.abspath(__file__)); TMP=os.path.join(os.environ.get('RING_SCRATCH','/tmp'),'ring_runs'); os.makedirs(TMP,exist_ok=True)
R=60268e3; MU=37931206.23e9; GN=6.6743e-11; TAU=np.sqrt(R**3/MU); RHOS=3*(MU/GN)/(4*np.pi*R**3)
MSAT=MU/GN; MIAP=120.51511e9/GN; MRING=1.54e19; LO,UP=74658/60268,136780/60268
def bodyR(m,rho): return (m*RHOS/rho)**(1/3)
def call(x,v,m,rad,alive,planet,drag,dt,ns,D,K,Cd,theta=.6,J2=0.,nsnap=1,tag='a',threads=1):
    N=len(m); fi=f'{TMP}/{tag}.in'; fo=f'{TMP}/{tag}.out'
    with open(fi,'wb') as f:
        np.int32(N).tofile(f); x.astype('f8').tofile(f); v.astype('f8').tofile(f); m.astype('f8').tofile(f); rad.astype('f8').tofile(f); alive.astype('i4').tofile(f)
    subprocess.run([f'{HERE}/rubble',fi,fo,str(planet),*[repr(float(z)) for z in (drag,dt)],str(int(ns)),*[repr(float(z)) for z in (theta,D,K,Cd,J2)],str(nsnap)],check=True,env=dict(os.environ,OMP_NUM_THREADS=str(threads)))
    out=[]; rec=N*52
    b=open(fo,'rb').read(); os.remove(fi); os.remove(fo)
    for k in range(len(b)//rec):
        c=b[k*rec:(k+1)*rec]; out.append((np.frombuffer(c[:24*N],'f8').reshape(N,3).copy(),np.frombuffer(c[24*N:48*N],'f8').reshape(N,3).copy(),np.frombuffer(c[48*N:],'i4').copy()))
    return out
def make_body(N,m,rho,fcore=.2,mu=2.5,packing='amorphous',scaleK=True,Kref=400.,seed=0,tag='b',threads=1,spread=.2,match=False,jitter=.3):
    """fcore: core volume fraction, mu: core/mantle material density ratio (1 = homogeneous), spread: half-width of the uniform size distribution.
    The body is relaxed at the nominal bulk density. info['d'] is the mean sphere diameter.
    match: readjust the diameters of an ordered (fcc) body as well, so that ordered and disordered bodies have the same relaxed density.
    jitter: largest random displacement along each axis at the start, in units of the lattice spacing before the expansion by 1.5. Values above 1 remove the order of the start lattice."""
    if packing=='fcc': spread=0.
    key=hashlib.md5(repr((N,float(m),float(rho),fcore,mu,packing,scaleK,Kref,seed,spread,'v3')+(('match',) if match else ())+(('jitter',jitter) if jitter!=.3 else ())).encode()).hexdigest()[:16]; fn=f'{TMP}/body_{key}.npz'
    if os.path.exists(fn):
        z=np.load(fn,allow_pickle=False); return z['x'],z['v'],z['w'],z['rad'],z['core'],json.loads(str(z['info']))
    Rc=bodyR(m,rho); wb=np.sqrt(m/Rc**3); d250=2*Rc*(.74048/250)**(1/3); phi=.74048 if packing=='fcc' else .66
    n=int(np.ceil((N)**(1/3)))+3; g=np.arange(-n,n+1); G=np.array(np.meshgrid(g,g,g,indexing='ij')).reshape(3,-1).T
    P=G[(G.sum(1)%2)==0]/np.sqrt(2)+np.array([.13,.07,.031]); r=np.linalg.norm(P,axis=1); o=np.argsort(r)[:N]; P=P[o]
    rng=np.random.default_rng(seed); f=np.ones(N)
    if packing!='fcc': P=P*1.5+rng.uniform(-jitter,jitter,P.shape); f=rng.uniform(1-spread,1+spread,N)
    o=np.argsort(np.linalg.norm(P,axis=1)); P=P[o]; vol=f**3; cv=np.cumsum(vol)/vol.sum(); core=cv<=fcore+1e-9
    w=vol*np.where(core,mu,1.); w*=m/w.sum()
    d=2*Rc*(phi/N/np.mean(f**3))**(1/3); x=P*d; v=np.zeros_like(x)
    for it in range(1 if packing=='fcc' and not match else 3):
        x=x-(w[:,None]*x).sum(0)/m; K=Kref*(d250/d)**2 if scaleK else Kref; dt=.16/np.sqrt(K); tr=6 if packing=='fcc' else (14 if it==0 else 5)
        ns=int(np.ceil(tr/wb/dt)); x,v,al=call(x,v,w,f*d/2,np.ones(N,int),0,2*wb,dt,ns,d*(1+spread),K,.6*np.sqrt(K),tag=tag,threads=threads)[-1]
        x-=(w[:,None]*x).sum(0)/m; reff=np.sqrt(5/3*(vol[:,None]*(x-(vol[:,None]*x).sum(0)/vol.sum())**2).sum()/vol.sum()); rho_eff=m/reff**3*RHOS
        if (packing=='fcc' and not match) or it==2: break
        k=(rho_eff/rho)**(1/3); d*=k; x*=k; v[:]=0
    v[:]=0; t=cKDTree(x); pr=t.query_pairs(d*(1+spread),output_type='ndarray'); sep=np.linalg.norm(x[pr[:,0]]-x[pr[:,1]],axis=1); nc=2*(sep<(f[pr[:,0]]+f[pr[:,1]])*d/2).sum()/N
    info=dict(Rc=float(Rc),wb=float(wb),d=float(d),dmax=float(d*(1+spread)),K=float(K),dt=float(dt),rho_eff=float(rho_eff),phi=float(((f*d/2)**3).sum()/reff**3),contacts=float(nc))
    t_=f'{fn}.{os.getpid()}.npz'; np.savez(t_,x=x,v=v,w=w,rad=f*d/2,core=core,info=json.dumps(info)); os.replace(t_,fn); return x,v,w,f*d/2,core,info
def orbit_state(q,e,r0=4.):
    p=q*(1+e); f=-np.arccos(np.clip((p/r0-1)/e,-1,1)); h=np.sqrt(p)
    X=np.array([r0*np.cos(f),r0*np.sin(f),0]); V=np.array([-np.sin(f)/h,(e+np.cos(f))/h,0])
    # time to periapsis
    F=np.linspace(0,-f,200001); g=1/(1+e*np.cos(F))**2; T=p**1.5*np.sum((g[1:]+g[:-1])/2)*(F[1]-F[0])
    return X,V,T
import ctypes
_lib=ctypes.CDLL(os.path.join(HERE,'libpot.so')); _fp=np.ctypeslib.ndpointer('f4',flags='C'); _lib.pot.argtypes=[ctypes.c_int,_fp,_fp,_fp,_fp,np.ctypeslib.ndpointer('f8',flags='C')]
def selfpot(x,w):
    o=np.zeros(len(w)); y=np.ascontiguousarray(x.T,dtype='f4'); _lib.pot(len(w),y[0].copy(),y[1].copy(),y[2].copy(),np.ascontiguousarray(w,dtype='f4'),o); return o
def groups(x,v,w,al,d,link=1.5):
    """bound multi-grain components; label -1 = isolated, -2 = impacted; 0 = remnant"""
    N=len(w); lab=np.full(N,-1); idx=np.where(al==1)[0]; lab[al!=1]=-2
    y=x[idx]-x[idx].mean(0); t=cKDTree(y); pr=t.query_pairs(link*d,output_type='ndarray')
    c=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(idx),)*2),directed=False)[1]
    comp=[]; cnt=np.bincount(c)
    for k in np.where(cnt>1)[0]:
        s=np.where(c==k)[0]
        while len(s)>1:
            g=idx[s]; yy=y[s]; M=w[g].sum(); vc=(w[g,None]*v[g]).sum(0)/M; e=.5*((v[g]-vc)**2).sum(1)+selfpot(yy-yy.mean(0),w[g])
            if (e<0).all(): break
            s=s[e<0]
        if len(s)>1: comp.append(idx[s])
    comp.sort(key=lambda g:-w[g].sum())
    for k,g in enumerate(comp): lab[g]=k
    for _ in range(20):
        r=lab==0; M=w[r].sum(); xc=(w[r,None]*x[r]).sum(0)/M; vc=(w[r,None]*v[r]).sum(0)/M; rh=np.linalg.norm(xc)*(M/3)**(1/3); add=0
        for k in range(1,lab.max()+1):
            g=lab==k
            if not g.any(): continue
            m1=w[g].sum(); a=(w[g,None]*x[g]).sum(0)/m1-xc; u=(w[g,None]*v[g]).sum(0)/m1-vc; ra=np.linalg.norm(a)
            if ra<rh and .5*u@u<(M+m1)/ra: lab[g]=0; add+=1
        g=np.where(lab==-1)[0]; ra=np.linalg.norm(x[g]-xc,axis=1); u2=((v[g]-vc)**2).sum(1); h=g[(ra<rh)&(.5*u2<M/ra)]; lab[h]=0; add+=len(h)
        if not add: break
    u=np.unique(lab[lab>0]); 
    for i,k in enumerate(u): lab[lab==k]=i+1
    return lab
def parcels(x,v,w,lab,core):
    """each isolated grain and each retained aggregate (centre of mass) as one ballistic parcel"""
    P=[]
    for k in range(lab.max()+1):
        g=lab==k; M=w[g].sum(); P.append((M,*(w[g,None]*x[g]).sum(0)/M,*(w[g,None]*v[g]).sum(0)/M,k,g.sum(),w[g&core].sum()/M))
    g=np.where(lab==-1)[0]
    A=np.column_stack([w[g],x[g],v[g],np.full(len(g),-1),np.ones(len(g)),core[g].astype(float)]) if len(g) else np.zeros((0,10))
    return np.vstack([np.array(P).reshape(-1,10),A])
def elements(P):
    """osculating Keplerian elements (point-mass field)"""
    x,v=P[:,1:4],P[:,4:7]; r=np.linalg.norm(x,axis=1); h=np.cross(x,v); H=np.linalg.norm(h,axis=1); E=.5*(v**2).sum(1)-1/r; p=H*H; e=np.sqrt(np.maximum(0,1+2*E*p)); return E,h[:,2],p,e,p/(1+e)
def elements_zonal(P,J2):
    """energy, axial angular momentum and true periapsis of near-equatorial parcels in the field of a planet with quadrupole J2 (Phi=-1/r-J2/(2 r^3) in the equator)"""
    x,v=P[:,1:4],P[:,4:7]; r=np.linalg.norm(x,axis=1); c2=(x[:,2]/r)**2; h=np.cross(x,v); E=.5*(v**2).sum(1)-1/r+J2*(1.5*c2-.5)/r**3; lz=h[:,2]; H2=(h**2).sum(1); q=np.zeros(len(r))
    for i in range(len(r)):   # largest root of 2E r^3+2 r^2-H2 r+J2=0 below the present radius at which the radial velocity vanishes: the periapsis
        z=np.roots([2*E[i],2.,-H2[i],J2]); z=np.sort(z[abs(z.imag)<1e-9].real); z=z[(z>0)&(z<=r[i]*(1+1e-9))]; q[i]=z[-1] if len(z) else 0.
    return E,lz,q
def budget(P,lab,x,v,w,al,m,lo=LO,up=UP):
    """axial angular momentum per unit body mass, summed directly over the ring part and over every member of the complement (remnant, spin of aggregates, other debris, spheres absorbed by the planet)"""
    E,lz,p,e,q=elements(P); k=P[:,7]; ring=(k!=0)&(E<0)&(q>1)&(lz>0)&(lz**2>=lo)&(lz**2<=up); Lx=w*np.cross(x,v)[:,2]; on=al==1; orb=(P[:,0]*lz)
    tot=float(Lx.sum()); hit=float(Lx[~on].sum()); spin=float(Lx[on].sum()-orb.sum())
    return dict(eta=float(P[ring,0].sum()/m),L_ring=float(orb[ring].sum()/m),L_remnant=float(orb[k==0].sum()/m),L_other=float(orb[(k!=0)&~ring].sum()/m),L_planet=hit/m,M_planet=float(w[~on].sum()/m),L_spin=spin/m,L_total=tot/m)
def rotate(x,seed):
    """random rotation of a body, used to vary the orientation of an ordered lattice"""
    from scipy.spatial.transform import Rotation
    return Rotation.random(random_state=seed).apply(x)
def summary(P,m,lo=LO,up=UP):
    E,lz,p,e,q=elements(P); rem=P[:,7]==0; M=P[:,0]/m; deb=~rem; bound=deb&(E<0)&(q>1); esc=deb&(E>=0)&(q>1); fall=deb&(q<=1)
    ok=bound&(lz>0)&(lz**2>=lo)&(lz**2<=up); iso=P[:,7]==-1
    f=lambda s: float(M[s].sum())
    return dict(remnant=f(rem),bound=f(bound),escape=f(esc),returning_impact=f(fall),compat=f(ok),compat_iso=f(ok&iso),bound_core=float((M*P[:,9])[bound].sum()),remE=float(E[rem][0]),remp=float(p[rem][0]),remq=float(q[rem][0]),
       lz_bound=float((M*lz)[bound].sum()/max(M[bound].sum(),1e-30)),nbound=int(P[bound,8].sum()),ngroups=int((P[:,7]>0).sum()))
def passage(N,q,e,s,m=MIAP/MSAT,rho=1200.,fcore=.2,mu=2.5,packing='amorphous',scaleK=True,Kref=400.,tends=(2.,),seed=0,theta=.6,J2=0.,tag='p',threads=1,body=None,keep=None,spread=.2,match=False,orient=0,jitter=.3):
    t0=time.time()
    x,v,w,rad,core,info=body if body is not None else make_body(N,m,rho,fcore,mu,packing,scaleK,Kref,seed,tag,threads,spread,match,jitter)
    x=x.copy();v=v.copy()
    if orient: x=rotate(x,orient)
    if s: v=v+np.cross([0,0,s*info['wb']],x)
    X,V,T=orbit_state(q,e); x=x+X; v=v+V; al=np.ones(N,int); J0=(w*np.cross(x,v)[:,2]).sum()/m
    out=[]; t=0.
    for te in tends:
        span=(te*T-t) if te<=20 else te-t   # te<=20: multiples of T; otherwise absolute tau
        ns=int(np.ceil(span/info['dt'])); dt=span/ns
        x,v,al=call(x,v,w,rad,al,1,0.,dt,ns,info['dmax'],info['K'],.6*np.sqrt(info['K']),theta=theta,J2=J2,tag=tag,threads=threads)[-1]; t+=span
        lab=groups(x,v,w,al,info['d']); P=parcels(x,v,w,lab,core); S=summary(P,m); S['impact']=float(w[al!=1].sum()/m); S['t']=t; S['budget']=dict(budget(P,lab,x,v,w,al,m),L_initial=float(J0)); S['dJ']=float((w*np.cross(x,v)[:,2]).sum()/m/J0-1)
        g=lab==0; xc=(w[g,None]*x[g]).sum(0)/w[g].sum(); vc=(w[g,None]*v[g]).sum(0)/w[g].sum(); y=x[g]-xc; u=v[g]-vc; Lz=(w[g]*np.cross(y,u)[:,2]).sum(); I=(w[g]*(y[:,:2]**2).sum(1)).sum(); S['rem_spin']=float(Lz/I/info['wb'])
        out.append(S)
        if keep: np.savez_compressed(f'{keep}_t{te:g}.npz',P=P,lab=lab,x=x,v=v,w=w,al=al,core=core,m=m,Ltot=float((w*np.cross(x,v)[:,2]).sum()/m))
    return dict(N=N,q=q,e=e,s=s,m=m*MSAT/MIAP,rho=rho,fcore=fcore,mu=mu,packing=packing,scaleK=scaleK,seed=seed,spread=spread,match=match,orient=orient,jitter=jitter,d_km=info['d']*R/1e3,phi=info['phi'],contacts=info['contacts'],rho_eff=info['rho_eff'],K=info['K'],c_kms=np.sqrt(info['K'])*info['d']*R/TAU/1e3,wall=time.time()-t0,out=out)

def multipass(N,q,e,npass=4,m=MIAP/MSAT,rho=1200.,fcore=.2,mu=2.5,seed=0,tag='mp',threads=1,keep=None,s=0.):
    x,v,w,rad,core,info=make_body(N,m,rho,fcore,mu,'amorphous',True,400.,seed,tag,threads); m0=m; res=[]; qq,ee=q,e; t0=time.time()
    if s: v=v+np.cross([0,0,s*info['wb']],x)
    for k in range(npass):
        n=len(w); X,V,T=orbit_state(qq,ee); y=x+X; u=v+V; al=np.ones(n,int); ns=int(np.ceil(4*T/info['dt'])); mk=w.sum()
        y,u,al=call(y,u,w,rad,al,1,0.,4*T/ns,ns,info['dmax'],info['K'],.6*np.sqrt(info['K']),tag=tag,threads=threads)[-1]
        lab=groups(y,u,w,al,info['d']); P=parcels(y,u,w,lab,core); S=summary(P,m0); S['impact']=float(w[al!=1].sum()/m0); S.update(npass=k+1,q_in=float(qq),e_in=float(ee))
        g=lab==0; M=w[g].sum(); xc=(w[g,None]*y[g]).sum(0)/M; vc=(w[g,None]*u[g]).sum(0)/M; x=y[g]-xc; v=u[g]-vc; w=w[g]; core=core[g]; rad=rad[g]
        I=(w*(x[:,:2]**2).sum(1)).sum(); S['rem_spin']=float((w*np.cross(x,v)[:,2]).sum()/I/info['wb']); res.append(S)
        if keep: np.savez_compressed(f'{keep}_pass{k+1}.npz',P=P,m=m0)
        if S['remE']>=0 or S['remq']<=1: break
        qq=S['remq']; ee=np.sqrt(max(0,1+2*S['remE']*S['remp']))
    return dict(N=N,q=q,e=e,s=s,m=m0*MSAT/MIAP,rho=rho,fcore=fcore,mu=mu,seed=seed,multipass=True,wall=time.time()-t0,out=res)
