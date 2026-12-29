
"""Restricted three-body re-computation of the inbound ensemble (Saturn, Titan on a circular orbit, massless satellite)."""
import numpy as np
from scipy.stats import qmc, rankdata
mT=8978.1371/37931206.23; aT=1221870/60268; nT=np.sqrt((1+mT)/aT**3)
def run(n=4096,seed=1,tmax=100):
    u=qmc.LatinHypercube(6,seed=seed).random(n)
    a=25+25*u[:,0]; q=.55+2.4*u[:,1]; inc=.055*u[:,2]; off=(1.6*u[:,3]-.8)/aT; node=2*np.pi*u[:,4]; e=1-q/a
    def rf(r): E=np.arccos(np.clip((1-r/a)/e,-1,1)); return E,(E-e*np.sin(E))*a**1.5
    E0,t0=rf(23.); E1,t1=rf(aT); dt=t0-t1
    def st(E):
        r=a*(1-e*np.cos(E)); return a*(np.cos(E)-e),-a*np.sqrt(1-e*e)*np.sin(E),np.sqrt(a)/r*np.sin(E),np.sqrt(a*(1-e*e))/r*np.cos(E)
    X,Y,VX,VY=st(E0); Xc,Yc,_,_=st(E1); w=2*np.pi*np.modf(u[:,5]*7.3)[0]
    def rot(x,y):
        x1=x*np.cos(w)-y*np.sin(w); y1=x*np.sin(w)+y*np.cos(w)
        return np.stack([x1*np.cos(node)-y1*np.cos(inc)*np.sin(node),x1*np.sin(node)+y1*np.cos(inc)*np.cos(node),y1*np.sin(inc)],1)
    x=rot(X,Y); v=rot(VX,VY); c=rot(Xc,Yc); lam=np.arctan2(c[:,1],c[:,0])+off-nT*dt
    titan=lambda t: aT*np.stack([np.cos(lam+nT*t),np.sin(lam+nT*t),0*t],1)
    def acc(x,t):
        r=np.linalg.norm(x,axis=1)[:,None]; T=titan(t); d=T-x; dd=np.linalg.norm(d,axis=1)[:,None]; return -x/r**3+mT*(d/dd**3-T/aT**3)
    t=np.zeros(n); hit=np.zeros(n,bool); hitT=np.zeros(n,bool); rmin=np.full(n,99.); rec=[]
    def osc():
        r=np.linalg.norm(x,axis=1); h=np.linalg.norm(np.cross(x,v),axis=1); en=.5*(v**2).sum(1)-1/r; ee=np.sqrt(np.maximum(0,1+2*en*h*h)); return r,h,h*h/(1+ee),np.linalg.norm(titan(t)-x,axis=1),ee
    rec.append(osc()); last=None
    for k in range(1,tmax+1):
        while True:
            act=(t<k-1e-12)&~hit&~hitT
            if not act.any(): break
            r=np.linalg.norm(x,axis=1); dT=np.linalg.norm(titan(t)-x,axis=1); H=np.where(act,np.minimum.reduce([np.full(n,.2),.03*r**1.5,.05*dT/.4,k-t]),0); h=H[:,None]
            k1=acc(x,t);k2=acc(x+h/2*v,t+H/2);k3=acc(x+h/2*v+h*h/4*k1,t+H/2);k4=acc(x+h*v+h*h/2*k2,t+H)
            x=x+h*v+h*h/6*(k1+k2+k3); v=v+h/6*(k1+2*k2+2*k3+k4); t=t+H
            r=np.linalg.norm(x,axis=1); rmin=np.minimum(rmin,r); hit|=r<=1; hitT|=np.linalg.norm(titan(t)-x,axis=1)<2575/60268
        if k<=9: rec.append(osc())
        if k==35: mid=osc()
    return q,hit,hitT,np.array(rec),rmin,mid
def words(rec):
    r,h,qq,dT,_=[rec[:,i].T for i in range(5)]; rH=aT*(mT/3)**(1/3); f=lambda y: np.diff(y,axis=1,prepend=y[:,:1]); dq,dh,dd=f(qq),f(h),f(dT)
    s=np.full(qq.shape,'S'); s[dd<0]='A'; s[dT<rH]='H'; s[dh<-.0005]='L'; s[dq<-.001]='Q'; return np.array([''.join(z) for z in s]),h,qq
def auc(s,y): rk=rankdata(s); n1=y.sum(); return (rk[y].sum()-n1*(n1+1)/2)/(n1*(~y).sum())

if __name__=='__main__':
    import os,json
    U=136780/60268; q0,hit,hitT,rec,rmin,mid=run(); W,h,qq=words(rec); has=lambda w: np.array([w in s for s in W]); loss=h[:,9]<h[:,0]-.001
    tab=[(lo,hi,int(s.sum()),int((loss&s).sum()),int((has('LL')&loss&s).sum()),int((has('AL')&loss&s).sum()),int((has('AQ')&loss&s).sum()),int((hit&s).sum())) for lo,hi in ((.55,1),(1,1.5),(1.5,2),(2,2.95)) for s in [(q0>=lo)&(q0<hi)]]
    qm,em=mid[2],mid[4]; sel=(qm>1.03)&(qm<1.165)&(em>.9)&(em<.99)&~hit; win=(qm>1)&(qm*(1+em)<=U); S={w:(float(has(w).mean()),int((has(w)&hit).sum()),int((has(w)&~hit).sum())) for w in ('AAALL','LL','AL','AQ')}
    out=dict(impact=float(hit.mean()),auc=float(auc(-q0,hit)),words=S,table=tab,selection=float(sel.mean()),window=float(win.mean())); print(out)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results'),exist_ok=True)
    json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','ensemble_check.json'),'w'))
