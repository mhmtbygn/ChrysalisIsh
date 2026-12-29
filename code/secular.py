"""Share of sampled satellite systems whose removal reverses the sign of the secular detuning of the planetary spin."""
import numpy as np
def secular_share(n=2_000_000,seed=1):
    """rigid precession constant with Titan and the lost satellite; tilt 26.73 deg, mode frequency 0.692 arcsec per year"""
    R=60268e3; mu=37931206.23e9; J2=16290.573e-6*(60330/60268)**2; yr=365.25*86400; om=2*np.pi/(10.55*3600); npl=2*np.pi/(29.46*yr); G=6.6743e-11; mIap=120.51511e9/mu; mT=8978.1371e9/mu; aT=1221870e3/R; asec=np.pi/180/3600; k=np.sqrt(mu/R**3)
    al=lambda lam,m,a: 1.5*npl**2/om*(J2+.5*(mT*aT**2+m*a**2))/(lam+(mT*np.sqrt(aT)+m*np.sqrt(a))*k/om)*yr/asec
    c=np.cos(np.radians(26.73)); f=lambda l: al(l,0.,30.)*c-.692; lo,hi=.2,.25
    for _ in range(60): md=(lo+hi)/2; lo,hi=(md,hi) if f(md)>0 else (lo,md)
    rng=np.random.default_rng(seed); lam=rng.uniform(.21,.24,n); a=rng.uniform(28,38,n); sh=lambda m: float(((al(lam,m*mIap,a)*c>.692)&(al(lam,0.,a)*c<.692)).mean())
    return dict(critical_inertia=lo,share=sh(rng.uniform(.1,3,n)),fixed={m:sh(m) for m in (.5,1.,2.)})
if __name__=='__main__': print(secular_share())
