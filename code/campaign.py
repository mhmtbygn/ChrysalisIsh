
"""All granular passages. Usage: python campaign.py (finished jobs in granular_runs.jsonl are skipped)."""
import sys,os,json,time,traceback
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import driver as D
from multiprocessing import Pool
KEEP=os.path.join(D.TMP,'keep'); os.makedirs(KEEP,exist_ok=True)
J=dict(m=2.01e21/D.MSAT,rho=1408.,fcore=(.5/3.0)/(.5/3.0+.5/.92),mu=3000/920)   # 50 per cent ice by mass
jobs=[]
def add(set_,**k): jobs.append((set_,k))
A=dict(q=1.09,e=.96); S2=(0.,.45)
for sd in range(3):
    for N in (500,1000,2000,4000):
        for s in S2: add('conv',N=N,s=s,seed=sd,**A)
for N in (250,500,1000,2000,4000):
    for s in S2: add('ordered',N=N,s=s,packing='fcc',**A)
for s in S2: add('conv',N=8000,s=s,seed=0,**A)
for q in (1.03,1.06,1.12,1.15,1.2,1.3,1.4):
    for s in S2: add('grid',N=8000,q=q,e=.96,s=s)
for q in (1.1,1.2,1.3,1.4,1.05): add('sph',N=8000,q=q,e=1-q/200,s=0.,**J)
for q in (1.03,1.09,1.15,1.2): add('grid',N=8000,q=q,e=.96,s=-.45)
for q in (1.09,1.2,1.3,1.4): add('multi',N=4000,q=q,e=.96)
for q in (1.2,1.3): add('multi_sph',N=4000,q=q,e=1-q/200,**J)
for N in (1000,4000):
    for s in S2: add('soft',N=N,s=s,scaleK=False,**A)
for s in S2:
    for e in (.8,.9,.99): add('ecc',N=4000,q=1.09,e=e,s=s)
    for r in (900.,1600.,2000.): add('dens',N=4000,q=1.09,e=.96,s=s,rho=r)
    add('zonal',N=4000,s=s,J2=.016324,**A); add('homog',N=4000,s=s,mu=1.,**A); add('direct',N=1000,s=s,theta=0.,**A)
for s in (.15,.3): add('spin',N=4000,q=1.09,e=.96,s=s)
for q in (1.1,1.2): add('sph_ordered',N=4000,q=q,e=1-q/200,s=0.,packing='fcc',**J)
for s in S2: add('conv',N=16000,s=s,seed=0,**A)
for k in (dict(s=0.,**A),dict(s=.45,**A),dict(s=0.,mu=1.,**A),dict(q=1.2,e=.96,s=.45)): add('late',N=4000,tends=(2.,4.,8.,20.),**k)
for q in (1.1,1.2,1.3): add('late_sph',N=4000,q=q,e=1-q/200,s=0.,tends=(2.,4.,8.,20.),**J)
# critical periapsis, replicated bodies at the highest resolutions, equal-density packing test, quadrupole near the edge of the window
for s in S2:
    for sd in range(3):
        for q in (1.16,1.17,1.18,1.19)+((1.15,1.2) if sd else ()): add('edge',N=8000,q=q,e=.96,s=s,seed=sd)
for sd in (1,2):
    for s in S2: add('conv',N=8000,s=s,seed=sd,**A)
for sd in (1,2):
    for s in S2: add('conv',N=16000,s=s,seed=sd,**A)
for s in S2:
    for N in (500,1000,2000,4000): add('ordered_eq',N=N,s=s,packing='fcc',match=True,**A)
    for o in (1,2): add('ordered_eq',N=4000,s=s,packing='fcc',match=True,orient=o,**A)
    for sd in range(3): add('dense_dis',N=4000,s=s,rho=1257.,seed=sd,**A); add('mono_dis',N=4000,s=s,spread=0.,seed=sd,**A)
    for q in (1.09,1.15,1.18,1.2): add('zonal_edge',N=8000,q=q,e=.96,s=s,J2=.016324)
for s in S2:
    for sd in range(3): add('rand_dis',N=4000,s=s,spread=0.,jitter=3.,seed=sd,**A)   # equal spheres without a start lattice
def go(a):
    i,(st,k)=a; k=dict(k); te=k.pop('tends',(2.,4.))
    try:
        if st.startswith('multi'): r=D.multipass(tag=f'j{i}',keep=f'{KEEP}/{st}_{i}',**k)
        else: r=D.passage(tag=f'j{i}',tends=te,keep=f'{KEEP}/{st}_{i}',**k)
        r['set']=st; r['job']=i; r['J2']=k.get('J2',0.); return r
    except Exception: return dict(set=st,job=i,error=traceback.format_exc())
if __name__=='__main__':
    out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'granular_runs.jsonl'); done=set()
    if os.path.exists(out): done={json.loads(l)['job'] for l in open(out) if 'error' not in l}
    t0=time.time()
    with Pool(int(os.environ.get('RING_PROCS','2'))) as p, open(out,'a') as f:
        for r in p.imap_unordered(go,[(i,j) for i,j in enumerate(jobs) if i not in done]):
            f.write(json.dumps(r)+'\n'); f.flush(); print(r['set'],r['job'],r.get('N'),r.get('q'),r.get('s'),'%.0fs'%r.get('wall',-1),'elapsed %.0f'%(time.time()-t0),r.get('error','')[-300:],flush=True)
