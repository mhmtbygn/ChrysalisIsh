"""Recalculates all tables and summary values from the stored results; writes ../results/tables/*.csv and ../results/values.json.
Rows are kept as text: $...$ marks a mathematical expression."""
import os,json,csv,pickle,numpy as np
import driver as D, theorem as T, population as P
from cascades import interval
from population import RES,K,ALL,RUNS,LATE,sel,debris,first
from figures import lever_points,b_ring_parcels,MR,mean2,JQ
last=lambda r: r['out'][-1]
S2_=(0.,.45); QS=(1.03,1.06,1.09,1.12,1.15,1.16,1.17,1.18,1.19,1.2,1.3,1.4); V={}; TAB={}
pc=lambda x,n=1: f'{100*x:.{n}f}'
f=lambda x,n=1: f'{x:.{n}f}'
sci=lambda x: (lambda m,e: rf'${m} \times 10^{{{int(e)}}}$')(*f'{x:.1e}'.split('e'))
spin=lambda s: '0' if s==0 else f'{s:.2f}'.rstrip('0') if s>0 else '−'+f'{-s:.2f}'
rng_=lambda y,n=1: f(min(y),n) if len(y)==1 else f'{f(min(y),n)}–{f(max(y),n)}'
mr=lambda y,n=1: f(np.mean(y),n)+(f' ({rng_(y,n)})' if len(y)>1 else '')
single=[r for r in RUNS if not r.get('multipass')]
grid=lambda q,s: sorted(sel(('grid','conv','edge'),q=float(q),s=float(s),N=8000),key=lambda r:r['seed'])
def bracket(r,zonal=0.,p=None):
    E,l,w=debris(r,20 if r['set'].startswith('late') else 4,p=p,zonal=zonal); a,b=(D.LZ,D.UZ) if zonal else (T.lL,T.lU)
    if not len(l): return dict(b=0.,lo=0.,sc=0.,up=0.,m=np.nan,l=l,w=w)
    return dict(b=w.sum(),lo=T.lower(l,w,b),sc=T.screened(l,w,a,b),up=T.upper(l,w,a,b),m=(w*l).sum()/w.sum(),l=l,w=w)
def edges_zonal():
    J=(16290.573e-6*(60330/60268)**2,-935.314e-6*(60330/60268)**4,86.340e-6*(60330/60268)**6)
    g=lambda r: np.sqrt(r*(1+1.5*J[0]/r**2-15/8*J[1]/r**4+35/16*J[2]/r**6)); V['corr2']=f(2*(1+J[0]/2-3*J[1]/8+5*J[2]/16),3); return g(T.LO),g(T.UP)
D.LZ,D.UZ=edges_zonal()

def granular():
    V['nruns']=str(len(ALL)); V['djmax']=sci(max(abs(o['dJ']) for r in single if r['set']!='direct' for o in r['out'])); V['djdir']=sci(max(abs(o['dJ']) for r in single if r['set']=='direct' for o in r['out'])); V['djlate']=sci(max(abs(o['dJ']) for r in LATE for o in r['out']))
    inc=[]
    for r in single:
        X=np.load(f"{K}/{r['set']}_{r['job']}_t4.npz")['P']; E,l,p,e,q=D.elements(X); b=(X[:,7]!=0)&(E<0)&(q>1); inc+=list(np.degrees(np.arccos(np.clip(l[b]/np.sqrt(p[b]),-1,1))))
    V['imax']=f(np.ceil(10*max(inc))/10)
    names=[('Resolution, disordered packing','conv'),('Resolution, ordered packing, density not adjusted','ordered'),('Resolution, ordered packing, nominal density','ordered_eq'),('Equal spheres, displaced lattice at the start','mono_dis'),('Equal spheres, random positions at the start','rand_dis'),('Disordered packing, density raised to 1,257 kg m{sup:−3}','dense_dis'),('Periapsis and spin','grid'),('Critical periapsis, repeated preparations','edge'),('Comparison body, disordered packing','sph'),('Comparison body, ordered packing','sph_ordered'),('Repeated encounters, reference body','multi'),('Repeated encounters, comparison body','multi_sph'),('Constant stiffness','soft'),('Eccentricity 0.80, 0.90 and 0.99','ecc'),('Bulk density 900, 1,600 and 2,000 kg m{sup:−3}','dens'),('Uniform internal density','homog'),('Planet with $J_{2}$','zonal'),('Planet with $J_{2}$, near the critical periapsis','zonal_edge'),('Direct summation of all pairs','direct'),('Intermediate spin','spin'),('Continued to 65 h, reference mass','late'),('Continued to 65 h, comparison body','late_sph')]
    rows=['Set | Spheres | $q_{0}/R$ | $s$ | Runs']; tot=0
    for n,s in names:
        R=[r for r in ALL if r['set']==s]; tot+=len(R)
        if not R: print('no runs in',s); continue
        u=lambda k,g: (lambda v: g(v[0]) if len(v)==1 else ', '.join(g(x) for x in v) if len(v)<4 else f'{g(v[0])}–{g(v[-1])}')(sorted({r.get(k,0.) for r in R}))
        rows.append(f"{n} | {u('N',lambda x:f'{x:,}')} | {u('q',lambda x:f(x,2))} | {u('s',spin)} | {len(R)}")
    assert tot==len(ALL),(tot,len(ALL)); TAB['sets']=rows
    # momentum balance
    L=lever_points(); d=np.array([abs(a-b)/a for _,a,b,_ in L]); V['nlever']=str(len(L)); V['levmed']=f(100*np.median(d),3); V['levmax']=f(100*d.max(),2); V['levmaxeta']=f(L[int(d.argmax())][1],4); V['etamin'],V['etamax']=f(min(v[1] for v in L),4),f(max(v[1] for v in L),2)
    # resolution
    for s in S2_:
        for N in (500,1000,2000,4000,8000,16000):
            y=[100*last(r)['bound'] for r in sel('conv',N=N,s=s)]; k=f"c{'45' if s else '0'}_{N}"
            if y: V[k]=f(np.mean(y)); V[k+'r']=rng_(y)
    V['ordmax']=f(max(100*last(r)['bound'] for r in sel(('ordered','ordered_eq'),s=0.)))
    B=[('Disordered, diameters within 20%',sel('conv',N=4000)),('Equal spheres, displaced lattice at the start',sel('mono_dis')),('Disordered, higher density',sel('dense_dis')),('Ordered, density not adjusted',sel('ordered',N=4000)),('Ordered, nominal density',sel('ordered_eq',N=4000)),('Equal spheres, random positions at the start',sel('rand_dis'))]
    TAB['pack']=['Body | Bulk density (kg m{sup:−3}) | Contacts per sphere | $n$ per spin | Bound, $s = 0$ | Bound, $s = 0.45$']
    for i,(n,R) in enumerate(B):
        y=[[100*last(r)['bound'] for r in R if r['s']==s] for s in S2_]
        if not all(y): continue
        TAB['pack'].append(f"{n} | {np.mean([r['rho_eff'] for r in R]):,.0f} | {np.mean([r['contacts'] for r in R]):.1f} | {len(y[0])} | {mr(y[0])} | {mr(y[1])}")
        for s,z in zip(('0','45'),y): V[f'pk{i}_{s}']=f(np.mean(z)); V[f'pk{i}_{s}r']=rng_(z)
    R=sel('ordered_eq')
    if R: V['eqrho']=f(max(100*abs(r['rho_eff']/r['rho']-1) for r in R),2); V['eqcontacts']=f(np.mean([r['contacts'] for r in R if r['N']==4000]))

def brackets():
    F=MR(first(1.09,0.)); rows=['$q_{0}/R$ | $s$ | $n$ | Bound debris | ${\\overline{\\ell}}^{2}$ ($R$) | $M_{\\min}$ | No exchange | $M_{\\max}$']; M={}
    for s in S2_:
        for q in QS:
            B=[bracket(r) for r in grid(q,s)]; M[q,s]=B
            if not B: continue
            g=lambda k: f(np.mean([b[k] for b in B])*F); m=[b['m']**2 for b in B if b['b']>0]
            rows.append(f"{q:.2f} | {spin(s)} | {len(B)} | {g('b')} | {f(np.mean(m),2) if m else '–'} | {g('lo')} | {g('sc')} | {g('up')}")
            k=f"{int(round(100*q))}_{'45' if s else '0'}"
            for a in ('b','lo','sc','up'): V[f'{a}{k}']=g(a); V[f'{a}{k}r']=rng_([b[a]*F for b in B])
            if m: V[f'm{k}']=f(np.mean(m),3); V[f'm{k}r']=rng_(m,3)
    TAB['bracket']=rows
    near=[q for q in QS if 1.14<q<1.21]
    def cross(m): i=[j for j in range(1,len(m)) if m[j]>T.lU>=m[j-1]]; return np.interp(T.lU,m[i[0]-1:i[0]+1],near[i[0]-1:i[0]+1]) if i else np.nan
    for s,t in ((0.,'0'),(.45,'45')):
        A=[[b['m'] for b in M[q,s]] for q in near]; V['qc'+t]=f(cross([np.mean(a) for a in A]),2); V['qc'+t+'l']=f(cross([np.mean(a) for a in A]),3)
        c=[cross([a[j] for a in A]) for j in range(min(map(len,A)))]; V['qc'+t+'r']=f'{f(np.nanmin(c),3)}–{f(np.nanmax(c),3)}'; print('crossing',s,c,[len(a) for a in A])
        V['full'+t]=', '.join(f'{q:.2f}: {sum(b["m"]<=T.lU for b in M[q,s])}/{len(M[q,s])}' for q in near)
    fr=[np.mean([b['sc'] for b in M[q,s]])/np.mean([b['b'] for b in M[q,s]]) for q in (1.09,1.12,1.15) for s in S2_]; V['fraclo'],V['frachi']=pc(min(fr),0),pc(max(fr),0)
    V['max0']=f(max(np.mean([b['b'] for b in M[q,0.]]) for q in QS if M[q,0.])*F); V['max45']=f(max(np.mean([b['b'] for b in M[q,.45]]) for q in QS if M[q,.45])*F)
    X,tot=b_ring_parcels(); w=X[:,5]; g=[(q,s,bracket(first(q,s))) for s in S2_ for q in (1.03,1.06,1.09,1.12,1.15,1.2,1.3,1.4)]; BE=117580/60268
    av=lambda c: (w*X[:,c]).sum()/w.sum()
    V.update(pB=f(100*w.sum()/tot),pBmax=f(max(100*b['w'][b['l']**2<BE].sum()/b['b'] for *_,b in g if b['b']>0)),nB=str(len(X)),nBpass=str(len({(a,b) for a,b in X[:,:2]})),qBmax=f(X[:,0].max(),2),eBlo=f(X[:,2].min(),3),eBhi=f(X[:,2].max(),3),qBlo=f(X[:,3].min(),3),qBhi=f(X[:,3].max(),3),pBlo=f(X[:,4].min(),3),pBhi=f(X[:,4].max(),3),lBlo=f(X[:,4].min()**.5,3),lBhi=f(X[:,4].max()**.5,3),eBm=f(av(2),3),qBm=f(av(3),3),pBm=f(av(4),3))
    al=np.concatenate([b['l']**2 for *_,b in g]); V['pall0'],V['pall1']=f(al.min(),2),f(al.max(),2)
    e=np.concatenate([np.sqrt(np.maximum(0,1+2*E*l*l)) for E,l,_ in (debris(first(q,s)) for q,s,_ in g)]); aw=np.concatenate([b['w'] for *_,b in g]); V['ebelow']=f(100*aw[e<.951].sum()/aw.sum()); V['eall0'],V['eall1']=f(e.min(),3),f(e.max(),3)
    J2=.016324; rows=['$q_{0}/R$ | $s$ | Spheres | Bound, K | Bound, Z | $M_{\\min}$, K | $M_{\\min}$, Z | No exchange, K | No exchange, Z | $M_{\\max}$, K | $M_{\\max}$, Z']; D_=[]
    for r in sorted(sel(('zonal','zonal_edge')),key=lambda r:(r['s'],r['q'],r['N'])):
        a,b=bracket(r),bracket(r,zonal=J2); rows.append(' | '.join([f(r['q'],2),spin(r['s']),f"{r['N']:,}"]+[pc(z[k],2) for k in ('b','lo','sc','up') for z in (a,b)])); D_.append([abs(a[k]-b[k])*100 for k in ('b','lo','sc','up')])
        V[f"zup{int(round(r['q']*100))}_{'45' if r['s'] else '0'}_{r['N']}"]=pc(a['up'],2)+' to '+pc(b['up'],2)
    if D_: TAB['j2']=rows; V['j2b'],V['j2lo'],V['j2sc'],V['j2up']=[f(x,2) for x in np.max(D_,0)]

def lists():
    head=['Bound','Escape','Impact','Lower','No exch.','Upper']; pk=lambda r: 'Ord.' if r.get('packing')=='fcc' else 'Dis.'
    vals=lambda r,o=None,p=None: (lambda b,o: [pc(o['bound'],2),pc(o['escape'],2),pc(o['impact']+o['returning_impact'],2),pc(b['lo'],2),pc(b['sc'],2),pc(b['up'],2)])(bracket(r,p=p),o or last(r))
    row=lambda *a: ' | '.join(a); key=lambda r:(r['s'],r['N'],r['q'],r.get('seed',0),r['job'])
    nt=dict(ordered='',conv='',ordered_eq='nominal density',mono_dis='Equal spheres, lattice start',rand_dis='Equal spheres, random start',dense_dis='1,257 kg m{sup:−3}',soft='constant stiffness',direct='direct summation')
    TAB['l1']=[row('$s$','Spheres','Packing and variation',*head)]+[row(spin(r['s']),f"{r['N']:,}",(nt[r['set']] if r['set'] in ('mono_dis','rand_dis') else pk(r)+(', '+nt[r['set']] if nt[r['set']] else '')),*vals(r)) for st in (('conv',),('mono_dis',),('rand_dis',),('dense_dis',),('ordered',),('ordered_eq',),('soft',),('direct',)) for r in sorted(sel(st),key=key)]
    R=sorted(sel(('grid','edge')),key=lambda r:(r['s'],r['q'],r.get('seed',0)))+sorted(sel('zonal_edge'),key=lambda r:(r['s'],r['q']))
    TAB['l2']=[row('$q_{0}/R$','$s$','$J_{2}$',*head)]+[row(f(r['q'],2),spin(r['s']),'yes' if r['J2'] else 'no',*vals(r)) for r in R]
    var=lambda r: {'ecc':f"$e_{{0}} = {r['e']:.2f}$",'dens':f"density {r['rho']:,.0f}",'homog':'uniform density','zonal':'planet with $J_{2}$','spin':'intermediate spin','late':'to 65 h'+(', uniform density' if r['mu']==1 else '')+(f", $q_{{0}} = {r['q']:.2f}R$" if r['q']!=1.09 else '')}[r['set']]
    TAB['l3']=[row('$s$','Variation',*head)]+[row(spin(r['s']),var(r),*vals(r)) for st in ('spin','ecc','dens','homog','zonal','late') for r in sorted(sel(st),key=lambda r:(r['s'],r['e'],r['rho'],r['q']))]
    TAB['l4']=[row('Set','$q_{0}/R$','$s$ after',*head)]; nm=dict(sph='Single, dis.',sph_ordered='Single, ord.',late_sph='Single, to 65 h',multi_sph='Repeated, comparison',multi='Repeated, reference')
    for st in nm:
        for r in sorted(sel(st),key=lambda r:r['q']):
            for i,o in enumerate(r['out'] if st.startswith('multi') else [last(r)]): TAB['l4'].append(row(nm[st]+(f', {i+1}' if st.startswith('multi') else ''),f(r['q'],2),f(o['rem_spin'],2),*vals(r,o,i+1 if st.startswith('multi') else None)))

def collisions():
    C=pickle.load(open(os.path.join(RES,'cascades.pkl'),'rb')); ks=sorted({k for _,m,k in C if m=='sharing'}); lab={'A':'A, $1.09R$, $s = 0$','B':'B, $1.15R$, $s = 0$','C':'C, $1.20R$, $s = 0.45$'}
    TAB['masses']=['Population | $M_{\\min}$ | No exchange | $M_{\\max}$ | Sharing, $\\kappa = 0$ | Merging | Sharing, $\\kappa = 0.05$ | Sharing, $\\kappa = 0.1$']
    for p in 'ABC':
        c=C[p,'sharing',0.]; sh=lambda m,k: np.array([r['share'] for r in C[p,m,k]['runs']]); V[p+'n']=str(c['n']); V[p+'lo'],V[p+'sc'],V[p+'up']=pc(c['lo']),pc(c['sc']),pc(c['up']); V[p+'m2']=f(c['mean2'] if 'mean2' in c else np.nan,3)
        TAB['masses'].append(' | '.join([lab[p]]+[pc(c[k]) for k in ('lo','sc','up')]+[pc(sh(*a).mean())+(' ({}–{})'.format(*map(pc,interval(sh(*a)))) if a[1] else '') for a in (('sharing',0.),('merging',0.),('sharing',.05),('sharing',.1))]))
    rows=list(csv.DictReader(open(os.path.join(RES,'cascades.csv')))); fl=float
    for p in 'ABC':
        T_=['Model | $\\kappa$ | Mean (95% CI) | Median | Smallest | Planet | Escape | Above $U$ | Collisions']
        for r in rows:
            if r['population']!=p: continue
            k=float(r['kappa']); T_.append(' | '.join(['Merging' if r['model']=='merging' else 'Sharing',f'{k:g}']+[pc(fl(r['mean']))+(f" ({pc(fl(r['ci_low']))}–{pc(fl(r['ci_high']))})" if k else '')]+[pc(fl(r[c])) for c in ('median','minimum','planet','escape','mean2_above')]+[f"{fl(r['collisions']):,.0f} ({int(fl(r['collisions_min'])):,})"]))
            n=f"{p}{'m' if r['model']=='merging' else 'k'}{int(round(100*k)):02d}"
            for a,c in (('','mean'),('md','median'),('mn','minimum'),('hi','above_90'),('lw','below_20'),('pl','planet'),('es','escape'),('ab','mean2_above'),('se','se')): V[n+a]=pc(fl(r[c]))
            V[n+'ci']=f"{pc(fl(r['ci_low']))}–{pc(fl(r['ci_high']))}"; V[n+'co'],V[n+'cm']=f"{fl(r['collisions']):,.0f}",f"{int(fl(r['collisions_min'])):,}"; V[n+'st']=pc(fl(r['stopped_by_trials']),0)
        TAB['c'+p.lower()]=T_
    G=json.load(open(os.path.join(RES,'grammar.json'))); o='DWCO'; comp=G['composition']; TAB['comp']=['Pair | Collisions | D | W | C | O']; nb=0
    for i in range(4):
        for j in range(i,4):
            v=[comp.get(f'{o[i]}{o[j]}>{x}',0) for x in o]; n=sum(v)+comp.get(f'{o[i]}{o[j]}>P',0)+comp.get(f'{o[i]}{o[j]}>E',0); nb+=sum(1 for x in v if x)
            TAB['comp'].append(f'{o[i]}{o[j]} | {n:,} | '+' | '.join('–' if not x else pc(x/n) for x in v))
    V['ncomp']=f'{sum(comp.values()):,}'; V['nprod']=str(nb); L=T.LET; rows=['$\\kappa$ | Letter before | $n$ | W | C | O | P | E | D']; key=lambda k: ('Merging' if k=='merge' else f'{k:g}')
    for k in list(G['kappa'])+['merge']:
        M=sum(np.array(G['tr'][f'{p},{k}']) for p in 'ABC')
        for a in 'DWCO':
            v=M[L.index(a)]; n=v.sum(); cell=lambda x: '0' if not x else (pc(x/n) if x/n>=.0005 else '<0.05' if x/n<.0005 else pc(x/n,2))
            if n>=20: rows.append(f'{key(k)} | {a} | {n:,} | '+' | '.join(cell(v[L.index(x)]) for x in 'WCOPED'))
            for x in 'PE': V[f"t{key(k).replace('.','')}{a}{x}"]=f'{100*v[L.index(x)]/max(n,1):.2f}'
        b=[G['bad'][f'{p},{k}'] for p in 'ABC']; V['bad'+key(k).replace('.','')]=pc(sum(x[0] for x in b)/sum(x[1] for x in b)); V['nbad'+key(k).replace('.','')]=f'{sum(x[1] for x in b):,}'
        for p in 'ABC': V[f"wd{p}{key(k).replace('.','')}"]=' and '.join(x for x,_ in G['words'][f'{p},{k}'][:2])
        import collections; W=collections.Counter()
        for p in 'ABC': W.update(dict((a,b) for a,b in G['words'][f'{p},{k}']))
        t=[x for x,_ in W.most_common(4)]; V['words'+key(k).replace('.','')]=', '.join(t[:-1])+' and '+t[-1]
    TAB['tr']=rows; TAB['sup']=['$q_{0}/R$ | $s$ | B | D | W | C | O | P | E']+[f"{x['q']:.2f} | {spin(x['s'])} | "+' | '.join(pc(x[k],2) for k in 'BDWCOPE') for x in G['supply']]
    R=list(csv.DictReader(open(os.path.join(RES,'cascade_sensitivity.csv'))))
    for r in R:
        t={'splitting threshold':'sp','outer cut-off':'cu','target per parcel':'tg','trial limit':'tl','pair selection':'ps'}[r['test']]; v=r['value']; v={'1000000000.0':'none','None':'none'}.get(v,v.replace('.0',''))
        V[f"s{r['population']}{t}{v}{'m' if r['model']=='merging' else 'k'}{int(round(100*float(r['kappa']))):02d}"]=pc(float(r['mean'])); V[f"s{r['population']}{t}{v}{'m' if r['model']=='merging' else 'k'}{int(round(100*float(r['kappa']))):02d}co"]=f"{float(r['collisions']):,.0f}"

def runs_and_preparations():
    """longer runs with rate-weighted pairs, and the cascades of three preparations per population"""
    rd=lambda n: list(csv.DictReader(open(os.path.join(RES,n)))); ci=lambda r: f"{pc(float(r['ci_low']))}–{pc(float(r['ci_high']))}"; S=rd('cascade_sensitivity.csv'); L=rd('cascade_convergence.csv'); Q=rd('cascade_preparations.csv')
    rows=['Population | $\\kappa$ | Target per parcel | Pair collisions | Mean (95% CI) | Median | Smallest | Uniform pairs']; k2=lambda r: f"{int(round(100*float(r['kappa']))):02d}"; D_=[]
    for r in L:
        n,t,c=r['population'],r['target_per_parcel'],r['trial_limit']; key=f"w{n}{t}k{k2(r)}"
        if c=='240': V[key],V[key+'ci'],V[key+'md'],V[key+'co']=pc(float(r['mean'])),ci(r),pc(float(r['median'])),f"{float(r['collisions']):,.0f}"
        o=[x for x in L if x['population']==n and x['kappa']==r['kappa'] and x['target_per_parcel']==t]; D_.append(max(float(x['mean']) for x in o)-min(float(x['mean']) for x in o))
        if c!=('60' if t=='30' else '240'): continue
        u=[x for x in S if x['population']==n and x['test']=='target per parcel' and x['value']=='100' and x['model']=='sharing' and float(x['kappa'])==float(r['kappa'])][0]
        rows.append(f"{n} | {float(r['kappa']):g} | {int(t):,} | {float(r['collisions']):,.0f} | {pc(float(r['mean']))} ({ci(r)}) | {pc(float(r['median']))} | {pc(float(r['minimum']))} | {pc(float(u['mean']))}")
    TAB['conv']=rows; V['wtrial']=pc(max(D_),2)
    col=[('sharing',0.,'uniform'),('sharing',.05,'uniform'),('sharing',.1,'uniform'),('sharing',0.,'rate'),('sharing',.05,'rate')]
    rows=['Population | Parcels | ${\\overline{\\ell}}^{2}$ ($R$) | No exchange | $M_{\\max}$ | Uniform, $\\kappa = 0$ | Uniform, 0.05 | Uniform, 0.1 | Rate, $\\kappa = 0$ | Rate, 0.05']
    for n in 'ABC':
        for i in '123':
            g=[r for r in Q if r['population']==n and r['preparation']==i]; a=g[0]; pick=lambda m,k,p: [r for r in g if r['model']==m and float(r['kappa'])==k and r['pairs']==p][0]
            rows.append(' | '.join([f'{n}, {i}',a['parcels'],f(float(a['mean2']),3),pc(float(a['no_exchange'])),pc(float(a['upper']))]+[pc(float(pick(*c)['mean'])) for c in col]))
            for m,k,p in col+[('merging',0.,'uniform')]: r=pick(m,k,p); q=f"p{n}{i}{'m' if m=='merging' else p[0]}{int(round(100*k)):02d}"; V[q],V[q+'ci'],V[q+'mn'],V[q+'ab']=pc(float(r['mean'])),ci(r),pc(float(r['minimum'])),pc(float(r['mean2_above']))
            V[f'p{n}{i}m2']=f(float(a['mean2']),3)
    TAB['prep']=rows
    V['pAspread']=f(max(np.ptp([100*float(r['mean']) for r in Q if r['population']=='A' and (r['model'],float(r['kappa']),r['pairs'])==c]) for c in col))

def graph():
    """knowledge graph and transition table as csv"""
    G=json.load(open(os.path.join(RES,'grammar.json'))); o='DWCO'; L=T.LET; comp=G['composition']; KG=[]
    for x in G['supply']:
        for k in 'DWCOPE':
            if x[k]>=5e-5: KG.append(('B','supplies',k,f'{x[k]:.4f}',f"share of the body; q0={x['q']:.2f} R, s={x['s']:g}",'granular simulation'))
    for i in range(4):
        for j in range(i,4):
            n=sum(comp.get(f'{o[i]}{o[j]}>{z}',0) for z in L); KG+=[(f'{o[i]}+{o[j]}','can_give',o[k],f"{comp.get(f'{o[i]}{o[j]}>{o[k]}',0)/n:.4f}",'share of random coplanar collisions, kappa=0','interval rule') for k in range(i,j+1)]
    KG+=[(a,'cannot_become',c,'0','completely inelastic collisions, coplanar and prograde','interval rule') for a in o for c in 'PE']+[('C','cannot_become',c,'0','completely inelastic collisions, any inclination','Theorem 3') for c in 'PE']; tr=[]
    for k in list(G['kappa'])+['merge']:
        M=sum(np.array(G['tr'][f'{p},{k}']) for p in 'ABC'); cond='true merging' if k=='merge' else f'momentum sharing, kappa={k:g}'
        KG+=[(a,'becomes',c,f'{M[L.index(a),L.index(c)]/M[L.index(a)].sum():.5f}',f'conditional share, {cond}','collision cascade') for a in 'WCO' for c in L if M[L.index(a),L.index(c)]]
        tr+=[[p,k,L[i]]+list(row) for p in 'ABC' for i,row in enumerate(G['tr'][f'{p},{k}'][:4])]
    KG+=[('W','part_of','main rings','','l_L <= l < sqrt(2)','definition'),('C','part_of','main rings','','sqrt(2) <= l <= l_U','definition'),('D','settles_in','region inside the C ring','','l^2 < 1.239','damping at fixed l'),('W','settles_in','C ring, B ring and inner Cassini Division','','1.239 <= l^2 < 2','damping at fixed l'),('C','settles_in','outer Cassini Division and A ring','','2 <= l^2 <= 2.270','damping at fixed l'),('O','settles_in','region outside the A ring','','l^2 > 2.270','damping at fixed l'),('main rings','mass_bounded_by','Theorem 2','','no debris below l_L, pairwise averaging exchanges','proof'),('B','ring_fraction_fixed_by','Theorem 1','','no external torque','proof'),('C','protected_by','Theorem 3','','point-mass field','proof')]
    for n,h,X in (('knowledge_graph',['subject','relation','object','value','condition','source'],KG),('transitions',['population','kappa','before']+list(L),tr)):
        with open(os.path.join(RES,n+'.csv'),'w',newline='') as g: w=csv.writer(g); w.writerow(h); w.writerows(X)
    V['kge']=str(len(KG)); V['kgn']=str(len({x for a,_,b,*_ in KG for x in (a,b)})); V['kgr']=str(len({x[1] for x in KG}))
def runs_csv():
    F='set job encounter hours_after_start N mass_iapetus density relaxed_density q0 e0 spin packing size_spread constant_K seed orientation J2 mean_diameter_km contacts remnant bound escaping returning_or_impacted inside_window_no_exchange lower_bound upper_bound remnant_spin remnant_energy remnant_periapsis relative_dJ'.split()
    with open(os.path.join(RES,'granular_runs.csv'),'w',newline='') as g:
        w=csv.writer(g); w.writerow(F); fx=lambda x,n=6: f'{x:.{n}f}'
        for r in ALL:
            mp=bool(r.get('multipass')) or r['set'].startswith('multi')
            for i,o in enumerate(r['out'] if mp else r['out'][-1:]):
                b=bracket(r,p=i+1 if mp else None); fcc=r.get('packing')=='fcc'
                w.writerow([r['set'],r['job'],i+1,f"{o.get('t',0)*D.TAU/3600:.2f}" if 't' in o else '',r['N'],r['m'],r['rho'],f"{r['rho_eff']:.1f}" if 'rho_eff' in r else '',r['q'],r['e'],r.get('s',0.),'ordered' if fcc else 'disordered',0. if fcc else r.get('spread',.2),not r.get('scaleK',True),r.get('seed',0),r.get('orient',0),r.get('J2',0.),f"{r.get('d_km',np.nan):.2f}",f"{r.get('contacts',np.nan):.2f}",fx(o['remnant']),fx(o['bound']),fx(o['escape']),fx(o['returning_impact']+o.get('impact',0.)),fx(b['sc']),fx(b['lo']),fx(b['up']),fx(o['rem_spin']),fx(o['remE']),fx(o['remq']),f"{o['dJ']:.2e}" if 'dJ' in o else ''])

def others():
    tt=json.load(open(os.path.join(RES,'theorem_tests.json'))); V['states']=f"{tt['states']:,}"; V['violations']=str(tt['violations']); V['pmin'],V['pmax']=f(tt['corridor']['pmin'],2),f(tt['corridor']['pmax'],2)
    F=MR(first(1.09,0.)); Fs=MR(sel('sph')[0]); one=lambda st,g=1.,**k: f(last(sel(st,**k)[0])['bound']*g)
    for d in (900,1600,2000): V[f'd{d}']=one('dens',100,s=0.,rho=float(d))
    for e in (80,90,99): V[f'e{e}']=one('ecc',100,s=0.,e=e/100)
    V['homog'],V['zonal']=one('homog',100,s=0.),one('zonal',100,s=0.); V['e99esc']=pc(last(sel('ecc',s=0.,e=.99)[0])['escape'])
    for q in (1.05,1.1,1.2,1.3,1.4): V[f'sph{int(round(q*100))}']=one('sph',Fs,q=q)
    mp={r['q']:r['out'] for r in sel('multi')}; m=lambda q: [f(o['bound']*F) for o in mp[q]]
    for q in mp: V[f'mp{int(round(q*100))}']=', '.join(m(q)); V[f'mpc{int(round(q*100))}']=f(sum(o['bound'] for o in mp[q])*F); V[f'mpr{int(round(q*100))}']=pc(mp[q][-1]['remnant'],0); V[f'mps{int(round(q*100))}']=f(mp[q][0]['rem_spin'],2)
    ms={r['q']:r for r in sel('multi_sph')}; V['ms120'],V['ms130']=[f(sum(o['bound'] for o in ms[q]['out'])*Fs) for q in (1.2,1.3)]
    jm=[(b['m']**2) for i in range(len(ms[1.2]['out'])) for b in [bracket(ms[1.2],p=i+1)] if b['b']>0]; V['jm120']=f'{min(jm):.2f} to {max(jm):.2f}'
    # planet with quadrupole moment, 8,000 spheres: supply and crossing of the outer edge of the zonal field
    for s in S2_:
        k='45' if s else '0'; q=[]; m=[]; up=[]
        for r in sorted(sel('zonal_edge',s=s),key=lambda r:r['q']):
            b=bracket(r,zonal=r['J2']); q.append(r['q']); m.append(b['m']**2); t=f"{round(100*r['q'])}"; ref=np.mean([last(x)['bound'] for x in grid(r['q'],s)]); V[f'zb{t}_{k}']=pc(last(r)['bound']); V[f'zr{t}_{k}']=pc(ref); up.append(last(r)['bound']/ref)
        V['zratio'+k]=f'{min(up):.1f} to {max(up):.1f}'; j=next(j for j in range(1,len(q)) if m[j]>D.UZ**2); V['qcz'+k]=f(q[j-1]+(q[j]-q[j-1])*(D.UZ**2-m[j-1])/(m[j]-m[j-1]),3)
    ws=json.load(open(os.path.join(RES,'window_seeds.json'))); V['win'],V['winlo'],V['winhi'],V['imp8']=pc(np.mean(ws['window'])),pc(min(ws['window'])),pc(max(ws['window'])),pc(np.mean(ws['impact']))

if __name__=='__main__':
    os.makedirs(os.path.join(RES,'tables'),exist_ok=True)
    for g in (granular,brackets,lists,collisions,runs_and_preparations,graph,runs_csv,others):
        try: g()
        except Exception as e:
            if os.environ.get('PARTIAL'): print('PARTIAL',g.__name__,repr(e))
            else: raise
    json.dump(V,open(os.path.join(RES,'values.json'),'w'),indent=1,ensure_ascii=False)
    for n,rows in TAB.items():
        with open(os.path.join(RES,'tables',n+'.csv'),'w',newline='',encoding='utf8') as h: csv.writer(h).writerows([c.strip() for c in r.split(' | ')] for r in rows)
        print(n,len(rows)-1,'rows')
