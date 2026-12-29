"""Figures of the calculations, drawn from the stored results. Usage: python figures.py [name ...]; the PNG files go to ../figures"""
import os,sys,json,pickle,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import matplotlib; matplotlib.use('Agg'); import matplotlib as mpl, matplotlib.pyplot as plt
import figure_style as hs, driver as D, theorem as T, population as P
from population import RES,sel,debris,first
hs.apply(8.5); mpl.rcParams.update({'savefig.bbox':'standard','axes.titlesize':9,'axes.labelsize':9,'lines.markersize':4,'legend.handlelength':1.7,'legend.handletextpad':.4,'legend.borderaxespad':.3})
FIG=os.path.join(HERE,'..','figures'); os.makedirs(FIG,exist_ok=True); W_=5.7
BLUE,RED,GREY=hs.SEGMENT,hs.PARTICIPANT,hs.NEUTRAL; C6=hs.CATEGORY_FIXED; GRN,GOLD,PURP=C6[1],C6[2],C6[4]
SPIN={0.:(BLUE,'s','no spin'),.45:(RED,'o','prograde spin'),-.45:(GREY,'^','retrograde spin')}; POP={'A':(C6[0],'s',r'$1.09R$, no spin'),'B':(PURP,'o',r'$1.15R$, no spin'),'C':(C6[3],'^',r'$1.20R$, prograde spin')}
MR=lambda r: r['m']*D.MIAP/D.MRING
last=lambda r: r['out'][-1]
def save(fig,name):
    from PIL import Image
    f=os.path.join(FIG,name+'.png'); fig.savefig(f,dpi=600); plt.close(fig); Image.open(f).convert('RGB').save(f,dpi=(600,600)); print(name,Image.open(f).size,flush=True)
title=hs.panel_title

def overview():
    """the method in four bands"""
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
    sans={'family':'sans-serif'}; fig=plt.figure(figsize=(W_,4.75)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,114); ax.set_ylim(0,95); ax.axis('off')
    def card(x,y,w,h,col,head,sub): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.4',fc=col,ec='#5B6470',lw=.7,zorder=3)); ax.text(x+w/2,y+h-3.1,head,ha='center',va='center',fontsize=7.6,weight='bold',zorder=4,**sans); ax.text(x+w/2,y+(h-4.6)/2,sub,ha='center',va='center',fontsize=6.7,zorder=4,linespacing=1.25,**sans)
    def arr(a,b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,lw=1.1,color='#3A4553',zorder=5,shrinkA=0,shrinkB=0))
    for y,k,t in ((91.4,'a','Model-dependent supply'),(68.4,'b','Exact partition for any debris distribution'),(45.4,'c','Idealized collision experiments'),(22.4,'d','Three different masses')): ax.text(1.5,y,k,fontsize=9.5,weight='bold',va='center',**sans); ax.text(5,y,t,fontsize=8.6,weight='bold',va='center',**sans)
    for y in (71.4,48.4,25.4): ax.plot([1,113],[y,y],color='#B9BFC7',lw=.7)
    x=(3,31.2,59.4,87.6); w=23.5
    for xi,h,s in zip(x,('Parent orbit','Granular passage','Parcels','Debris distribution'),(r'$q_0=1.03R$–$1.40R$'+'\n'+r'$e_0=0.80$–$0.995$, spin $s$','gravity and contacts\n250–16,000 spheres','energy and periapsis\nremnant separated',r'mass against specific'+'\n'+r'axial momentum $\ell$')): card(xi,74.5,w,13.2,'#D7E5F2',h,s)
    for a in x[:-1]: arr((a+w,81.1),(a+w+4.7,81.1))
    x3=(3,40.6,78.2); w3=32.9
    for xi,h,s in zip(x3,('Theorem 1: lever rule','Theorem 2: bracket','Theorem 3: corridor'),('mass and axial momentum only\nany process','pairwise averaging exchanges\n'+r'$M_{\min}\leq M_R\leq M_{\max}$','completely inelastic mergers\nno impact and no escape')): card(xi,51.5,w3,13.2,'#D9EBDC',h,s)
    for xi,h,s in zip(x3,('Momentum sharing','True merging','Partly elastic sharing'),(r'$\kappa=0$, constant parcel number'+'\n30 pair collisions per parcel','one parcel per collision\nat most $N-1$ collisions',r'$0<\kappa\leq 0.5$, planar scattering'+'\n512 runs per case')): card(xi,28.5,w3,13.2,'#F6E7C8',h,s)
    for xi,h,s in zip(x3,('Guaranteed minimum','Realized mass','Maximum feasible mass'),(r'$M_{\min}$ from Theorem 2'+'\ncoplanar debris','depends on the collision\nhistory and on the model',r'$M_{\max}$ from Theorem 2'+'\ndecided by the mean of '+r'$\ell$')): card(xi,5.5,w3,13.2,'#E4DDF0',h,s)
    for y0 in (74.5,51.5,28.5): arr((99.35,y0),(99.35,y0-9.8))
    ax.text(57,2,'The bounds state what is mathematically possible. They do not state which mass a real collision history delivers.',ha='center',va='center',fontsize=6.6,color='#555555',**sans)
    save(fig,'fig1')

def geometry():
    fig,axs=plt.subplots(1,3,figsize=(W_,2.45),layout='constrained')
    ax=axs[0]; q=np.linspace(1,1.8,400); l0=np.sqrt(2*q)
    for pm,c,ls,xy in ((2.8,BLUE,'-',(1.43,.05)),(4,RED,'--',(1.56,.50)),(10,GRN,'-.',(1.46,.94))):
        lm=np.sqrt(pm); ax.plot(q,np.where(l0<=T.lU,1,np.clip((lm-l0)/(lm-T.lU),0,None)),c=c,ls=ls,lw=1.4); ax.text(*xy,r'$\ell_{\max}^2=%g$'%pm,color=c,fontsize=7.5)
    ax.axvline(T.UP/2,c='k',lw=.7,ls=':'); ax.text(T.UP/2-.012,.05,'$U/2$',fontsize=7.5,ha='right'); ax.set(xlabel='Periapsis, $q_0/R$',ylabel=r'Largest ring fraction, $\eta$',ylim=(0,1.06),xlim=(1,1.8)); title(ax,'a','Lever rule')
    ax=axs[1]; E,l,w=debris(first(1.15,0.)); o=np.argsort(l); x=l[o]**2; cm=np.cumsum(w[o])*100; up,lo,sc=[f(l,w)*100 for f in (T.upper,T.lower,T.screened)]; xr=(x[0]-.02,x[-1]+.04)
    ax.axvspan(xr[0],T.UP,color=GOLD,alpha=.22,lw=0); ax.step(np.r_[x[0],x,xr[1]],np.r_[0,cm,cm[-1]],where='post',c='k',lw=1.2)
    for v,c,t,ls in ((up,GRN,r'$M_{\max}$','--'),(sc,GREY,'no exchange',':'),(lo,RED,r'$M_{\min}$','--')): ax.axhline(v,c=c,lw=1.2,ls=ls); r_='min' in t; ax.text(xr[1]-.01 if r_ else xr[0]+.012,v+cm[-1]*.015,t,color=c,fontsize=7.5,va='bottom',ha='right' if r_ else 'left')
    ax.set(xlim=xr,ylim=(0,cm[-1]*1.13),xlabel=r'Equivalent radius, $\ell^2$ ($R$)',ylabel='Cumulative debris (% of body)'); title(ax,'b','Collective bracket')
    ax=axs[2]; Q,I=np.meshgrid(np.linspace(1,2.2,500),np.linspace(0,60,500)); rr=2*Q*np.cos(np.radians(I))**2
    b=[0,T.LO,92000/60268,117580/60268,122170/60268,T.UP,9]; ax.contourf(Q,I,rr,levels=b,colors=['#E9E9E9','#CFE0EE','#8FB4D3','#F6E9B9','#E9BE8A','#F7F7F7']); mpl.rcParams['hatch.linewidth']=.5; ax.contourf(Q,I,rr,levels=[2,T.UP],colors='none',hatches=['////'])
    for t,qx,ix in (('B ring',1.62,43),('C ring',1.62,50.2),('outside\nthe rings',1.85,14),('inside C ring',1.30,55)): ax.text(qx,ix,t,fontsize=7.2,ha='center',va='center')
    ax.annotate('A ring',xy=(1.55,29.5),xytext=(1.33,14),fontsize=7.2,ha='center',va='center',arrowprops=dict(arrowstyle='-',lw=.7)); ax.set(xlabel='Periapsis, $q_0/R$',ylabel='Inclination, $i_0$ (degrees)'); title(ax,'c','Settling region')
    save(fig,'fig2')

def lever_points():
    """ring fraction counted, and calculated with the complement summed directly over the remnant, its spin, all other debris and the planet"""
    out=[]
    for r in P.RUNS:
        for o in r['out'][-1:]:
            b=o.get('budget')
            if r.get('multipass') or not b or b['eta']<=0: continue
            lR=b['L_ring']/b['eta']; lC=(b['L_remnant']+b['L_other']+b['L_planet']+(0 if b.get('spin_in_remnant') else b['L_spin']))/(1-b['eta']); out.append((r,b['eta'],(lC-b['L_initial'])/(lC-lR),(b['L_total']-b['L_initial'])/b['L_initial']))
    return out
def cascades():
    C=pickle.load(open(os.path.join(RES,'cascades.pkl'),'rb')); fig,axs=plt.subplots(2,2,figsize=(W_,4.6),layout='constrained')
    ax=axs[0,0]; L=lever_points()
    for s in (0.,.45): xy=np.array([v[1:3] for v in L if v[0]['s']==s]); ax.loglog(xy[:,0],xy[:,1],SPIN[s][1],mfc='none',mec=SPIN[s][0],mew=.9,label=SPIN[s][2])
    lim=[min(v[1] for v in L)*.6,.6]; ax.plot(lim,lim,c='k',lw=.7,zorder=0); ax.set(xlabel=r'Ring fraction counted, $\eta$',ylabel='Ring fraction from Eq. (4)'); ax.legend(loc='upper left'); title(ax,'a','Momentum balance')
    ax=axs[0,1]; c0=C['B','sharing',0.]; ax.axhspan(c0['lo'],c0['up'],color=GRN,alpha=.14,lw=0); ax.axhline(c0['sc'],c=GREY,lw=1,ls=':'); n=c0['n']; Wd=c0.get('W',debris(first(1.15,0.))[2].sum())
    for key,c,ls,t in ((('B','sharing',0.),GRN,'-',r'$\kappa=0$'),(('B','sharing',.05),C6[0],'--',r'$\kappa=0.05$'),(('B','sharing',.1),GOLD,'-.',r'$\kappa=0.1$'),(('B','sharing',.3),C6[3],(0,(1,1)),r'$\kappa=0.3$')):
        g=np.linspace(0,60,121); Y=np.array([np.interp(g,np.r_[0,2*h[:,0]/n],np.r_[c0['sc'],h[:,1]/Wd]) for h in (x['hist'] for x in C[key]['runs']) if len(h)]); ax.plot(g,Y.mean(0),c=c,ls=ls,lw=1.5,label=t)
    ax.set(xlabel='Participations per parcel',ylabel='Share inside the window',ylim=(0,1.42),xlim=(0,60)); ax.set_yticks([0,.25,.5,.75,1]); ax.text(59,c0['sc']+.015,'no exchange',fontsize=8,ha='right',color='#555555'); ax.legend(loc='upper center',ncols=2,fontsize=8.5); title(ax,'b',r'History, $1.15R$ without spin')
    ax=axs[1,0]; ks=sorted({k for _,m,k in C if m=='sharing'})
    for j,p in enumerate('ABC'):
        c,mk,t=POP[p]; f=[[r['share'] for r in C[p,'sharing',k]['runs']] for k in ks]; ax.fill_between(ks,[np.quantile(x,.1) for x in f],[np.quantile(x,.9) for x in f],color=c,alpha=.13,lw=0); ax.plot(ks,[np.mean(x) for x in f],mk+'-',c=c,lw=1.3,label=t); x=-.125+.03*j; b=C[p,'sharing',0.]; ax.plot([x,x],[b['lo'],b['up']],c=c,lw=4,solid_capstyle='butt'); ax.plot([x],[b['sc']],mk,mfc='white',mec=c)
    ax.axvline(-.035,c='#BBBBBB',lw=.7); ax.set(xlim=(-.15,.52),ylim=(-.03,1.5),xlabel=r'Surviving relative speed, $\kappa$',ylabel='Final share inside the window'); ax.set_xticks([0,.1,.2,.3,.4,.5]); ax.set_yticks([0,.25,.5,.75,1]); ax.text(-.145,1.05,'bracket',fontsize=8.5); ax.legend(loc='upper right',fontsize=8.5); title(ax,'c','Realized share')
    ax=axs[1,1]; cm_=plt.cm.viridis(np.linspace(0,.88,5))
    for k,c,ls in zip((.05,.06,.07,.08,.1),cm_,('-','--','-.',(0,(4,1,1,1,1,1)),':')): f=np.sort([r['share'] for r in C['B','sharing',k]['runs']]); ax.step(np.r_[0,f,1],np.r_[0,np.arange(1,len(f)+1),len(f)]*100/len(f),where='post',color=c,ls=ls,lw=1.5,label=r'$\kappa=%g$'%k)
    ax.set(xlabel='Final share inside the window',ylabel='Runs up to this share (%)',xlim=(0,1),ylim=(0,150)); ax.set_yticks([0,25,50,75,100]); ax.legend(loc='upper center',ncols=2,fontsize=8,columnspacing=1); title(ax,'d',r'Single runs, $1.15R$ without spin')
    save(fig,'fig3')

def grammar():
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Circle
    G=json.load(open(os.path.join(RES,'grammar.json'))); K_=G['kappa']; pop='ABC'
    fig=plt.figure(figsize=(W_,5.6),layout='constrained'); gs=fig.add_gridspec(3,2,height_ratios=(1.45,1,1)); axs=[fig.add_subplot(gs[0,:]),*(fig.add_subplot(gs[i,j]) for i in (1,2) for j in (0,1))]
    ax=axs[0]; ax.set_xlim(2,96); ax.set_ylim(1,60); ax.axis('off'); COL=dict(B='#DCDDEF',D='#E9E9E9',W='#CBE7CF',C='#8DCFB4',O='#C1DDF0',P='#F3C3C8',E='#F6E0B8'); pos=dict(B=(9,30),D=(33,30),W=(50,30),C=(67,30),O=(84,30),P=(50,6),E=(67,54)); nm=dict(B='satellite',D='below',W='window',C='corridor',O='outside',P='planet',E='escape')
    ax.add_patch(FancyBboxPatch((42.5,17.5),32,21.5,boxstyle='round,pad=0,rounding_size=2.5',fc='#FFF6E3',ec=GOLD,lw=.9,zorder=0)); ax.text(58.5,19.6,'main rings',ha='center',va='center',fontsize=8.5,color='#8A5A00')
    ax.add_patch(FancyBboxPatch((25,14.5),68,29.5,boxstyle='round,pad=0,rounding_size=3',fc='none',ec='#8A8F98',lw=.8,ls=(0,(4,2)),zorder=0)); ax.text(26.3,16.8,'bound debris',ha='left',va='center',fontsize=8.5,color='#444444')
    for k,(x,y) in pos.items(): ax.add_patch(Circle((x,y),4.1,fc=COL[k],ec='#333333',lw=.8,zorder=4)); ax.text(x,y,k,ha='center',va='center',fontsize=11,zorder=5); s=k in 'PE'; ax.text(x+(5.4 if s else 0),y-(0 if s else 6.9),nm[k],ha='left' if s else 'center',va='center',fontsize=8.5,zorder=5)
    arr=lambda a,b,c,ls='-',lw=1.1,rad=0.,st='-|>',z=3: ax.add_patch(FancyArrowPatch(a,b,arrowstyle=st,mutation_scale=7,lw=lw,color=c,ls=ls,connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0,zorder=z))
    for a,b in ('DW','WC','CO'): arr((pos[a][0]+4.4,30),(pos[b][0]-4.4,30),GRN,st='<|-|>')
    sup=[x for x in G['supply'] if x['q']==1.15 and x['s']==0][0]
    for k,rad in (('C',-.27),('O',-.36)): arr((pos['B'][0]+1.8,33.8),(pos[k][0]-1.2,34.2),BLUE,rad=rad)
    ax.text(18,51,f"{100*sup['C']:.1f}% to C\n{100*sup['O']:.1f}% to O",fontsize=8.5,color=BLUE,ha='center',va='center',bbox=dict(fc='white',ec='none',pad=.6),zorder=6)
    for a,b in (((50,14.3),(50,10.6)),((67,44.2),(67,49.4))): arr(a,b,RED,ls=(0,(3,2)))
    ax.text(47.5,12.2,r'excluded for $\kappa=0$',fontsize=8.5,color=RED,ha='right',va='center'); ax.text(65,47.2,r'excluded for $\kappa=0$',fontsize=8.5,color=RED,ha='right',va='center'); title(ax,'a','States and transitions')
    ax=axs[1]; o='DWCO'; ax.set_xlim(-.5,3.5); ax.set_ylim(3.5,-.5)
    for i in range(4):
        for j in range(4): a,b=min(i,j),max(i,j); ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,fc=plt.cm.Greens(.12+.17*(b-a)),ec='white',lw=1.5)); ax.text(j,i,' '.join(o[a:b+1]) if b-a<2 else ' '.join(o[a:a+2])+'\n'+' '.join(o[a+2:b+1]),ha='center',va='center',fontsize=8.5)
    ax.set_xticks(range(4),list(o)); ax.set_yticks(range(4),list(o)); ax.tick_params(length=0); ax.set(xlabel='Second partner',ylabel='First partner'); [sp.set_visible(False) for sp in ax.spines.values()]; title(ax,'b','Possible products')
    for ax,k,ll in ((axs[2],0,'c'),(axs[3],.3,'d')):
        M=sum(np.array(G['tr'][f'{p},{k}']) for p in pop)[1:4,1:]; Pc=100*M/M.sum(1,keepdims=True); ax.imshow(np.sqrt(Pc/100),cmap='Blues',vmin=0,vmax=1.15,aspect='auto')
        for i in range(3):
            for j in range(5): v=Pc[i,j]; ax.text(j,i,'·' if M[i,j]==0 else (f'{v:.0f}' if v>=9.5 else f'{v:.1f}' if v>=.05 else f'{v:.2f}' if v>=.005 else '<0.01'),ha='center',va='center',fontsize=8.5,color='white' if v>45 else 'black')
        ax.set_xticks(range(5),list('WCOPE')); ax.set_yticks(range(3),list('WCO')); ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]; ax.axvline(2.5,c='white',lw=3); ax.set(xlabel='Letter after',ylabel='Letter before'); title(ax,ll,rf'Transitions, $\kappa={k:g}$ (%)')
    ax=axs[4]
    for p in pop: ax.plot(K_,[100*G['bad'][f'{p},{k}'][0]/G['bad'][f'{p},{k}'][1] for k in K_],POP[p][1]+'-',c=POP[p][0],lw=1.3,label=POP[p][2])
    ax.set(xlabel=r'Surviving speed, $\kappa$',ylabel='Excluded products (%)'); ax.set_ylim(-.4,ax.get_ylim()[1]*1.45); ax.legend(loc='upper left',fontsize=8.5,handlelength=1.2); title(ax,'e','Rule violations'); save(fig,'fig4')

def snapshots_and_packing():
    fig=plt.figure(figsize=(W_,4.1),layout='constrained'); gs=fig.add_gridspec(2,2,height_ratios=(1.05,1)); 
    for i,s in enumerate((0.,.45)):
        ax=fig.add_subplot(gs[0,i]); r=[r for r in sel('conv',N=16000,s=s) if r['seed']==0][0]; z=np.load(f"{RES}/snapshots/{r['set']}_{r['job']}_t2.npz"); x,w,lab,al=z['x'],z['w'],z['lab'],z['al']; Z=z['P']; E,l,p,e,q=D.elements(Z); kind=np.where(E>=0,2,np.where((l>=T.lL)&(l<=T.lU)&(q>1),0,1)); cls=np.full(len(w),-1)
        for n,k in enumerate(Z[:,7].astype(int)):
            if k>0: cls[lab==k]=kind[n]
        iso=np.where(lab==-1)[0]; cls[iso]=kind[Z[:,7]==-1]; g=lab==0; xc=(w[g,None]*x[g]).sum(0)/w[g].sum(); y=(x-xc)*D.R/1e6
        for m,c in ((lab==0,'#8A8F98'),(cls==1,BLUE),(cls==0,GOLD),(cls==2,RED)):
            if m.any(): ax.plot(y[m&(al==1),0],y[m&(al==1),1],'.',ms=1.,c=c,rasterized=True)
        R_=np.abs(y[(al==1)&(lab!=-2)][:,:2]).max()*1.05; ax.set_xlim(-R_,R_); ax.set_ylim(-R_,R_); ax.set_aspect('equal'); ax.set(xlabel=r'$\Delta x$ (1,000 km)',ylabel=r'$\Delta y$ (1,000 km)'); title(ax,'ab'[i],SPIN[s][2].capitalize())
    h=[plt.Line2D([],[],ls='',marker='o',ms=3.5,c=c,label=t) for c,t in (('#8A8F98','remnant'),(GOLD,'bound, inside window'),(BLUE,'bound, outside window'),(RED,'escaping'))]; fig.legend(handles=h,loc='outside upper center',ncols=4,columnspacing=1,handletextpad=.1,fontsize=7.5)
    ax=fig.add_subplot(gs[1,0])
    for s in (.45,0.):
        R_=sel('conv',s=s); Ns=sorted({r['N'] for r in R_}); Y=[[last(r)['bound']*100 for r in R_ if r['N']==n] for n in Ns]; c,mk,t=SPIN[s]
        for n,y in zip(Ns,Y): ax.plot([n]*len(y),y,mk,ms=3.2,mfc='none',mec=c,mew=.8)
        ax.plot(Ns,[np.mean(y) for y in Y],c=c,lw=1.3,label=t)
    ax.set_xscale('log'); ax.set(xlabel='Number of spheres',ylabel='Bound debris (% of body)',ylim=(0,42)); ax.set_xticks([500,1000,2000,4000,8000,16000],['500','1k','2k','4k','8k','16k']); ax.minorticks_off(); ax.legend(loc='upper center',ncols=2,fontsize=7.5); title(ax,'c','Resolution')
    ax=fig.add_subplot(gs[1,1]); G=[('±20%,\ndispl.',lambda s: sel('conv',N=4000,s=s)),('±20%,\n+5% dens.',lambda s: sel('dense_dis',s=s)),('Equal,\nrandom',lambda s: sel('rand_dis',s=s)),('Equal,\ndispl.',lambda s: sel('mono_dis',s=s)),('Equal,\nlattice',lambda s: sel('ordered_eq',N=4000,s=s)),('Lattice,\n+5% dens.',lambda s: sel('ordered',N=4000,s=s))]
    for j,s in enumerate((0.,.45)):
        for i,(n,f) in enumerate(G): y=[last(r)['bound']*100 for r in f(s)]; ax.bar(i+(j-.5)*.38,np.mean(y),.36,color=SPIN[s][0],alpha=.35,lw=0); ax.plot([i+(j-.5)*.38]*len(y),y,SPIN[s][1],ms=3.2,mfc='none',mec=SPIN[s][0],mew=.8)
    ax.set_xticks(range(len(G)),[g[0] for g in G],fontsize=5.9); ax.set(ylabel='Bound debris (% of body)',ylim=(0,42)); title(ax,'d','Packing and density'); save(fig,'fig5')

JQ=np.array([(1.05,78.27),(1.10,14.53),(1.20,12.60),(1.30,5.36),(1.40,1.86),(1.45,.93)])   # bound mass in ring masses, Jiao et al. 2026, series d
QS=(1.03,1.06,1.09,1.12,1.15,1.16,1.17,1.18,1.19,1.2,1.3,1.4)
def at(q,s): return [r for r in sel(('grid','conv','edge'),q=float(q),s=s,N=8000)]
def mean2(l,w): return ((w*l).sum()/w.sum())**2
def supply():
    fig,axs=plt.subplots(2,2,figsize=(W_,4.6),layout='constrained'); lim=T.UP/1.96
    ax=axs[0,0]
    for s in (.45,0.,-.45):
        c,mk,t=SPIN[s]; qs=[q for q in QS if at(q,s)]
        for q in qs: y=[last(r)['bound']*MR(r) for r in at(q,s)]; ax.plot([q]*len(y),y,mk,ms=3,mfc='none',mec=c,mew=.7)
        ax.plot(qs,[np.mean([last(r)['bound']*MR(r) for r in at(q,s)]) for q in qs],c=c,lw=1.3,label=t)
    ax.axvline(lim,c='k',lw=.7,ls=':'); ax.set(xlabel='Periapsis, $q_0/R$',ylabel='Bound debris (ring masses)',ylim=(-1,None)); ax.legend(loc='upper right',fontsize=8.5); title(ax,'a','Supply of the reference body')
    ax=axs[0,1]; ax.plot(JQ[:,0],JQ[:,1],'D-',c='k',ms=3.5,lw=1.2,label='hydrodynamic (published)')
    for st,c,mk,t in (('sph',BLUE,'s','disordered spheres'),('sph_ordered',GREY,'^','ordered spheres')): R_=sorted(sel(st),key=lambda r:r['q']); ax.plot([r['q'] for r in R_],[max(last(r)['bound']*MR(r),.03) for r in R_],mk+'-',c=c,ms=3.5,lw=1.3,label=t)
    ax.set_yscale('log'); ax.set_ylim(.02,4000); ax.set_yticks([.1,1,10,100],['0.1','1','10','100']); ax.axhline(.03,c='#BBBBBB',lw=.6); ax.text(1.45,.035,'none',fontsize=8,ha='right',color='#555555'); ax.set(xlabel='Periapsis, $q_0/R$',ylabel='Bound debris (ring masses)'); ax.legend(loc='upper right',fontsize=8.5); title(ax,'b','Differentiated body')
    ax=axs[1,0]; ax.axhline(T.UP,c='k',lw=.8,ls='--'); ax.text(1.151,T.UP+.004,'$U/R$',fontsize=8.5,va='bottom')
    for s in (.45,0.):
        c,mk,t=SPIN[s]; qs=[q for q in QS if 1.14<q<1.21]; M=[[mean2(*debris(r)[1:]) for r in at(q,s) if len(debris(r)[1])] for q in qs]
        for q,m in zip(qs,M): ax.plot([q]*len(m),m,mk,ms=3.2,mfc='none',mec=c,mew=.8)
        ax.plot(qs,[np.mean(m) for m in M],c=c,lw=1.3,label=t)
    ax.set(xlabel='Periapsis, $q_0/R$',ylabel=r'Mean equivalent radius, $\overline{\ell}^{\,2}$ ($R$)'); ax.legend(loc='lower right',fontsize=8.5); title(ax,'c','Mean of the debris near the edge')
    ax=axs[1,1]; ax.axhspan(4,20,color='#DDDDDD',alpha=.6,lw=0); ax.text(1.395,18.9,'4–20 ring masses',fontsize=8,ha='right',va='top',color='#555555')
    for s in (.45,0.):
        c,mk,t=SPIN[s]; qs=[q for q in QS if at(q,s)]; f=lambda g: [np.mean([g(*debris(r)[1:])*MR(r) if len(debris(r)[1]) else 0 for r in at(q,s)]) for q in qs]; ax.fill_between(qs,f(T.lower),f(T.upper),color=c,alpha=.22,lw=0); ax.plot(qs,f(T.screened),c=c,lw=1.3,ls='--',label=t)
    ax.axvline(lim,c='k',lw=.7,ls=':'); ax.set(xlabel='Periapsis, $q_0/R$',ylabel='Ring-compatible mass (ring masses)',ylim=(-.5,None)); ax.legend(loc='upper right',fontsize=8.5); title(ax,'d','Bracket for the main rings'); save(fig,'fig6')
def repeated():
    fig,axs=plt.subplots(1,3,figsize=(W_,2.45),layout='constrained'); col={1.09:(C6[0],'s'),1.2:(PURP,'o'),1.3:(GRN,'^'),1.4:(GOLD,'D')}
    for r in sorted(sel('multi'),key=lambda r:r['q']):
        c,mk=col[r['q']]; o=r['out']; n=np.arange(1,len(o)+1); axs[0].plot(n,np.cumsum([z['bound'] for z in o])*MR(r),mk+'-',c=c,ms=3.5,lw=1.3,label='$q_0=%.2fR$'%r['q']); axs[1].plot(np.r_[0,n],np.r_[0,[z['rem_spin'] for z in o]],mk+'-',c=c,ms=3.5,lw=1.3); axs[2].plot(np.r_[0,n],np.r_[1,[z['remnant'] for z in o]],mk+'-',c=c,ms=3.5,lw=1.3)
    for a,k,t,y in zip(axs,'abc',('Bound debris','Spin of the remnant','Mass of the remnant'),('Cumulative mass (ring masses)','Spin, $s$','Share of the initial mass')): a.set(xlabel='Encounter',ylabel=y); title(a,k,t)
    axs[0].set_xticks([1,2,3,4]); axs[2].set_ylim(0,1.05); axs[1].set_ylim(0,None); axs[0].set_ylim(0,axs[0].get_ylim()[1]*1.5); axs[0].legend(loc='upper left',fontsize=7); save(fig,'fig7')

def parameters():
    fig,axs=plt.subplots(1,2,figsize=(W_,2.9),layout='constrained',sharey=True); base=lambda s: sel('conv',N=4000,s=s)
    items=[('Reference',base)]+[('Eccentricity %.2f'%e,lambda s,e=e: sel('ecc',s=s,e=e)) for e in (.8,.9,.99)]+[(f'Density {int(d):,} kg m$^{{-3}}$',lambda s,d=d: sel('dens',s=s,rho=d)) for d in (900.,1600.,2000.)]+[('Uniform internal density',lambda s: sel('homog',s=s)),('Planet with $J_2$',lambda s: sel('zonal',s=s)),('Constant stiffness',lambda s: sel('soft',s=s,N=4000))]; y=np.arange(len(items))[::-1]
    for ax,s,k in zip(axs,(0.,.45),'ab'):
        ax.axvline(np.mean([last(r)['bound']*100 for r in base(s)]),c='k',lw=.7,ls=':')
        for yy,(n,f) in zip(y,items): v=[last(r)['bound']*100 for r in f(s)]; ax.hlines(yy,0,np.mean(v),color='#D5D8DD',lw=1); ax.plot(v,[yy]*len(v),SPIN[s][1],c=SPIN[s][0],ms=4)
        ax.set(xlabel='Bound debris (% of body)',xlim=(-1,None)); title(ax,k,SPIN[s][2].capitalize())
    axs[0].set_yticks(y,[n for n,_ in items]); save(fig,'figS1')
B_EDGE=117580/60268
def b_ring_parcels():
    """debris inside the outer edge of the B ring in the passages of the reference body at e0=0.96 without repeated seeds: q0, spin, eccentricity, periapsis, l^2, mass"""
    out=[]; tot=0.
    for s in (0.,.45):
        for q0 in (1.03,1.06,1.09,1.12,1.15,1.2,1.3,1.4):
            E,l,w=debris(first(q0,s)); p=l*l; e=np.sqrt(np.maximum(0,1+2*E*p)); tot+=w.sum()
            out+=[(q0,s,a,b,c,d) for a,b,c,d,k in zip(e,p/(1+e),p,w,p<B_EDGE) if k]
    return np.array(out),tot
def b_ring():
    X,tot=b_ring_parcels(); al=[debris(first(q,s)) for s in (0.,.45) for q in (1.03,1.06,1.09,1.12,1.15,1.2,1.3,1.4)]; E,l,w=[np.concatenate([a[i] for a in al]) for i in range(3)]; p=l*l; e=np.sqrt(np.maximum(0,1+2*E*p)); q=p/(1+e)
    fig,axs=plt.subplots(1,3,figsize=(W_,2.4),layout='constrained')
    for ax,x,xb,b,lab,k,t in ((axs[0],e,X[:,2],np.linspace(.85,1,31),'Eccentricity, $e$','a','Eccentricity'),(axs[1],q,X[:,3],np.linspace(1,1.5,31),'Periapsis, $q/R$','b','Periapsis'),(axs[2],p,X[:,4],np.linspace(1.85,2.95,34),r'Equivalent radius, $\ell^2$ ($R$)','c','Equivalent radius')):
        ax.hist(np.clip(x,b[0],b[-1]),b,weights=w/tot*100,color='#C9CED6',label='all bound debris'); ax.hist(xb,b,weights=X[:,5]/tot*100,color=RED,label='inside the B ring edge'); ax.set(xlabel=lab); title(ax,k,t)
    axs[0].axvline(B_EDGE-1,c='k',lw=.8,ls=':'); axs[2].axvline(B_EDGE,c='k',lw=.8,ls=':'); axs[0].set_ylabel('Share of the bound mass (%)'); h,la=axs[0].get_legend_handles_labels(); fig.legend(h,la,loc='outside upper center',ncols=2,fontsize=7.5); save(fig,'figS2')
def sensitivity():
    import csv
    R=list(csv.DictReader(open(os.path.join(RES,'cascade_sensitivity.csv')))); T_=[('splitting threshold','Splitting threshold',['5','10','20','40','None'],['5','10','20','40','none']),('outer cut-off','Outer cut-off ($R$)',['50.0','100.0','200.0','400.0','1000000000.0'],['50','100','200','400','none']),('target per parcel','Target collisions per parcel',['10','30','100'],None)]
    L=list(csv.DictReader(open(os.path.join(RES,'cascade_convergence.csv')))); fig,axs=plt.subplots(2,2,figsize=(W_,4.7),layout='constrained',sharey=True)
    for ax,k,(t,lab,vals,tick) in zip(axs.flat,'abcd',T_):
        for p in 'ABC':
            for kp,ls in ((.05,'-'),(.1,'--')):
                y=[[float(r['mean']) for r in R if r['population']==p and r['test']==t and r['value']==v and r['model']=='sharing' and float(r['kappa'])==kp][0] for v in vals]; ax.plot(range(len(vals)),y,POP[p][1]+ls,c=POP[p][0],ms=3.5,lw=1.2,label=f'{POP[p][2]}, $\\kappa={kp:g}$')
        ax.set_xticks(range(len(vals)),tick or vals); ax.set(xlabel=lab,ylim=(-.03,1.05),xlim=(-.45,len(vals)-.55)); title(ax,k,{'a':'Splitting of parcels','b':'Outer cut-off','c':'Length of the run','d':'Selection of pairs'}[k])
    ax=axs[1,1]; g=['30','100','300','1000']
    for p in 'ABC':
        for kp,ls in ((0.,':'),(.05,'-')):
            y=[[float(r['mean']) for r in L if r['population']==p and float(r['kappa'])==kp and r['target_per_parcel']==n and r['trial_limit']==('60' if n=='30' else '240')][0] for n in g]; u=[float(r['mean']) for r in R if r['population']==p and r['test']=='target per parcel' and r['value']=='100' and r['model']=='sharing' and float(r['kappa'])==kp][0]
            ax.plot(range(4),y,POP[p][1]+ls,c=POP[p][0],ms=3.5,lw=1.2,label=f'{POP[p][2]}, $\\kappa=0$' if kp==0 else None); ax.plot([4.1+.22*(kp>0)],[u],POP[p][1],mfc='white' if kp==0 else POP[p][0],mec=POP[p][0],ms=4)
    ax.axvline(3.6,c='#BBBBBB',lw=.7); ax.set_xticks([0,1,2,3,4.2],['30','100','300','1,000','uniform']); ax.set(xlabel='Target collisions per parcel',ylim=(-.03,1.05),xlim=(-.3,4.7)); title(ax,'d','Rate-weighted pairs')
    for a in axs[:,0]: a.set_ylabel('Mean final share')
    h,la=[a+b for a,b in zip(axs[0,0].get_legend_handles_labels(),ax.get_legend_handles_labels())]; o=[0,1,6,2,3,7,4,5,8]; h,la=[h[i] for i in o],[la[i] for i in o]; fig.legend(h,la,loc='outside upper center',ncols=3,fontsize=7,columnspacing=1,handlelength=2.6); save(fig,'figS3')
def thresholds():
    import ensemble as EN
    ej=json.load(open(os.path.join(RES,'ensemble_check.json'))); q0,hit,hitT,rec,rmin,mid=EN.run(); W=EN.words(rec)[0]; has=lambda w: np.array([w in s for s in W])
    fig,axs=plt.subplots(1,2,figsize=(W_,2.7),layout='constrained'); ax=axs[0]; b=np.linspace(.5,3,51); ax.hist(q0[has('AL')],b,color=BLUE,alpha=.7,label='sequence contains AL'); ax.hist(q0[has('AQ')],b,histtype='step',color=RED,lw=1.4,label='sequence contains AQ')
    ax.axvline(1,c='k',lw=.8,ls=':'); ax.text(.97,100,'surface',rotation=90,ha='right',va='top',fontsize=7.5); ax.set(xlabel='Initial periapsis ($R$)',ylabel='Trajectories',ylim=(0,165)); ax.legend(loc='upper right',fontsize=7.5); title(ax,'a','Initial periapsis')
    ax=axs[1]; tb=ej['table']; x=np.arange(4); ax.bar(x-.2,[100*t[3]/t[2] for t in tb],.38,color='#C9CED6',ec='#333333',lw=.6,label='trajectories with a net loss'); ax.bar(x+.2,[100*t[5]/t[3] for t in tb],.38,color=BLUE,ec='#333333',lw=.6,label='losses written with L',hatch='//')
    ax.set_xticks(x,['0.55–1','1–1.5','1.5–2','2–2.95']); ax.set(xlabel='Initial periapsis ($R$)',ylabel='Share (%)',ylim=(0,135)); ax.set_yticks([0,25,50,75,100]); ax.legend(loc='upper right',fontsize=7.5); title(ax,'b','Losses and symbols'); save(fig,'figS6')
ALL_=dict(fig1=overview,fig2=geometry,fig3=cascades,fig4=grammar,fig5=snapshots_and_packing,fig6=supply,fig7=repeated,figS1=parameters,figS2=b_ring,figS3=sensitivity,figS6=thresholds)
if __name__=='__main__':
    for n in (sys.argv[1:] or ALL_): ALL_[n]()
