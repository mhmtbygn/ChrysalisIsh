
// Self-gravitating soft-sphere body (spheres of unequal size) passing a planet. Units: planet radius, planet mass, tau (G=1).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
#define LEAF 16
#define GRP 64
typedef struct {double c[3]; double m; double lo[3],hi[3]; double q[6]; int first,n,child,nchild;} Node;
static int N; static double *x,*v,*m,*a,*rad; static int *alive;
static double D,K,Cd,theta; static int planet; static double J2=0;
static uint64_t *key; static int *ord,*tmpi; static uint64_t *tmpk; static Node *nd; static int nn; static int *grp; static int ng;
static float *sx,*sy,*sz,*su,*sv,*sw,*sm,*sr; static double *px; static int Na;
static uint64_t spread(uint64_t t){t&=0x1fffff;t=(t|t<<32)&0x1f00000000ffffULL;t=(t|t<<16)&0x1f0000ff0000ffULL;t=(t|t<<8)&0x100f00f00f00f00fULL;t=(t|t<<4)&0x10c30c30c30c30c3ULL;t=(t|t<<2)&0x1249249249249249ULL;return t;}
static void radix(int n){for(int p=0;p<8;p++){int c[257]={0};int sh=8*p;for(int i=0;i<n;i++)c[((key[i]>>sh)&255)+1]++;for(int i=0;i<256;i++)c[i+1]+=c[i];for(int i=0;i<n;i++){int b=(key[i]>>sh)&255;tmpk[c[b]]=key[i];tmpi[c[b]++]=ord[i];}uint64_t*t=key;key=tmpk;tmpk=t;int*u=ord;ord=tmpi;tmpi=u;}}
static void build(int id,int first,int n,int level){
  Node*o=&nd[id];o->first=first;o->n=n;o->nchild=0;
  if(n>LEAF&&level>=0){int st[9];int sh=3*level;int k=0,i=first,cnt=0;int beg[8],num[8];
    while(i<first+n){int oc=(key[i]>>sh)&7;int j=i;while(j<first+n&&(int)((key[j]>>sh)&7)==oc)j++;beg[cnt]=i;num[cnt++]=j-i;i=j;}
    int ch=nn;nn+=cnt;nd[id].child=ch;nd[id].nchild=cnt;
    for(k=0;k<cnt;k++)build(ch+k,beg[k],num[k],level-1);
    o=&nd[id];double M=0,c[3]={0};for(int q=0;q<3;q++){o->lo[q]=1e30;o->hi[q]=-1e30;}
    for(k=0;k<cnt;k++){Node*s=&nd[ch+k];M+=s->m;for(int q=0;q<3;q++){c[q]+=s->m*s->c[q];if(s->lo[q]<o->lo[q])o->lo[q]=s->lo[q];if(s->hi[q]>o->hi[q])o->hi[q]=s->hi[q];}}
    for(int q=0;q<3;q++)o->c[q]=c[q]/M;o->m=M;memset(o->q,0,48);
    for(k=0;k<cnt;k++){Node*s=&nd[ch+k];double d[3];for(int q=0;q<3;q++)d[q]=s->c[q]-o->c[q];double w=s->m;
      o->q[0]+=s->q[0]+w*d[0]*d[0];o->q[1]+=s->q[1]+w*d[1]*d[1];o->q[2]+=s->q[2]+w*d[2]*d[2];o->q[3]+=s->q[3]+w*d[0]*d[1];o->q[4]+=s->q[4]+w*d[0]*d[2];o->q[5]+=s->q[5]+w*d[1]*d[2];}
  } else {double M=0,c[3]={0};for(int q=0;q<3;q++){o->lo[q]=1e30;o->hi[q]=-1e30;}
    for(int i=first;i<first+n;i++){double w=sm[i];M+=w;for(int q=0;q<3;q++){double p=px[3*i+q];c[q]+=w*p;if(p<o->lo[q])o->lo[q]=p;if(p>o->hi[q])o->hi[q]=p;}}
    for(int q=0;q<3;q++)o->c[q]=c[q]/M;o->m=M;memset(o->q,0,48);
    for(int i=first;i<first+n;i++){double d[3];for(int q=0;q<3;q++)d[q]=px[3*i+q]-o->c[q];double w=sm[i];
      o->q[0]+=w*d[0]*d[0];o->q[1]+=w*d[1]*d[1];o->q[2]+=w*d[2]*d[2];o->q[3]+=w*d[0]*d[1];o->q[4]+=w*d[0]*d[2];o->q[5]+=w*d[1]*d[2];}
  }}
static void mkgrp(int id){if(nd[id].n<=GRP||nd[id].nchild==0){grp[ng++]=id;return;}for(int k=0;k<nd[id].nchild;k++)mkgrp(nd[id].child+k);}
static void forces(void){
  Na=0;double lo[3]={1e30,1e30,1e30},hi[3]={-1e30,-1e30,-1e30};
  for(int i=0;i<N;i++)if(alive[i]){ord[Na++]=i;for(int q=0;q<3;q++){double p=x[3*i+q];if(p<lo[q])lo[q]=p;if(p>hi[q])hi[q]=p;}}
  double L=0;for(int q=0;q<3;q++)if(hi[q]-lo[q]>L)L=hi[q]-lo[q];L*=1.0000001;L+=1e-12;double sc=2097151.0/L;
  #pragma omp parallel for
  for(int i=0;i<Na;i++){double*p=x+3*ord[i];key[i]=spread((uint64_t)((p[0]-lo[0])*sc))<<2|spread((uint64_t)((p[1]-lo[1])*sc))<<1|spread((uint64_t)((p[2]-lo[2])*sc));}
  radix(Na);
  #pragma omp parallel for
  for(int i=0;i<Na;i++){int j=ord[i];for(int q=0;q<3;q++)px[3*i+q]=x[3*j+q];su[i]=v[3*j];sv[i]=v[3*j+1];sw[i]=v[3*j+2];sm[i]=m[j];sr[i]=rad[j];}
  nn=1;build(0,0,Na,20);ng=0;mkgrp(0);
  double th2=theta*theta;
  #pragma omp parallel
  {int cap=Na+64;float*Lx=malloc(4*cap),*Ly=malloc(4*cap),*Lz=malloc(4*cap),*Lu=malloc(4*cap),*Lv=malloc(4*cap),*Lw=malloc(4*cap),*Lm=malloc(4*cap),*Lr=malloc(4*cap);
   int cc=nn+64;float*Cx=malloc(4*cc),*Cy=malloc(4*cc),*Cz=malloc(4*cc),*Cm=malloc(4*cc),*Q0=malloc(4*cc),*Q1=malloc(4*cc),*Q2=malloc(4*cc),*Q3=malloc(4*cc),*Q4=malloc(4*cc),*Q5=malloc(4*cc);int*stk=malloc(4*4096);
   #pragma omp for schedule(dynamic,8)
   for(int g=0;g<ng;g++){Node*G=&nd[grp[g]];double o[3];for(int q=0;q<3;q++)o[q]=.5*(G->lo[q]+G->hi[q]);
     float vo[3]={su[G->first],sv[G->first],sw[G->first]};
     int np=0,nc=0,sp=0;stk[sp++]=0;
     while(sp){Node*o2=&nd[stk[--sp]];double d2=0,sz_=0,d2b=0;
       for(int q=0;q<3;q++){double p=o2->c[q],t=0;if(p<G->lo[q])t=G->lo[q]-p;else if(p>G->hi[q])t=p-G->hi[q];d2+=t*t;double e=o2->hi[q]-o2->lo[q];if(e>sz_)sz_=e;
         double u=0;if(o2->hi[q]<G->lo[q])u=G->lo[q]-o2->hi[q];else if(o2->lo[q]>G->hi[q])u=o2->lo[q]-G->hi[q];d2b+=u*u;}
       if(sz_*sz_<th2*d2&&d2b>D*D&&o2->n>1){Cx[nc]=o2->c[0]-o[0];Cy[nc]=o2->c[1]-o[1];Cz[nc]=o2->c[2]-o[2];Cm[nc]=o2->m;Q0[nc]=o2->q[0];Q1[nc]=o2->q[1];Q2[nc]=o2->q[2];Q3[nc]=o2->q[3];Q4[nc]=o2->q[4];Q5[nc]=o2->q[5];nc++;}
       else if(o2->nchild){for(int k=0;k<o2->nchild;k++)stk[sp++]=o2->child+k;}
       else for(int i=o2->first;i<o2->first+o2->n;i++){Lx[np]=px[3*i]-o[0];Ly[np]=px[3*i+1]-o[1];Lz[np]=px[3*i+2]-o[2];Lu[np]=su[i]-vo[0];Lv[np]=sv[i]-vo[1];Lw[np]=sw[i]-vo[2];Lm[np]=sm[i];Lr[np]=sr[i];np++;}}
     float fK=K,fC=Cd;
     for(int i=G->first;i<G->first+G->n;i++){float xi=px[3*i]-o[0],yi=px[3*i+1]-o[1],zi=px[3*i+2]-o[2],ui=su[i]-vo[0],vi=sv[i]-vo[1],wi=sw[i]-vo[2],mi=sm[i],Ri=sr[i];float ax=0,ay=0,az=0;
       #pragma omp simd reduction(+:ax,ay,az)
       for(int j=0;j<np;j++){float dx=Lx[j]-xi,dy=Ly[j]-yi,dz=Lz[j]-zi;float r2=dx*dx+dy*dy+dz*dz;float ok=r2>1e-20f?1.f:0.f;float ri=1.f/sqrtf(r2+1e-20f);float r=r2*ri;
         float ov=Ri+Lr[j]-r;float xd=((Lu[j]-ui)*dx+(Lv[j]-vi)*dy+(Lw[j]-wi)*dz)*ri;float f=fK*ov-fC*xd;f=(ov>0.f&&f>0.f)?f:0.f;
         float s=ok*(Lm[j]*ri*ri*ri-f*Lm[j]/(mi+Lm[j])*ri);ax+=s*dx;ay+=s*dy;az+=s*dz;}
       #pragma omp simd reduction(+:ax,ay,az)
       for(int j=0;j<nc;j++){float dx=Cx[j]-xi,dy=Cy[j]-yi,dz=Cz[j]-zi;float r2=dx*dx+dy*dy+dz*dz;float ri2=1.f/r2,ri=sqrtf(ri2),ri3=ri*ri2,ri5=ri3*ri2;
         float qx=Q0[j]*dx+Q3[j]*dy+Q4[j]*dz,qy=Q3[j]*dx+Q1[j]*dy+Q5[j]*dz,qz=Q4[j]*dx+Q5[j]*dy+Q2[j]*dz;float qq=qx*dx+qy*dy+qz*dz,tr=Q0[j]+Q1[j]+Q2[j];
         float s=Cm[j]*ri3+(7.5f*qq*ri2-1.5f*tr)*ri5;ax+=s*dx-3.f*qx*ri5;ay+=s*dy-3.f*qy*ri5;az+=s*dz-3.f*qz*ri5;}
       int k=ord[i];a[3*k]=ax;a[3*k+1]=ay;a[3*k+2]=az;}
   }
   free(Lx);free(Ly);free(Lz);free(Lu);free(Lv);free(Lw);free(Lm);free(Lr);free(Cx);free(Cy);free(Cz);free(Cm);free(Q0);free(Q1);free(Q2);free(Q3);free(Q4);free(Q5);free(stk);}
  if(planet){
    #pragma omp parallel for
    for(int i=0;i<N;i++)if(alive[i]){double*p=x+3*i;double r2=p[0]*p[0]+p[1]*p[1]+p[2]*p[2],r=sqrt(r2),s=-1/(r2*r);double zz=p[2]*p[2]/r2,j=1.5*J2/(r2*r2*r);
      a[3*i]+=p[0]*(s-j*(1-5*zz));a[3*i+1]+=p[1]*(s-j*(1-5*zz));a[3*i+2]+=p[2]*(s-j*(3-5*zz));}}
}
int main(int c,char**g){ // in out planet drag dt nsteps theta D K Cd J2 nsnap
  FILE*f=fopen(g[1],"rb");if(fread(&N,4,1,f)!=1)return 1;x=malloc(24*N);v=malloc(24*N);m=malloc(8*N);rad=malloc(8*N);a=calloc(3*N,8);alive=malloc(4*N);
  if(fread(x,8,3*N,f)+fread(v,8,3*N,f)+fread(m,8,N,f)+fread(rad,8,N,f)+fread(alive,4,N,f)==0)return 1;fclose(f);
  planet=atoi(g[3]);double drag=atof(g[4]),dt=atof(g[5]);long ns=atol(g[6]);theta=atof(g[7]);D=atof(g[8]);K=atof(g[9]);Cd=atof(g[10]);J2=atof(g[11]);int nsnap=atoi(g[12]);
  key=malloc(8*N);tmpk=malloc(8*N);ord=malloc(4*N);tmpi=malloc(4*N);nd=malloc(sizeof(Node)*(2*N+1024));grp=malloc(4*(N+64));px=malloc(24*N);
  su=malloc(4*N);sv=malloc(4*N);sw=malloc(4*N);sm=malloc(4*N);sr=malloc(4*N);
  FILE*o=fopen(g[2],"wb");
  for(long s=1;s<=ns;s++){
    #pragma omp parallel for
    for(int i=0;i<3*N;i++)if(alive[i/3])x[i]+=.5*dt*v[i];
    if(planet)for(int i=0;i<N;i++)if(alive[i]&&x[3*i]*x[3*i]+x[3*i+1]*x[3*i+1]+x[3*i+2]*x[3*i+2]<=1)alive[i]=0;
    forces();
    #pragma omp parallel for
    for(int i=0;i<3*N;i++)if(alive[i/3]){v[i]+=dt*(a[i]-drag*v[i]);x[i]+=.5*dt*v[i];}
    if((s*nsnap)/ns!=((s-1)*nsnap)/ns){fwrite(x,8,3*N,o);fwrite(v,8,3*N,o);fwrite(alive,4,N,o);}
  }
  fclose(o);return 0;}
