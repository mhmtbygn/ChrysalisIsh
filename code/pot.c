
#include <math.h>
void pot(int n,const float*x,const float*y,const float*z,const float*m,double*out){
 #pragma omp parallel for schedule(static)
 for(int i=0;i<n;i++){float s=0;float a=x[i],b=y[i],c=z[i];
  #pragma omp simd reduction(+:s)
  for(int j=0;j<n;j++){float u=x[j]-a,v=y[j]-b,w=z[j]-c;float r2=u*u+v*v+w*w;s+=(r2>1e-20f)?m[j]/sqrtf(r2+1e-20f):0.f;}
  out[i]=-s;}}
