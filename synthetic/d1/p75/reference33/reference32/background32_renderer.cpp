// Intrinsic-flux background-only renderer. No model fitting or truth input to an estimator.
#include "reference31/fit31.hpp"
extern "C" void background32(int n,double w,const double *param,const int*offsets,
 const double*near,double*out){
 for(int s=0;s<n;s++,param+=7,out+=169){
  fill(out,out+169,0.);
  const double sig=1.6*w*(1+param[5]);
  for(int k=offsets[s];k<offsets[s+1];k++){
   Axis x,y;x.set(near[k*3]+param[2],sig);y.set(near[k*3+1]+param[3],sig);
   for(int j=0;j<13;j++)for(int i=0;i<13;i++)out[13*j+i]+=near[k*3+2]*x.g[i]*y.g[j];
  }
 }
}
