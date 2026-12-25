#include "fit31.hpp"
#include <limits>
#include "safe31.hpp"
inline double profile(const Fit *fit,const double*y,float*out){
 double best=1e100;float got[4];int branch=-1;
 for(int k=0;k<3;k++){
   double sc=safeestimate(fit[k],y,got);
   if(sc<best && isfinite(got[0])){best=sc;out[0]=got[0];branch=k;}
 }
 out[1]=branch;out[2]=best;return best;
}
// Pixel-integrated image of a point in local detector coordinates.
inline void point(double x,double y,double flux,double sigma,double*image){
 Axis a,b;a.set(x,sigma);b.set(y,sigma);
 for(int j=0;j<13;j++)for(int i=0;i<13;i++)image[j*13+i]+=flux*a.g[i]*b.g[j];
}
extern "C" void fit_images(int n,double w,double e,const double*y,float*out){
 Fit fixed(w,e),fit[3]={{w,e,.6,1.},{w,e,1.3,.3},{w,e,2.,1.}};
 for(int i=0;i<n;i++,y+=169,out+=4){
  float a[4],b[4];fixed.estimate(y,0,0,a);profile(fit,y,b);
  out[0]=a[0];out[1]=b[0];out[2]=b[1];out[3]=b[2];
 }
}
// 16 independent detector pointings in the same latent population.
// par: delta,theta,cx,cy,control_flux_offset,width_offset,control_log_ratio.
// mark: pair total, faint/bright; sources exclude the selected pair.
extern "C" void survey31(double w,double e,const double*param,const double*mark,
 const int*offsets,const double*near,const double*noise,float*out,double*images){
 Fit fixed(w,e),fit[3]={{w,e,.6,1.},{w,e,1.3,.3},{w,e,2.,1.}};
 for(int s=0;s<16;s++,param+=7,mark+=2,noise+=169,out+=8){
   double control[D],natural[D]={},full[D],back[D]={};float a[4],b[4];
   fixed.eval<false>(param,control,nullptr);
   double r=mark[1],q=r/(1+r),total=mark[0],amp=F*sqrt(2*e)/1.3;
   double u=W*param[0]*cos(param[1]),v=W*param[0]*sin(param[1]);
   double sig=1.6*w*(1+param[5]);
   point(param[2]-q*u,param[3]-q*v,amp*total*(1-q),sig,natural);
   point(param[2]+(1-q)*u,param[3]+(1-q)*v,amp*total*q,sig,natural);
   for(int j=offsets[s];j<offsets[s+1];j++)
      point(near[j*3]+param[2],near[j*3+1]+param[3],amp*near[j*3+2],sig,back);
   for(int p=0;p<169;p++){
      full[p]=natural[p]+back[p]+noise[p];natural[p]+=noise[p];control[p]+=noise[p];
      if(images){images[(s*3)*169+p]=control[p];images[(s*3+1)*169+p]=natural[p];images[(s*3+2)*169+p]=full[p];}
   }
   fixed.estimate(control,0,0,a);out[0]=a[0];
   fixed.estimate(natural,0,0,a);out[1]=a[0];
   fixed.estimate(full,0,0,a);out[2]=a[0];
   profile(fit,natural,b);out[3]=b[0];out[5]=b[1];
   profile(fit,full,b);out[4]=b[0];out[6]=b[1];
   out[7]=sqrt(Fit::dot(back,back));
 }
}
