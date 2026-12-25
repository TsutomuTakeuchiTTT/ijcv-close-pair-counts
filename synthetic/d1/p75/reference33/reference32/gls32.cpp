// Full-image Gaussian working fit. Only observed pixels and frozen training
// moments enter prediction; renderer truth is exposed through a separate API.
#include "reference31/image31.cpp"
#include <vector>
#include <array>

struct GLS32 {
 const double *P,*mean; const int *ix; int n,starts,steps;
 GLS32(const double *pp,const double *mm,const int *indices,int nn,int st,int it):
 P(pp),mean(mm),ix(indices),n(nn),starts(st),steps(it){}
 void multiply(const double*x,double*y)const{
  for(int a=0;a<n;a++){
   double z=0;const double *row=P+a*n;
   #pragma omp simd reduction(+:z)
   for(int b=0;b<n;b++)z+=row[b]*x[b];
   y[a]=z;
  }
 }
 double dotn(const double*x,const double*y)const{
  double z=0;
  #pragma omp simd reduction(+:z)
  for(int k=0;k<n;k++)z+=x[k]*y[k];return z;
 }
 double objective(const Fit&f,const double*y,const double*p)const{
  double g[D],r[D],Pr[D];f.eval<false>(p,g,nullptr);
  for(int k=0;k<n;k++)r[k]=y[ix[k]]-mean[k]-g[ix[k]];
  multiply(r,Pr);double value=dotn(r,Pr);
  const double prior[7]={0,0,48,48,1200,1200,200},center[7]={.45,0,.17,-.23,0,0,0};
  for(int j=2;j<7;j++)value+=prior[j]*(p[j]-center[j])*(p[j]-center[j]);
  return value;
 }
 double refine(const Fit&f,const double*y,double*p)const{
  bounds(p);double current=objective(f,y,p),damp=.001;
  const double prior[7]={0,0,48,48,1200,1200,200},center[7]={.45,0,.17,-.23,0,0,0};
  for(int step=0;step<steps;step++){
   alignas(64) double JJ[7][D],J[7][D],PJ[7][D],g[D],r[D],A[7][7],b[7];
   f.eval<true>(p,g,JJ);
   for(int k=0;k<n;k++){r[k]=y[ix[k]]-mean[k]-g[ix[k]];for(int a=0;a<7;a++)J[a][k]=JJ[a][ix[k]];}
   for(int a=0;a<7;a++){
    multiply(J[a],PJ[a]);b[a]=dotn(PJ[a],r)-prior[a]*(p[a]-center[a]);
    for(int c=0;c<=a;c++)A[a][c]=dotn(PJ[a],J[c]);
    A[a][a]+=prior[a];A[a][a]+=damp*max(1.,A[a][a]);
   }
   for(int a=0;a<7;a++){
    for(int c=0;c<a;c++){double z=A[a][c];for(int k=0;k<c;k++)z-=A[a][k]*A[c][k];A[a][c]=z/A[c][c];}
    double z=A[a][a];for(int k=0;k<a;k++)z-=A[a][k]*A[a][k];A[a][a]=sqrt(max(z,1.e-12));
   }
   for(int a=0;a<7;a++){for(int c=0;c<a;c++)b[a]-=A[a][c]*b[c];b[a]/=A[a][a];}
   for(int a=6;a>=0;a--){for(int c=a+1;c<7;c++)b[a]-=A[c][a]*b[c];b[a]/=A[a][a];}
   double q[7];for(int a=0;a<7;a++)q[a]=p[a]+b[a];bounds(q);
   const double candidate=objective(f,y,q);
   if(isfinite(candidate)&&candidate<=current){double gain=current-candidate;copy(q,q+7,p);current=candidate;damp=max(1.e-10,damp*.3);if(gain<1.e-8*(1+current))break;}
   else{damp*=10;if(damp>1.e12)break;}
  }
  return current;
 }
 double estimate(const Fit&f,const double*y,double*output)const{
  const bool equal=f.r0==1.;const int nang=equal?8:16;
  double p[7]={.45,0,.17,-.23,0,0,0},best=1.e100;
  std::vector<std::pair<double,double>> choices;
  for(int a=0;a<nang;a++){p[1]=a*pi/8;choices.push_back({objective(f,y,p),p[1]});}
  sort(choices.begin(),choices.end());std::vector<double> used;
  for(auto choice:choices){
   bool close=false;for(double angle:used)if(fabs(remainder(choice.second-angle,equal?pi:2*pi))<pi/3)close=true;
   if(close)continue;used.push_back(choice.second);
   p[0]=.45;p[1]=choice.second;p[2]=.17;p[3]=-.23;p[4]=p[5]=p[6]=0;
   double value=refine(f,y,p);
   if(value<best){best=value;copy(p,p+7,output);}
   if(int(used.size())>=starts)break;
  }
  return best;
 }
};

extern "C" void gls32_fit(int samples,double w,double e,const double*y,
 int n,const int*index,const double*means,const double*precision,const double*offset,
 int starts,int steps,double*out,double*pars){
 Fit fits[3]={{w,e,.6,1.},{w,e,1.3,.3},{w,e,2.,1.}};
 for(int s=0;s<samples;s++){
  double best=1.e100,p[7];
  for(int b=0;b<3;b++){
   GLS32 fitter(precision+b*n*n,means+b*n,index,n,starts,steps);
   const double value=fitter.estimate(fits[b],y+s*169,p)+offset[b];
   if(value<best){best=value;out[3*s]=p[0];out[3*s+1]=b;out[3*s+2]=value;if(pars)copy(p,p+7,pars+s*7);}
  }
 }
}

extern "C" void render32(double w,double e,const double*param,const double*mark,
 const int*offsets,const double*near,const double*noise,double*images){
 const double amp=F*sqrt(2*e)/1.3;
 for(int s=0;s<16;s++){
  const double *p=param+s*7,*m=mark+s*2;double natural[D]={},back[D]={};
  const double r=m[1],q=r/(1+r),u=W*p[0]*cos(p[1]),v=W*p[0]*sin(p[1]),sig=1.6*w*(1+p[5]);
  point(p[2]-q*u,p[3]-q*v,amp*m[0]*(1-q),sig,natural);
  point(p[2]+(1-q)*u,p[3]+(1-q)*v,amp*m[0]*q,sig,natural);
  for(int j=offsets[s];j<offsets[s+1];j++)point(near[j*3]+p[2],near[j*3+1]+p[3],amp*near[j*3+2],sig,back);
  for(int k=0;k<169;k++){images[(s*2)*169+k]=natural[k]+noise[s*169+k];images[(s*2+1)*169+k]=natural[k]+back[k]+noise[s*169+k];}
 }
}
