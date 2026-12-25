// Pilot 33 Gaussian full-background control, with optional fixed shared PSF.
// A warm state retains each of the three branch hypotheses separately.
#include "reference32/reference31/image31.cpp"
#include <vector>
#include <array>

struct GLS33 {
 const double *P,*mean; const int *ix; int n,starts,steps; double eta;
 GLS33(const double*pp,const double*mm,const int*indices,int nn,int st,int it,double ee):
 P(pp),mean(mm),ix(indices),n(nn),starts(st),steps(it),eta(ee){}
 bool fixed()const{return isfinite(eta)&&fabs(eta)<=.0750000001;}
 void constrain(double*p)const{bounds(p);if(fixed())p[5]=eta;}
 void multiply(const double*x,double*y)const{
  for(int a=0;a<n;a++){double z=0;const double *row=P+a*n;
   #pragma omp simd reduction(+:z)
   for(int b=0;b<n;b++)z+=row[b]*x[b];y[a]=z;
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
  multiply(r,Pr);double val=dotn(r,Pr);
  const double prior[7]={0,0,48,48,1200,75,200},center[7]={.45,0,.17,-.23,0,0,0};
  for(int j=2;j<7;j++)val+=prior[j]*(p[j]-center[j])*(p[j]-center[j]);
  return val;
 }
 void normal(const Fit&f,const double*y,const double*p,double A[7][7],double*b)const{
  alignas(64) double JJ[7][D],J[7][D],PJ[7][D],g[D],r[D];f.eval<true>(p,g,JJ);
  const double prior[7]={0,0,48,48,1200,75,200},center[7]={.45,0,.17,-.23,0,0,0};
  for(int k=0;k<n;k++){r[k]=y[ix[k]]-mean[k]-g[ix[k]];for(int j=0;j<7;j++)J[j][k]=JJ[j][ix[k]];}
  for(int j=0;j<7;j++){
   multiply(J[j],PJ[j]);b[j]=dotn(PJ[j],r)-prior[j]*(p[j]-center[j]);
   for(int a=0;a<=j;a++)A[j][a]=dotn(PJ[j],J[a]);A[j][j]+=prior[j];
  }
  for(int j=0;j<7;j++)for(int a=0;a<j;a++)A[a][j]=A[j][a];
 }
 static void chol(double A[7][7],int m){
  for(int j=0;j<m;j++){
   for(int a=0;a<j;a++){double z=A[j][a];for(int k=0;k<a;k++)z-=A[j][k]*A[a][k];A[j][a]=z/A[a][a];}
   double z=A[j][j];for(int k=0;k<j;k++)z-=A[j][k]*A[j][k];A[j][j]=sqrt(max(z,1.e-12));
  }
 }
 static void solve(const double A[7][7],double*b,int m){
  for(int j=0;j<m;j++){for(int a=0;a<j;a++)b[j]-=A[j][a]*b[a];b[j]/=A[j][j];}
  for(int j=m-1;j>=0;j--){for(int a=j+1;a<m;a++)b[j]-=A[a][j]*b[a];b[j]/=A[j][j];}
 }
 double refine(const Fit&f,const double*y,double*p)const{
  constrain(p);double current=objective(f,y,p),damp=.001;
  for(int step=0;step<steps;step++){
   double A[7][7],b[7];normal(f,y,p,A,b);
   for(int j=0;j<7;j++)A[j][j]+=damp*max(1.,A[j][j]);
   if(fixed()){for(int j=0;j<7;j++)A[5][j]=A[j][5]=0;A[5][5]=1;b[5]=0;}
   chol(A,7);solve(A,b,7);
   double q[7];for(int j=0;j<7;j++)q[j]=p[j]+b[j];constrain(q);
   const double candidate=objective(f,y,q);
   if(isfinite(candidate)&&candidate<=current){double gain=current-candidate;copy(q,q+7,p);current=candidate;damp=max(1.e-10,damp*.3);if(gain<1.e-8*(1+current))break;}
   else{damp*=10;if(damp>1.e12)break;}
  }
  return current;
 }
 double estimate(const Fit&f,const double*y,double*out,const double*warm)const{
  if(warm){copy(warm,warm+7,out);return refine(f,y,out);}
  const bool equal=f.r0==1.;const int nang=equal?8:16;
  double p[7]={.45,0,.17,-.23,0,0,0},best=1.e100;constrain(p);
  std::vector<std::pair<double,double>> choices;
  for(int a=0;a<nang;a++){p[1]=a*pi/8;choices.push_back({objective(f,y,p),p[1]});}
  sort(choices.begin(),choices.end());std::vector<double> used;
  for(auto choice:choices){
   bool close=false;for(double angle:used)if(fabs(remainder(choice.second-angle,equal?pi:2*pi))<pi/3)close=true;
   if(close)continue;used.push_back(choice.second);
   p[0]=.45;p[1]=choice.second;p[2]=.17;p[3]=-.23;p[4]=p[5]=p[6]=0;constrain(p);
   const double value=refine(f,y,p);if(value<best){best=value;copy(p,p+7,out);}
   if(int(used.size())>=starts)break;
  }
  return best;
 }
 void profile_stats(const Fit&f,const double*y,const double*p,double*out)const{
  double H[7][7],b[7];normal(f,y,p,H,b);
  const int u[6]={0,1,2,3,4,6};double A[7][7]{},h[7]{},c[7]{};
  for(int j=0;j<6;j++){h[j]=H[u[j]][5];c[j]=b[u[j]];for(int a=0;a<6;a++)A[j][a]=H[u[j]][u[a]];}
  chol(A,6);solve(A,h,6);solve(A,c,6);
  double curv=H[5][5],rhs=b[5];for(int j=0;j<6;j++){curv-=H[5][u[j]]*h[j];rhs-=H[5][u[j]]*c[j];}
  out[0]=rhs;out[1]=curv;
 }
};

extern "C" void gls33_fit(int samples,double w,double e,const double*y,int n,const int*ix,
 const double*mean,const double*P,double logdet,int starts,int steps,double eta,
 const double*warm,double*out,double*pars,double*state,double*scores){
 Fit fits[3]={{w,e,.6,1.},{w,e,1.3,.3},{w,e,2.,1.}};
 GLS33 fitter(P,mean,ix,n,starts,steps,eta);
 for(int s=0;s<samples;s++){
  double best=1.e100;
  for(int b=0;b<3;b++){
   double *p=state+(s*3+b)*7;const double val=fitter.estimate(fits[b],y+s*169,p,warm?warm+(s*3+b)*7:nullptr);
   scores[s*3+b]=val+logdet;
   if(scores[s*3+b]<best){best=scores[s*3+b];out[s*6]=p[0];out[s*6+1]=b;out[s*6+2]=0;out[s*6+3]=best;out[s*6+4]=val;out[s*6+5]=p[5];fill(pars+s*32,pars+(s+1)*32,0.);copy(p,p+7,pars+s*32);}
  }
 }
}
extern "C" void gls33_evaluate(int samples,double w,double e,const double*y,int n,const int*ix,
 const double*mean,const double*P,double logdet,const double*state,double eta,double*out){
 Fit fits[3]={{w,e,.6,1.},{w,e,1.3,.3},{w,e,2.,1.}};GLS33 f(P,mean,ix,n,1,1,eta);
 for(int s=0;s<samples;s++)for(int b=0;b<3;b++){double p[7];copy(state+(s*3+b)*7,state+(s*3+b+1)*7,p);if(f.fixed())p[5]=eta;out[s*3+b]=f.objective(fits[b],y+s*169,p)+logdet;}
}
extern "C" void gls33_stats(int samples,double w,double e,const double*y,int n,const int*ix,
 const double*mean,const double*P,const double*state,double*out){
 Fit fits[3]={{w,e,.6,1.},{w,e,1.3,.3},{w,e,2.,1.}};GLS33 f(P,mean,ix,n,1,1,100.);
 for(int s=0;s<samples;s++)for(int b=0;b<3;b++)f.profile_stats(fits[b],y+s*169,state+(s*3+b)*7,out+(s*3+b)*2);
}
