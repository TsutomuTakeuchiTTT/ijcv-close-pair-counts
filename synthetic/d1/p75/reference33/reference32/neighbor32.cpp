// Development prototype: pixel-derived neighboring sources plus selected pair.
// All source coordinates are estimated from pixels; the caller passes no catalog.
#include "reference31/image31.cpp"
#include <vector>
#include <array>
#include <memory>
constexpr int NN32=8, NP32=8+3*NN32;
struct Neighbor32 {
 double w,e,amp,wt[D],rootwt[D];
 std::vector<std::array<double,D>> dictionary;
 std::vector<std::array<double,2>> grid;
 std::vector<double> norm;
 Neighbor32(double width,double expo):w(width),e(expo),amp(F*sqrt(2*expo)/1.3){
  for(int k=0;k<169;k++){double x=k%13-6-.17,y=k/13-6+.23;wt[k]=exp(-.5*(x*x+y*y)/(2.*2.));rootwt[k]=sqrt(wt[k]);}
  for(double y=-8.;y<=8.;y+=.5)for(double x=-8.;x<=8.;x+=.5){
   std::array<double,D> a{};point(x,y,1.,1.6*w,a.data());double s=0;
   for(int k=0;k<169;k++)s+=wt[k]*a[k]*a[k];
   dictionary.push_back(a);grid.push_back({x,y});norm.push_back(s);
  }
 }
 static void endpoints(const Fit&f,const double*p,double z[2][2]){
  double rr=f.r0*exp(p[6]),q=rr/(1+rr),u=W*p[0]*cos(p[1]),v=W*p[0]*sin(p[1]);
  for(int j=0;j<2;j++){z[j][0]=p[2]+(j-q)*u;z[j][1]=p[3]+(j-q)*v;}
 }
 static bool allowed(const Fit&f,const double*p,double x,double y){
  double z[2][2];endpoints(f,p,z);double d=W*p[0];
  for(int j=0;j<2;j++)if(hypot(x-z[j][0],y-z[j][1])<d)return false;
  return true;
 }
 void constrain(const Fit&f,double*p,int n)const{
  bounds(p);p[7]=clamp(p[7],0.,.5);
  double z[2][2];endpoints(f,p,z);double d=W*p[0]+1.e-6;
  for(int j=0;j<n;j++){
   double &x=p[8+3*j],&y=p[9+3*j],&s=p[10+3*j];
   x=clamp(x,-9.,9.);y=clamp(y,-9.,9.);s=clamp(s,0.,3.);
   for(int it=0;it<6;it++)for(int a=0;a<2;a++){
    double dx=x-z[a][0],dy=y-z[a][1],r=hypot(dx,dy);
    if(r<d){if(r<1.e-12){dx=d;dy=0;r=d;}x=z[a][0]+dx*d/r;y=z[a][1]+dy*d/r;}
   }
  }
 }
 template<bool grad> void eval(const Fit&f,const double*p,int n,double*g,double J[][D])const{
  f.eval<grad>(p,g,J);double sig=f.s0*(1+p[5]);
  for(int k=0;k<169;k++){g[k]+=amp*p[7];if(grad)J[7][k]=amp;}
  for(int j=0;j<n;j++){
   double x=p[8+3*j],y=p[9+3*j],flux=p[10+3*j];Axis a,b;a.set(x,sig);b.set(y,sig);
   for(int iy=0;iy<13;iy++)for(int ix=0;ix<13;ix++){
    int k=iy*13+ix;double h=a.g[ix]*b.g[iy];g[k]+=amp*flux*h;
    if(grad){J[8+3*j][k]=amp*flux*a.dx[ix]*b.g[iy];J[9+3*j][k]=amp*flux*a.g[ix]*b.dx[iy];J[10+3*j][k]=amp*h;
      J[5][k]+=amp*flux*f.s0*(a.ds[ix]*b.g[iy]+a.g[ix]*b.ds[iy]);}
   }
  }
 }
 double objective(const Fit&f,const double*y,const double*p,int n)const{
  double g[D];eval<false>(f,p,n,g,nullptr);double out=0;
  for(int k=0;k<169;k++){double r=g[k]-y[k];out+=wt[k]*r*r;}
  const double prior[7]={0,0,48,48,1200,1200,200},center[7]={.45,0,.17,-.23,0,0,0};
  for(int j=2;j<7;j++)out+=prior[j]*(p[j]-center[j])*(p[j]-center[j]);
  return out;
 }
 void amplitudes(const Fit&f,const double*y,double*p,int n)const{
  double core[D];f.eval<false>(p,core,nullptr);double A[NN32+1][D],G[NN32+1][NN32+1]{},b[NN32+1]{},x[NN32+1];
  for(int k=0;k<169;k++)A[0][k]=1.;x[0]=p[7];
  for(int j=0;j<n;j++){for(int k=0;k<D;k++)A[j+1][k]=0;point(p[8+3*j],p[9+3*j],1.,f.s0*(1+p[5]),A[j+1]);x[j+1]=p[10+3*j];}
  for(int j=0;j<=n;j++){
   for(int k=0;k<169;k++)b[j]+=wt[k]*A[j][k]*(y[k]-core[k])/amp;
   for(int a=0;a<=n;a++)for(int k=0;k<169;k++)G[j][a]+=wt[k]*A[j][k]*A[a][k];
  }
  for(int it=0;it<40;it++)for(int j=0;j<=n;j++){
   double h=b[j];for(int a=0;a<=n;a++)if(a!=j)h-=G[j][a]*x[a];
   x[j]=clamp(h/max(G[j][j],1.e-15),0.,j==0?.5:3.);
  }
  p[7]=x[0];for(int j=0;j<n;j++)p[10+3*j]=x[j+1];
 }
 int initialize(const Fit&f,const double*y,double*p,int nmax)const{
  int n=0;amplitudes(f,y,p,n);
  // Pair parameters and neighbor coordinates remain fixed during greedy seeding.
  // Cache the admissibility decisions, and vectorize the residual projections.
  std::vector<unsigned char> admissible(grid.size());
  for(size_t j=0;j<grid.size();j++)admissible[j]=allowed(f,p,grid[j][0],grid[j][1]);
  for(;n<nmax;){
   double model[D],residual[D];eval<false>(f,p,n,model,nullptr);double best=0,bestflux=0;int at=-1;
   for(int k=0;k<169;k++)residual[k]=wt[k]*(y[k]-model[k])/amp;
   for(size_t j=0;j<grid.size();j++){
    if(!admissible[j])continue;
    double b=Fit::dot(dictionary[j].data(),residual);
    double flux=clamp(b/max(norm[j],1.e-15),0.,3.);double score=2*flux*b-flux*flux*norm[j];
    if(flux>=.08 && score>best){best=score;bestflux=flux;at=int(j);}
   }
   if(at<0 || best*amp*amp<36.)break;
   p[8+3*n]=grid[at][0];p[9+3*n]=grid[at][1];p[10+3*n]=bestflux;n++;
   for(size_t j=0;j<grid.size();j++){
    double dx=grid[j][0]-grid[at][0],dy=grid[j][1]-grid[at][1];
    if(dx*dx+dy*dy<.7*.7)admissible[j]=0;
   }
   amplitudes(f,y,p,n);
  }
  return n;
 }
 double refine(const Fit&f,const double*y,double*p,int n,int steps)const{
  int m=8+3*n;constrain(f,p,n);double current=objective(f,y,p,n),damp=.001;
  const double prior[NP32]={0,0,48,48,1200,1200,200},center[7]={.45,0,.17,-.23,0,0,0};
  for(int step=0;step<steps;step++){
   alignas(64) double J[NP32][D],g[D],A[NP32][NP32],b[NP32];eval<true>(f,p,n,g,J);
   for(int k=0;k<169;k++){double s=rootwt[k];g[k]=(y[k]-g[k])*s;for(int j=0;j<m;j++)J[j][k]*=s;}
   for(int j=0;j<m;j++){
    b[j]=Fit::dot(J[j],g)-(j<7?prior[j]*(p[j]-center[j]):0.);
    for(int a=0;a<=j;a++)A[j][a]=Fit::dot(J[j],J[a]);
    A[j][j]+=prior[j];A[j][j]+=damp*max(A[j][j],1.);
   }
   for(int j=0;j<m;j++){
    for(int a=0;a<j;a++){double z=A[j][a];for(int k=0;k<a;k++)z-=A[j][k]*A[a][k];A[j][a]=z/A[a][a];}
    double z=A[j][j];for(int k=0;k<j;k++)z-=A[j][k]*A[j][k];A[j][j]=sqrt(max(z,1.e-12));
   }
   for(int j=0;j<m;j++){for(int a=0;a<j;a++)b[j]-=A[j][a]*b[a];b[j]/=A[j][j];}
   for(int j=m-1;j>=0;j--){for(int a=j+1;a<m;a++)b[j]-=A[a][j]*b[a];b[j]/=A[j][j];}
   double q[NP32];copy(p,p+m,q);for(int j=0;j<m;j++)q[j]+=b[j];constrain(f,q,n);
   double cand=objective(f,y,q,n);
   if(isfinite(cand)&&cand<=current){double gain=current-cand;copy(q,q+m,p);current=cand;damp=max(1.e-10,damp*.3);if(gain<1.e-8*(1+current))break;}
   else{damp*=10;if(damp>1.e12)break;}
  }
  return current;
 }
 void estimate(const double*y,int nmax,int starts,int steps,double*out,double*pars)const{
  Fit fits[3]={{w,e,.6,1.},{w,e,1.3,.3},{w,e,2.,1.}};double best=1.e100;
  for(int branch=0;branch<3;branch++){
   Fit &f=fits[branch];double p[NP32]{.45,0,.17,-.23,0,0,0,0};std::vector<std::pair<double,double>> choices;
   int nang=branch==1?16:8;
   for(int a=0;a<nang;a++){p[1]=a*pi/8;choices.push_back({objective(f,y,p,0),p[1]});}
   sort(choices.begin(),choices.end());
   // Mixed marks distinguish the orientation sign. Always search both signs.
   if(branch==1 && starts>=2){double a=choices.front().second;choices.clear();choices.push_back({0.,a});choices.push_back({1.,a+pi});}
   std::vector<double> used;
   for(auto choice:choices){
    bool close=false;for(double theta:used)if(fabs(remainder(choice.second-theta,branch==1?2*pi:pi))<pi/3)close=true;
    if(close)continue;used.push_back(choice.second);fill(p,p+NP32,0.);p[0]=.45;p[1]=choice.second;p[2]=.17;p[3]=-.23;
    int n=initialize(f,y,p,min(nmax,NN32));double val=refine(f,y,p,n,steps);
    int active=0;for(int j=0;j<n;j++)active+=p[10+3*j]>.07;
    double score=val+3.*active*log(169.);
    if(score<best){best=score;out[0]=p[0];out[1]=branch;out[2]=n;out[3]=score;out[4]=val;out[5]=p[5];if(pars)copy(p,p+NP32,pars);}
    if(int(used.size())>=starts)break;
   }
  }
 }
};
extern "C" void neighbor32_fit(int n,double w,double e,const double*y,int nmax,int starts,int steps,double*out,double*pars){
 // One dictionary per process/thread and physical setting; no source-data cache.
 static thread_local std::unique_ptr<Neighbor32> fitter;
 if(!fitter || fitter->w!=w || fitter->e!=e)fitter.reset(new Neighbor32(w,e));
 for(int i=0;i<n;i++)fitter->estimate(y+i*169,nmax,starts,steps,out+i*6,pars?pars+i*NP32:nullptr);
}
