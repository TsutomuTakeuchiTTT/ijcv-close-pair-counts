// Pilot 33: selected far-background GLS plus explicit positive near sources.
// Pixel-only inference. The far mean/precision are fixed training quantities.
// Near sources occupy the fixed detector-origin disk; no pedestal is fitted.
#include "reference32/reference31/image31.cpp"
#include <array>
#include <vector>
#include <memory>

constexpr int PIX33=169, MAX_NEAR33=8, PAR33=32;
constexpr double GEOM_EPS33=1.e-6, GEOM_TOL33=1.e-10;
constexpr double PRIOR33[7]={0.,0.,48.,48.,1200.,1200.,200.};
constexpr double CENTER33[7]={.45,0.,.17,-.23,0.,0.,0.};
struct XY33 { double x,y; };
struct Circle33 { XY33 c; double r; };

static void endpoints33(const Fit& f,const double* p,XY33 z[2]) {
 const double rr=f.r0*exp(p[6]),q=rr/(1.+rr);
 const double u=W*p[0]*cos(p[1]),v=W*p[0]*sin(p[1]);
 for(int j=0;j<2;j++) z[j]={p[2]+(j-q)*u,p[3]+(j-q)*v};
}

// Exact nearest-point projection onto one disk intersected with the exteriors
// of two disks. A nearest point on any feasible boundary arc is either the
// unrestricted nearest point on its circle or an endpoint at an intersection.
// Enumerating those finite candidates also handles origins outside either
// target disk; no star-shapedness assumption is made.
static bool project33(const Fit& f,const double* p,double radius,XY33& z) {
 XY33 target[2];endpoints33(f,p,target);
 const Circle33 circles[3]={{{0.,0.},radius-GEOM_EPS33},
                           {target[0],W*p[0]+GEOM_EPS33},
                           {target[1],W*p[0]+GEOM_EPS33}};
 auto feasible=[&](XY33 q,double tol) {
  if(!isfinite(q.x)||!isfinite(q.y)) return false;
  if(hypot(q.x,q.y)>circles[0].r+tol) return false;
  for(int j=1;j<3;j++)
   if(hypot(q.x-circles[j].c.x,q.y-circles[j].c.y)<circles[j].r-tol) return false;
  return true;
 };
 if(feasible(z,0.)) return true;
 if(!isfinite(z.x)||!isfinite(z.y)) z={0.,0.};
 const XY33 original=z; XY33 best{};double bestdist=1.e300;bool found=false;
 auto consider=[&](XY33 q) {
  if(!feasible(q,GEOM_TOL33)) return;
  const double dx=q.x-original.x,dy=q.y-original.y,d2=dx*dx+dy*dy;
  if(!found||d2<bestdist) {best=q;bestdist=d2;found=true;}
 };
 for(const auto& c:circles) {
  const double dx=original.x-c.c.x,dy=original.y-c.c.y,l=hypot(dx,dy);
  if(l>1.e-14) consider({c.c.x+c.r*dx/l,c.c.y+c.r*dy/l});
  else { // Every point is equally near when query equals a circle center.
   consider({c.c.x+c.r,c.c.y});consider({c.c.x-c.r,c.c.y});
   consider({c.c.x,c.c.y+c.r});consider({c.c.x,c.c.y-c.r});
  }
 }
 for(int i=0;i<3;i++) for(int j=i+1;j<3;j++) {
  const auto &a=circles[i],&b=circles[j];
  const double dx=b.c.x-a.c.x,dy=b.c.y-a.c.y,l=hypot(dx,dy);
  if(l<1.e-14) continue; // Coincident circles add no isolated endpoints.
  if(l>a.r+b.r+GEOM_TOL33||l<fabs(a.r-b.r)-GEOM_TOL33) continue;
  const double t=(a.r*a.r-b.r*b.r+l*l)/(2.*l);
  double h2=a.r*a.r-t*t;
  if(h2 < -GEOM_TOL33) continue;
  const double h=sqrt(max(0.,h2)),ux=dx/l,uy=dy/l;
  const XY33 mid={a.c.x+t*ux,a.c.y+t*uy};
  consider({mid.x-h*uy,mid.y+h*ux});
  consider({mid.x+h*uy,mid.y-h*ux});
 }
 if(found) z=best;
 return found;
}

struct Hybrid33 {
 double w,e,radius,amp,logdet;
 std::array<double,PIX33> mean;
 std::array<double,PIX33*PIX33> P;
 std::vector<std::array<double,D>> dictionary,Pdictionary;
 std::vector<XY33> grid;
 std::vector<double> norm;

 Hybrid33(double width,double expo,double rad,const double* mm,const double* pp,double ld):
  w(width),e(expo),radius(rad),amp(F*sqrt(2*expo)/1.3),logdet(ld) {
  copy(mm,mm+PIX33,mean.begin());copy(pp,pp+PIX33*PIX33,P.begin());
  const int extent=int(ceil(2.*radius));
  for(int iy=-extent;iy<=extent;iy++) for(int ix=-extent;ix<=extent;ix++) {
   const double x=.5*ix,y=.5*iy;
   if(hypot(x,y)>=radius-GEOM_EPS33) continue;
   std::array<double,D> a{},pa{};point(x,y,1.,1.6*w,a.data());multiply(a.data(),pa.data());
   dictionary.push_back(a);Pdictionary.push_back(pa);grid.push_back({x,y});
   norm.push_back(Fit::dot(a.data(),pa.data()));
  }
 }

 void multiply(const double* x,double* y) const {
  for(int a=0;a<PIX33;a++) {
   double z=0.;const double* row=P.data()+a*PIX33;
   #pragma omp simd reduction(+:z)
   for(int b=0;b<PIX33;b++) z+=row[b]*x[b];
   y[a]=z;
  }
 }
 static int active(const double* p,int n) {
  int result=0;for(int j=0;j<n;j++) result+=p[10+3*j]>.07;return result;
 }
 double penalty(const double* p,int n) const {return 3.*active(p,n)*log(169.);}
 bool allowed(const Fit& f,const double* p,XY33 z) const {
  if(hypot(z.x,z.y)>=radius-GEOM_EPS33) return false;
  XY33 targets[2];endpoints33(f,p,targets);
  for(const auto& t:targets)
   if(hypot(z.x-t.x,z.y-t.y)<W*p[0]+GEOM_EPS33) return false;
  return true;
 }
 void constrain(const Fit& f,double* p,int n,bool fixed,double eta) const {
  bounds(p);if(fixed) p[5]=eta;
  p[7]=0.; // Reserved slot preserves the Pilot32 parameter-array layout.
  for(int j=0;j<n;j++) {
   XY33 z={p[8+3*j],p[9+3*j]};
   p[10+3*j]=clamp(p[10+3*j],0.,3.);
   if(project33(f,p,radius,z)) {p[8+3*j]=z.x;p[9+3*j]=z.y;}
   else {p[8+3*j]=p[9+3*j]=p[10+3*j]=0.;}
  }
  for(int j=8+3*n;j<PAR33;j++) p[j]=0.;
 }
 template<bool grad> void eval(const Fit& f,const double* p,int n,double* g,double J[][D]) const {
  f.eval<grad>(p,g,J);
  const double sigma=f.s0*(1.+p[5]);
  for(int j=0;j<n;j++) {
   const double x=p[8+3*j],y=p[9+3*j],flux=p[10+3*j];Axis a,b;a.set(x,sigma);b.set(y,sigma);
   for(int iy=0;iy<13;iy++) for(int ix=0;ix<13;ix++) {
    const int k=13*iy+ix;const double basis=a.g[ix]*b.g[iy];g[k]+=amp*flux*basis;
    if(grad) {
     J[8+3*j][k]=amp*flux*a.dx[ix]*b.g[iy];
     J[9+3*j][k]=amp*flux*a.g[ix]*b.dx[iy];
     J[10+3*j][k]=amp*basis;
     J[5][k]+=amp*flux*f.s0*(a.ds[ix]*b.g[iy]+a.g[ix]*b.ds[iy]);
    }
   }
  }
 }
 double objective(const Fit& f,const double* y,const double* p,int n) const {
  double g[D],r[D],Pr[D];eval<false>(f,p,n,g,nullptr);
  for(int k=0;k<PIX33;k++) r[k]=y[k]-mean[k]-g[k];
  multiply(r,Pr);double value=Fit::dot(r,Pr);
  for(int j=2;j<7;j++) value+=PRIOR33[j]*(p[j]-CENTER33[j])*(p[j]-CENTER33[j]);
  return value;
 }
 double score(const Fit& f,const double* y,const double* p,int n) const {
  return objective(f,y,p,n)+penalty(p,n)+logdet;
 }
 void amplitudes(const Fit& f,const double* y,double* p,int n) const {
  if(n==0) return;
  double core[D],r[D],Pr[D];f.eval<false>(p,core,nullptr);
  for(int k=0;k<PIX33;k++) r[k]=(y[k]-mean[k]-core[k])/amp;
  multiply(r,Pr);
  alignas(64) double A[MAX_NEAR33][D]{},PA[MAX_NEAR33][D];
  double G[MAX_NEAR33][MAX_NEAR33]{},b[MAX_NEAR33]{},x[MAX_NEAR33];
  for(int j=0;j<n;j++) {
   point(p[8+3*j],p[9+3*j],1.,f.s0*(1.+p[5]),A[j]);multiply(A[j],PA[j]);x[j]=p[10+3*j];
   b[j]=Fit::dot(A[j],Pr);
  }
  for(int j=0;j<n;j++) for(int a=0;a<n;a++) G[j][a]=Fit::dot(A[j],PA[a]);
  for(int it=0;it<40;it++) for(int j=0;j<n;j++) {
   double h=b[j];for(int a=0;a<n;a++) if(a!=j) h-=G[j][a]*x[a];
   x[j]=clamp(h/max(G[j][j],1.e-15),0.,3.);
  }
  for(int j=0;j<n;j++) p[10+3*j]=x[j];
 }
 int initialize(const Fit& f,const double* y,double* p,int nmax) const {
  for(int k=7;k<PAR33;k++) p[k]=0.;
  std::vector<unsigned char> admissible(grid.size());
  for(size_t j=0;j<grid.size();j++) admissible[j]=allowed(f,p,grid[j]);
  int n=0;
  while(n<nmax) {
   double prediction[D],residual[D];eval<false>(f,p,n,prediction,nullptr);
   for(int k=0;k<PIX33;k++) residual[k]=(y[k]-mean[k]-prediction[k])/amp;
   double best=0.,bestflux=0.;int at=-1;
   for(size_t j=0;j<grid.size();j++) {
    if(!admissible[j]) continue;
    const double b=Fit::dot(Pdictionary[j].data(),residual);
    const double flux=clamp(b/max(norm[j],1.e-15),0.,3.);
    const double gain=2.*flux*b-flux*flux*norm[j];
    if(flux>=.08&&gain>best) {best=gain;bestflux=flux;at=int(j);}
   }
   if(at<0||best*amp*amp<36.) break;
   p[8+3*n]=grid[at].x;p[9+3*n]=grid[at].y;p[10+3*n]=bestflux;n++;
   for(size_t j=0;j<grid.size();j++)
    if(hypot(grid[j].x-grid[at].x,grid[j].y-grid[at].y)<.7) admissible[j]=0;
   amplitudes(f,y,p,n);
  }
  return n;
 }

 // Projected, damped Gauss--Newton. Accept Q-decreasing steps, and retain the
 // best complete penalized score along the path because active-source count
 // is discontinuous at the fixed 0.07 flux threshold.
 double refine(const Fit& f,const double* y,double* p,int n,int steps,bool fixed,double eta) const {
  constrain(f,p,n,fixed,eta);
  double current=objective(f,y,p,n),bestval=current,bestscore=current+penalty(p,n),bestp[PAR33];
  copy(p,p+PAR33,bestp);double damp=.001;
  int map[PAR33],m=0;
  for(int j=0;j<7;j++) if(!(fixed&&j==5)) map[m++]=j;
  for(int j=8;j<8+3*n;j++) map[m++]=j;
  for(int step=0;step<steps;step++) {
   alignas(64) double J[PAR33][D],PJ[PAR33][D],prediction[D],r[D];
   double A[PAR33][PAR33],b[PAR33];eval<true>(f,p,n,prediction,J);
   for(int k=0;k<PIX33;k++) r[k]=y[k]-mean[k]-prediction[k];
   for(int j=0;j<m;j++) {
    const int u=map[j];multiply(J[u],PJ[j]);
    const double prior=u<7?PRIOR33[u]:0.;
    b[j]=Fit::dot(PJ[j],r)-(u<7?prior*(p[u]-CENTER33[u]):0.);
    for(int a=0;a<=j;a++) A[j][a]=Fit::dot(PJ[j],J[map[a]]);
    A[j][j]+=prior;A[j][j]+=damp*max(A[j][j],1.);
   }
   for(int j=0;j<m;j++) {
    for(int a=0;a<j;a++) {double z=A[j][a];for(int k=0;k<a;k++) z-=A[j][k]*A[a][k];A[j][a]=z/A[a][a];}
    double z=A[j][j];for(int k=0;k<j;k++) z-=A[j][k]*A[j][k];A[j][j]=sqrt(max(z,1.e-12));
   }
   for(int j=0;j<m;j++) {for(int a=0;a<j;a++) b[j]-=A[j][a]*b[a];b[j]/=A[j][j];}
   for(int j=m-1;j>=0;j--) {for(int a=j+1;a<m;a++) b[j]-=A[a][j]*b[a];b[j]/=A[j][j];}
   double q[PAR33];copy(p,p+PAR33,q);for(int j=0;j<m;j++) q[map[j]]+=b[j];constrain(f,q,n,fixed,eta);
   const double candidate=objective(f,y,q,n);
   if(isfinite(candidate)&&candidate<=current) {
    const double gain=current-candidate;copy(q,q+PAR33,p);current=candidate;
    const double complete=current+penalty(p,n);
    if(complete<bestscore) {bestscore=complete;bestval=current;copy(p,p+PAR33,bestp);}
    damp=max(1.e-10,damp*.3);
    if(gain<1.e-8*(1.+current)) break;
   } else {damp*=10.;if(damp>1.e12) break;}
  }
  copy(bestp,bestp+PAR33,p);return bestval;
 }

 void branch_fit(const Fit& f,const double* y,int nmax,int starts,int steps,
                 bool fixed,double eta,const double* warm,int warmn,bool reseed,
                 double* bestp,int& bestn,double& bestscore) const {
  bestscore=1.e300;bestn=0;
  auto try_candidate=[&](double* p,int n) {
   refine(f,y,p,n,steps,fixed,eta);const double sc=score(f,y,p,n);
   if(sc<bestscore) {bestscore=sc;bestn=n;copy(p,p+PAR33,bestp);}
  };
  if(warm) {
   double p[PAR33];copy(warm,warm+PAR33,p);
   try_candidate(p,warmn);
   if(reseed) {
    copy(bestp,bestp+PAR33,p);const int n=initialize(f,y,p,nmax);try_candidate(p,n);
    copy(bestp,bestp+PAR33,p);for(int j=7;j<PAR33;j++) p[j]=0.;try_candidate(p,0);
   }
   return;
  }
  const bool equal=f.r0==1.;const int nang=equal?8:16;
  double p[PAR33]{.45,0.,.17,-.23,0.,fixed?eta:0.,0.,0.};
  std::vector<std::pair<double,double>> choices;
  for(int a=0;a<nang;a++) {p[1]=a*pi/8.;choices.push_back({objective(f,y,p,0),p[1]});}
  sort(choices.begin(),choices.end());std::vector<double> used;
  for(auto choice:choices) {
   bool close=false;for(double angle:used) if(fabs(remainder(choice.second-angle,equal?pi:2*pi))<pi/3.) close=true;
   if(close) continue;used.push_back(choice.second);
   fill(p,p+PAR33,0.);p[0]=.45;p[1]=choice.second;p[2]=.17;p[3]=-.23;p[5]=fixed?eta:0.;
   // Include an explicit zero-neighbor alternative. This is a candidate in
   // the working model, not an exclusion of a difficult simulated stamp.
   double zero[PAR33];copy(p,p+PAR33,zero);try_candidate(zero,0);
   if(nmax>0) {const int n=initialize(f,y,p,nmax);if(n>0) try_candidate(p,n);}
   if(int(used.size())>=starts) break;
  }
 }

 void eta_stats(const Fit& f,const double* y,const double* p,int n,double* output) const {
  alignas(64) double J[PAR33][D],PJ[PAR33][D],prediction[D],r[D];
  eval<true>(f,p,n,prediction,J);
  for(int k=0;k<PIX33;k++) r[k]=y[k]-mean[k]-prediction[k];
  int map[PAR33],m=0;for(int j=0;j<7;j++) if(j!=5) map[m++]=j;
  for(int j=8;j<8+3*n;j++) map[m++]=j;
  double H[PAR33][PAR33],b[PAR33],h[PAR33],solveb[PAR33],solveh[PAR33],Peta[D];
  multiply(J[5],Peta);
  const double b_eta=Fit::dot(Peta,r)-PRIOR33[5]*p[5];
  const double H_eta=Fit::dot(Peta,J[5])+PRIOR33[5];
  for(int j=0;j<m;j++) {
   const int u=map[j];multiply(J[u],PJ[j]);
   b[j]=Fit::dot(PJ[j],r)-(u<7?PRIOR33[u]*(p[u]-CENTER33[u]):0.);
   h[j]=Fit::dot(Peta,J[u]);
   for(int a=0;a<=j;a++) H[j][a]=Fit::dot(PJ[j],J[map[a]]);
   H[j][j]+=(u<7?PRIOR33[u]:0.);
   // This tiny ridge only stabilizes a step proposal in singular nuisance
   // directions. It is not added to any returned fitting objective.
   H[j][j]+=1.e-8*max(1.,H[j][j]);
  }
  for(int j=0;j<m;j++) {
   for(int a=0;a<j;a++) {double z=H[j][a];for(int k=0;k<a;k++) z-=H[j][k]*H[a][k];H[j][a]=z/H[a][a];}
   double z=H[j][j];for(int k=0;k<j;k++) z-=H[j][k]*H[j][k];H[j][j]=sqrt(max(z,1.e-12));
  }
  copy(b,b+m,solveb);copy(h,h+m,solveh);
  for(double* rhs:{solveb,solveh}) {
   for(int j=0;j<m;j++) {for(int a=0;a<j;a++) rhs[j]-=H[j][a]*rhs[a];rhs[j]/=H[j][j];}
   for(int j=m-1;j>=0;j--) {for(int a=j+1;a<m;a++) rhs[j]-=H[a][j]*rhs[a];rhs[j]/=H[j][j];}
  }
  double effective_b=b_eta,effective_H=H_eta;
  for(int j=0;j<m;j++) {effective_b-=h[j]*solveb[j];effective_H-=h[j]*solveh[j];}
  // Exact PSD arithmetic yields effective_H >= eta-prior precision.
  output[0]=effective_b;output[1]=max(PRIOR33[5],effective_H);
  output[2]=b_eta;output[3]=H_eta;
 }
};

extern "C" void* hybrid33_create(double w,double e,double radius,const double* mean,const double* precision,double logdet) {
 return new Hybrid33(w,e,radius,mean,precision,logdet);
}
extern "C" void hybrid33_destroy(void* handle) {delete static_cast<Hybrid33*>(handle);}
extern "C" void hybrid33_fit(void* handle,int samples,const double* y,int nmax,int starts,int steps,
 int fixed,double eta,const int* warm_counts,const double* warm_pars,int reseed,
 double* out,double* pars,int* state_counts,double* state_pars,double* state_scores) {
 const auto& h=*static_cast<Hybrid33*>(handle);
 Fit fits[3]={{h.w,h.e,.6,1.},{h.w,h.e,1.3,.3},{h.w,h.e,2.,1.}};
 for(int s=0;s<samples;s++) {
  double best=1.e300;int winner=0;
  for(int branch=0;branch<3;branch++) {
   const int k=s*3+branch;int n=0;double sc;
   h.branch_fit(fits[branch],y+s*169,nmax,starts,steps,fixed!=0,eta,
     warm_pars?warm_pars+k*PAR33:nullptr,warm_counts?warm_counts[k]:0,reseed!=0,
     state_pars+k*PAR33,n,sc);
   state_counts[k]=n;state_scores[k]=sc;
   if(sc<best) {best=sc;winner=branch;}
  }
  const int k=s*3+winner,n=state_counts[k];const double* p=state_pars+k*PAR33;
  out[s*6]=p[0];out[s*6+1]=winner;out[s*6+2]=n;out[s*6+3]=best;
  out[s*6+4]=h.objective(fits[winner],y+s*169,p,n);out[s*6+5]=p[5];
  copy(p,p+PAR33,pars+s*PAR33);
 }
}
extern "C" void hybrid33_evaluate_state(void* handle,int samples,const double* y,const int* counts,
 const double* pars,int override_eta,double eta,double* scores) {
 const auto& h=*static_cast<Hybrid33*>(handle);
 Fit fits[3]={{h.w,h.e,.6,1.},{h.w,h.e,1.3,.3},{h.w,h.e,2.,1.}};
 for(int s=0;s<samples;s++) for(int branch=0;branch<3;branch++) {
  const int k=s*3+branch;double p[PAR33];copy(pars+k*PAR33,pars+(k+1)*PAR33,p);
  if(override_eta) p[5]=eta;
  scores[k]=h.score(fits[branch],y+s*169,p,counts[k]);
 }
}
extern "C" void hybrid33_eta_stats(void* handle,int samples,const double* y,const int* counts,
 const double* pars,double* output) {
 const auto& h=*static_cast<Hybrid33*>(handle);
 Fit fits[3]={{h.w,h.e,.6,1.},{h.w,h.e,1.3,.3},{h.w,h.e,2.,1.}};
 for(int s=0;s<samples;s++) for(int branch=0;branch<3;branch++) {
  const int k=s*3+branch;h.eta_stats(fits[branch],y+s*169,pars+k*PAR33,counts[k],output+k*4);
 }
}
// A small deterministic geometry-check API; not used to generate field fits.
extern "C" int hybrid33_project(double radius,int branch,const double* p,double* xy) {
 const double totals[3]={.6,1.3,2.},ratios[3]={1.,.3,1.};Fit f(.5,1024,totals[branch],ratios[branch]);
 XY33 z={xy[0],xy[1]};const bool okay=project33(f,p,radius,z);xy[0]=z.x;xy[1]=z.y;return okay?1:0;
}
