// Integrated two-Gaussian forward model, local Gauss-Newton fit and conditional linear updates.
#include <algorithm>
#include <cmath>
#include <cstring>
using namespace std;
constexpr double W=1.6*2.354820045030949382, F=576.386441052055, pi=3.14159265358979323846;
constexpr int D=176;
struct Table {
 double val[24579],den[24579];
 Table(){for(int i=0;i<24579;i++){double v=i/1024.-12;val[i]=.5*erfc(-v/sqrt(2.));den[i]=exp(-.5*v*v)/sqrt(2*pi);}}
 inline void cdf(double v,double &p,double &f)const{
   double u=clamp(v*1024.+12288.,0.,24576.);int i=int(u);double a=u-i;
   double g=val[i],m=den[i]/1024.,n=den[i+1]/1024.,d=val[i+1]-g;
   double b=3*d-2*m-n,c=m+n-2*d;
   p=g+a*(m+a*(b+a*c));f=1024*(m+a*(2*b+3*a*c));
 }
} const T;
struct Axis { double g[13],dx[13],ds[13];
 inline void set(double x,double s){
   double p0,f0,t0=(-6.5-x)/s,inv=1/s;
   T.cdf(t0,p0,f0);
   for(int i=0;i<13;i++){
     double t=(i-5.5-x)*inv,p,f;T.cdf(t,p,f);
     g[i]=p-p0;dx[i]=(f0-f)*inv;ds[i]=(t0*f0-t*f)*inv;
     p0=p;f0=f;t0=t;
   }
 }
};
// par = delta, theta, x, y, flux offset, width offset, log flux ratio offset
struct Fit {
 double s0,f0,win[13*13]; 
 Fit(double w,double e):s0(1.6*w),f0(F*sqrt(2*e)){
   for(int i=0;i<169;i++){double x=i%13-6-.17,y=i/13-6+.23;win[i]=exp(-.5*(x*x+y*y)/(2.25*s0*s0+0.3));}
 }
 template<bool grad> inline void eval(const double*p,double *g,double j[][D])const{
   double s=s0*(1+p[5]),r=.30*exp(p[6]),q=r/(1+r),flux=f0*(1+p[4]);
   double co=cos(p[1]),si=sin(p[1]),u=co*W*p[0],v=si*W*p[0];
   Axis X[2],Y[2];
   for(int t=0;t<2;t++){X[t].set(p[2]+(t-q)*u,s);Y[t].set(p[3]+(t-q)*v,s);}
   for(int y=0;y<13;y++){
     const double a=Y[0].g[y]*(1-q),b=Y[1].g[y]*q;
     for(int x=0;x<13;x++){
       int i=y*13+x;double h=a*X[0].g[x],k=b*X[1].g[x];
       g[i]=flux*(h+k);
       if(grad){
        double ax=flux*a*X[0].dx[x],bx=flux*b*X[1].dx[x];
        double ay=flux*(1-q)*Y[0].dx[y]*X[0].g[x],by=flux*q*Y[1].dx[y]*X[1].g[x];
        double dx=bx-q*(ax+bx),dy=by-q*(ay+by);
        j[0][i]=W*(dx*co+dy*si);j[1][i]=u*dy-v*dx;
        j[2][i]=ax+bx;j[3][i]=ay+by;j[4][i]=f0*(h+k);
        j[5][i]=flux*s0*(a*X[0].ds[x]+b*X[1].ds[x]+(1-q)*Y[0].ds[y]*X[0].g[x]+q*Y[1].ds[y]*X[1].g[x]);
        j[6][i]=flux*(k-q*(h+k))-q*(1-q)*(u*(ax+bx)+v*(ay+by));
       }
     }
   }
 }
 static inline double dot(const double*a,const double*b){
   double d=0;
   #pragma omp simd reduction(+:d)
   for(int i=0;i<169;i++)d+=a[i]*b[i];return d;
 }
 template<bool last> inline double step(const double*Y,double*p,double ws,double lr,float*out)const{
   alignas(64) double J[7][D],g[D];
   eval<true>(p,g,J);
   for(int i=0;i<169;i++)g[i]=Y[i]-g[i];
   constexpr double prec[7]={0.,0.,48.,48.,1200.,1200.,200.};
   constexpr double p0[7]={.45,0,.17,-.23,0,0,0};
   double mat[7][7],b[7],obj=dot(g,g);
   for(int a=0;a<7;a++){
     double v=p[a]-p0[a];
     b[a]=dot(J[a],g)-prec[a]*v;obj+=prec[a]*v*v;
     for(int k=0;k<=a;k++)mat[a][k]=dot(J[a],J[k]);
     mat[a][a]+=prec[a];
   }
   for(int a=0;a<7;a++){
     for(int k=0;k<a;k++){
       double val=mat[a][k];for(int i=0;i<k;i++)val-=mat[a][i]*mat[k][i];
       mat[a][k]=val*mat[k][k];
     }
     double val=mat[a][a];for(int k=0;k<a;k++)val-=mat[a][k]*mat[a][k];
     mat[a][a]=1/sqrt(max(val,1.e-12));
   }
   auto solve=[&](double*rhs){
     for(int a=0;a<7;a++){for(int k=0;k<a;k++)rhs[a]-=mat[a][k]*rhs[k];rhs[a]*=mat[a][a];}
     for(int a=6;a>=0;a--){for(int k=a+1;k<7;k++)rhs[a]-=mat[k][a]*rhs[k];rhs[a]*=mat[a][a];}
   };
   double x[7];copy(b,b+7,x);solve(x);
   for(int a=0;a<7;a++){obj-=x[a]*b[a];p[a]+=x[a];}
   if(last){
     double A[7]={0,0,0,0,0,1,0},B[7]={0,0,0,0,0,0,1};solve(A);solve(B);
     double ds=ws-p[5],dl=lr-p[6],det=A[5]*B[6]-A[6]*B[5];
     out[0]=p[0];out[1]=p[0]+A[0]*ds/A[5];out[2]=p[0]+B[0]*dl/B[6];
     out[3]=p[0]+(A[0]*(ds*B[6]-dl*B[5])+B[0]*(dl*A[5]-ds*A[6]))/det;
   }else {
     p[0]=clamp(p[0],.32,.58);
     p[2]=clamp(p[2],-.2,.54);p[3]=clamp(p[3],-.60,.14);
     p[4]=clamp(p[4],-.08,.08);p[5]=clamp(p[5],-.075,.075);p[6]=clamp(p[6],-.32,.32);
   }return obj;
 }
 inline void estimate(const double*y,double ws,double lr,float*out)const{
   double n=0,x=0,v=0,xx=0,xy=0,yy=0;
   for(int i=0;i<169;i++){
     double h=y[i]*win[i],a=i%13-6,b=i/13-6;
     n+=h;x+=h*a;v+=h*b;xx+=h*a*a;xy+=h*a*b;yy+=h*b*b;
   }
   x/=n;v/=n;
   double t=.5*atan2(2*(xy-n*x*v),xx-yy-n*(x*x-v*v));
   double p[7]={.45,t,.17+1.4*(x-.17),-.23+1.4*(v+.23),0,0,0},q[7];
   copy(p,p+7,q);q[1]+=pi;
   double o=step<false>(y,p,ws,lr,out),r=step<false>(y,q,ws,lr,out);
   if(r<o)copy(q,q+7,p);
   for(int k=0;k<3;k++)step<false>(y,p,ws,lr,out);
   step<true>(y,p,ws,lr,out);
 }
};
extern "C" void simulate(int n,double w,double e,const double*param,const double*d,const double*noise,float*z){
   Fit fit(w,e);double g[D],p[7];
   for(int j=0;j<n;j++,noise+=169,param+=6){
     copy(param,param+6,p+1);
     for(int k=0;k<4;k++,z+=4){
       p[0]=*d++;fit.eval<false>(p,g,nullptr);
       for(int i=0;i<169;i++)g[i]+=noise[i];
       fit.estimate(g,p[5],p[6],z);
     }
   }
}
extern "C" void estimate(int n,double w,double e,const double*y,const double*meta,float*z){
 Fit fit(w,e);
 for(int j=0;j<n;j++,y+=169,meta+=2,z+=4)fit.estimate(y,meta[0],meta[1],z);
}
extern "C" void render(int n,double w,double e,const double*p,double*z,double*jac){
 Fit fit(w,e);double J[7][D];
 for(int j=0;j<n;j++,p+=7,z+=169){
    fit.eval<true>(p,z,J);for(int k=0;k<7;k++,jac+=169)copy(J[k],J[k]+169,jac);
 }
}
