// Bounded damped Gauss-Newton refinement. Never accepts a higher objective.
inline double objective(const Fit&f,const double*y,const double*p){
 double m[D];f.eval<false>(p,m,nullptr);
 for(int k=0;k<169;k++)m[k]-=y[k];
 double prec[7]={0,0,48,48,1200,1200,200},p0[7]={.45,0,.17,-.23,0,0,0};
 double v=Fit::dot(m,m);
 for(int k=2;k<7;k++)v+=prec[k]*(p[k]-p0[k])*(p[k]-p0[k]);return v;
}
inline void bounds(double*p){
 p[0]=clamp(p[0],.30,.65);p[2]=clamp(p[2],-.2,.54);p[3]=clamp(p[3],-.60,.14);
 p[4]=clamp(p[4],-.08,.08);p[5]=clamp(p[5],-.075,.075);p[6]=clamp(p[6],-.32,.32);
}
inline double safeestimate(const Fit&f,const double*y,float*out){
 double n=0,x=0,v=0,xx=0,xy=0,yy=0;
 for(int i=0;i<169;i++){double h=y[i]*f.win[i],a=i%13-6,b=i/13-6;n+=h;x+=h*a;v+=h*b;xx+=h*a*a;xy+=h*a*b;yy+=h*b*b;}
 x/=n;v/=n;double theta=.5*atan2(2*(xy-n*x*v),xx-yy-n*(x*x-v*v));
 double best=1e100;
 for(int dir=0;dir<2;dir++){
  double p[7]={.45,theta+dir*pi,.17+1.4*(x-.17),-.23+1.4*(v+.23),0,0,0};bounds(p);
  double current=objective(f,y,p),damp=.001;
  for(int step=0;step<32;step++){
   alignas(64) double J[7][D],g[D];f.eval<true>(p,g,J);
   for(int i=0;i<169;i++)g[i]=y[i]-g[i];
   constexpr double prec[7]={0.,0.,48.,48.,1200.,1200.,200.},p0[7]={.45,0,.17,-.23,0,0,0};
   double A[7][7],b[7];
   for(int i=0;i<7;i++){
    b[i]=Fit::dot(J[i],g)-prec[i]*(p[i]-p0[i]);
    for(int j=0;j<=i;j++)A[i][j]=Fit::dot(J[i],J[j]);
    A[i][i]+=prec[i];A[i][i]+=damp*max(1.,A[i][i]);
   }
   for(int i=0;i<7;i++){
    for(int j=0;j<i;j++){double val=A[i][j];for(int k=0;k<j;k++)val-=A[i][k]*A[j][k];A[i][j]=val/A[j][j];}
    double val=A[i][i];for(int j=0;j<i;j++)val-=A[i][j]*A[i][j];A[i][i]=sqrt(max(val,1.e-12));
   }
   for(int i=0;i<7;i++){for(int j=0;j<i;j++)b[i]-=A[i][j]*b[j];b[i]/=A[i][i];}
   for(int i=6;i>=0;i--){for(int j=i+1;j<7;j++)b[i]-=A[j][i]*b[j];b[i]/=A[i][i];}
   double q[7];for(int i=0;i<7;i++)q[i]=p[i]+b[i];bounds(q);
   double cand=objective(f,y,q);
   if(isfinite(cand)&&cand<=current){
     double gain=current-cand;copy(q,q+7,p);current=cand;damp=max(1.e-10,damp*.3);
     if(gain<1.e-8*(1+current))break;
   }else {damp*=10;if(damp>1.e12)break;}
  }
  if(current<best){best=current;out[0]=p[0];}
 }
 return best;
}
