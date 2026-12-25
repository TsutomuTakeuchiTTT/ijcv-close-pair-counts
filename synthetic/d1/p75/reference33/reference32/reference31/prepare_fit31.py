from pathlib import Path
s=Path('reference/image27.cpp').read_text().split('extern "C"')[0]
s=s.replace('double s0,f0,win[13*13]','double s0,f0,r0,win[13*13]')
s=s.replace('Fit(double w,double e):s0(1.6*w),f0(F*sqrt(2*e))','Fit(double w,double e,double total=1.3,double ratio=.30):s0(1.6*w),f0(F*sqrt(2*e)*total/1.3),r0(ratio)')
s=s.replace('r=.30*exp(p[6])','r=r0*exp(p[6])')
s=s.replace('inline void estimate(const double*y,double ws,double lr,float*out)const{','inline double estimate(const double*y,double ws,double lr,float*out)const{')
s=s.replace('   step<true>(y,p,ws,lr,out);\n }','''   step<true>(y,p,ws,lr,out);
   double model[D];eval<false>(p,model,nullptr);
   for(int i=0;i<169;i++)model[i]-=y[i];
   double prec[7]={0,0,48,48,1200,1200,200},p0[7]={.45,0,.17,-.23,0,0,0};
   double score=dot(model,model);
   for(int a=2;a<7;a++)score+=prec[a]*(p[a]-p0[a])*(p[a]-p0[a]);
   return isfinite(score)?score:1e99;
 }''')
Path('fit31.hpp').write_text('// Generated deterministically from reference/image27.cpp by prepare_fit31.py\n'+s)
