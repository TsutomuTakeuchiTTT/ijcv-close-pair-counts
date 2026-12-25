"""Optional AVX-512 kernel for batched Jacobian columns. Uses the reference GCC znver4 eight-lane FMA ordering."""
from pathlib import Path
import subprocess as sp
from runtime_ijcv import code
src=code/'reference33'
out=Path.cwd()
s=(src/'hybrid33.cpp').read_text()
assert s.count('const int u=map[j];multiply(J[u],PJ[j]);')==2
s='#include <immintrin.h>\n'+s
s=s.replace(' static int active(',r'''
 // The same dot product in blocks of 4 rows and up to 5 columns.
 template<int K> __attribute__((noinline)) void block(const int* map,const double J[][D],double PJ[][D]) const{
    const double *x[K];
    for(int k=0;k<K;k++) x[k]=J[map[k]];
    for(int i=0;i<168;i+=4){
       __m512d z[4][K]{};
       for(int a=0;a<168;a+=8){
          __m512d v[K];
          #pragma GCC unroll 5
          for(int k=0;k<K;k++)v[k]=_mm512_load_pd(x[k]+a);
          #pragma GCC unroll 4
          for(int j=0;j<4;j++){
             const __m512d p=_mm512_loadu_pd(P.data()+(i+j)*169+a);
             #pragma GCC unroll 5
             for(int k=0;k<K;k++)z[j][k]=_mm512_fmadd_pd(p,v[k],z[j][k]);
          }
       }
       #pragma GCC unroll 4
       for(int j=0;j<4;j++){
          #pragma GCC unroll 5
          for(int k=0;k<K;k++){
             alignas(64) double sum[8];
             _mm512_store_pd(sum,z[j][k]);
             sum[0]=__builtin_fma(P[(i+j)*169+168],x[k][168],sum[0]);
             double q=0.;
             for(int a=0;a<8;a++)q+=sum[a];
             PJ[k][i+j]=q;
          }
       }
    }
    for(int k=0;k<K;k++)PJ[k][168]=Fit::dot(P.data()+168*169,x[k]);
 }
 void mat(const int* map,int m,const double J[][D],double PJ[][D])const{
   int j=0;
   for(;j+5<=m;j+=5) block<5>(map+j,J,PJ+j);
   switch(m-j){
    case 4:block<4>(map+j,J,PJ+j);break;
    case 3:block<3>(map+j,J,PJ+j);break;
    case 2:block<2>(map+j,J,PJ+j);break;
    case 1:multiply(J[map[j]],PJ[j]);break;
   }
 }
 static int active(''')
import re
s=re.sub(r'for\(int j=0;j<m;j\+\+\) \{\s+const int u=map\[j\];multiply\(J\[u\],PJ\[j\]\);','mat(map,m,J,PJ);for(int j=0;j<m;j++) {const int u=map[j];',s)
assert s.count('mat(map,m,J,PJ)')==2
sp.run(['g++','-I',str(src),'-std=c++17','-O3','-fopenmp-simd','-march=znver4','-fPIC','-shared','-x','c++','-','-o',str(out/'hybrid33_core.so')],input=s.encode(),check=True)
