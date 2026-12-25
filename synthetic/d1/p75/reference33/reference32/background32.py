"""Exact selection-law training and random-location control for Gaussian working fits.

Training-only latent positions identify the neighboring-light image. Prediction
must use only the fixed pooled mean/covariance and the observed pixels. The
model deliberately does not claim that a selected background is Gaussian or
independent of target-pair geometry. Final calibration must use different IDs.
"""
from pathlib import Path
import sys,os,time,json,ctypes as C
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.linalg import eigh
ROOT=Path(__file__).resolve().parent
REF=ROOT/'reference31'
sys.path.insert(0,str(REF))
from survey31 import geometry,inputs,ptr,SEED,BLOCKS
from process31 import displacement,BOX

ST=ROOT/'study';ST.mkdir(exist_ok=True)
WIDTHS=[.5,.75]
POPS=[(0,0,0),(0,4,0),(0,4,1),(1,0,0),(1,4,0),(1,4,1)]
_lib=None
def lib():
 global _lib
 if _lib is None:
  _lib=C.CDLL(str(ROOT/'background32_renderer.so'))
  _lib.background32.argtypes=[C.c_int,C.c_double]+[C.c_void_p]*4
  _lib.background32.restype=None
 return _lib

def render(param,offsets,near,w):
 out=np.empty((16,169),dtype=np.float64)
 lib().background32(16,w,*ptr(np.ascontiguousarray(param),np.ascontiguousarray(offsets,dtype='i'),np.ascontiguousarray(near),out))
 return out

def random_background(phase,trial,di,mu,g,cat,param):
 """Four uniform centers/quadrant in the same accepted catalog, no exclusions."""
 xy,fl,pair,center=cat;tree=g[3]
 rng=np.random.default_rng([SEED+32001,phase,trial,di,mu])
 centers=np.empty((16,2))
 for b,ix in enumerate(BLOCKS):centers[ix]=rng.uniform(0,BOX/2,(4,2))+[BOX/2*(b%2),BOX/2*(b//2)]
 neigh=tree.query_ball_point(centers,24,workers=1)
 off=[0];blocks=[]
 for c,ix in zip(centers,neigh):
  ix=np.asarray(ix,int);blocks.append(np.column_stack([displacement(xy[ix],c),fl[ix]]));off.append(off[-1]+len(ix))
 return np.array(off,'i'),np.ascontiguousarray(np.concatenate(blocks))

def field(phase,trial,di,mu):
 g=geometry(phase,trial,di,mu);variants=[]
 for v in range(1 if mu==0 else 2):
  args,info,cat=inputs(phase,trial,di,mu,v==1,g)
  param,mark,off,near,noise=args
  roff,rnear=random_background(phase,trial,di,mu,g,cat,param)
  images=np.array([[render(param,off,near,w),render(param,roff,rnear,w)] for w in WIDTHS])
  variants.append(images)
 return np.array(variants),g[4]

def chunk(key):
 phase,di,mu,start,count=key;t=time.time();vals=[];attempts=0
 for trial in range(start,start+count):
  a,ntry=field(phase,trial,di,mu);vals.append(a);attempts+=ntry-1
 # [field,variant,width,law,site,pixel]
 # Store the simulated background as float32, then compute moments in float64
 # from those exact stored values, so summary reconstruction is deterministic.
 a=np.array(vals,dtype=np.float32);x=a.transpose(1,2,3,0,4,5).reshape(a.shape[1],2,2,-1,169).astype(np.float64)
 sums=x.sum(-2);cross=np.einsum('...ni,...nj->...ij',x,x,optimize=True)
 # Field means support independent-field uncertainty in mean background.
 means=a.mean(-2,dtype=np.float64)
 return key,sums,cross,means,a,attempts,time.time()-t

def train(n=512,phase=201,workers=2):
 jobs=[(phase,di,mu,i,min(32,n-i)) for di in range(2) for mu in [0,4] for i in range(0,n,32)]
 sums=np.zeros((6,2,2,169));cross=np.zeros((6,2,2,169,169));fm=[[] for _ in range(6)];rej=np.zeros(6,int)
 raw=np.empty((6,n,2,2,16,169),dtype=np.float32)
 with ProcessPoolExecutor(max_workers=workers) as pool:
  for key,s,ss,m,a,rr,elapsed in pool.map(chunk,jobs):
   _,di,mu,start,count=key
   for v in range(s.shape[0]):
    p=POPS.index((di,mu,v));sums[p]+=s[v];cross[p]+=ss[v];fm[p].append(m[:,v]);rej[p]+=rr
    raw[p,start:start+count]=a[:,v]
   print(key,'seconds',round(elapsed,2),flush=True)
 count=n*16;mean=sums/count
 # Covariance of uniformly chosen site from an equally weighted accepted field.
 cov=cross/count-mean[...,None]*mean[...,None,:]
 pooled_mean=mean.mean(0)
 pooled_cov=(cov+mean[...,None]*mean[...,None,:]).mean(0)-pooled_mean[...,None]*pooled_mean[...,None,:]
 field_means=np.array([np.concatenate(x,axis=0) for x in fm])
 dest=ST/f'background32_phase{phase}.npz'
 with dest.with_suffix('.new').open('wb') as f:
  np.savez_compressed(f,mean=mean,cov=cov,pooled_mean=pooled_mean,pooled_cov=pooled_cov,
                     field_mean=field_means,populations=np.array(POPS),widths=WIDTHS,phase=phase,n_fields=n,
                     rejected_attempts=rej,laws=np.array(['selected','random_position']))
 dest.with_suffix('.new').replace(dest)
 rawdest=ST/f'background32_phase{phase}_raw.npz'
 with rawdest.with_suffix('.new').open('wb') as f:
  np.savez_compressed(f,B=raw,populations=np.array(POPS),widths=WIDTHS,phase=phase,trial_ids=np.arange(n),laws=np.array(['selected','random_position']))
 rawdest.with_suffix('.new').replace(rawdest)
 print('TRAINED',str(dest),flush=True)
 return dest

def metric(path,w,E,law='selected',side=13,shrink=0.):
 """Return fixed pooled mean and precision for a centered odd-square core.

 Shrink only toward the sample covariance diagonal. Add detector variance
 exactly after scaling. Inputs are population-training statistics, never true
 test-field parameters. Eigh is used only for numerical factorization.
 """
 with np.load(path) as a:
  j=list(a['widths']).index(w);l=list(a['laws']).index(law)
  m=a['pooled_mean'][j,l];C0=a['pooled_cov'][j,l]
 ix=np.arange(169).reshape(13,13)[(13-side)//2:(13+side)//2,(13-side)//2:(13+side)//2].reshape(-1)
 amp=576.386441052055*np.sqrt(2*E)/1.3
 cov=amp**2*C0[np.ix_(ix,ix)]
 cov=(1-shrink)*cov+shrink*np.diag(np.diag(cov))+np.eye(len(ix))
 eig,U=eigh(cov);floor=max(1.,np.max(eig)*1.e-12);eig=np.maximum(eig,floor)
 precision=(U/eig)@U.T
 # Upper factor W obeys W.T@W = inverse covariance.
 whitening=(U/np.sqrt(eig)).T
 return dict(index=ix,mean=amp*m[ix],cov=cov,precision=precision,whitening=whitening,eigenvalues=eig,
             width=w,E=E,law=law,side=side,shrink=shrink)

def branch_metric(path,w,E,branch,law='selected',side=13,shrink=0.):
 """Training-conditional working metric, evaluated for every candidate branch.

 The supplied branch is a hypothesis index, never the unknown test truth. The
 score offset is log(det(Sigma_branch)) - 2*log(prior_branch). Prediction must
 compare the same complete objective across all three candidate branches.
 """
 with np.load(path) as a:
  j=list(a['widths']).index(w);l=list(a['laws']).index(law)
  m=a['pooled_mean'][j,l,branch];C0=a['pooled_cov'][j,l,branch];prior=float(a['prior'][branch])
 ix=np.arange(169).reshape(13,13)[(13-side)//2:(13+side)//2,(13-side)//2:(13+side)//2].reshape(-1)
 amp=576.386441052055*np.sqrt(2*E)/1.3
 cov=amp**2*C0[np.ix_(ix,ix)]
 cov=(1-shrink)*cov+shrink*np.diag(np.diag(cov))+np.eye(len(ix))
 eig,U=eigh(cov);floor=max(1.,np.max(eig)*1.e-12);eig=np.maximum(eig,floor)
 precision=(U/eig)@U.T;whitening=(U/np.sqrt(eig)).T
 logdet=float(np.log(eig).sum());offset=logdet-2*np.log(prior)
 return dict(index=ix,mean=amp*m[ix],cov=cov,precision=precision,whitening=whitening,eigenvalues=eig,
             width=w,E=E,law=law,side=side,shrink=shrink,branch=branch,prior=prior,logdet=logdet,offset=offset)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=512);p.add_argument('--phase',type=int,default=201);p.add_argument('--workers',type=int,default=2)
 a=p.parse_args();train(a.n,a.phase,a.workers)
