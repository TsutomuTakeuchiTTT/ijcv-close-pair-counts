"""Input axes law, trial, [procedure], stamp. All ranks are one-based."""
import numpy as np
def scores(x,y):
 assert x.shape==(6,1024,6,16) and y.shape==(6,1024,16)
 assert np.isfinite(x).all() and np.isfinite(y).all()
 vals=[]
 for tau in (.44,.45,.46):
  k=(y<tau).sum(-1)
  if tau==.45:center=abs(k-8)
  w=np.sort(x,axis=-1)-tau
  vals.append(np.maximum(0,np.where(np.arange(16)<k[...,None,None],w,-w)).max(-1))
 return np.concatenate([vals[1],np.maximum.reduce(vals),center[...,None]],axis=-1)
def margins(x,y):
 q=np.sort(scores(x,y),axis=1)[:,997,:]
 return q,q.max(0)
def bounds(x,tau,L):
 a=x-tau
 return (a< -np.asarray(L)[...,None]).sum(-1),(a<=np.asarray(L)[...,None]).sum(-1)
def paired_mae(x,y):
 from scipy.stats import t
 assert x.shape[0]==6 and x.shape[2:]==(6,16) and y.shape==x.shape[:2]+(16,)
 err=abs((x<.45).sum(-1)-(y<.45).sum(-1)[...,None])
 v=(err[...,5]-err[...,4]).mean(0);m=v.mean();se=v.std(ddof=1)/np.sqrt(len(v))
 return m,se,m+t.ppf([.025,.975],len(v)-1)*se
if __name__=='__main__':
 from scipy.stats import binom
 import json
 spec=json.load(open('SC_D1.json'))
 p=binom.sf(997,1024,.95)
 assert abs(1-13*p-spec['calibration']['confidence_family'])<1.e-14
 rng=np.random.default_rng(400);grid=np.array([.3,.44,.45,.46,.6])
 x=rng.choice(grid,(6,1024,6,16));y=rng.choice(grid,(6,1024,16))
 y[:,0]=.3;y[:,1]=.6;x[:,0:2]=.45
 s=scores(x,y);q,L=margins(x,y)
 assert q.shape==(6,13)
 for ii in [0,6]:
  for l in [L[ii:ii+6],np.zeros(6),np.full(6,.46-.45)]:
   inc=True
   for tau in ([.45] if ii==0 else [.44,.45,.46]):
    k=(y<tau).sum(-1)[...,None];lo,hi=bounds(x,tau,l)
    inc=inc&((lo<=k)&(k<=hi))
   assert np.array_equal(inc,s[...,ii:ii+6]<=l)
 print('Boundary and joint inversion checks passed',p,1-13*p,1-16*p)
