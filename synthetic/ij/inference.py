"""Frozen neural estimators. Takes 16 x 169 pixel fields in original units."""
import numpy as np
from scipy.special import expit
from sets import forward
def loadmodel(path):
 with np.load(path) as m:
  if 'mode' in m:
   mode=str(m['mode'])
   P=[m[f'w{i}'].astype(float) for i in range(6 if mode=='mlp' else 8)]
  else:
   mode='mlp';P=[m[f'{k}_{i}'].astype(float) for i in range(3) for k in ('coef','intercept')]
  return mode,P,float(m['mean']),float(m['scale'])
def predict(model,x):
 mode,P,mu,sd=model
 x=np.asarray(x,dtype=float)
 assert x.shape[1:]==(16,169) and np.isfinite(x).all()
 a=((x-mu)/sd).reshape(-1,13,13);p=np.zeros(x.shape[:2])
 for k in range(8):
  v=np.rot90(a if k<4 else a[:,:,::-1],k%4,(1,2)).copy().reshape(-1,169)
  if mode=='mlp':
   for i in range(0,4,2):v=np.maximum(0,v@P[i]+P[i+1])
   p+=expit(v@P[4]+P[5]).reshape(-1,16)/8
  else:p+=forward(P,v,mode=='sets')/8
 return np.clip(p,1e-12,1-1e-12)
def count(p):return np.floor(p.sum(-1)+.5).astype(int)
