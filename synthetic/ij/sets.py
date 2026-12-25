"""Permutation-equivariant network on fields. Axis order is field, stamp, pixel."""
import numpy as np
from scipy.special import expit
def init(seed,dtype=np.float32):
 rng=np.random.RandomState(seed);P=[]
 for a,b in [(169,32),(32,16),(32,16),(16,1)]:
  t=np.sqrt(6/(a+b))
  P.extend([rng.uniform(-t,t,size=s).astype(dtype) for s in [(a,b),(b,)]])
 return P
def forward(P,x,shared,y=None):
 a,b,c,d,e,f,g,h=P
 X=x.reshape(-1,169)
 u=np.maximum(0,X@a+b)
 v=np.maximum(0,u@c+d)
 pool=v.reshape(-1,16,16).mean(1) if shared else np.zeros((len(v)//16,16),dtype=v.dtype)
 z=np.concatenate((v,pool.repeat(16,axis=0)),axis=1)
 w=np.maximum(0,z@e+f)
 p=expit(w@g+h)
 if y is None:return p.reshape(-1,16)
 r=(p-y.reshape(-1,1))/len(p)
 dw=(r@g.T)*(w>0);dz=dw@e.T
 dv=dz[:,:16].copy()
 if shared:dv+=dz[:,16:].reshape(-1,16,16).mean(1).repeat(16,axis=0)
 dv*=v>0;du=(dv@c.T)*(u>0)
 return [X.T@du,du.sum(0),u.T@dv,dv.sum(0),z.T@dw,dw.sum(0),w.T@r,r.sum(0)]
def gradcheck():
 rng=np.random.default_rng(88);x=rng.normal(size=(3,16,169));y=rng.integers(2,size=(3,16))
 for shared in (False,True):
  P=init(36036,float);grad=forward(P,x,shared,y)
  def loss():
   p=forward(P,x,shared);return -np.mean(np.log(np.where(y,p,1-p)))
  for a,g in zip(P,grad):
   r=rng.normal(size=a.shape);r/=np.linalg.norm(r)
   v=a.copy();a[:]=v+1e-6*r;hi=loss();a[:]=v-1e-6*r;lo=loss();a[:]=v
   np.testing.assert_allclose((hi-lo)/2e-6,(r*g).sum(),atol=1.e-8)
 print('16 directional derivative tests passed')
if __name__=='__main__':gradcheck()
