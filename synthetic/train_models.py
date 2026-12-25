"""C4 training loop with local data paths and evaluation of the original epoch-40 checkpoint."""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from pathlib import Path
from ij.sets import forward, init
from scipy.special import expit
import time,csv
old=Path(__file__).resolve().parent/'ij'
root=old.parent/'artifacts'/'training'
root.mkdir(parents=True,exist_ok=True)
def d4(x,k):
 a=x.reshape(-1,13,13)
 return np.rot90(a if k<4 else a[:,:,::-1],k%4,(1,2)).copy().reshape(-1,169)
def load():
 data=[]
 for f in sorted(root.glob('phase801*.npz')):
  with np.load(f) as a:
   assert np.array_equal(a['trial_ids'],np.arange(512)) and np.array_equal(a['labels'],a['delta']<.45)
   data.append((a['images'],a['labels']))
 v=np.load(old/'validation_trial_ids36.npy')
 assert len(data)==6 and np.array_equal(v,np.sort(np.random.default_rng(36036).choice(512,103,replace=False)))
 mask=np.isin(np.arange(512),v)
 return [np.concatenate([a[j][m] for a in data]) for m in (~mask,mask) for j in (0,1)]
def train(mode,seed):
 start=time.time()
 X,Y,V,W=load();mu=X.mean(dtype=float);sig=X.std(dtype=float)
 rng=np.random.default_rng(seed);rng.choice(512,103,replace=False)
 x=X.reshape(-1,169);y=Y.ravel()
 def norm(u):return ((u.astype(float)-mu)/sig).astype('f')
 M=mode=='mlp'
 if M:
  from sklearn.neural_network import MLPClassifier
  clf=MLPClassifier(hidden_layer_sizes=(32,16),activation='relu',solver='adam',alpha=.001,batch_size=256,learning_rate_init=.0003,max_iter=1,shuffle=True,random_state=seed,tol=0)
 else:
  P=init(seed);sh=mode=='sets'
  from sklearn.neural_network._stochastic_optimizers import AdamOptimizer
  opt=AdamOptimizer(P,learning_rate_init=.0003)
  order=np.random.default_rng(seed+100)
 best=1e9;fn=str(root/(mode+str(seed)))
 val=[norm(d4(V,k)) for k in range(8)]
 with open(fn+'.csv','w') as file:
  wr=csv.writer(file);wr.writerow(['epoch','loss','soft_mae','mae'])
  for ep in range(1,161):
   choices=rng.integers(0,8,size=len(x));u=np.empty_like(x)
   for k in range(8):
    sel=choices==k;u[sel]=d4(x[sel],k)
   u=norm(u)
   if M:
    if ep==1:clf.partial_fit(u,y,classes=np.array([0,1],dtype=np.uint8))
    else:clf.partial_fit(u,y)
    P=[v for pair in zip(clf.coefs_,clf.intercepts_) for v in pair]
   else:
    perm=order.permutation(len(Y))
    for st in range(0,len(Y),16):
     idx=perm[st:st+16];G=forward(P,u.reshape(-1,16,169)[idx],sh,Y[idx].astype('f'))
     for w,g in zip(P[::2],G[::2]):g+=.001/(16*len(idx))*w
     opt.update_params(P,G)
   pred=np.zeros(W.shape)
   for v in val:pred+=(clf.predict_proba(v)[:,1].reshape(W.shape) if M else forward(P,v,sh))/8
   p=np.clip(pred,1e-12,1-1e-12);loss=-np.mean(W*np.log(p)+(1-W)*np.log1p(-p))
   soft=p.sum(1);truth=W.sum(1)
   wr.writerow([ep,loss,abs(soft-truth).mean(),abs(np.floor(soft+.5)-truth).mean()]);file.flush()
   if ep==40 and M and seed==36036:
    m=dict(np.load(old/'model36.npz'));diff=max(abs(a-m[('coef_' if i%2==0 else 'intercept_')+str(i//2)]).max() for i,a in enumerate(P))
    print('Replay',loss,diff,flush=True);print('Epoch 40 maximum weight drift:',diff)
   if loss<best:
    best=loss;be=ep
    np.savez(fn+'.npz',mode=mode,seed=seed,mean=mu,scale=sig,epoch=ep,loss=loss,**{f'w{i}':v for i,v in enumerate(P)})
   if ep%20==0 or ep==1:print(ep,loss,be,time.time()-start,flush=True)
   if ep-be>=15:break
 print('done',ep,be,best,time.time()-start)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('mode',choices=['mlp','sets','zero'])
 p.add_argument('seed',type=int,choices=[36036,36037,36038])
 args=p.parse_args()
 train(args.mode,args.seed)
