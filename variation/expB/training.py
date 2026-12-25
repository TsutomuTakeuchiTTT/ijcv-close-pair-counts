"""Construct two far-only banks using identical accepted training fields. Run from root."""
import sys
from pathlib import Path
import hashlib, json, time, multiprocessing as mp
import numpy as np
from runtime_ijcv import sv, ct, spec, cfg, sha
import background33 as bg
import background32 as b32
base=Path(__file__).resolve().parent
def job(key):
 t,di,mu=key
 g=sv.geometry(401,t,di,mu)
 ans=[]
 for v in range(1+int(mu>0)):
  (par,mark,of,ns,noise),info,cat=sv.inputs(401,t,di,mu,bool(v),g)
  ro,rn=b32.random_background(401,t,di,mu,g,cat,par)
  both=[]
  for off,src in ((of,ns),(ro,rn)):
   no,n,fo,f,counts=bg.split_neighbors(par,off,src,3.)
   assert np.array_equal(np.diff(no)+np.diff(fo),np.diff(off))
   full=bg.render(par,off,src,.5)
   near=bg.render(par,no,n,.5)
   far=bg.render(par,fo,f,.5)
   assert np.max(abs(full-near-far))<2e-12
   both.append((far.astype(np.float32),counts,np.diff(fo),near.astype(np.float32)))
  ans.append((spec['laws'].index([di,mu,v]),both))
 return t,ans
def make(workers):
 start=time.monotonic()
 data=np.empty((2,6,512,16,169),'f')
 near_mean=np.empty((2,6,512,169),dtype=float)
 ct0=np.zeros((2,6,512,16,2),int)
 done=np.zeros((6,512),bool)
 with mp.get_context('fork').Pool(workers) as pool:
  for i,(t,results) in enumerate(pool.imap_unordered(job,[(t,d,m) for t in range(512) for d in [0,1] for m in [0,4]],chunksize=2),1):
   for l,both in results:
    assert not done[l,t]
    for b,(f,n,z,near) in enumerate(both):
     near_mean[b,l,t]=near.mean(0,dtype=float)
     data[b,l,t]=f;ct0[b,l,t,:,0]=n;ct0[b,l,t,:,1]=z
    done[l,t]=True
   if i%128==0: print(i,round(time.monotonic()-start,3),flush=True)
 assert done.all()
 from analyze import laws, write
 rows=[]
 profiles=[]
 for b,tag in enumerate(('selected','random')):
  n=near_mean[b].mean(1)
  f=data[b].mean((1,2),dtype=float)
  for key,mn,mf in [('all',n.mean(0),f.mean(0))]+list(zip(laws,n,f)):
   rows.append(dict(background=tag,law=key,near_center=mn[84],far_center=mf[84],full_center=mn[84]+mf[84],near_sum=mn.sum(),far_sum=mf.sum(),full_sum=mn.sum()+mf.sum()))
  profiles.append(n.mean(0))
 write('partition',rows)
 write('near_profile',[dict(pixel=i,selected=profiles[0][i],random=profiles[1][i]) for i in range(169)])
 logs={}
 for b,tag in enumerate(('selected','random')):
  s=np.zeros((6,169));xx=np.zeros((6,169,169))
  for t in range(0,512,32):
   x=data[b,:,t:t+32].reshape(6,-1,169).astype('d')
   s+=x.sum(-2)
   xx+=np.einsum('...ni,...nj->...ij',x,x,optimize=True)
  mean=s/8192
  raw=xx/8192
  cov=raw-mean[...,None]*mean[...,None,:]
  pm=mean.mean(0)
  pc=raw.mean(0)-np.outer(pm,pm)
  fm=data[b].mean(2,dtype='d')
  if b==0 and ct.hybrid33.DEFAULT_MODEL.is_file():
   with np.load(ct.hybrid33.DEFAULT_MODEL) as a:
    for var,A,B in [('mean',mean,a['mean'][:,0,1]),('cov',cov,a['cov'][:,0,1]),('pooled_mean',pm,a['pooled_mean'][0,1]),('pooled_cov',pc,a['pooled_cov'][0,1]),('field_mean',fm,a['field_mean'][:,:,0,1]),('near_counts',ct0[b,...,0],a['near_counts'][:,:,0])]:
     print(var,'max diff',abs(A-B).max(),flush=True)
     logs[var+'_abs_max']=float(abs(A-B).max())
     assert np.allclose(A,B,rtol=1.e-10,atol=1.e-13)
    # Keep the independently computed moments in both arms.
  logs[tag+'_pixel_sha256']=hashlib.sha256(data[b].tobytes()).hexdigest()
  logs[tag+'_total']=float(pm.sum())
  logs[tag+'_central']=float(pm[84])
  logs[tag+'_central_variance']=float(pc[84,84])
  logs[tag+'_mean_near_count']=float(ct0[b,...,0].mean())
  logs[tag+'_mean_far_count']=float(ct0[b,...,1].mean())
  bg.atomic_npz(base/(tag+'.npz'),widths=np.array([.5]),laws=np.array(['far_R3']),pooled_mean=pm[None,None],pooled_cov=pc[None,None])
  bg.atomic_npz(base/(tag+'_aux.npz'),mean=mean,cov=cov,field_mean=fm,source_counts=ct0[b])
 print(logs)
 (base/'training.json').write_text(json.dumps(logs,indent=2)+'\n')
if __name__=='__main__':make(int(sys.argv[1]) if len(sys.argv)>1 else 8)
