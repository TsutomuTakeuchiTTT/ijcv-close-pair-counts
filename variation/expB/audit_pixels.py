"""Pixel replay. Ancillary diagnostic of far-field moments using latent simulated light.
This does not alter or select predictions. Use from project root with compiled renderer.
"""
import time
import hashlib, json, sys
from pathlib import Path
import numpy as np
from runtime_ijcv import sv, spec
import background33 as bg
base=Path(__file__).resolve().parent
root=base.parent
plan=json.loads((base/'plan.json').read_text())
from analyze import laws
from analyze import stats, write
from scipy.linalg import cho_factor,cho_solve
def audit(wait=False):
 amp=576.386441052055*np.sqrt(2*1024)/1.3
 info=[]
 for tag in ('random','selected'):
  with np.load(base/(tag+'.npz')) as f:
   mean=f['pooled_mean'][0,0]*amp
   cov=np.eye(169)+amp**2*f['pooled_cov'][0,0]
  c=cho_factor(cov)
  P=cho_solve(c,np.eye(169))
  ld=2*np.log(np.diag(c[0])).sum()
  m=bg.metric(base/(tag+'.npz'),.5,1024,law='far_R3')
  assert np.max(abs(m['precision']-P))<1e-7 and abs(m['logdet']-ld)<1.e-6
  info.append((mean,P,ld))
 prev=set()
 for f in sorted((root/'bank').glob('210[123]/*.npz')):
  with np.load(f) as z:prev.update(z['pixel_hash'])
 print('prior hashes',len(prev),flush=True)
 if prev:assert len(prev)==15360
 seen=set();rows=[];maxdiff=0.
 for i in range(plan['trials']):
  path=base/f'fields/{i:04d}.npz'
  if wait:
   while not path.exists():time.sleep(3)
  with np.load(path) as z:
   memo={}
   for l,(di,mu,v) in enumerate(spec['laws']):
    if (di,mu) not in memo:memo[di,mu]=sv.geometry(plan['phase'],i,di,mu)
    a,b,_=sv.inputs(plan['phase'],i,di,mu,bool(v),memo[di,mu])
    p,_,o,w,noise=a
    x=sv.render(a,*spec['settings'])
    y=np.ascontiguousarray(x[:,1]).reshape(16,169)
    h=hashlib.sha256(y.tobytes()).hexdigest()
    assert h==z['pixel_hash'][l] and h not in seen and h not in prev
    seen.add(h)
    assert p[0,5]==z['true_eta'][l] and (p[:,5]==p[0,5]).all()
    assert np.array_equal(b['delta'],z['truth'][l]) and np.array_equal(b['branch'],z['true_branch'][l])
    no,n,fo,f,nc=bg.split_neighbors(p,o,w,3.)
    far=bg.render(p,fo,f,.5)
    near=bg.render(p,no,n,.5)
    maxdiff=max(maxdiff,abs((near+far)*amp+x[:,0]-y).max())
    assert maxdiff<1.e-8
    row=dict(trial=i,law=laws[l],pixel_hash=h,far_total=far.sum(-1).mean(),far_center=far[:,84].mean(),near_count=nc.mean())
    for tag,(m,P,ld) in zip(['R','S'],info):
     r=far*amp-m
     row['score_'+tag]=(np.mean(np.sum((r@P)*r,axis=1))+np.trace(P)+ld)/169
    row['diff']=row['score_S']-row['score_R']
    rows.append(row)
  if (i+1)%32==0:print(i+1,len(seen),'verified',flush=True)
 assert len(seen)==plan['trials']*6
 print('full reconstruction max abs error',float(maxdiff))
 write('far_scores',rows)
 a={k:np.array([r[k] for r in rows]).reshape(-1,6) for k in ['far_total','far_center','near_count','score_R','score_S','diff']}
 out=[]
 for g,sl in [('all',slice(None))]+[(law,slice(j,j+1)) for j,law in enumerate(laws)]:
  mean,se,lo,hi=stats(a['diff'][:,sl])
  out.append(dict(group=g,**{k:float(v[:,sl].mean()) for k,v in a.items()},se=se,lo=lo,hi=hi))
 write('far_summary',out)
 print(out[0])
if __name__=='__main__':audit('--wait' in sys.argv)
