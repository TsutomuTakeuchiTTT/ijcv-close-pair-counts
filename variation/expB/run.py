"""SC-D1 matched calls, identical input for both backgrounds. From SC-D1 root."""
from pathlib import Path
import sys
import hashlib, json, time, multiprocessing as mp
import numpy as np
from runtime_ijcv import sv, ct, spec, cfg, sha
base=Path(__file__).resolve().parent
plan=json.load(open(base/'plan.json'))
ph=plan['phase'];nt=plan['trials']
folder=base/'fields'
mod=ct.hybrid33
M=[]
def prepare(fast):
 assert ph==2201 and nt==256 and spec['seed']==plan['seed']
 assert sha(base.parent/'SC_D1.json')==plan['dependencies']['SC_D1.json']
 mod.DEFAULT_MODEL=base/'selected.npz'
 M.clear()
 if fast:mod.ROOT=base
 for name in ['random','selected']:
  M.append(mod.model(*spec['settings'],cfg['radius'],base/(name+'.npz')))
 assert M[0].sha256!=M[1].sha256 and not np.array_equal(M[0].mean,M[1].mean)
 control=mod.model(*spec['settings'],cfg['radius'])
 assert np.array_equal(control.mean,M[1].mean) and np.array_equal(control.precision,M[1].precision)
def switch(w=.5,E=1024,radius=3.,model_path=None):
 assert w==.5 and E==1024 and radius==3. and model_path is None
 return M[slot]
def compute(key):
 global slot
 trial,l=key
 a,info,_=sv.inputs(ph,trial,*spec['laws'][l])
 px=np.ascontiguousarray(sv.render(a,*spec['settings'])[:,1]).reshape(16,169)
 h=hashlib.sha256(px.tobytes()).hexdigest()
 assert np.isfinite(px).all()
 data=[]
 mod.model=switch
 for slot in [0,1]:
  raw,pars,sd,bd,tm,det=ct.fit_family(px,cfg,'hybrid',*spec['settings'])
  assert det['image_sha256']==h and det['initial_state_unchanged']
  assert sd[2]==bd[1]==bd[0] and bd[3]==24
  assert all(np.isfinite(v).all() for v in (raw,pars,sd,bd))
  data.append(dict(delta=raw[:,:,0].T.copy(),eta=raw[:,:,5].T.copy(),branch=raw[:,:,1].T.astype('i1'),neighbors=raw[:,:,2].T.astype('i1'),shared=sd,budget=bd))
 val={k:np.stack([d[k] for d in data]) for k in data[0]}
 val.update(trial=trial,law=l,truth=info['delta'],true_branch=info['branch'].astype('i1'),true_eta=a[0][0,5],pixel_hash=h)
 return val
def save(t,rows):
 assert len(rows)==6
 path=folder/f'{t:04d}.npz'
 out={k:np.stack([rows[j][k] for j in range(6)]) for k in rows[0]}
 assert np.array_equal(out['law'],np.arange(6)) and (out['trial']==t).all()
 with path.with_suffix('.partial').open('wb') as f:
  np.savez_compressed(f,phase=ph,plan=sha(base/'plan.json'),**out)
 path.with_suffix('.partial').replace(path)
def check(t):
 path=folder/f'{t:04d}.npz'
 if not path.exists():return False
 with np.load(path) as z:
  assert z['phase']==ph and z['plan']==sha(base/'plan.json') and (z['trial']==t).all()
  assert z['delta'].shape==(6,2,3,16) and np.isfinite(z['delta']).all()
 return True
if __name__=='__main__':
 prepare('--fast' in sys.argv)
 folder.mkdir(exist_ok=True)
 tasks=[(t,l) for t in range(nt) if not check(t) for l in range(6)]
 print('phase',ph,'trials',nt,'pending fields',len(tasks),'models',[v.sha256 for v in M],flush=True)
 start=time.monotonic();done=nt-len(tasks)//6;partial={}
 with mp.get_context('fork').Pool(int(sys.argv[1])) as pool:
  for j,a in enumerate(pool.imap_unordered(compute,tasks),1):
   t=a['trial'];l=a['law']
   partial.setdefault(t,{})[l]=a
   if len(partial[t])==6:
    save(t,partial.pop(t));done+=1
    if done<=4 or done%4==0:print('complete',done,'of',nt,'fields',j,'seconds',round(time.monotonic()-start,2),flush=True)
 assert not partial and done==nt and all(check(t) for t in range(nt))
 print('ALL COMPLETE',round(time.monotonic()-start,2))
