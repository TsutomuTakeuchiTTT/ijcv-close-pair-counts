"""Two secondary coherence levels. Same fields, estimators, thresholds, and random draws."""
import run as core
from run import base,sys,json,time,sha,np,mp,plan_hash,T,phase
add=base/'addendum.json'
add_hash=sha(add)
seq=json.loads(add.read_text())['rho']
out=base/'fine'
def setup(fast):
 core.prep(fast)
 j=json.loads(add.read_text())
 assert j['main_plan']==plan_hash and j['fine_script']==sha(base/'fine.py')
 core.seq=[1.]+seq
def compute(task):
 # The only difference from run.task is that the two additional widths are indexed as 1 and 2 here.
 t,l=task
 args,info,cat=core.sv.inputs(phase,t,*core.spec['laws'][l])
 ws=core.widths(t)
 assert np.array_equal(args[0][:,5],ws[0])
 with np.load(core.path/f'{t:04d}.npz') as z:
  assert z['plan']==plan_hash and z['trial']==t
  assert core.digest(args[-1])==z['noise_hash'][l] and core.digest(args[0][:,2:4])==z['offset_hash'][l]
  assert core.digest(np.column_stack(cat[0:2]))==z['catalog_hash'][l]
  assert np.array_equal(info['delta'],z['truth'][l]) and np.array_equal(cat[2],z['true_pairs'][l])
  assert core.digest(core.sv.render(args,core.w,core.E)[:,1])==z['pixel_hash'][l,0]
 data=[]
 for eta in ws[1:]:
  args[0][:,5]=eta
  px=np.ascontiguousarray(core.sv.render(args,core.w,core.E)[:,1]).reshape(16,169)
  raw,pars,sd,bd,tm,det=core.ct.fit_family(px,core.cfg,'hybrid',core.w,core.E)
  assert det['image_sha256']==core.digest(px) and det['initial_state_unchanged']
  assert sd[2]==bd[1]==bd[0] and bd[3]==24
  known=np.stack([core.h.fit(px[j:j+1],w=core.w,E=core.E,radius=3.,nmax=8,starts=4,steps=36,
                        fixed_eta=float(eta[j]))[0][0] for j in range(16)])
  assert np.array_equal(known[:,5],eta)
  z=np.concatenate([raw.transpose(1,0,2),known[None]],axis=0)
  assert all(np.isfinite(x).all() for x in (z,sd,bd,pars))
  data.append(dict(delta=z[:,:,0],eta=z[:,:,5],branch=z[:,:,1].astype('i1'),neighbors=z[:,:,2].astype('i1'),
                 shared=sd,budget=bd,pixel_hash=core.digest(px),true_eta=eta))
 return t,l,{k:np.stack([a[k] for a in data]) for k in data[0]}
def run(workers,fast=True):
 setup(fast);t0=time.monotonic();out.mkdir(exist_ok=True)
 tasks=[];cached=0
 for t in range(T):
  fn=out/f'{t:04d}.npz'
  if fn.exists():
   with np.load(fn) as z:
    assert z['addendum']==add_hash and z['trial']==t and z['plan']==plan_hash and z['delta'].shape==(6,2,4,16)
    for name in z.files:assert z[name].size>0
   cached+=1
  else:tasks.extend((t,l) for l in range(6))
 print('A supplementary levels',seq,'locked',add_hash,'cached',cached,'workers',workers,flush=True)
 n=cached;temp={}
 with mp.get_context('fork').Pool(workers) as pool:
  for i,(t,l,data) in enumerate(pool.imap_unordered(compute,tasks),1):
   parts=temp.setdefault(t,{});parts[l]=data
   if len(parts)==6:
    vals={k:np.stack([parts[j][k] for j in range(6)]) for k in parts[0]}
    assert np.unique(vals['pixel_hash']).size==12
    fn=out/f'{t:04d}.npz';tmp=fn.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,trial=t,phase=phase,plan=plan_hash,addendum=add_hash,**vals)
    tmp.replace(fn);del temp[t];n+=1
    if n<=4 or n%8==0:print('trial files',n,'of',T,'rendered fields',2*i,'seconds',round(time.monotonic()-t0,2),flush=True)
 assert n==T and not temp
 print('ALL COMPLETE',round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 2,'--fast' in sys.argv)
