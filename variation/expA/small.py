"""One exploratory stress point at a scale of approximately 0.3 percent.
Execute after the main four levels, using exactly the fine-grid procedure.
"""
import fine,run as core
from run import base,np,json,sys,time,mp,T,phase,sha
extra=base/'small_plan.json'
metadata=json.loads(extra.read_text())
level=metadata['rho']
path=base/'small'
def init(fast):
 fine.setup(fast)
 assert metadata['main_plan']==core.plan_hash and metadata['fine_plan']==fine.add_hash and metadata['script']==sha(base/'small.py')
 core.seq=[1.0,level]
def run(n,fast):
 init(fast);t0=time.monotonic();path.mkdir(exist_ok=True)
 start=0;todo=[]
 for t in range(T):
  f=path/f'{t:04d}.npz'
  if f.exists():
   with np.load(f) as z:
    assert z['trial']==t and z['phase']==phase and z['small']==sha(extra) and z['delta'].shape==(6,1,4,16)
    for k in z.files:assert z[k].size>0
   start+=1
  else:todo.extend((t,l) for l in range(6))
 print('exploratory',level,'plan',sha(extra),'cached',start,flush=True)
 temp={};done=start
 with mp.get_context('fork').Pool(n) as pool:
  for j,(t,l,data) in enumerate(pool.imap_unordered(fine.compute,todo),1):
   parts=temp.setdefault(t,{});parts[l]=data
   if len(parts)==6:
    vals={k:np.stack([parts[g][k] for g in range(6)]) for k in parts[0]}
    assert len(np.unique(vals['pixel_hash']))==6
    fn=path/f'{t:04d}.npz';tmp=fn.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,trial=t,phase=phase,plan=core.plan_hash,small=sha(extra),**vals)
    tmp.replace(fn);done+=1;del temp[t]
    if done%16==0:print('trials',done,'of',T,'seconds',round(time.monotonic()-t0,2),flush=True)
 assert done==T and not temp
 print('ALL COMPLETE',round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 2,'--fast' in sys.argv)
