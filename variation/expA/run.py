"""PSF coherence experiment. The public launcher supplies the shared native modules.
Fitters and scripts do not use any evaluation truth except the clearly marked
known-width diagnostic. The primary methods finish before that diagnostic.
"""
from pathlib import Path
import os,sys,time,json,hashlib,math,multiprocessing as mp
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from scipy.special import ndtr
base=Path(__file__).resolve().parent
root=base.parent
from runtime_ijcv import sv, ct, spec, code
h=ct.hybrid33
cfg=spec['fit_config'];w,E=spec['settings']
plan=json.loads((base/'plan.json').read_text())
phase=plan['id'];T=plan['trials'];seq=plan['rho'];path=base/'fields'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan_hash=sha(base/'plan.json')
def check():
 assert spec['seed']==sv.SEED==plan['seed'] and phase==2202 and (w,E)==(.5,1024)
 assert cfg['hybrid_steps']==36 and cfg['hybrid_starts']==4 and cfg['shared_refit_steps']==24
 assert spec['laws']==[list(a) for a in sv.POPS] and len(spec['laws'])==6
 assert sha(root/'SC_D1.json')==plan['hashes']['SC_D1.json']
 assert sha(base/'IJCV_2101_margins.json')==plan['hashes']['expA/IJCV_2101_margins.json']
def prep(fast=False):
 check()
 if fast:h.ROOT=base
 h.DEFAULT_MODEL=base/'selected.npz'
 h.model(w,E,cfg['radius'])
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def widths(t):
 z=np.random.default_rng([spec['seed']+10,phase,t]).standard_normal(2)[0]
 zi=np.random.default_rng([spec['seed']+plan['innovation_key'],phase,t]).standard_normal(16)
 v=np.array([math.sqrt(r)*z+math.sqrt(1.-r)*zi for r in seq])
 return .05*(2.*ndtr(v)-1.)
def task(key):
 t,l=key
 args,info,cat=sv.inputs(phase,t,*spec['laws'][l])
 all_eta=widths(t)
 assert np.array_equal(args[0][:,5],all_eta[0])
 out=[]
 for a,eta in enumerate(all_eta):
  args[0][:,5]=eta
  px=np.ascontiguousarray(sv.render(args,w,E)[:,1]).reshape(16,169)
  hh=digest(px)
  raw,pars,sd,bd,tm,det=ct.fit_family(px,cfg,'hybrid',w,E)
  assert det['image_sha256']==hh and det['initial_state_unchanged']
  assert sd[2]==bd[1]==bd[0] and bd[3]==24
  # Independent cold fit per stamp. No catalog information or branch labels.
  known=np.stack([h.fit(px[j:j+1],w=w,E=E,radius=cfg['radius'],nmax=cfg['nmax'],
                   starts=cfg['hybrid_starts'],steps=cfg['hybrid_steps'],fixed_eta=float(eta[j]))[0][0] for j in range(16)])
  assert np.array_equal(known[:,5],eta)
  z=np.concatenate([raw.transpose(1,0,2),known[None]],axis=0)
  assert all(np.isfinite(x).all() for x in (z,sd,bd,pars))
  out.append(dict(delta=z[:,:,0],eta=z[:,:,5],branch=z[:,:,1].astype('i1'),neighbors=z[:,:,2].astype('i1'),
            shared=sd,budget=bd,pixel_hash=hh))
 data={k:np.stack([r[k] for r in out]) for k in out[0]}
 data.update(truth=info['delta'],true_branch=info['branch'].astype('i1'),true_eta=all_eta,
     noise_hash=digest(args[-1]),offset_hash=digest(args[0][:,2:4]),catalog_hash=digest(np.column_stack(cat[0:2])),
     true_pairs=cat[2])
 return t,l,data
def pack(t,parts):
 vals={k:np.stack([parts[l][k] for l in range(6)]) for k in parts[0]}
 assert (vals['true_eta'][0]==vals['true_eta']).all()
 assert (vals['noise_hash'][0]==vals['noise_hash']).all()
 assert len(np.unique(vals['pixel_hash']))==24
 fn=path/f'{t:04d}.npz';tmp=fn.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,trial=t,plan=plan_hash,phase=phase,**vals)
 tmp.replace(fn)
def run(workers,fast=False):
 prep(fast);t0=time.monotonic()
 path.mkdir(exist_ok=True)
 tasks=[];cache=0
 for t in range(T):
  fn=path/f'{t:04d}.npz'
  if fn.exists():
   with np.load(fn,allow_pickle=False) as z:
    assert z['plan']==plan_hash and z['trial']==t and z['phase']==phase and z['delta'].shape==(6,4,4,16)
    for name in z.files:assert z[name].size>0
   cache+=1
  else:tasks.extend((t,l) for l in range(6))
 print('Experiment A',phase,'plan',plan_hash,'trials',T,'cached',cache,'workers',workers,'batched',fast,flush=True)
 done=cache;temp={}
 with mp.get_context('fork').Pool(workers) as pool:
  for i,(t,l,data) in enumerate(pool.imap_unordered(task,tasks,chunksize=1),1):
   temp.setdefault(t,{})[l]=data
   if len(temp[t])==6:
    pack(t,temp.pop(t));done+=1
    if done<=4 or done%4==0:print('trial files',done,'of',T,'rendered fields',4*i,'seconds',round(time.monotonic()-t0,2),flush=True)
 assert done==T and not temp
 print('ALL COMPLETE',round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 2,'--fast' in sys.argv)
