"""Replay input pixels and verify against the fitted banks. Run from project root."""
from pathlib import Path
import sys
import hashlib, json, time, multiprocessing as mp
import numpy as np
from runtime_ijcv import sv, ct, spec, cfg, sha
from analyze import read,choose,laws,base,plan
def images(task):
 t,l=task
 args,info,_=sv.inputs(2201,t,*spec['laws'][l])
 im=np.ascontiguousarray(sv.render(args,*spec['settings'])[:,1]).reshape(16,13,13)
 return t,l,im,info['delta'],args[0][0,5],info['branch']
def run(a,audit=True):
 examples=choose(a)
 assert len(examples)==5
 fields=sorted(set((i,l) for _,i,l,_,_,_ in examples))
 jobs=[(i,l) for i in range(len(a['k'])) for l in range(6)] if audit else fields
 prev=set()
 if audit:
  from itertools import chain
  for f in sorted(Path('bank').glob('210[123]/*.npz')):
   with np.load(f) as z:prev.update(z['pixel_hash'])
  if prev:assert len(prev)==15360
 imbank={}
 with mp.get_context('fork').Pool(2) as pool:
  for i,l,im,y,e,b in pool.imap(images,jobs):
   assert np.array_equal(a['truth'][i,l],y) and e==a['true_eta'][i,l] and np.array_equal(a['true_branch'][i,l],b)
   h=hashlib.sha256(im.tobytes()).hexdigest()
   assert h==a['pixel_hash'][i,l] and h not in prev
   if (i,l) in fields:imbank[i,l]=im
 for name,i,l,q,fr,to in examples:
  print(name,i,laws[l],q+1,'pixel range',imbank[i,l].min(),imbank[i,l].max(),'counts',a['k'][i,l],a['pred'][i,l])
  if q>=0:print('truth, before, after',a['truth'][i,l,q],a['delta'][i,l,[fr,to],q])
 np.savez_compressed(base/'input_examples.npz',**{f't{i}_l{l}':imbank[i,l] for i,l in fields})
 print('Verified pixels, truth, eta, branches:',len(jobs),'prior hashes compared',len(prev))
if __name__=='__main__':
 test='--preview' in sys.argv
 run(read(8 if test else None),not test)
