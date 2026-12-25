"""Fresh whole-field Pilot34 experiment with controlled refinement budgets.

All six predictors see the same pixels. The matched-refinement predictor is
an image-only composite: its schedule comes from the shared solver. Every
scheduled field is retained, including unsuccessful bounded optimization.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib, json, sys, time
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'reference33'))
sys.path.insert(0,str(ROOT/'reference33/reference32'))
from gls32 import render
from survey31 import geometry, inputs, SEED, DENS, BLOCKS
import gls33, hybrid33
from controls34 import predict_all, CHANNELS, STATUS, BUDGET_COLUMNS, SHARED_COLUMNS

ST=ROOT/'study'; BANK=ROOT/'bank34'
POPS=[(di,mu,v) for di in range(2) for mu in (0,4) for v in range(1 if mu==0 else 2)]
SETTINGS=(.5,1024); CHUNK=8

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def design(): return json.loads((ROOT/'design34.json').read_text())

def verify_frozen():
    d=design()
    for name,h in d['frozen_sha256'].items():
        assert digest(ROOT/name)==h,('Changed frozen input',name)
    assert d['channels']==list(CHANNELS) and d['chunk']==CHUNK
    assert tuple(d['setting'])==SETTINGS and d['training_phase']==401
    assert set(map(int,d['phases']))=={701,702,703}
    lock=json.loads((ST/'design_lock34.json').read_text())
    assert lock['sha256']==digest(ROOT/'design34.json')
    return d

def path(di,mu,phase,start): return BANK/f'field34_{phase}_{di}_{mu}_{start:05d}.npz'

def task(key):
    di,mu,phase,start,count=key; dest=path(di,mu,phase,start)
    d=design(); cfg=d['fit_config']; dh=digest(ROOT/'design34.json')
    if dest.exists():
        with np.load(dest,allow_pickle=False) as a:
            assert np.array_equal(a['trial_ids'],np.arange(start,start+count))
            assert np.isfinite(a['fit']).all() and list(a['channels'])==list(CHANNELS)
            assert str(a['design_sha256'])==dh
            assert (int(a['phase']),int(a['density_index']),int(a['mu']))==(phase,di,mu)
        return key,'cached',0.
    begun=time.time(); nv=1 if mu==0 else 2
    raw=np.empty((count,nv,16,6,6)); pars=np.empty((count,nv,16,6,32))
    shared=np.empty((count,nv,2,8)); budget=np.empty((count,nv,2,len(BUDGET_COLUMNS)))
    seconds=np.empty((count,nv,6));delta=np.empty((count,16))
    branch=np.empty((count,nv,16),dtype='i1');third=np.empty((count,nv,16))
    near_count=np.empty((count,nv,16,2),dtype='i2');meta=np.empty((count,3),dtype='i4')
    true_eta=np.empty(count);details=[]
    for i in range(count):
        trial=start+i;g=geometry(phase,trial,di,mu);trial_details=[]
        for v in range(nv):
            args,info,_=inputs(phase,trial,di,mu,v==1,g)
            images=render(args,*SETTINGS)[:,1]
            rr,pp,ss,bb,tt,dd=predict_all(images,cfg,*SETTINGS)
            raw[i,v],pars[i,v],shared[i,v],budget[i,v],seconds[i,v]=rr,pp,ss,bb,tt
            trial_details.append(dd)
            delta[i]=info['delta'];branch[i,v]=info['branch'];third[i,v]=info['third']
            meta[i]=info['meta'];true_eta[i]=args[0][0,5]
            assert np.all(args[0][:,5]==true_eta[i])
            for slot in range(16):
                xy=args[3][args[2][slot]:args[2][slot+1],:2]+args[0][slot,2:4]
                r2=np.einsum('ij,ij->i',xy,xy)
                near_count[i,v,slot]=[np.count_nonzero(r2<r*r) for r in (3.,4.)]
        details.append(trial_details)
    fit=raw[...,[0,1,3]]
    assert all(np.isfinite(x).all() for x in [fit,pars,shared,budget,seconds])
    temporary=dest.with_suffix('.new')
    with temporary.open('wb') as f:
        np.savez_compressed(f,fit=fit,raw_outputs=raw,parameters=pars,shared_diagnostics=shared,
            budget_diagnostics=budget,seconds=seconds,delta=delta,branch=branch,third=third,
            near_counts=near_count,meta=meta,true_eta=true_eta,trial_ids=np.arange(start,start+count),
            phase=phase,density_index=di,mu=mu,channels=list(CHANNELS),
            shared_status_names=list(STATUS),shared_columns=list(SHARED_COLUMNS),
            budget_columns=list(BUDGET_COLUMNS),fit_details_json=json.dumps(details,allow_nan=False),
            design_sha256=dh)
    temporary.replace(dest)
    return key,'done',time.time()-begun

def load(di,mu,phase):
    n=int(design()['phases'][str(phase)]);data={}
    for start in range(0,n,CHUNK):
        with np.load(path(di,mu,phase,start),allow_pickle=False) as a:
            for k in ['fit','raw_outputs','parameters','shared_diagnostics','budget_diagnostics','seconds',
                      'delta','branch','third','near_counts','meta','true_eta','trial_ids']:
                data.setdefault(k,[]).append(a[k])
    r={k:np.concatenate(v,axis=0) for k,v in data.items()}
    assert np.array_equal(r['trial_ids'],np.arange(n))
    return r

def warm_models(config):
    gls33.model(*SETTINGS);hybrid33.model(*SETTINGS,radius=config['radius'])

def main():
    import argparse,multiprocessing as mp
    p=argparse.ArgumentParser();p.add_argument('--phase',type=int,nargs='+',default=[701])
    p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int)
    a=p.parse_args();d=verify_frozen();BANK.mkdir(exist_ok=True)
    assert set(a.phase)<=set(map(int,d['phases']))
    if any(ph!=701 for ph in a.phase):
        lock=json.loads((ST/'calibration_lock34.json').read_text())
        assert digest(ST/'calibration34.npz')==lock['sha256']
        assert lock['design_sha256']==digest(ROOT/'design34.json')
    warm_models(d['fit_config']);jobs=[]
    for phase in a.phase:
        n=int(d['phases'][str(phase)])
        for start in range(0,n,CHUNK):
            for di in range(2):
                for mu in (0,4):jobs.append((di,mu,phase,start,min(CHUNK,n-start)))
    if a.limit:jobs=jobs[:a.limit]
    begin=time.time();print('START34',dict(phases=a.phase,jobs=len(jobs),workers=a.workers,
        design_sha256=digest(ROOT/'design34.json')),flush=True)
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('fork')) as pool:
        futures={pool.submit(task,j):j for j in jobs}
        for i,future in enumerate(as_completed(futures),1):
            key,status,elapsed=future.result()
            print('CHUNK34',i,'/',len(jobs),key,status,round(elapsed,3),'elapsed',round(time.time()-begin,1),flush=True)
    print('COMPLETE34',round(time.time()-begin,2),flush=True)

if __name__=='__main__':main()
