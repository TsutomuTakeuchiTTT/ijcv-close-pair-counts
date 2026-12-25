"""Six selected-field populations. Calibration and evaluation use disjoint phases."""
from pathlib import Path
import numpy as np,os,time,ctypes as C
from scipy.special import ndtr
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from process31 import *
ROOT=Path(__file__).resolve().parent
ST=ROOT/'study'
BANK=Path(os.getenv('BANK31',ROOT.parent/'bank31'))
DENS=[.04,.08]
SETTINGS=[(.5,1024),(.75,256),(.5,16384)]
PHASE=[0,8192,8192,4096]
DEVELOPMENT=128  # Phase 1 IDs 0..127 were used to freeze the fitter.
CHANNELS=['control_old','marks_old','field_old','marks_profile','field_profile']
POP=['poisson','cox_iid','cox_marked']
BLOCKS=np.array([[0,1,4,5],[2,3,6,7],[8,9,12,13],[10,11,14,15]])
SEED=261214311001
fptr=C.c_void_p

def ptr(*a):
    assert all(x.flags.c_contiguous for x in a)
    return [fptr(x.ctypes.data) for x in a]
@lru_cache(None)
def dll():
    lib=C.CDLL(str(ROOT/'image31.so'))
    lib.survey31.argtypes=[C.c_double,C.c_double]+[fptr]*7
    lib.survey31.restype=None
    lib.fit_images.argtypes=[C.c_int,C.c_double,C.c_double,fptr,fptr]
    lib.fit_images.restype=None
    return lib

def geometry(phase,trial,di,mu):
    attempts=0
    while True:
        rng=np.random.default_rng([SEED,phase,trial,di,mu,attempts])
        xy,cl=catalog(rng,DENS[di],mu)
        tree,jj,dd=nearest(xy)
        pr,dist=eligible_pairs(jj,dd)
        mid=(xy[pr[:,0]]+.5*displacement(xy[pr[:,1]],xy[pr[:,0]]))%BOX
        quad=(mid[:,0]>=BOX/2).astype(int)+2*(mid[:,1]>=BOX/2)
        available=[np.flatnonzero(quad==b) for b in range(4)]
        attempts+=1
        if min(map(len,available))>=4:break
    rng=np.random.default_rng([SEED+2,phase,trial,di,mu])
    select=np.empty(16,int)
    for b,x in enumerate(available):select[BLOCKS[b]]=rng.choice(x,4,replace=False)
    return xy,cl,pr[select],tree,attempts,len(pr)

def inputs(phase,trial,di,mu,coupled=False,shared=None):
    xy,cl,pair,tree,attempts,neligible=geometry(phase,trial,di,mu) if shared is None else shared
    fl=marks(np.random.default_rng([SEED+6,phase,trial,di,mu]),cl,DENS[di],mu,coupled)
    pair=pair.copy()
    swap=fl[pair[:,0]]<fl[pair[:,1]]
    pair[swap]=pair[swap,::-1]
    displacement_pair=displacement(xy[pair[:,1]],xy[pair[:,0]])
    distance=np.linalg.norm(displacement_pair,axis=1)/W
    total=fl[pair].sum(1);ratio=fl[pair[:,1]]/fl[pair[:,0]]
    center=(xy[pair[:,0]]+displacement_pair*(fl[pair[:,1]]/total)[:,None])%BOX
    rng=np.random.default_rng([SEED+10,phase,trial])
    z=rng.normal(size=2)
    offsets=rng.uniform(-1,1,(16,3))
    par=np.column_stack((distance,np.arctan2(displacement_pair[:,1],displacement_pair[:,0]),
        .17+.25*offsets[:,0],-.23+.25*offsets[:,1],.05*offsets[:,2],
        np.full(16,.05*(2*ndtr(z[0])-1)),np.full(16,np.sqrt(.005)*z[1])))
    noise=rng.normal(size=(16,169))
    ix=tree.query_ball_point(center,24,workers=1)
    blocks=[];lengths=[0];third=[]
    for s,c in enumerate(center):
        j=np.array([q for q in ix[s] if q not in pair[s]],int)
        pos=displacement(xy[j],c)
        blocks.append(np.column_stack((pos,fl[j])))
        lengths.append(lengths[-1]+len(j))
        third.append(np.linalg.norm(pos,axis=1).min() if len(j) else 24.)
    near=np.concatenate(blocks)
    mark=np.column_stack([total,ratio])
    return (np.ascontiguousarray(par),mark,np.array(lengths,'i'),near,noise),dict(delta=distance,branch=np.where(total<1,0,np.where(total>1.5,2,1)),third=third,meta=[len(xy),neligible,attempts]),(xy,fl,pair,center)

def draw(phase,trial,di,mu,coupled=False,shared=None,saveimages=False):
    args,info,cat=inputs(phase,trial,di,mu,coupled,shared)
    res=np.empty((len(SETTINGS),16,8),'f')
    images=np.empty((3,16,3,169)) if saveimages else None
    for j,(w,e) in enumerate(SETTINGS):
        dll().survey31(w,e,*ptr(*args,res[j]),fptr(images[j].ctypes.data) if images is not None else None)
    return res,info,images,cat,args

def path(di,mu,ph,start):return BANK/f'raw_{di}_{mu}_{ph}_{start:05d}.npz'
def task(key):
    di,mu,ph,start,count=key
    dest=path(di,mu,ph,start)
    if os.getenv('RESUME')=='1' and dest.exists():return
    t=time.time();v=1 if mu==0 else 2
    fit=np.empty((count,v,3,16,8),'f');d=np.empty((count,16));b=np.empty((count,v,16),'i1');th=np.empty((count,v,16),'f');meta=np.empty((count,3),'i')
    for i in range(count):
        g=geometry(ph,start+i,di,mu)
        for k in range(v):
            y,x,_,_,_=draw(ph,start+i,di,mu,k==1,g)
            fit[i,k]=y;d[i]=x['delta'];b[i,k]=x['branch'];th[i,k]=x['third'];meta[i]=x['meta']
    assert np.isfinite(fit).all() and ((d>=.4)&(d<=.5)).all()
    tmp=dest.with_suffix('.new')
    with tmp.open('wb') as f:np.savez_compressed(f,fit=fit,delta=d,branch=b,third=th,meta=meta)
    tmp.rename(dest)
    print(key,round(time.time()-t,2),flush=True)

def load(di,mu,ph):
    saved=ST/f'image_bank31_{di}_{mu}_phase{ph}.npz'
    if saved.exists():
        with np.load(saved) as a:
            expected=np.arange(DEVELOPMENT if ph==1 else 0,(DEVELOPMENT if ph==1 else 0)+PHASE[ph])
            assert np.array_equal(a['source_trial_ids'],expected),(saved,'trial IDs')
            return {k:a[k] for k in ['fit','delta','branch','third','meta']}
    files=sorted(BANK.glob(f'raw_{di}_{mu}_{ph}_*.npz'))
    values={k:[] for k in ['fit','delta','branch','third','meta']}
    for f in files:
        start=int(f.stem.rsplit('_',1)[1])
        # Calibration IDs 128..8319; never reuse the development sample.
        if ph==1 and not DEVELOPMENT<=start<DEVELOPMENT+PHASE[1]:continue
        with np.load(f) as v:
            for k in values:values[k].append(v[k])
    res={k:np.concatenate(v) for k,v in values.items()}
    assert len(res['fit'])==PHASE[ph],(di,mu,ph,len(res['fit']))
    return res

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--small',action='store_true');p.add_argument('--replacement',action='store_true');a=p.parse_args()
    BANK.mkdir(exist_ok=True)
    n=[0,128] if a.small else PHASE
    jobs=[]
    for ph,c in enumerate(n):
        if not c:continue
        first=DEVELOPMENT if ph==1 and not a.small else 0
        for start in range(first,first+c,128):
            for di in range(2):
                for mu in [0,4]:jobs.append((di,mu,ph,start,min(128,first+c-start)))
    if a.replacement:jobs=[(di,mu,1,8192,128) for di in range(2) for mu in [0,4]]
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','4'))) as pool:list(pool.map(task,jobs))
