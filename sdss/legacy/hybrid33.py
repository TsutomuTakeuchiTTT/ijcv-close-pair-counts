"""Pilot33 near/far working fit, with all-branch warm states for shared PSF.

The public fit uses observed pixels and a fixed phase401 training metric. The
far distribution is marginalized over training PSF variation; it is therefore
held fixed when eta changes. No source catalog, population label, true branch,
true pair separation or true PSF enters this module.

Output columns follow neighbor32: delta, branch, parameterized-neighbor count,
complete score, quadratic objective with priors, eta. Parameter slot7 is always
zero (the old pedestal is removed); near triples remain at slots8+3*j.
"""
from pathlib import Path
from functools import lru_cache
import ctypes as C
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
DEFAULT_MODEL=ROOT/'study/background33_phase401.npz'
MAX_NEIGHBORS=8
N_PARAMETERS=32
ETA_BOUND=.075

def ptr(a):
    assert a.flags.c_contiguous
    return C.c_void_p(a.ctypes.data)

@lru_cache(None)
def library():
    lib=C.CDLL(str(ROOT/'hybrid33_core.so'));p=C.c_void_p;i=C.c_int;d=C.c_double
    lib.hybrid33_create.argtypes=[d,d,d,p,p,d];lib.hybrid33_create.restype=p
    lib.hybrid33_destroy.argtypes=[p];lib.hybrid33_destroy.restype=None
    lib.hybrid33_fit.argtypes=[p,i,p,i,i,i,i,d,p,p,i,p,p,p,p,p];lib.hybrid33_fit.restype=None
    lib.hybrid33_evaluate_state.argtypes=[p,i,p,p,p,i,d,p];lib.hybrid33_evaluate_state.restype=None
    lib.hybrid33_eta_stats.argtypes=[p,i,p,p,p,p];lib.hybrid33_eta_stats.restype=None
    lib.hybrid33_project.argtypes=[d,i,p,p];lib.hybrid33_project.restype=i
    return lib

class _Model:
    def __init__(self,path,w,E,radius):
        from background33 import metric
        self.path=Path(path).resolve()
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.w=float(w);self.E=float(E);self.radius=float(radius)
        self.metric=metric(self.path,self.w,self.E,law=f'far_R{self.radius:g}',side=13,shrink=0.)
        self.mean=np.ascontiguousarray(self.metric['mean'],dtype=np.float64)
        self.precision=np.ascontiguousarray(self.metric['precision'],dtype=np.float64)
        self.logdet=float(self.metric['logdet'])
        assert self.mean.shape==(169,) and self.precision.shape==(169,169)
        assert np.isfinite(self.mean).all() and np.isfinite(self.precision).all() and np.isfinite(self.logdet)
        assert np.array_equal(self.metric['index'],np.arange(169))
        self.handle=library().hybrid33_create(self.w,self.E,self.radius,ptr(self.mean),ptr(self.precision),self.logdet)
        if not self.handle:raise RuntimeError('Could not create hybrid fitter.')
        self.key=('hybrid33',self.sha256,self.w,self.E,self.radius)
    def __del__(self):
        try:
            if self.handle:library().hybrid33_destroy(self.handle);self.handle=None
        except Exception:
            pass

@lru_cache(None)
def model(w=.5,E=1024,radius=3.,model_path=None):
    """Prepare once (also safe to prepare before Linux fork); no image cache."""
    if not np.isfinite([w,E,radius]).all() or w<=0 or E<=0 or radius<=1.e-6:
        raise ValueError('Finite positive imaging parameters and radius required.')
    return _Model(DEFAULT_MODEL if model_path is None else model_path,w,E,radius)

def _images(images):
    y=np.ascontiguousarray(images,dtype=np.float64)
    if y.size==0 or y.size%169:raise ValueError('Expected one or more 13x13 images.')
    y=y.reshape(-1,169)
    if not np.isfinite(y).all():raise ValueError('Image pixels must be finite.')
    return y

def _eta(value):
    if value is None:return False,0.
    eta=float(value)
    if not np.isfinite(eta) or not -ETA_BOUND<=eta<=ETA_BOUND:
        raise ValueError('fixed_eta must lie in [-0.075,0.075].')
    return True,eta

def _state(y,state,m,nmax=None):
    if state is None:return None,None
    if tuple(state['model_key'])!=m.key:raise ValueError('Warm state belongs to another training model or setting.')
    digest=hashlib.sha256(y.tobytes()).hexdigest()
    if state['image_sha256']!=digest:raise ValueError('Warm state must belong to these exact image pixels.')
    counts=np.ascontiguousarray(state['counts'],dtype=np.int32)
    pars=np.ascontiguousarray(state['parameters'],dtype=np.float64)
    if counts.shape!=(len(y),3) or pars.shape!=(len(y),3,N_PARAMETERS):raise ValueError('Wrong warm-state shape.')
    if not np.isfinite(pars).all() or (counts<0).any() or (counts>MAX_NEIGHBORS).any():raise ValueError('Invalid warm state.')
    if nmax is not None and (int(state['nmax'])!=nmax or (counts>nmax).any()):raise ValueError('Warm-state cap mismatch.')
    return counts,pars

def fit(images,w=.5,E=1024,radius=3.,nmax=8,starts=2,steps=36,
        fixed_eta=None,state=None,return_state=False,reseed=False,model_path=None):
    """Fit all three candidate mark branches using a fixed far-only metric.

    With no state, each branch uses separated angular starts, a zero-neighbor
    candidate and greedy near-source seeding. With a state, every stored branch
    is refined from its own solution; no branch label is treated as observed.
    `reseed=True` additionally rebuilds near seeds and tests a zero-neighbor
    candidate from each warm branch. A fixed eta removes that coordinate from
    the LM solve, but its inherited +1200*eta**2 prior remains in the returned
    objective. A shared field objective should count that prior only once.
    """
    y=_images(images);nmax=int(nmax);starts=int(starts);steps=int(steps)
    if not 0<=nmax<=MAX_NEIGHBORS or starts<1 or steps<0:raise ValueError('Invalid fit controls.')
    fixed,eta=_eta(fixed_eta);m=model(w,E,radius,model_path)
    counts0,pars0=_state(y,state,m,nmax)
    out=np.empty((len(y),6));pars=np.empty((len(y),N_PARAMETERS))
    counts=np.empty((len(y),3),dtype=np.int32)
    branch_pars=np.empty((len(y),3,N_PARAMETERS));scores=np.empty((len(y),3))
    library().hybrid33_fit(m.handle,len(y),ptr(y),nmax,starts,steps,int(fixed),eta,
        None if counts0 is None else ptr(counts0),None if pars0 is None else ptr(pars0),int(reseed),
        ptr(out),ptr(pars),ptr(counts),ptr(branch_pars),ptr(scores))
    if not (np.isfinite(out).all() and np.isfinite(pars).all() and np.isfinite(branch_pars).all() and np.isfinite(scores).all()):
        raise FloatingPointError('Nonfinite hybrid result; no stamp is discarded.')
    if not return_state:return out,pars
    result_state=dict(model_key=m.key,image_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        nmax=nmax,counts=counts,parameters=branch_pars,scores=scores)
    return out,pars,result_state

def evaluate_state(images,state,eta=None,w=.5,E=1024,radius=3.,model_path=None):
    """Score each retained branch without nuisance refitting (shape n x 3).

    eta=None preserves every stored branch's eta. A scalar eta replaces it in
    all branch models; near/MNN support does not depend on the PSF width. This
    cheap score is useful for a safeguarded shared-eta coordinate proposal.
    """
    y=_images(images);m=model(w,E,radius,model_path);counts,pars=_state(y,state,m)
    fixed,value=_eta(eta);out=np.empty((len(y),3))
    library().hybrid33_evaluate_state(m.handle,len(y),ptr(y),ptr(counts),ptr(pars),int(fixed),value,ptr(out))
    if not np.isfinite(out).all():raise FloatingPointError('Nonfinite state objective.')
    return out

def profile_eta_stats(images,state,w=.5,E=1024,radius=3.,model_path=None):
    """Gauss--Newton Schur proposal statistics for each stored branch.

    Returns [b_eff,H_eff,b_eta,H_eta] at shape [image,branch,4], with half-score
    derivative -b and curvature H. Nuisance constraints and source-count jumps
    are not differentiated, so these are proposals, not an exact profile
    Hessian or uncertainty estimate. A 1e-8 relative nuisance diagonal ridge
    stabilizes the Schur solve and does not alter the fitted objective. The
    eta prior is included per stamp. For 16 shared stamps, add 15*1200*eta to
    summed b_eff and subtract 15*1200 from summed H_eff; then require an actual
    common-objective decrease after bounded, fixed-eta nuisance refitting.
    """
    y=_images(images);m=model(w,E,radius,model_path);counts,pars=_state(y,state,m)
    out=np.empty((len(y),3,4))
    library().hybrid33_eta_stats(m.handle,len(y),ptr(y),ptr(counts),ptr(pars),ptr(out))
    if not np.isfinite(out).all():raise FloatingPointError('Nonfinite Schur proposal.')
    return out
