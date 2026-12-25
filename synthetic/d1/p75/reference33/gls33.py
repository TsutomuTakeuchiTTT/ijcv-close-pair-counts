"""Full selected-background control with per-stamp or fixed PSF width.

Only image pixels, a nominal acquisition setting and frozen training moments
enter this interface. Shared-field orchestration is defined separately.
"""
from pathlib import Path
from functools import lru_cache
import ctypes as C
import numpy as np
ROOT=Path(__file__).resolve().parent

def ptr(x):
    assert x.flags.c_contiguous
    return C.c_void_p(x.ctypes.data)

@lru_cache(None)
def library():
    lib=C.CDLL(str(ROOT/'gls33_core.so'));p=C.c_void_p;i=C.c_int;d=C.c_double
    lib.gls33_fit.argtypes=[i,d,d,p,i,p,p,p,d,i,i,d,p,p,p,p,p]
    lib.gls33_fit.restype=None
    lib.gls33_evaluate.argtypes=[i,d,d,p,i,p,p,p,d,p,d,p]
    lib.gls33_evaluate.restype=None
    lib.gls33_stats.argtypes=[i,d,d,p,i,p,p,p,p,p]
    lib.gls33_stats.restype=None
    return lib

@lru_cache(None)
def model(w=.5,E=1024):
    from background33 import metric
    m=metric(ROOT/'study/background33_phase401.npz',w,E,law='full',side=13,shrink=0.)
    return {**m,'index':np.ascontiguousarray(m['index'],dtype='i'),
            'mean':np.ascontiguousarray(m['mean'],dtype=float),
            'precision':np.ascontiguousarray(m['precision'],dtype=float)}

def _input(images,w,E):
    y=np.ascontiguousarray(images,dtype=float).reshape(-1,169)
    if not np.isfinite(y).all():raise ValueError('Images must be finite.')
    return y,model(w,E)

def fit(images,w=.5,E=1024,starts=2,steps=28,fixed_eta=None,state=None,return_state=False):
    y,m=_input(images,w,E);n=len(y)
    if fixed_eta is not None and not -.075<=float(fixed_eta)<=.075:raise ValueError('PSF eta outside inherited bounds')
    warm=None if state is None else np.ascontiguousarray(state['parameters'],dtype=float)
    if warm is not None and warm.shape!=(n,3,7):raise ValueError('Invalid warm-state shape')
    out=np.empty((n,6));pars=np.empty((n,32));bp=np.empty((n,3,7));scores=np.empty((n,3))
    library().gls33_fit(n,w,E,ptr(y),len(m['index']),ptr(m['index']),ptr(m['mean']),ptr(m['precision']),m['logdet'],
        starts,steps,100. if fixed_eta is None else float(fixed_eta),None if warm is None else ptr(warm),ptr(out),ptr(pars),ptr(bp),ptr(scores))
    state_out={'parameters':bp,'scores':scores}
    return (out,pars,state_out) if return_state else (out,pars)

def evaluate_state(images,state,eta,w=.5,E=1024):
    if not -.075<=float(eta)<=.075:raise ValueError('PSF eta outside inherited bounds')
    y,m=_input(images,w,E);bp=np.ascontiguousarray(state['parameters'],dtype=float);out=np.empty((len(y),3))
    assert bp.shape==(len(y),3,7)
    library().gls33_evaluate(len(y),w,E,ptr(y),len(m['index']),ptr(m['index']),ptr(m['mean']),ptr(m['precision']),m['logdet'],ptr(bp),float(eta),ptr(out))
    return out

def profile_eta_stats(images,state,w=.5,E=1024):
    y,m=_input(images,w,E);bp=np.ascontiguousarray(state['parameters'],dtype=float);out=np.empty((len(y),3,2))
    assert bp.shape==(len(y),3,7)
    library().gls33_stats(len(y),w,E,ptr(y),len(m['index']),ptr(m['index']),ptr(m['mean']),ptr(m['precision']),ptr(bp),ptr(out))
    return out
