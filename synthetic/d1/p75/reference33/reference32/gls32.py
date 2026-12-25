"""Frozen-moment Gaussian working image fit and separate simulation renderer."""
from pathlib import Path
import ctypes as C
from functools import lru_cache
import numpy as np
from background32 import metric
ROOT=Path(__file__).resolve().parent
def ptr(x):
    assert x.flags.c_contiguous
    return C.c_void_p(x.ctypes.data)
@lru_cache(None)
def library():
    a=C.CDLL(str(ROOT/'gls32_core.so'));p=C.c_void_p
    a.gls32_fit.argtypes=[C.c_int,C.c_double,C.c_double,p,C.c_int,p,p,p,p,C.c_int,C.c_int,p,p]
    a.gls32_fit.restype=None
    a.render32.argtypes=[C.c_double,C.c_double]+[p]*6;a.render32.restype=None
    a.fit_images.argtypes=[C.c_int,C.c_double,C.c_double,p,p];a.fit_images.restype=None
    return a
@lru_cache(None)
def model(w=.5,E=1024,law='selected',side=13,shrink=0.,branch=False):
    if branch:
        from background32 import branch_metric
        parts=[branch_metric(ROOT/'study/background32_phase201_branches.npz',w,E,law=law,side=side,shrink=shrink,branch=b) for b in range(3)]
    else:
        m=metric(ROOT/'study/background32_phase201.npz',w,E,law=law,side=side,shrink=shrink)
        parts=[m]*3
    return dict(index=np.ascontiguousarray(parts[0]['index'],dtype='i'),
        mean=np.ascontiguousarray([m['mean'] for m in parts]),
        precision=np.ascontiguousarray([m['precision'] for m in parts]),
        offset=np.ascontiguousarray([m.get('offset',0.) for m in parts]))
def fit(images,w=.5,E=1024,law='selected',side=13,shrink=0.,branch=False,starts=1,steps=28):
    y=np.ascontiguousarray(images,dtype=np.float64).reshape(-1,169);m=model(w,E,law,side,shrink,branch)
    out=np.empty((len(y),3));pars=np.empty((len(y),7))
    library().gls32_fit(len(y),w,E,ptr(y),len(m['index']),ptr(m['index']),ptr(m['mean']),ptr(m['precision']),ptr(m['offset']),starts,steps,ptr(out),ptr(pars))
    return out,pars
def profile(images,w=.5,E=1024):
    y=np.ascontiguousarray(images,dtype=np.float64).reshape(-1,169);out=np.empty((len(y),4),'f')
    library().fit_images(len(y),w,E,ptr(y),ptr(out));return out[:,1:]
def render(args,w=.5,E=1024):
    out=np.empty((16,2,169));a=[np.ascontiguousarray(v) for v in args]
    library().render32(w,E,*[ptr(x) for x in a],ptr(out));return out
