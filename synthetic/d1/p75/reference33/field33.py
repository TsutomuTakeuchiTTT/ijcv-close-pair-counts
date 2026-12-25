"""Pixel-only common-PSF fitting across the sixteen inherited pointings.

Every full/far background metric remains fixed while eta is profiled. Each
native stamp score includes ETA_PRECISION*eta**2; the field correction retains FIELD_PRECISION*eta**2. Schur steps are proposals, accepted only after bounded nuisance
refits decrease the actual field objective. This is a fixed local optimizer.
"""
import importlib
import time
import numpy as np

ETA_MIN,ETA_MAX=-.075,.075
ETA_PRECISION=75.
FIELD_PRECISION=16*ETA_PRECISION

def fitter(family):
    if family not in ('gaussian','hybrid'):raise ValueError('Unknown working family')
    return importlib.import_module('gls33' if family=='gaussian' else 'hybrid33')

def settings(family,w,E,radius,nmax,starts,steps):
    d=dict(w=w,E=E,starts=starts,steps=steps)
    if family=='hybrid':d.update(radius=radius,nmax=nmax)
    return d

def field_objective(out,eta):
    return float(np.asarray(out)[:,3].sum()-(len(out)*ETA_PRECISION-FIELD_PRECISION)*eta*eta)

def selected_stats(module,images,state,out,w,E,family,radius,nmax):
    kw=dict(w=w,E=E)
    if family=='hybrid':kw.update(radius=radius)
    stats=module.profile_eta_stats(images,state,**kw)
    assert stats.ndim==3 and stats.shape[:2]==(len(out),3) and stats.shape[2]>=2
    chosen=np.asarray(out[:,1],dtype=int)
    return stats[np.arange(len(out)),chosen,:2]

def fit_shared(images,w=.5,E=1024,family='gaussian',radius=3.,nmax=8,
               starts=2,local_steps=None,refit_steps=24,max_outer=4,
               max_backtrack=4,max_eta_step=.03,eta_tolerance=2.e-5,
               local_result=None,return_state=False):
    y=np.ascontiguousarray(images,dtype=float).reshape(-1,169)
    if y.shape!=(16,169) or not np.isfinite(y).all():raise ValueError('A finite 16-image field is required')
    module=fitter(family);local_steps=local_steps or (28 if family=='gaussian' else 36)
    if local_result is None:
        local_result=module.fit(y,**settings(family,w,E,radius,nmax,starts,local_steps),return_state=True)
    local_out,local_pars,local_state=local_result
    stats=selected_stats(module,y,local_state,local_out,w,E,family,radius,nmax)
    H=float(stats[:,1].sum()-(16*ETA_PRECISION-FIELD_PRECISION))
    numerator=float((stats[:,0]+stats[:,1]*local_out[:,5]).sum())
    bad_initial=not(np.isfinite(H) and H>=.5*FIELD_PRECISION and np.isfinite(numerator))
    eta=float(np.clip(np.median(local_out[:,5]) if bad_initial else numerator/H,ETA_MIN,ETA_MAX))
    kwargs=settings(family,w,E,radius,nmax,starts,refit_steps)
    out,pars,state=module.fit(y,**kwargs,fixed_eta=eta,state=local_state,return_state=True)
    objective=field_objective(out,eta)
    trace=[dict(stage='initial',eta=eta,objective=objective,curvature=H,fallback_median=bool(bad_initial))]
    n_refits=1;status='iteration_limit'
    for iteration in range(max_outer):
        stats=selected_stats(module,y,state,out,w,E,family,radius,nmax)
        H=float(stats[:,1].sum()-(16*ETA_PRECISION-FIELD_PRECISION))
        B=float(stats[:,0].sum()+(16*ETA_PRECISION-FIELD_PRECISION)*eta)
        if not(np.isfinite(H) and np.isfinite(B) and H>=.5*FIELD_PRECISION):
            status='invalid_profile_curvature';trace.append(dict(stage=status,curvature=H,rhs=B));break
        step=float(np.clip(B/H,-max_eta_step,max_eta_step))
        proposal=float(np.clip(eta+step,ETA_MIN,ETA_MAX))
        if abs(proposal-eta)<eta_tolerance:
            status='eta_step_small';break
        accepted=False
        for backtrack in range(max_backtrack):
            candidate=float(eta+(proposal-eta)*(0.5**backtrack))
            trial_out,trial_pars,trial_state=module.fit(y,**kwargs,fixed_eta=candidate,state=state,return_state=True)
            n_refits+=1;trial_objective=field_objective(trial_out,candidate)
            if np.isfinite(trial_objective) and trial_objective<=objective:
                gain=objective-trial_objective
                out,pars,state=trial_out,trial_pars,trial_state
                eta,objective=candidate,trial_objective;accepted=True
                trace.append(dict(stage='accepted',iteration=iteration,backtrack=backtrack,
                                  eta=eta,objective=objective,gain=gain,curvature=H,rhs=B))
                if gain<1.e-8*(1+abs(objective)):status='objective_gain_small'
                break
        if not accepted:
            status='no_decreasing_profile_step';break
        if status=='objective_gain_small':break
    assert np.isfinite(out).all() and np.isfinite(pars).all()
    assert np.max(abs(pars[:,5]-eta))<1.e-13
    objectives=[v['objective'] for v in trace if 'objective' in v]
    assert np.all(np.diff(objectives)<=1.e-8)
    diagnostic=dict(eta=eta,objective=objective,status=status,refits=n_refits,
                    accepted_steps=len(objectives)-1,initial_eta=trace[0]['eta'],
                    initial_objective=trace[0]['objective'],trace=trace)
    return (out,pars,diagnostic,state) if return_state else (out,pars,diagnostic)
