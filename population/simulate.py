"""Full PGFL, cumulants and independent random-pixel Monte Carlo for Pilot 31."""
from pathlib import Path
import os,sys,time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.fft import fft2,ifft2
from scipy.stats import beta
ROOT=Path(__file__).resolve().parent
ST=ROOT/'study'
WIDTH=np.array([.5,.75,1.])
DENSITY=np.array([.04,.08])
MODELS=['poisson','C4iid','C4mark','C16iid','C16mark']
FREQ=np.array([0.,.5,1,2,4,8,16,32,64,128,256])
NMC=131072
SEED=261214310221
RB=12.;RP=24.;A=2.

def parameters(model,lam):
    if model=='poisson':return 0.,0.,lam,.5,.5
    mu=4. if model.startswith('C4') else 16.
    kap=2*lam/mu**2
    bg=lam-kap*mu
    pc=.8 if model.endswith('mark') else .5
    pb=(.5*lam-kap*mu*pc)/bg
    assert 0<=pb<=1
    return mu,kap,bg,pc,pb

def quadrature(w,dx=.0625,side=32.):
    n=int(round(side/dx));assert n*dx==side
    x=(np.arange(n)-n//2)*dx
    h1=ndtr((x+.5)/(1.6*w))-ndtr((x-.5)/(1.6*w))
    h=h1[:,None]*h1[None,:]
    f=np.exp(-(x[:,None]**2+x[None,:]**2)/(2*A*A))/(2*np.pi*A*A)
    kern=fft2(np.fft.ifftshift(f))*dx*dx
    def conv(a):return ifft2(fft2(a)*kern)
    q=[conv(h**j).real for j in range(1,5)]
    integ=lambda a:float(a.sum()*dx*dx)
    H=[integ(h**j) for j in range(1,5)]
    cross=[integ(q[0]**2),integ(q[0]*q[1]),integ(q[0]**3),integ(q[0]*q[2]),integ(q[1]**2),integ(q[0]**2*q[1]),integ(q[0]**4)]
    trans=[]
    for t in FREQ:
        lo=np.expm1(1j*t*.3*h);hi=np.expm1(1j*t*h)
        trans.append((lo.sum()*dx*dx,hi.sum()*dx*dx,conv(lo),conv(hi)))
    return H,cross,trans

def model_values(w,dx=.0625,side=32.):
    H,cross,trans=quadrature(w,dx,side)
    rows=[];phi=np.empty((2,5,len(FREQ)),complex)
    mix=np.array([(.3**k+1)/2 for k in range(1,5)])
    j11,j12,j111,j13,j22,j112,j1111=cross
    for u,lam in enumerate(DENSITY):
        for v,model in enumerate(MODELS):
            mu,kap,bg,pc,pb=parameters(model,lam)
            m=np.array([(1-pc)*.3**k+pc for k in range(1,5)])
            cum=lam*mix*np.array(H)
            cum[1]+=kap*mu**2*m[0]**2*j11
            cum[2]+=3*kap*mu**2*m[0]*m[1]*j12+kap*mu**3*m[0]**3*j111
            cum[3]+=kap*mu**2*(4*m[0]*m[2]*j13+3*m[1]**2*j22)+6*kap*mu**3*m[0]**2*m[1]*j112+kap*mu**4*m[0]**4*j1111
            for k,(bl,bh,gl,gh) in enumerate(trans):
                expo=bg*((1-pb)*bl+pb*bh)
                if kap:expo+=kap*np.expm1(mu*((1-pc)*gl+pc*gh)).sum()*dx*dx
                phi[u,v,k]=np.exp(expo)
            rows.append(dict(w=w,density=lam,model=model,dx=dx,side=side,mean=cum[0],variance=cum[1],kappa3=cum[2],kappa4=cum[3],skew=cum[2]/cum[1]**1.5,excess=cum[3]/cum[1]**2,sd=np.sqrt(cum[1]),H1=H[0]))
    return pd.DataFrame(rows),phi

def quad_task(w):
    start=time.time();tab,phi=model_values(w)
    fine,phi2=model_values(w,.03125)
    # Enlarged domain check at the coarser step changes only negligible Gaussian tails.
    wide,phi3=model_values(w,.0625,40.)
    cm=['mean','variance','kappa3','kappa4']
    checks=pd.DataFrame({'w':w,'density':np.repeat(DENSITY,5),'model':MODELS*2,
                        'max_phi_step':np.abs(phi2-phi).max(-1).ravel(),
                        'max_phi_domain':np.abs(phi3-phi).max(-1).ravel(),
                        'max_rel_cumulant_step':(np.abs(fine[cm].to_numpy()-tab[cm].to_numpy())/np.maximum(np.abs(fine[cm].to_numpy()),1e-99)).max(1),
                        'max_rel_cumulant_domain':(np.abs(wide[cm].to_numpy()-tab[cm].to_numpy())/np.maximum(np.abs(wide[cm].to_numpy()),1e-99)).max(1)})
    np.savez_compressed(ST/f'pgfl_quad_{w:.2f}.npz',freq=FREQ,phi=phi2,coarse=phi,wide=phi3)
    fine.to_csv(ST/f'pgfl_moments_{w:.2f}.csv',index=False)
    checks.to_csv(ST/f'pgfl_convergence_{w:.2f}.csv',index=False)
    print('quadrature',w,round(time.time()-start,1),'max step',checks.max_phi_step.max(),flush=True)

def disks(g,n,radius):
    theta=g.random(n)*(2*np.pi);r=radius*np.sqrt(g.random(n))
    return np.column_stack((r*np.cos(theta),r*np.sin(theta)))

def poisson_points(g,n,mean,radius):
    counts=g.poisson(mean,n);ids=np.repeat(np.arange(n),counts)
    xy=disks(g,len(ids),radius)
    return ids,xy

def signal(ids,xy,u,prob,n):
    marks=np.where(u<prob,1.,.3)
    z=np.empty((n,3))
    for j,w in enumerate(WIDTH):
        h=ndtr((xy+.5)/(1.6*w))-ndtr((xy-.5)/(1.6*w))
        z[:,j]=np.bincount(ids,weights=marks*h.prod(1),minlength=n)
    return z

def mc_task(key):
    di,kind=key;lam=DENSITY[di];mu=kind
    model='poisson' if not mu else f'C{mu}iid'
    meanmu,kap,bg,_,_=parameters(model,lam)
    start=time.time();n=NMC;block=512
    records=np.empty((n,2 if mu else 1,3))
    for left in range(0,n,block):
        b=min(block,n-left)
        g=np.random.default_rng([SEED,di,mu,left])
        ids,xy=poisson_points(g,b,bg*np.pi*RB**2,RB);u=g.random(len(ids))
        records[left:left+b,0]=signal(ids,xy,u,.5,b)
        if mu:
            pc=.8;pb=(.5*lam-kap*mu*pc)/bg
            records[left:left+b,1]=signal(ids,xy,u,pb,b)
            parent,centers=poisson_points(g,b,kap*np.pi*RP**2,RP)
            count=g.poisson(mu,len(centers));paridx=np.repeat(np.arange(len(centers)),count)
            oid=parent[paridx];loc=centers[paridx]+g.normal(size=(len(paridx),2))*A
            v=g.random(len(oid))
            records[left:left+b,0]+=signal(oid,loc,v,.5,b)
            records[left:left+b,1]+=signal(oid,loc,v,.8,b)
    labels=['poisson'] if not mu else [f'C{mu}iid',f'C{mu}mark']
    assert np.all(records>=0) and np.isfinite(records).all()
    np.savez_compressed(ST/f'pgfl_mc_{di}_{mu}.npz',values=records,models=labels,w=WIDTH,density=lam,seed=SEED,n=n,source_radius=RB,parent_radius=RP)
    print('MC',di,mu,round(time.time()-start,1),records.mean(0),flush=True)

def cp(n,k):
    return beta.ppf(.025,k,n+1-k) if k else 0.,beta.isf(.025,k+1,n-k) if k<n else 1.

def summarize():
    analytic=pd.concat([pd.read_csv(ST/f'pgfl_moments_{w:.2f}.csv') for w in WIDTH],ignore_index=True)
    conv=pd.concat([pd.read_csv(ST/f'pgfl_convergence_{w:.2f}.csv') for w in WIDTH],ignore_index=True)
    phi=np.stack([np.load(ST/f'pgfl_quad_{w:.2f}.npz')['phi'] for w in WIDTH])
    assert np.max(conv.max_phi_step)<1e-6 and np.max(conv.max_phi_domain)<1e-8
    def get(w,lam,model):
        return analytic.query('w==@w and density==@lam and model==@model').iloc[0]
    rows=[];deltas=[];cf=[];hist=[];tails=[]
    bins=np.concatenate((np.arange(0,.25000001,.0025),np.arange(.26,2.000001,.01)))
    for di,lam in enumerate(DENSITY):
        for mu in (0,4,16):
            z=np.load(ST/f'pgfl_mc_{di}_{mu}.npz');y=z['values'];nn=len(y)
            for j,w in enumerate(WIDTH):
                ref=get(w,lam,'poisson');cut=ref['mean']+3*ref.sd
                for k,model in enumerate(z['models']):
                    t=y[:,k,j];ar=get(w,lam,model);mean=t.mean();d=t-mean;v=np.mean(d*d)
                    variance_if=d*d-v;third_if=d**3-np.mean(d**3)-3*v*d
                    fourth_c=np.mean(d**4)-3*v*v
                    fourth_if=d**4-np.mean(d**4)-4*np.mean(d**3)*d-6*v*(d*d-v)
                    prob=np.mean(t>cut);lo,hi=cp(nn,int((t>cut).sum()))
                    mu0,kap,bg,pc,pb=parameters(model,lam)
                    tailbound=bg*((1-pb)*.3+pb)*np.exp(-(RB-np.sqrt(.5))**2/(2*(1.6*w)**2))
                    tailbound+=kap*mu0*((1-pc)*.3+pc)*np.exp(-(RP-np.sqrt(.5))**2/(2*((1.6*w)**2+A*A)))
                    row=ar.to_dict();row.update(n=nn,mc_mean=mean,se_mean=t.std(ddof=1)/np.sqrt(nn),mc_variance=v,se_variance=variance_if.std(ddof=1)/np.sqrt(nn),mc_kappa3=np.mean(d**3),se_kappa3=third_if.std(ddof=1)/np.sqrt(nn),mc_kappa4=fourth_c,se_kappa4=fourth_if.std(ddof=1)/np.sqrt(nn),tail_cut=cut,tail=prob,tail_lo=lo,tail_hi=hi,omitted_mean_bound=tailbound,mc_max=t.max())
                    rows.append(row)
                    for nsigma in [3,5,8,12]:
                        threshold=ref['mean']+nsigma*ref.sd
                        count=int(np.sum(t>threshold));tlo,thi=cp(nn,count)
                        tails.append(dict(w=w,density=lam,model=model,nsigma=nsigma,threshold=threshold,n=nn,successes=count,probability=count/nn,lo=tlo,hi=thi))
                    empirical=np.exp(1j*t[:,None]*FREQ).mean(0)
                    target=phi[j,di,MODELS.index(model)]
                    rr=np.exp(1j*t[:,None]*FREQ)
                    for f,orig,calc,se_r,se_i in zip(FREQ,target,empirical,rr.real.std(0,ddof=1)/np.sqrt(nn),rr.imag.std(0,ddof=1)/np.sqrt(nn)):
                        cf.append(dict(w=w,density=lam,model=model,frequency=f,analytic_real=orig.real,analytic_imag=orig.imag,mc_real=calc.real,mc_imag=calc.imag,se_real=se_r,se_imag=se_i))
                    counts,_=np.histogram(t,bins)
                    for l,h,c in zip(bins[:-1],bins[1:],counts):hist.append(dict(w=w,density=lam,model=model,lo=l,hi=h,density_value=c/nn/(h-l),count=c,n=nn))
                if mu:
                    a,b=y[:,0,j],y[:,1,j];a0=a-a.mean();b0=b-b.mean();va=np.mean(a0*a0);vb=np.mean(b0*b0)
                    ratio=np.sqrt(vb/va)
                    influ=ratio*.5*((b0*b0-vb)/vb-(a0*a0-va)/va)
                    ta=get(w,lam,f'C{mu}iid');tb=get(w,lam,f'C{mu}mark')
                    d=(b>cut).astype(int)-(a>cut).astype(int)
                    deltas.append(dict(w=w,density=lam,mu=mu,sd_ratio_analytic=tb.sd/ta.sd,sd_ratio_mc=ratio,se_sd_ratio=influ.std(ddof=1)/np.sqrt(nn),tail_delta=d.mean(),tail_delta_se=d.std(ddof=1)/np.sqrt(nn)))
    table=pd.DataFrame(rows)
    table.to_csv(ST/'pgfl31.csv',index=False)
    pd.DataFrame(cf).to_csv(ST/'pgfl_cf31.csv',index=False)
    pd.DataFrame(hist).to_csv(ST/'pgfl_hist31.csv',index=False)
    pd.DataFrame(tails).to_csv(ST/'pgfl_tails31.csv',index=False)
    np.savez_compressed(ST/'pgfl31.npz',w=WIDTH,density=DENSITY,models=MODELS,freq=FREQ,phi=phi,bins=bins)
    pd.DataFrame(deltas).to_csv(ST/'pgfl_marks31.csv',index=False)
    conv.to_csv(ST/'pgfl_convergence31.csv',index=False)
    for lam in DENSITY:
        for w in WIDTH:
            for tag in ['iid','mark']:
                a=get(w,lam,'C4'+tag);b=get(w,lam,'C16'+tag)
                assert np.allclose(a[['mean','variance']].to_numpy(dtype=float),b[['mean','variance']].to_numpy(dtype=float),rtol=1e-12)
                assert b.kappa3>a.kappa3 and b.kappa4>a.kappa4
    print(table[['w','density','model','mean','sd','skew','tail','tail_lo','tail_hi']].to_string(index=False))

if __name__=='__main__':
    ST.mkdir(exist_ok=True)
    if '--tables' not in sys.argv:
        with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','1'))) as pool:
            for x in pool.map(mc_task,[(i,m) for i in range(2) for m in (0,4,16)]):pass
            for x in pool.map(quad_task,WIDTH):pass
    summarize()
