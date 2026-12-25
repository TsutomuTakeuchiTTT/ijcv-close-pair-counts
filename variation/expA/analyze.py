"""Numerical tables for the IJCV within-field PSF experiment.
Requires only NumPy and SciPy. No native fitting code or original data bundles required.
All comparisons are within trial, across both the six laws and the PSF conditions.
"""
from pathlib import Path
import csv,hashlib,json,math,sys,os
import numpy as np
from scipy.stats import t as student
d=Path(__file__).resolve().parent
cfg=json.loads((d/'plan.json').read_text())
add=json.loads((d/'addendum.json').read_text())
cal=json.loads((d/'IJCV_2101_margins.json').read_text())
methods=cfg['methods'];laws=['P04','I04','C04','P08','I08','C08']
small=json.loads((d/'small_plan.json').read_text())
R=np.array([1.,.99,.95,.9,.75,.5,0.]);main=np.isin(R,cfg['rho'])
tau=.45
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(name,rows,dest=d):
 dest.mkdir(exist_ok=True,parents=True)
 with (dest/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(n=None,primary=False,folder=d):
 n=n or cfg['trials']
 assert cal['phase']==2101 and cal['n']==1024 and cal['rank']==998
 assert np.array_equal(np.max(cal['rank_by_law'],axis=0),cal['common'])
 assert sha(d/'IJCV_2101_margins.json')==cfg['hashes']['expA/IJCV_2101_margins.json']
 lock=sha(d/'plan.json');ah=sha(d/'addendum.json');assert add['main_plan']==lock and small['fine_plan']==ah and small['main_plan']==lock
 keys=['truth','true_branch','delta','eta','branch','neighbors','true_eta','pixel_hash','shared','budget']
 full=[]
 for i in range(n):
  with np.load(folder/f'fields/{i:04d}.npz',allow_pickle=False) as f:
   assert f['trial']==i and f['plan']==lock and f['phase']==2202
   x={k:f[k] for k in keys}
   assert np.unique(f['noise_hash']).size==np.unique(f['offset_hash']).size==1
  if not primary:
   with np.load(folder/f'fine/{i:04d}.npz',allow_pickle=False) as g:
    assert g['trial']==i and g['plan']==lock and g['addendum']==ah and g['phase']==2202
    for k in keys[2:]:x[k]=np.concatenate((x[k][:,:1],g[k],x[k][:,1:]),axis=1)
   with np.load(folder/f'small/{i:04d}.npz',allow_pickle=False) as g:
    assert g['trial']==i and g['plan']==lock and g['small']==sha(d/'small_plan.json') and g['phase']==2202
    for k in keys[2:]:x[k]=np.concatenate((x[k][:,:1],g[k],x[k][:,1:]),axis=1)
  full.append(x)
 a={k:np.stack([item[k] for item in full]) for k in keys}
 for k in keys:
  if k!='pixel_hash':assert np.isfinite(a[k]).all(),k
 rho=R[main] if primary else R
 assert np.array_equal(rho,np.array(cfg['rho']) if primary else np.array([1,small['rho']]+add['rho']+cfg['rho'][1:]))
 assert a['delta'].shape==(n,6,len(rho),4,16)
 assert len(np.unique(a['pixel_hash']))==n*6*len(rho)
 assert (a['true_eta'][:,0:1]==a['true_eta']).all()
 assert (a['eta'][...,2,:]==a['shared'][...,0,None]).all()
 assert (a['eta'][...,3,:]==a['true_eta']).all()
 assert abs(a['true_eta']).max()<=.05 and abs(a['eta']).max()<=.075
 assert ((a['truth']>=.4)&(a['truth']<=.5)).all()
 assert abs(a['truth'][:,[1,4]]-a['truth'][:,[2,5]]).max()<1.e-13
 bd=a['budget'];sd=a['shared']
 assert (sd[...,2]==bd[...,0]).all() and (bd[...,0]==bd[...,1]).all()
 assert (bd[...,2]==48*bd[...,0]).all() and (bd[...,3]==24).all()
 assert np.all(bd[...,4]==bd[...,2]*24) and (sd[...,2]>=1).all() and (sd[...,2]<=65).all()
 a['rho']=rho
 return a
def CI(y,m=1):
 y=np.asarray(y,dtype=float);n=len(y);se=y.std(ddof=1)/np.sqrt(n)
 h=student.ppf(1.-.025/m,n-1)*se;return y.mean(),se,y.mean()-h,y.mean()+h
def margin(m,kind):
 return cal['common'][cal['order'].index('hybrid_'+m+'_'+kind)]
def coverage(x,y,m,kind):
 L=margin(m,kind);c=np.ones(x.shape[:-1],bool)
 for u in ([tau] if kind=='direct' else [.44,.45,.46]):
  k=np.sum(y<u,axis=-1)
  lo=np.sum(x<u-L,axis=-1)
  hi=np.sum(x<=u+L,axis=-1)
  c &= (lo<=k)&(k<=hi)
  if u==tau:
   size=hi-lo+1
   assert np.array_equal(size,1+np.sum((x>=u-L)&(x<=u+L),axis=-1))
 return c,size
def derive(a):
 x=a['delta'];y=a['truth'][:,:,None,None,:];eta=a['eta'];true=a['true_eta'][:,:,:,None,:]
 v=x<tau;w=y<tau;pred=v.sum(-1);truth=w.sum(-1);err=pred-truth
 fp=(v&~w).sum(-1);fn=(~v&w).sum(-1);cancel=np.minimum(fp,fn)
 assert np.array_equal(err,fp-fn) and np.array_equal(abs(err),fp+fn-2*cancel)
 a.update(pred=pred,k=truth,err=err,ae=abs(err),fp=fp,fn=fn,cancel=cancel,
          pair_bad=v!=w,wrong=(fp+fn)/16.,exact=err==0,sep=abs(x-y).mean(-1),
          width=((eta-true)**2).mean(-1),average_width=(eta.mean(-1)-true.mean(-1))**2,
          variation=true[:,:,:,0,:].var(axis=-1))
 assert np.allclose(a['width'][...,2],a['average_width'][...,2]+a['variation'],rtol=1e-13,atol=1e-20)
 a['D']=a['ae'][...,2]-a['ae'][...,1]
 a['sets']={(mi,kind):coverage(x[:,:,:,mi,:],a['truth'][:,:,None,:],m,kind)
            for mi,m in enumerate(methods[:3]) for kind in ['direct','joint']}
 return a
def analyze(a,dest=d):
 rho=a['rho'];n=len(a['delta'])
 groups=[('all',slice(None)),('low',slice(3)),('high',slice(3,6))]+[(s,slice(i,i+1)) for i,s in enumerate(laws)]
 metrics=[];contrasts=[];sets=[];diagn=[];physical=[];trials=[];counts=[];mechanism=[]
 rng=np.random.default_rng(2202256)
 weight=np.zeros((20000,n),np.int16)
 for start in range(0,20000,2000):
  index=rng.integers(n,size=(2000,n))
  np.add.at(weight[start:start+2000],(np.arange(2000)[:,None],index),1)
 assert np.all(weight.sum(1)==n)
 for j,r in enumerate(rho):
  typ='main' if r in cfg['rho'] else ('secondary' if r in add['rho'] else 'exploratory')
  par=a['true_eta'][:,0,j,:]
  c=min(1.,6/math.pi*math.asin(r/2))
  theory=.05*math.sqrt(15/16*(1-c)/3)
  empirical=math.sqrt(np.mean(par.var(axis=1)))
  ctr=par-par.mean()
  corr=np.mean(ctr.sum(-1)**2-(ctr**2).sum(-1))/(16*15*ctr.var())
  physical.append(dict(rho=r,grid=typ,theory_corr=c,theory_field_spread=theory,observed_field_spread=empirical,
        empirical_pair_corr=corr,marginal_mean=par.mean(),marginal_sd=par.std(),min=par.min(),max=par.max(),
        single_width_floor_fraction=empirical**2/a['width'][:,:,j,2].mean()))
  for g,sl in groups:
   base=dict(group=g,rho=r,grid=typ,trials=n,fields=a['D'][:,sl,j].size)
   def v(k):return a[k][:,sl,j]
   def mean(k,m):return v(k)[:,:,m].mean()
   for m,name in enumerate(methods):
    yy=v('ae')[:,:,m];m1,se,lo,hi=CI(yy.mean(1))
    metrics.append(dict(**base,method=name,mae=m1,se=se,lo=lo,hi=hi,exact=mean('exact',m),bias=mean('err',m),
        pair_error=mean('wrong',m),separation_mae=mean('sep',m),eta_rmse=np.sqrt(mean('width',m)),
        field_mean_eta_rmse=np.sqrt(mean('average_width',m)),false_positives=v('fp')[:,:,m].sum(),
        false_negatives=v('fn')[:,:,m].sum(),cancellations=v('cancel')[:,:,m].sum(),
        all_correct=np.mean(v('wrong')[:,:,m]==0),branch_error=np.mean(v('branch')[:,:,m]!=a['true_branch'][:,sl,:])))
    if m<3:
     for kind in ['direct','joint']:
      cv,sz=a['sets'][m,kind];cc,ss=cv[:,sl,j],sz[:,sl,j]
      avg,cs,cl,ch=CI(cc.mean(1))
      sets.append(dict(**base,method=name,kind=kind,margin=margin(name,kind),covered=int(cc.sum()),coverage=cc.mean(),
         coverage_se=cs,central_size=ss.mean(),size_se=ss.mean(1).std(ddof=1)/math.sqrt(n),size17=(ss==17).sum()))
   q=v('D');u=q.mean(1);ctrl=v('ae')[:,:,1].mean()
   for label,vec in [('shared_minus_refined',u),('change_from_common',u-a['D'][:,sl,0].mean(1))]:
    if label=='change_from_common' and r==1:continue
    delta,se,lo,hi=CI(vec)
    extra={k:'' for k in ['boot_lo','boot_hi','lo7','hi7','lo11','hi11','lo13','hi13']}
    if g=='all':
     extra['boot_lo'],extra['boot_hi']=np.quantile((weight@vec)/n,[.025,.975])
     if typ=='main':extra['lo7'],extra['hi7']=CI(vec,7)[2:]
     if typ!='exploratory':extra['lo11'],extra['hi11']=CI(vec,11)[2:]
     extra['lo13'],extra['hi13']=CI(vec,13)[2:]
    first=label=='shared_minus_refined'
    contrasts.append(dict(**base,contrast=label,diff=delta,se=se,lo=lo,hi=hi,**extra,
        relative_reduction=-delta/ctrl if first else '',better=(q<0).sum() if first else '',
        equal=(q==0).sum() if first else '',worse=(q>0).sum() if first else ''))
   ref=v('pair_bad')[:,:,1];shr=v('pair_bad')[:,:,2]
   change=int((shr&~ref).sum()-(ref&~shr).sum())
   cancel=int((v('cancel')[:,:,2]-v('cancel')[:,:,1]).sum())
   assert change-2*cancel==q.sum()
   for metric in ['wrong','sep','exact','err','width','average_width']:
    vec=(v(metric)[:,:,2].astype(float)-v(metric)[:,:,1].astype(float)).mean(1)
    m,se,lo,hi=CI(vec)
    mechanism.append(dict(**base,metric=metric,delta=m,se=se,lo=lo,hi=hi,corrected=int((ref&~shr).sum()),
                           lost=int((shr&~ref).sum()),net_pair_errors=change,net_cancellations=cancel,net_abs_error=int(q.sum())))
   sd=v('shared');bd=v('budget')
   diag=dict(**base,calls=sd[...,2].mean(),min_calls=int(sd[...,2].min()),max_calls=int(sd[...,2].max()),
       mismatches=(bd[...,0]!=bd[...,1]).sum(),median_fallback=int(sd[...,7].sum()))
   for k,key in enumerate(['limit','small_step','small_gain','no_descent','invalid_curvature']):diag[key]=(sd[...,4]==k).sum()
   assert sum((sd[...,4]==k).sum() for k in range(5))==base['fields']
   diagn.append(diag)
  for i in range(n):
   trials.append(dict(trial=i,rho=r,**dict(zip(methods,a['ae'][i,:,j,:].mean(0))),delta=a['D'][i,:,j].mean(),
             change=(a['D'][i,:,j]-a['D'][i,:,0]).mean(),within_eta_rms=par[i].std(),mean_eta=par[i].mean()))
   for l,law in enumerate(laws):
    counts.append(dict(trial=i,law=law,rho=r,truth=a['k'][i,l,0,0],**dict(zip(methods,a['pred'][i,l,j,:])),
            delta=a['D'][i,l,j],refits=int(a['shared'][i,l,j,2]),status=int(a['shared'][i,l,j,4]),
            shared_eta=a['shared'][i,l,j,0],pixel_hash=a['pixel_hash'][i,l,j]))
 for key,rows in [('metrics',metrics),('contrasts',contrasts),('coverage',sets),('solver',diagn),('widths',physical),
      ('trials',trials),('counts',counts),('decomposition',mechanism)]:write(key,rows,dest)
 for row in contrasts:
  if row['group']=='all':print(row['rho'],row['contrast'],*[round(row[k],6) for k in ('diff','lo','hi','lo13','hi13')])
if __name__=='__main__':
 from error_profile import summarize
 a=derive(read());analyze(a);summarize(a)
