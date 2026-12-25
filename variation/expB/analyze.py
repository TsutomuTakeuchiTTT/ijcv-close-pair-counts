"""Recompute all tables from saved Experiment B trials, using no fitting library."""
from pathlib import Path
import numpy as np
import json, csv, hashlib
from scipy.stats import t as tdist
base=Path(__file__).resolve().parent
plan=json.loads((base/'plan.json').read_text())
methods=plan['methods']
laws=['P04','I04','C04','P08','I08','C08']
contrasts={
 'B_shared':(3,1),
 'B_refined':(2,0),
 'PSF_selected':(3,2),
 'PSF_random':(1,0),
 'interaction':(3,2,1,0),
 'combined':(3,0)}
def write(name,rows):
 with (base/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(n=None):
 if n is None:n=plan['trials']
 rows=[]
 for i in range(n):
  with np.load(base/f'fields/{i:04d}.npz') as z:
   assert z['phase']==plan['phase'] and np.all(z['trial']==i) and (z['law']==np.arange(6)).all()
   assert z['plan']==hashlib.sha256((base/'plan.json').read_bytes()).hexdigest()
   rows.append({k:z[k] for k in z.files if k not in ['phase','trial','law','plan']})
 a={k:np.stack([r[k] for r in rows]) for k in rows[0]}
 assert all(np.isfinite(v).all() for k,v in a.items() if k!='pixel_hash')
 assert np.unique(a['pixel_hash']).size==6*n
 assert a['truth'].shape==(n,6,16)
 assert np.all((a['truth']>=.4)&(a['truth']<=.5))
 # The brighter-source ordering can reverse a torus displacement and shift its final bits.
 assert np.max(abs(a['truth'][:,[1,4]]-a['truth'][:,[2,5]]))<1e-13
 assert np.array_equal(a['truth'][:,[1,4]]<.45,a['truth'][:,[2,5]]<.45)
 assert np.all(a['true_eta'][:,:1]==a['true_eta'])
 assert (a['budget'][...,0]==a['budget'][...,1]).all() and (a['budget'][...,0]==a['shared'][...,2]).all() and (a['budget'][...,3]==24).all()
 assert (a['eta'][:,:,:,2,:]==a['shared'][...,0,None]).all()
 for k in ('delta','eta','branch','neighbors'):
  a[k]=a[k][:,:,:,1:,:].reshape(n,6,4,16)
 a['y']=a['truth']<.45;a['classhat']=a['delta']<.45
 a['k']=a['y'].sum(-1);a['pred']=a['classhat'].sum(-1)
 a['err']=a['pred']-a['k'][...,None];a['ae']=abs(a['err'])
 a['bad']=a['classhat']!=a['y'][:,:,None,:]
 return a

def diff(x,ix):
 d=x[:,:,ix[0]]-x[:,:,ix[1]]
 if len(ix)==4:d=d-(x[:,:,ix[2]]-x[:,:,ix[3]])
 return d
def stats(x):
 y=x.mean(1)
 se=y.std(ddof=1)/np.sqrt(y.size)
 lo,hi=y.mean()+tdist.ppf([.025,.975],y.size-1)*se
 return y.mean(),se,lo,hi
def choose(a):
 ans=[('field',0,5,-1,-1,-1)]
 for label in ['B_shared','PSF_selected']:
  to,fr=contrasts[label]
  d=diff(a['ae'],(to,fr))
  for sgn,key in [(-1,'better'),(1,'worse')]:
   loc=np.argwhere(d*sgn>0)
   if len(loc):
    i,l=loc[0]
    candidates=np.flatnonzero((a['bad'][i,l,to].astype(int)-a['bad'][i,l,fr])*sgn>0)
    assert len(candidates)
    ans.append((label+'_'+key,int(i),int(l),int(candidates[0]),fr,to))
 return ans
def analyze(a):
 n=len(a['k'])
 assert n==plan['trials']
 ae=a['ae'];err=a['err'];k=a['k'];y=a['y'];bad=a['bad'];x=a['delta'];z=a['eta']
 fp=(a['classhat'] & ~y[:,:,None,:]).sum(-1)
 fn=(~a['classhat'] & y[:,:,None,:]).sum(-1)
 sep=abs(x-a['truth'][:,:,None,:]).mean(-1)
 eta=abs(z-a['true_eta'][:,:,None,None]).mean(-1)
 eta2=((z-a['true_eta'][:,:,None,None])**2).mean(-1)
 assert np.array_equal(err,fp-fn) and np.array_equal(ae,fp+fn-2*np.minimum(fp,fn))
 out=[];pair=[];terms=[];events=[];diagn=[]
 groups=[('all',slice(None)),('low',slice(0,3)),('high',slice(3,6))]+[(s,slice(i,i+1)) for i,s in enumerate(laws)]
 # percentile resampling with the same index array for each paired contrast
 rng=np.random.default_rng(2201256)
 idx=rng.integers(0,n,(20000,n))
 measures=dict(count_mae=ae,separation_mae=sep,PSF_eta_mae=eta,pair_error=bad.mean(-1),bias=err,exact=(ae==0).astype(int))
 for name,li in groups:
  for j,method in enumerate(methods):
   mask=(slice(None),li,j);v=ae[mask];b=bad[mask].sum(-1);m,se,lo,hi=stats(v)
   out.append(dict(group=name,method=method,fields=v.size,mae=m,se=se,lo=lo,hi=hi,
    signed_bias=err[mask].mean(),exact=(v==0).mean(),all_correct=(b==0).mean(),
    exact_despite_errors=((v==0)&(b>0)).mean(),false_positive=fp[mask].sum(),false_negative=fn[mask].sum(),
    cancellations=np.minimum(fp[mask],fn[mask]).sum(),pair_error=b.mean()/16,
    separation_mae=sep[mask].mean(),eta_mae=eta[mask].mean(),eta_rmse=np.sqrt(eta2[mask].mean())))
  for tag,ix in contrasts.items():
   d=diff(ae,ix)[:,li]
   m,se,lo,hi=stats(d)
   if name=='all':
    boot=d.mean(1)[idx].mean(1)
    lboot,hboot=np.quantile(boot,[.025,.975])
   else:lboot=hboot=''
   row=dict(group=name,contrast=tag,n_trials=n,fields=d.size,difference=m,se=se,lo=lo,hi=hi,boot_lo=lboot,boot_hi=hboot,
    relative_reduction='',better='',tied='',worse='',count_changed='',pair_corrected='',pair_lost='')
   if len(ix)==2:
    to,fr=ix
    bt=bad[:,li,to];bf=bad[:,li,fr]
    row.update(relative_reduction=-m/ae[:,li,fr].mean(),better=int((d<0).sum()),tied=int((d==0).sum()),worse=int((d>0).sum()),
     count_changed=int((a['pred'][:,li,to]!=a['pred'][:,li,fr]).sum()),pair_corrected=int((bf & ~bt).sum()),pair_lost=int((bt & ~bf).sum()))
    if name=='all':
     for e in range(-int(abs(d).max()),int(abs(d).max())+1):
      events.append(dict(contrast=tag,delta_abs_error=e,fields=int((d==e).sum()),sum_abs_error_change=e*int((d==e).sum())))
   pair.append(row)
   for metric,vals in measures.items():
    m,se,lo,hi=stats(diff(vals,ix)[:,li])
    terms.append(dict(group=name,contrast=tag,metric=metric,difference=m,se=se,lo=lo,hi=hi))
  for j,bg in enumerate(('random','selected')):
   sd=a['shared'][:,li,j];bd=a['budget'][:,li,j]
   diagn.append(dict(group=name,background=bg,n=sd.shape[0]*sd.shape[1],mean_calls=sd[...,2].mean(),
    min_calls=sd[...,2].min(),max_calls=sd[...,2].max(),call_mismatch=(sd[...,2]!=bd[...,1]).sum(),
    **{k:int((sd[...,4]==h).sum()) for h,k in enumerate(['iteration_limit','eta_step_small','objective_gain_small','no_decreasing_profile_step','invalid_profile_curvature'])}))
 write('cells',out);write('contrasts',pair);write('metrics',terms);write('solver',diagn);write('events',events)
 trials=[dict(trial=t,**{methods[j]:ae[t,:,j].mean() for j in range(4)},**{tag:diff(ae,ix)[t].mean() for tag,ix in contrasts.items()}) for t in range(n)]
 write('trials',trials)
 raw=[]
 for i in range(n):
  for l,law in enumerate(laws):
   r=dict(trial=i,law=law,truth=int(k[i,l]),**{m:int(a['pred'][i,l,j]) for j,m in enumerate(methods)})
   r.update(refits_R=int(a['shared'][i,l,0,2]),refits_S=int(a['shared'][i,l,1,2]),pixel_sha256=a['pixel_hash'][i,l])
   raw.append(r)
 write('counts',raw)
 ex=[]
 for tag,i,l,q,fr,to in choose(a):
  for u in range(16):
   r=dict(example=tag,trial=i,law=laws[l],stamp=u+1,focus=int(q==u),truth=a['truth'][i,l,u])
   r.update({m:x[i,l,j,u] for j,m in enumerate(methods)})
   ex.append(r)
 write('examples',ex)
 for r in pair[:6]:print(r)
 print('examples',choose(a))
if __name__=='__main__':analyze(read())
