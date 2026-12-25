"""Independent recount. Use sorted separations and invert the minimum covering scores.
Use trial sums of integers and an independent confidence interval path. No imports from analyze.py.
"""
from pathlib import Path
from statistics import mean,stdev
from scipy.stats import t as student
import numpy as np,json,csv,sys,math
base=Path(__file__).resolve().parent
def records(name,out):
 with (out/(name+'.csv')).open() as h:return list(csv.DictReader(h))
def near(v,r,key,tol=2.e-12):
 assert abs(v-float(r[key]))<tol,(key,v,r[key])
def kcount(x,cut):
 # Count strict events by binary searching the sorted separation estimates.
 return np.apply_along_axis(lambda z: np.searchsorted(z,cut,side='left'),-1,x)
def scores(x,cut):
 # For every possible count 0..16, compute the required margin.
 z=np.zeros(x.shape[:-1]+(1,))
 return np.maximum(np.concatenate([z,x-cut],axis=-1),np.concatenate([cut-x,z],axis=-1))
def check(dir=base,n=256,small=False):
 methods=['local','refined','shared','known']
 laws=['P04','I04','C04','P08','I08','C08']
 cal=json.loads((base/'IJCV_2101_margins.json').read_text())
 L={k:max(v) for k,v in zip(cal['order'],zip(*cal['rank_by_law']))}
 metrics=records('metrics',dir);comp=records('contrasts',dir);cov=records('coverage',dir);cnt=records('counts',dir)
 physical=records('widths',dir)
 countcheck={(int(r['trial']),r['law'],float(r['rho'])):r for r in cnt}
 rhos=[1,.75,.50,0] if small else [1,.99,.95,.9,.75,.5,0]
 truth=[];x=[];width=[];actual=[]
 for i in range(n):
  with np.load(base/'fields'/f'{i:04d}.npz') as b:
   truth.append(b['truth'])
   if not small:
    with np.load(base/'fine'/f'{i:04d}.npz') as f,np.load(base/'small'/f'{i:04d}.npz') as g:
     for key,store in zip(['delta','eta','true_eta'],[x,width,actual]):store.append(np.take(np.concatenate((b[key],f[key],g[key]),axis=1),[0,6,4,5,1,2,3],axis=1))
   else:
    for key,store in zip(['delta','eta','true_eta'],[x,width,actual]):store.append(b[key])
 truth=np.stack(truth);x=np.stack(x);width=np.stack(width);actual=np.stack(actual)
 assert np.array_equal(actual,width[...,3,:])
 assert np.array_equal(actual,actual[:,[0]*6])
 assert np.max(np.ptp(actual[:,:,0],axis=-1))==0.
 assert np.all(np.ptp(actual[:,:,1:],axis=-1)>0)
 ordered=np.sort(x,axis=-1);y=np.sort(truth)
 k=kcount(y,.45);prediction=kcount(ordered,.45);loss=abs(prediction-k[:,:,None,None])
 assert loss.shape==(n,6,len(rhos),4)
 for i in range(n):
  for j,g in enumerate(laws):
   for a,r in enumerate(rhos):
    row=countcheck[i,g,r];assert int(row['truth'])==k[i,j]
    assert list(prediction[i,j,a])==[int(row[m]) for m in methods]
 print('Counts verified',prediction.size,'truth, local, refined, shared and known-width entries per field',flush=True)
 e=loss[:,:,:,2]-loss[:,:,:,1]
 samples=np.random.default_rng(2202256).integers(0,n,(20000,n))
 for r in comp:
  g=r['group'];j=rhos.index(float(r['rho']))
  sl={'all':slice(None),'low':slice(3),'high':slice(3,None)}.get(g)
  if sl is None:sl=[laws.index(g)]
  q=e[:,sl,j].copy()
  if r['contrast']=='change_from_common':q-=e[:,sl,0]
  else:
   assert [int(r[k]) for k in ['better','equal','worse']]==[(q<0).sum(),(q==0).sum(),(q>0).sum()]
  trials=list(map(float,q.sum(1)/q.shape[1]))
  m=mean(trials);se=stdev(trials)/math.sqrt(n)
  near(m,r,'diff');near(se,r,'se')
  for suffix,scale in [('',1),('7',7),('11',11),('13',13)]:
   if r['hi'+suffix]:
    h=student.isf(.025/scale,n-1)*se
    near(m-h,r,'lo'+suffix);near(m+h,r,'hi'+suffix)
  if r['boot_lo']:
   boots=np.take(trials,samples).mean(axis=1)
   near(np.percentile(boots,2.5),r,'boot_lo');near(np.percentile(boots,97.5),r,'boot_hi')
 print('Paired contrasts, tail probabilities and trial resampling',len(comp),'rows OK',flush=True)
 for r in metrics:
  if r['group']!='all':continue
  j=rhos.index(float(r['rho']));m=methods.index(r['method'])
  near(loss[:,:,j,m].sum()/(6*n),r,'mae')
  near(np.count_nonzero(loss[:,:,j,m]==0)/(6*n),r,'exact')
  near(np.linalg.norm(width[:,:,j,m]-actual[:,:,j])/math.sqrt(n*96),r,'eta_rmse')
  near(np.count_nonzero((x[:,:,j,m]<.45)^(truth<.45))/(96*n),r,'pair_error')
  near(np.mean(abs(x[:,:,j,m]-truth)),r,'separation_mae')
  near(np.linalg.norm((width[:,:,j,m]-actual[:,:,j]).mean(-1))/math.sqrt(n*6),r,'field_mean_eta_rmse')
 for j,r in enumerate(physical):
  near(np.sqrt(np.mean(((actual[:,:,j,:,None]-actual[:,:,j,None,:])**2)*.5)),r,'observed_field_spread')
 for r in cov:
  if r['group']!='all':continue
  j=rhos.index(float(r['rho']));m=methods.index(r['method'])
  thresh=L['hybrid_'+methods[m]+'_'+r['kind']]
  near(thresh,r,'margin')
  ss=[]
  for cut in ([.45] if r['kind']=='direct' else [.44,.45,.46]):
   sc=scores(ordered[:,:,j,m],cut)
   truth_k=kcount(y,cut)
   ss.append(np.take_along_axis(sc,truth_k[...,None],axis=-1)[...,0])
   if cut==.45:near(np.count_nonzero(sc<=thresh)/(6*n),r,'central_size')
  assert np.count_nonzero(np.maximum.reduce(ss)<=thresh)==int(r['covered'])
 print('Order statistics, width RMSE, per-stamp errors, empirical coverage and size verified.',flush=True)
if __name__=='__main__':check()
