"""Exploratory post-hoc count set diagnostics with the same fitted separations."""
import argparse
import numpy as np
from scipy.stats import t,binom
from pathlib import Path
import json,csv
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'artifacts')
args = parser.parse_args()
out = args.out / 'diagnostics'
out.mkdir(exist_ok=True, parents=True)
m=json.loads((args.out/'margins.json').read_text())
assert m['order'][5]=='hybrid_shared_direct' and m['order'][11]=='hybrid_shared_joint'
print('Calibration tail',binom.sf(997,1024,.95))
def read(ph,i):
 with np.load(args.out/('bank/%s/%04d.npz'%(ph,i))) as z:
  assert int(z['phase'])==ph and int(z['trial'])==i
  return z['pred'][:,5],z['pred'][:,4],z['truth'],z['probs']
tau=np.array([.44,.45,.46])[None,None,:,None]
def load(ph,n):
 x,r,y,p=map(np.array,zip(*(read(ph,i) for i in range(n))))
 k=(y[:,:,None,:]<tau).sum(-1)
 h=(x[:,:,None,:]<tau).sum(-1)
 er=abs(k-h)
 return x,r,y,p,k,h,er
sizes=[];contrasts=[];results=[]
decomp=[]
for ph,n in [(2101,1024),(2102,1024),(2103,512)]:
 x,r,y,p,k,h,er=load(ph,n)
 if ph==2101:
  qa=np.sort(er.max(-1),axis=0)[997]
  q=qa.max()
  q1=np.sort(er[:,:,1],axis=0)[997].max()
  print('Exploratory maximum count-error radii',qa,q)
  assert q1==m['common'][13]
  continue
 a=k[:,:,1];b=h[:,:,1]
 def ci(name,z):
  d=z.mean(axis=1)
  se=d.std(ddof=1)/np.sqrt(n)
  lo,hi=d.mean()+t.ppf([.025,.975],n-1)*se
  contrasts.append(dict(phase=ph,measure=name,difference=d.mean(),se=se,lower=lo,upper=hi))
 def avg(Li):
  diff=x[:,:,None,:]-tau
  l=(diff<-Li).sum(-1);u=(diff<=Li).sum(-1)
  return ((l<=k)&(k<=u)),u-l+1
 di,sz=avg(m['common'][5]);di=di[...,1];sz=sz[...,1]
 dj,szj=avg(m['common'][11])
 ab=er[...,1]<=q1;sa=np.minimum(b+q1,16)-np.maximum(0,b-q1)+1
 aj=(er.max(-1)<=q);saj=np.minimum(h+q,16)-np.maximum(0,h-q)+1
 for name,inc,size in [('direct',di,sz[...,None]),('abs',ab,sa[...,None]),('direct_joint',dj.all(-1),szj),('abs_joint',aj,saj)]:
  results.append(dict(phase=ph,procedure=name,hits=inc.sum(),n=inc.size,coverage=inc.mean(),size_center=size[...,size.shape[-1]//2].mean(),size_average=size.mean(),min_law_coverage=inc.mean(0).min()))
 ci('direct_minus_abs_joint_center_size',szj[:,:,1]-saj[:,:,1])
 for j in range(3):ci('direct_minus_abs_joint_size_'+str(j),szj[:,:,j]-saj[:,:,j])
 for method,pred in [('refined',r),('shared',x)]:
  e=(pred<.45).astype(int)-(y<.45)
  v=(e**2).sum(-1);w=(e.sum(-1))**2
  decomp.append(dict(phase=ph,method=method,errors_per_field=v.mean(),cross=w.mean()-v.mean(),count_mse=w.mean(),count_mae=abs(e.sum(-1)).mean(),exact=(w==0).mean(),wrong_but_exact=((w==0)&(v>0)).mean(),no_errors=(v==0).mean(),one_or_more_errors=(v>0).mean()))
 ci('direct_minus_abs_coverage',di.astype(float)-ab);ci('direct_minus_abs_size',sz-sa)
 ci('direct_minus_abs_joint_coverage',dj.all(-1).astype(float)-aj);ci('direct_minus_abs_joint_mean_size',szj.mean(-1)-saj.mean(-1))
 mlp,sets=np.moveaxis(abs(np.floor(.5+p.sum(-1))-a[:,:,None]),-1,0)
 ci('DeepSets_minus_MLP_MAE',sets-mlp)
 for desc,mask in [(str(j),sz==j) for j in range(1,18)]+[('1-3',sz<=3),('4-7',(sz>=4)&(sz<=7)),('8-17',sz>=8)]:
  sizes.append(dict(phase=ph,direct_set_size=desc,fields=mask.sum(),direct_hits=di[mask].sum(),absolute_hits=ab[mask].sum(),direct_coverage=di[mask].mean() if mask.any() else '',absolute_coverage=ab[mask].mean() if mask.any() else '',mae=er[...,1][mask].mean() if mask.any() else ''))
 d=abs(a-b)-abs(a-(r<.45).sum(-1))
 ci('shared_minus_refined_MAE',d)
 print(ph,'bootstrap percentile interval',np.quantile(np.random.default_rng(322).choice(d.mean(1),size=(10000,n)).mean(1),[.025,.975]))
for name,rows in [('decomposition',decomp),('by_size',sizes),('contrasts',contrasts),('sets',results)]:
 with open(out/f'IJCV_v08_review_{name}.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
