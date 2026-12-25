"""Exploratory paired losses and flux-stratified errors. Uses stored optical predictions."""
import argparse
import csv
from pathlib import Path
from run_ijcv import mp, np, sv, nn, spec, hashlib, root, verify
from scipy.stats import t as student

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, default=root / 'artifacts')
parser.add_argument('--workers', type=int, default=2)
args = parser.parse_args()
out = args.out / 'diagnostics'
out.mkdir(exist_ok=True, parents=True)
names=[f'{model}{seed}' for seed in [36036,36037,36038] for model in ['mlp','sets','zero']]
nets=[nn.loadmodel(root/'ij'/(n+'.npz')) for n in names]
def one(key):
 ph,i=key
 with np.load(args.out/f'bank/{ph}/{i:04d}.npz') as f:
  truth=f['truth'];pixels=f['pixel_hash'];probs=f['probs'];pred=f['pred']
 geo={};images=[];meta=[]
 for j,(d,mu,flag) in enumerate(spec['laws']):
  if (d,mu) not in geo:geo[d,mu]=sv.geometry(ph,i,d,mu)
  a,info,_=sv.inputs(ph,i,d,mu,bool(flag),geo[d,mu])
  px=np.ascontiguousarray(sv.render(a,*spec['settings'])[:,1]).reshape(16,169)
  assert hashlib.sha256(px.tobytes()).hexdigest()==pixels[j] and np.array_equal(info['delta'],truth[j])
  images.append(px)
  meta.append([info['branch'],info['third']])
 p=np.stack([nn.predict(net,np.stack(images)) for net in nets],axis=1)
 assert np.allclose(probs,p[:,:2],rtol=0,atol=1.e-12)
 assert np.array_equal(np.floor(probs.sum(-1)+.5),np.floor(p[:,:2].sum(-1)+.5))
 return p,truth,np.array(meta),pred[:,4:6]
def summary(a):
 x=a.mean(1)
 m=x.mean();se=x.std(ddof=1)/np.sqrt(len(x))
 return [m,*list(m+se*student.ppf([.025,.975],len(x)-1))]
if __name__=='__main__':
 verify()
 rows=[];pairs=[];stamps=[]
 with mp.get_context('fork').Pool(args.workers) as pool:
  for ph,n in [(2102,1024),(2103,512)]:
   data=[]
   for i,row in enumerate(pool.imap(one,[(ph,i) for i in range(n)]),1):
    data.append(row)
    if i%128==0: print(ph,i,flush=True)
   p,y,meta,pred=map(np.stack,zip(*data))
   Y=y[:,:,None,:]<.45
   e=p-Y
   k=Y.sum(-1);ae=abs(np.floor(p.sum(-1)+.5)-k)
   bce=-np.where(Y,np.log(p),np.log1p(-p)).mean(-1)
   mse=(e**2).sum(-1);total=e.sum(-1)**2
   for j,model in enumerate(names):
    rows.append([ph,model,*[x[:,:,j].mean() for x in (ae,bce,mse,total-mse,total)]])
   for j in [0,3,6]:
    for ref in [j,j+2]:
     pairs.append([ph,names[j+1],names[ref],*summary(ae[:,:,j+1]-ae[:,:,ref]),*summary(bce[:,:,j+1]-bce[:,:,ref])])
   for j in range(3):
    mask=meta[:,:,0]==j
    for h in [0,1]:
     err=pred[:,:,h]-y
     wrong=(pred[:,:,h]<.45)!=(y<.45)
     stamps.append([ph,['faint-faint','mixed','bright-bright'][j],['refined','shared'][h],mask.sum(),abs(err[mask]).mean(),wrong[mask].mean()])
 for key,header,rr in [('models','phase model count_mae pair_bce sum_pair_mse cross_terms soft_count_mse',rows),('paired','phase model reference diff_mae lo95 hi95 diff_bce lo95_bce hi95_bce',pairs),('branches','phase branch hybrid n sep_mae pair_error',stamps)]:
  with (out/('network_'+key+'.csv')).open('w',newline='') as f:
   w=csv.writer(f);w.writerow(header.split());w.writerows(rr)
