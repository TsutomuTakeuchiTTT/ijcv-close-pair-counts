"""Descriptive secondary analysis motivated by the interim supplementary check.
The three thresholds (.44, .45, .46) are inherited from v08. No change in estimators.
"""
from analyze import *
def summarize(v,where=d):
 rows=[];gap=[]
 for j,r in enumerate(v['rho']):
  tru=v['truth']
  band=(tru>=.44)&(tru<.46)
  absolute_width=abs(v['eta'][:,:,j]-v['true_eta'][:,:,j,None,:])
  absolute_delta=abs(v['delta'][:,:,j]-tru[:,:,None,:])
  bad=v['pair_bad'][:,:,j]
  for tag,selected in [('all',np.ones_like(band)),('central',band),('outer',~band)]:
   for mi in [1,2]:
    ew=absolute_width[:,:,mi,:][selected];ed=absolute_delta[:,:,mi,:][selected];err=bad[:,:,mi,:][selected]
    row=dict(rho=r,method=methods[mi],band=tag,n=len(ew),wrong=int(err.sum()),rate=err.mean())
    for label,X in [('width',ew),('separation',ed)]:
     row[label+'_mae']=X.mean()
     row[label+'_rmse']=np.sqrt(np.mean(X**2))
     for p in [50,95,99]:row[label+'_p'+str(p)]=np.percentile(X,p)
     row[label+'_abs_sd']=X.std()
     assert abs(row[label+'_rmse']**2-X.mean()**2-X.var())<1e-14
    rows.append(row)
   if tag=='all':
    for label,A in [('width_absolute',absolute_width),('width_squared',absolute_width**2),
     ('separation_absolute',absolute_delta),('separation_squared',absolute_delta**2),('error_rate',bad.astype(float))]:
     mu,se,lo,hi=CI((A[:,:,2]-A[:,:,1]).mean((1,2)))
     gap.append(dict(rho=r,metric=label,shared_minus_refined=mu,se=se,lo=lo,hi=hi))
  assert rows[-6]['wrong']==rows[-4]['wrong']+rows[-2]['wrong']
  assert rows[-5]['wrong']==rows[-3]['wrong']+rows[-1]['wrong']
  assert rows[-5]['wrong']-rows[-6]['wrong']==(v['D'][:,:,j].sum()+2*(v['cancel'][:,:,j,2]-v['cancel'][:,:,j,1]).sum())
 write('error_profile',rows,where)
 write('error_gaps',gap,where)
if __name__=='__main__':summarize(derive(read()))
