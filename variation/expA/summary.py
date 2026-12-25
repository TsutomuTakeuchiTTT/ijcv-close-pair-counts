"""Portable single-table summary. Fraction columns are on a 0-1 scale except where marked pct."""
from values import *
with (base/'IJCV_A_2202_summary.csv').open('w',newline='') as f:
 for i,r in enumerate(R):
  x=W[r];y=C[r];v=V.get(r,{})
  row=dict(grid=y['grid'],rho=r,law_count=6,trials=int(y['trials']),fields=int(y['fields']),
    width_corr=x['theory_corr'],rms_pct_theory=100*x['theory_field_spread'],rms_pct_observed=100*x['observed_field_spread'],
    local_mae=m(r,'local'),refined_mae=m(r,'refined'),shared_mae=m(r,'shared'),known_mae=m(r,'known'),
    delta=y['diff'],ci_low=y['lo'],ci_high=y['hi'],ci_low_7=y['lo7'],ci_high_7=y['hi7'],
    ci_low_13=y['lo13'],ci_high_13=y['hi13'],bootstrap_low=y['boot_lo'],bootstrap_high=y['boot_hi'],
    change_pct=-100*y['relative_reduction'],from_common=v.get('diff',0.),from_common_low=v.get('lo',''),from_common_high=v.get('hi',''),
    improved=int(y['better']),unchanged=int(y['equal']),worsened=int(y['worse']))
  for mm in ['refined','shared']:
   for key in ['separation_mae','pair_error','eta_rmse','field_mean_eta_rmse','bias','exact']:row[mm+'_'+key]=m(r,mm,key)
   for kind in ['direct','joint']:
    for k in ['coverage','central_size']:row[mm+'_'+kind+'_'+k]=coverage(r,mm,k,kind)
  row['avg_calls']=S[r]['calls'];row['call_mismatches']=int(S[r]['mismatches'])
  if i==0:w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader()
  w.writerow(row)
