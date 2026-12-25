"""Save only trial 0, coupled Cox at density 0.08. This uses no predictions in choosing the field."""
from run import *
def show():
 check()
 lev=seq+json.loads((base/'addendum.json').read_text())['rho']+[.99]
 args,info,cat=sv.inputs(phase,0,*spec['laws'][5])
 z=np.random.default_rng([spec['seed']+10,phase,0]).standard_normal(2)[0]
 zi=np.random.default_rng([spec['seed']+plan['innovation_key'],phase,0]).standard_normal(16)
 res={}
 for r in lev:
  args[0][:,5]=.05*(2*ndtr(np.sqrt(r)*z+np.sqrt(1.-r)*zi)-1)
  y=np.ascontiguousarray(sv.render(args,w,E)[:,1])
  res[str(int(100*r))]=y
 np.savez_compressed(base/'figure_bank.npz',**res)
 print('Range of shown pixels',min(x.min() for x in res.values()),max(x.max() for x in res.values()))
if __name__=='__main__': show()
