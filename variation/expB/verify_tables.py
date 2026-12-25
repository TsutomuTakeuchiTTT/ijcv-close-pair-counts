"""Independent integer recount, inference and checks of raw switches. No fitting."""
import numpy as np,csv,json,math,statistics,hashlib
from pathlib import Path
from scipy.stats import t as student
base=Path(__file__).resolve().parent
def table(name):
 with (base/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def check():
 spec=json.loads((base/'plan.json').read_text())
 n=spec['trials'];names=spec['methods']
 assert len(table('counts'))==6*n
 laws=['P04','I04','C04','P08','I08','C08']
 scores=[]; maec=[];changes=[];diffs=[];same=0
 max_delta=0.
 counts=table('counts')
 for i in range(n):
  with np.load(base/'fields'/f'{i:04d}.npz') as z:
   tr=z['truth'];d=z['delta'];sd=z['shared'];bd=z['budget'];ph=z['pixel_hash']
   for u,v in [(1,2),(4,5)]:
    max_delta=max(max_delta,max(abs(tr[u]-tr[v])))
   for l in range(6):
    assert all(sd[l,:,2]==bd[l,:,1])
    assert all(bd[l,:,0]==bd[l,:,1])
    same+=int(bd[l,0,0]==bd[l,1,0])
    rec=counts[6*i+l]
    assert int(rec['trial'])==i and rec['law']==laws[l] and ph[l]==rec['pixel_sha256']
    y=np.asarray([tr[l]]+[d[l,b,j] for b,j in [(0,1),(0,2),(1,1),(1,2)]])
    k=[int(np.searchsorted(np.sort(w),.45,side='left')) for w in y]
    assert k==[int(rec[key]) for key in ['truth']+names]
    v,w,x,q=[abs(s-k[0]) for s in k[1:]]
    maec.append([v,w,x,q])
    scores.append([q-w,x-v,q-x,w-v,(q-w)-(x-v),q-v])
    changes.append([k[4]-k[2],k[3]-k[1],k[4]-k[3],k[2]-k[1],k[4]-k[1]])
    diffs.append((bd[l,1,0]-bd[l,0,0]))
 assert max_delta<1.e-13
 print('Max Cox ordering roundoff',max_delta)
 assert len(table('cells'))==36
 for j,row in enumerate(table('cells')[:4]):
  assert row['method']==names[j]
  assert float(row['mae'])==sum(v[j] for v in maec)/(n*6)
 cs=table('contrasts')
 for k,row in enumerate(cs[:6]):
  seq=[v[k] for v in scores]
  trials=[sum(seq[i:i+6])/6 for i in range(0,len(seq),6)]
  m=statistics.mean(trials);se=statistics.stdev(trials)/math.sqrt(n)
  r=student.isf(.025,n-1)*se
  for field,expected in zip(('difference','se','lo','hi'),(m,se,m-r,m+r)):
   assert abs(float(row[field])-expected)<1.e-12
  if k!=4:
   for s,field in [(-1,'better'),(0,'tied'),(1,'worse')]:
    assert sum((v>0)-(v<0)==s for v in seq)==int(row[field])
   assert sum(v[k if k<4 else 4]!=0 for v in changes)==int(row['count_changed'])
 print('Matched refits within each background, fields',len(counts))
 print('Identical schedules between backgrounds',same,'of',len(counts))
 print('Mean abs change in calls between backgrounds',statistics.mean(map(abs,diffs)))
 print('Integer recount and trial CIs verified for all four cells and six overall contrasts')
 for r in table('examples'):
  if int(r['focus'])!=1:continue
  idx=laws.index(r['law']);t=int(r['trial'])
  j=0 if r['example'].startswith('B') else 2
  ix=6*t+idx
  sign=-1 if r['example'].endswith('better') else 1
  assert scores[ix][j]*sign>0 and all(s[j]*sign<=0 for s in scores[:ix])
  with np.load(base/f'fields/{t:04d}.npz') as z:
   tr=z['truth'][idx]<.45
   after=z['delta'][idx,1,2]<.45
   before=(z['delta'][idx,0,2] if j==0 else z['delta'][idx,1,1])<.45
   focus=next(k for k in range(16) if (int(after[k]!=tr[k])-int(before[k]!=tr[k]))*sign>0)
   assert focus+1==int(r['stamp'])
 print('All four example choices match specified order.')
if __name__=='__main__':check()
