"""Azimuthal summary of the two training moment pairs on the 13 by 13 grid."""
from pathlib import Path
import numpy as np,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
base=Path(__file__).resolve().parent
def profile():
 Y,X=np.mgrid[-6:7,-6:7]
 r=np.rint(np.hypot(X,Y)).astype(int).ravel()
 data=[dict(r=i,pixels=int((r==i).sum())) for i in range(9)]
 for b,label in enumerate(['random','selected']):
  with np.load(base/(label+'.npz')) as z:
   mean=z['pooled_mean'][0,0];cov=z['pooled_cov'][0,0]
   for i in range(9):
    data[i][label+'_mean']=mean[r==i].mean()
    data[i][label+'_rms_sd']=np.sqrt(np.diag(cov)[r==i].mean())
 with (base/'far_profile.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.8,'pdf.fonttype':42,'mathtext.fontset':'dejavusans',
  'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'ytick.labelsize':7.9,'xtick.labelsize':7.9})
if __name__=='__main__':profile()
