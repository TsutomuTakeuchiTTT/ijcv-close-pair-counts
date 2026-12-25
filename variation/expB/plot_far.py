"""Full, near and far moment diagnostics on paired training catalogs."""
import numpy as np,csv
from radial_b import base,plt,profile
def plot():
 profile()
 r=np.rint(np.hypot(*np.mgrid[-6:7,-6:7])).astype(int).ravel()
 near=list(csv.DictReader((base/'near_profile.csv').open()))
 full={};far={};sd={}
 for j,tag in enumerate(['random','selected']):
  with np.load(base/(tag+'.npz')) as z:
   g=z['pooled_mean'][0,0]
   q=np.diag(z['pooled_cov'][0,0])
   b=g+np.array([float(v[tag]) for v in near])
   full[tag]=np.array([b[r==i].mean() for i in range(9)])
   far[tag]=np.array([g[r==i].mean() for i in range(9)])
   sd[tag]=np.sqrt([q[r==i].mean() for i in range(9)])
 fig,ax=plt.subplots(1,2,figsize=(7.32,2.82))
 fig.subplots_adjust(left=.102,right=.974,top=.845,bottom=.192,wspace=.335)
 for j,a in enumerate(ax):
  a.set_xlim(-.19,8.19);a.set_xticks(range(9));a.set_xlabel('Pixel radius from stamp center')
  a.grid(axis='y',color='#dbe4ea',lw=.55);a.set_axisbelow(True)
  a.text(-.19,1.095,['(a)','(b)'][j],transform=a.transAxes,weight='bold',fontsize=10)
  a.axvline(3,ls=(0,(4,3)),lw=.8,c='#485668')
  a.axhline(0,ls='-',lw=.67,c='#597085')
  a.set_ylabel('Relative change (%)')
 for j,series in enumerate([[(full,'All neighbors'),(far,'Far only')],[(sd,'Far pixel SD'),(far,'Far mean')]]):
  for i,(data,label) in enumerate(series):
   y=(data['selected']/data['random']-1)*100
   ax[j].plot(range(9),y,mfc=['white','#007568'][i],mec=['#953f0d','#007568'][i],c=['#a8450d','#007568'][i],label=label,
              marker=['o','D'][i],ls=['--','-'][i],ms=4.5,mew=1.,lw=1.25)
  ax[j].legend(loc='lower center',ncol=2,bbox_to_anchor=(.53,1.005),frameon=False,fontsize=8.45,handlelength=1.7,columnspacing=1.,handletextpad=.45,borderaxespad=.25)
 ax[0].set_ylim(-100,32);ax[1].set_ylim(-1.5,21.)
 ax[0].set_yticks([-100,-75,-50,-25,0,25]);ax[1].set_yticks([0,5,10,15,20])
 for ext in ('pdf','png'):fig.savefig(base/('IJCV_B_far.'+ext),dpi=240,bbox_inches='tight',pad_inches=.04)
 plt.close(fig)
if __name__=='__main__':plot()
