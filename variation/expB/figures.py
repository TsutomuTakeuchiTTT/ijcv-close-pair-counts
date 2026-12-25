"""Journal figures for Experiment B. No simulated image generation at plot time."""
from pathlib import Path
import numpy as np,hashlib,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from analyze import base,read,choose,laws
plt.rcParams.update({'font.size':8.3,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','pdf.fonttype':42,'ps.fonttype':42,
                     'xtick.labelsize':8,'ytick.labelsize':8,'axes.labelsize':8.6,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.65,'xtick.major.size':3,'ytick.major.size':3,'lines.solid_capstyle':'round'})
ink='#17283c';cgrey='#757d8a';cs='#007769';cr='#a64210';grid='#dce2ea';light='#e7f4f3'
palette=['#Ae6238','#ce5213','#496991','#007467']
marks=['^','o','s','D']
labs=['R refined','R shared','S refined','S shared']
norm=AsinhNorm(linear_width=40,vmin=-5,vmax=14000)
def draw(ax,im,s=None):
 assert im.shape==(13,13) and im.max()<=14000 and im.min()>=-5
 m=ax.imshow(im,origin='lower',cmap='magma',norm=norm,interpolation='none')
 if s is not None:ax.text(.035,.962,str(s),ha='left',va='top',fontsize=7.6,weight='bold',transform=ax.transAxes,color='white',bbox=dict(facecolor='#0a0a1a',edgecolor='none',pad=.6,alpha=.74))
 ax.set_xticks([]);ax.set_yticks([])
 for spine in ax.spines.values():spine.set_visible(False)
 return m
def color(fig,m,pos):
 cb=fig.colorbar(m,cax=fig.add_axes(pos))
 cb.set_ticks([0,50,200,1000,5000,14000]);cb.set_ticklabels(['0','50','200','1000','5000','14000'])
 cb.ax.tick_params(labelsize=7,pad=1.5,length=2.2)
 cb.outline.set_linewidth(.4)
def emit(fig,name):
 for ext in ['pdf','png']:
  fig.savefig(base/(name+'.'+ext),dpi=240,bbox_inches='tight',pad_inches=.035,facecolor='white')
 plt.close(fig)
def field(a,bank):
 t=0;l=5
 img=bank['t0_l5']
 fig=plt.figure(figsize=(7.36,4.25))
 fig.text(.009,.867,'(a)',weight='bold',fontsize=10,color=ink)
 fig.text(.513,.867,'(b)',weight='bold',fontsize=10,color=ink)
 h=.710;left=.01;bt=.134;w=h*4.25/7.36
 gs=fig.add_gridspec(4,4,left=left,right=left+w,top=bt+h,bottom=bt,wspace=.045,hspace=.045)
 for j in range(16):
  m=draw(fig.add_subplot(gs[j//4,j%4]),img[j],j+1)
 color(fig,m,[left+w+.009,bt,.009,h])
 ax=fig.add_axes([.558,bt,.427,h])
 y=np.arange(1,17);truth=a['truth'][t,l]
 x=a['delta'][t,l]
 ax.set_xlim(.38,.52);ax.set_ylim(16.55,.45)
 ax.axvspan(.38,.45,color='#eff7f7')
 ax.axvline(.45,c=ink,lw=.72,ls=(0,(3,2)))
 for j in range(16):
  if np.any((x[:,j]<.45)!=(truth[j]<.45)):ax.axhspan(j+.55,j+1.45,color='#f9ebd7',zorder=.2)
 ax.set_yticks(y);ax.set_xticks([.38,.40,.42,.44,.46,.48,.50,.52])
 ax.tick_params(axis='y',length=0,pad=3.2)
 ax.set_axisbelow(True);ax.grid(axis='y',lw=.5,c=grid)
 ax.spines['left'].set_color(grid)
 hh=[ax.plot(truth,y,ls='',marker='|',ms=10,c=ink,mew=1.55,label='Truth')[0]]
 for j in range(4):
  off=[-.295,-.10,.10,.295][j]
  hh.append(ax.plot(x[j],y+off,ls='',marker=marks[j],ms=3.75,mec=palette[j],mew=.82,mfc=palette[j] if j%2 else 'white',label=labs[j])[0])
 fig.legend([hh[k] for k in [0,1,3,2,4]],[hh[k].get_label() for k in [0,1,3,2,4]],ncol=5,loc='upper center',bbox_to_anchor=(.498,.984),frameon=False,columnspacing=1.25,handletextpad=.28,handlelength=1.,fontsize=8.35)
 ax.set_xlabel(r'Separation in reference FWHM units',labelpad=4)
 emit(fig,'IJCV_B_field')
def examples(a,bank):
 fig=plt.figure(figsize=(7.36,4.25))
 axes=[];first=None
 ex=choose(a)[1:];assert len(ex)==4
 for r,(tag,t,l,q,fr,to) in enumerate(ex):
  im=bank[f't{t}_l{l}'][q]
  bottom=.748-r*.209
  ax=fig.add_axes([.003,bottom,.107,.185])
  m=draw(ax,im)
  if r==0:first=m
  ax.text(-.08,.99,'('+chr(97+r)+')',weight='bold',fontsize=9.0,transform=ax.transAxes,va='top',ha='right',color=ink)
  ay=fig.add_axes([.210,bottom+.002,.395,.180])
  data=[a['truth'][t,l,q],a['delta'][t,l,fr,q],a['delta'][t,l,to,q]]
  counts=[a['k'][t,l],a['pred'][t,l,fr],a['pred'][t,l,to]]
  names=['Truth',labs[fr],labs[to]]
  xs=[None,fr,to]
  ay.axvspan(.43,.45,color='#eff7f7',zorder=0);ay.axvline(.45,c=ink,lw=.8,ls=(0,(3,2)))
  ay.set_xlim(.43,.46);ay.set_ylim(-.55,2.55);ay.set_yticks([2,1,0]);ay.set_yticklabels(names,fontsize=7.8)
  ay.set_xticks([.43,.435,.44,.445,.45,.455,.46])
  ay.set_xticklabels(['0.430','','0.440','','0.450','','0.460'] if r==3 else ['']*7)
  ay.grid(axis='y',lw=.45,c=grid);ay.tick_params(axis='y',length=0,pad=4)
  ay.spines['left'].set_visible(False)
  if r<3:ay.tick_params(axis='x',length=0);ay.spines['bottom'].set_visible(False)
  if r==3:ay.set_xlabel(r'Separation in reference FWHM units')
  if r==0:
   for px,header in [(1.17,r'$\delta$'),(1.405,'Count'),(1.643,r'$|\widehat K-K|$')]:
    ay.text(px,1.065,header,transform=ay.transAxes,ha='center',va='bottom',color=ink,fontsize=8.8)
  for j,(d,k,i) in enumerate(zip(data,counts,xs)):
   col=ink if i is None else palette[i]
   ay.plot(d,2-j,ls='',marker='|' if i is None else marks[i],ms=10 if i is None else 5.4,
          mec=col,mew=1.6 if i is None else 1,mfc='white' if i is not None and i%2==0 else col)
   for xx,s in [(1.17,f'{d:.5f}'),(1.405,f'{k:d}'),(1.643,' ' if i is None else str(abs(counts[0]-k)))]:
    ay.text(xx,2-j,s,transform=ay.get_yaxis_transform(),ha='center',va='center',color=col,fontsize=8.45)
  if r<3:fig.add_artist(Line2D([.124,.899],[bottom-.011,bottom-.011],transform=fig.transFigure,lw=.65,color=grid))
 color(fig,first,[.915,.125,.01,.798])
 emit(fig,'IJCV_B_switches')
if __name__=='__main__':
 a=read(8 if '--preview' in sys.argv else None)
 with np.load(base/'input_examples.npz') as bank:
  for _,i,l,*_ in choose(a):
   assert hashlib.sha256(bank[f't{i}_l{l}'].tobytes()).hexdigest()==a['pixel_hash'][i,l]
  field(a,bank);examples(a,bank)
