"""Paper figures. Data are drawn from the saved tables and the exact rendered stamp arrays."""
import sys,hashlib,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import AsinhNorm
from matplotlib.ticker import MultipleLocator,FormatStrFormatter
from analyze import read,derive,methods,write,laws
base=Path(__file__).resolve().parent
ink='#142c42';dim='#485e74';rule='#d9e2e9';green='#006d68';brown='#b24b16';blue='#355983'
plt.rcParams.update({'font.size':8.4,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','pdf.fonttype':42,'ps.fonttype':42,
 'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,'axes.labelcolor':ink,'axes.edgecolor':dim,'text.color':ink,
 'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':8.2,'ytick.labelsize':8.2,'axes.labelsize':8.6,'lines.solid_capstyle':'round',
 'legend.handletextpad':.5,'legend.columnspacing':1.8,'legend.frameon':False,'xtick.major.size':3,'ytick.major.size':3})
def emit(fig,name,out):
 for ext in ('pdf','png'):
  fig.savefig(out/(name+'.'+ext),dpi=230,bbox_inches='tight',pad_inches=.036,facecolor='white')
 plt.close(fig)
def rows(folder,name):
 with (folder/(name+'.csv')).open() as f:return [v for v in csv.DictReader(f) if v.get('group','all')=='all']
def panel(ax,s):
 ax.text(-.145,1.075,'('+s+')',transform=ax.transAxes,fontsize=10.7,fontweight='bold',color=ink,va='center')
def setting(ax,lab):
 ax.set_axisbelow(True);ax.grid(axis='y',color=rule,lw=.58)
 ax.set_xlim(-.125,2.99);ax.set_xticks(np.arange(0,2.91,.5));ax.set_xlabel(lab,labelpad=4.2)
def main_figure(out):
 ow=rows(out,'widths');co=[r for r in rows(out,'contrasts') if r['contrast']=='shared_minus_refined']
 xx=np.array([float(v['observed_field_spread'])*100 for v in ow])
 assert [r['rho'] for r in ow]==[r['rho'] for r in co]
 fig,axes=plt.subplots(1,2,figsize=(7.22,3.15))
 fig.subplots_adjust(left=.092,right=.982,top=.813,bottom=.178,wspace=.295)
 ax=axes[0];setting(ax,'Within-field RMS variation (%)');panel(ax,'a')
 ax.axhline(0,color=ink,linestyle=(0,(3.5,2.5)),lw=.92)
 leg=[]
 for key,mk,c,name in [('main','o',green,'Main'),('secondary','D',brown,'Extra'),('exploratory','^',blue,'Exploratory')]:
  leg.append(Line2D([],[],ls='none',ms=5.3,mec=c,mfc=c if key=='main' else 'white',mew=1.1,marker=mk,label=name))
  for x,r in zip(xx,co):
   if r['grid']!=key:continue
   y,lo,hi=[float(r[k]) for k in ('diff','lo','hi')]
   ax.errorbar(x,y,[[y-lo],[hi-y]],fmt=mk,mec=c,mfc=c if key=='main' else 'white',ms=5.25,mew=1.05,elinewidth=1.15,
           capsize=3,ecolor=c,zorder=5)
 ax.set_ylabel('Count MAE difference (pairs per field)',fontsize=8.05)
 lims=[min(float(v['lo']) for v in co),max(float(v['hi']) for v in co)]
 ax.set_ylim(min(-.16,lims[0]-.04),max(.66,lims[1]+.055));ax.yaxis.set_major_locator(MultipleLocator(.1 if lims[1]<.72 else .2))
 ax.legend(handles=leg,loc='lower center',bbox_to_anchor=(.515,1.018),ncol=3,fontsize=7.15,columnspacing=.78,handlelength=1.25,borderaxespad=0)
 ax=axes[1];setting(ax,'Within-field RMS variation (%)');panel(ax,'b')
 ax.plot([0,2.995],[0,2.995],color=dim,lw=1,ls=(0,(3,3)),zorder=1)
 mm=rows(out,'metrics')
 for name,mk,c in [('refined','s',blue),('shared','o',green)]:
  err=[100*float(v['eta_rmse']) for v in mm if v['method']==name]
  ax.plot(xx,err,ls='none',mec=c,mfc='white' if name=='refined' else c,marker=mk,ms=5.3,mew=1.1,label=name.capitalize(),zorder=4)
 ax.set_ylim(-.09,3.6);ax.set_ylabel('PSF width RMSE per stamp (%)')
 ax.yaxis.set_major_locator(MultipleLocator(.5))
 ax.legend(loc='lower center',bbox_to_anchor=(.5,1.018),ncol=2,fontsize=8,borderaxespad=0)
 emit(fig,'IJCV_A_effect',out)
def empirical(out):
 ow=rows(out,'widths');co=rows(out,'coverage')
 xx=np.array([float(v['observed_field_spread'])*100 for v in ow])
 fig,axes=plt.subplots(1,2,figsize=(7.22,3.02))
 fig.subplots_adjust(left=.09,right=.976,top=.817,bottom=.18,wspace=.30)
 for i,k in enumerate(['coverage','central_size']):
  ax=axes[i];setting(ax,'Within-field RMS variation (%)');panel(ax,'ab'[i])
  for m,mk,c in [('refined','s',blue),('shared','o',green)]:
   vals=[v for v in co if v['method']==m and v['kind']=='direct']
   scale=100 if not i else 1
   x=xx+(-.046 if m=='refined' else .046)
   yy=np.array([float(v[k]) for v in vals])*scale
   e=np.array([float(v['coverage_se' if not i else 'size_se']) for v in vals])*scale
   ax.errorbar(x,yy,e,fmt=mk,mec=c,mfc='white' if m=='refined' else c,ms=5.3,mew=1.1,ecolor=c,elinewidth=.92,capsize=2.8,
         label=m.capitalize(),zorder=5)
  if not i:
   ax.axhline(95,color=dim,ls=(0,(3,2)),lw=.9);ax.set_ylabel('Empirical count coverage (%)');ax.set_ylim(min(87.6,ax.get_ylim()[0]),100.15)
   ax.yaxis.set_major_locator(MultipleLocator(2))
  else:
   ax.set_ylabel('Mean number of candidate counts')
   ax.yaxis.set_major_locator(MultipleLocator(.1))
  ax.legend(loc='lower center',bbox_to_anchor=(.5,1.018),ncol=2,fontsize=8,borderaxespad=0)
 emit(fig,'IJCV_A_coverage',out)
def field(a,out):
 t=0;l=5
 norm=AsinhNorm(linear_width=40.,vmin=-5.,vmax=16000.)
 fn=base/'figure_bank.npz'
 bank=np.load(fn)
 rowsout=[]
 for j,r in enumerate(a['rho']):
  px=bank[str(int(100*r))]
  assert hashlib.sha256(px.tobytes()).hexdigest()==a['pixel_hash'][t,l,j]
  for i in range(16):
   rec=dict(stamp=i+1,rho=r,true_delta=a['truth'][t,l,i],true_eta=a['true_eta'][t,l,j,i])
   for m,name in enumerate(methods):
    rec[name+'_delta']=a['delta'][t,l,j,m,i];rec[name+'_eta']=a['eta'][t,l,j,m,i]
   rowsout.append(rec)
 write('example',rowsout,out)
 fig=plt.figure(figsize=(7.24,4.54))
 ht=.377;left=.037;bt=.109;w=ht*4.54/7.24
 for jj,(k,x0,label) in enumerate([(0,.533,'(a)'),(-1,.108,'(b)')]):
  arr=bank[str(int(a['rho'][k]*100))]
  gs=fig.add_gridspec(4,4,left=left,right=left+w,top=x0+ht,bottom=x0,wspace=.043,hspace=.043)
  fig.text(.0,x0+ht,label,fontweight='bold',color=ink,fontsize=9.5,va='top')
  for q in range(16):
   ax=fig.add_subplot(gs[q//4,q%4]);ax.axis('off')
   assert arr[q].max()<16000 and arr[q].min()>-5
   im=ax.imshow(arr[q].reshape(13,13),origin='lower',cmap='magma',interpolation='none',norm=norm)
   ax.text(.03,.97,str(q+1),transform=ax.transAxes,ha='left',va='top',size=6.0,color='white',weight='bold',
     bbox=dict(facecolor='#0a0a1a',edgecolor='none',pad=.38,alpha=.75))
 cax=fig.add_axes([.29,.108,.012,.802])
 cb=fig.colorbar(im,cax=cax);cb.set_ticks([0,50,200,1000,5000,16000]);cb.set_ticklabels(['0','50','200','1000','5000','16000']);cb.ax.tick_params(labelsize=7.4,pad=1.7,length=2.4)
 cb.outline.set_linewidth(.5)
 leg=[Line2D([],[],ls='none',marker=m,ms=sz,mec=c,mfc=f,mew=1.35,label=lb) for m,sz,c,f,lb in
     [('|',9.5,ink,ink,'Truth'),('o',4.7,green,green,r'Shared, $\rho=1$'),('D',4.5,brown,'white',r'Shared, $\rho=0$')]]
 fig.legend(handles=leg,loc='upper center',bbox_to_anchor=(.696,1.023),ncol=3,fontsize=8,columnspacing=1.25)
 fig.text(.39,.962,'(c)',fontweight='bold',color=ink,fontsize=9.7)
 ax=fig.add_axes([.451,.108,.535,.802])
 ax.set_ylim(16.5,.5);ax.set_xlim(.289,.515)
 ax.set_yticks(np.arange(1,17));ax.set_yticklabels([str(i) for i in range(1,17)])
 ax.tick_params(axis='y',length=0,pad=3)
 ax.set_ylabel('Stamp number',labelpad=3)
 ax.set_xticks([.30,.35,.40,.45,.50]);ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 ax.set_xlabel('Separation in reference FWHM units',labelpad=3)
 ax.axvspan(.289,.45,color='#edf6f5')
 ax.axvline(.45,color=ink,lw=.86,ls=(0,(3.2,2.7)))
 ax.grid(axis='y',color=rule,lw=.5)
 for sp in ['left','right','top']:ax.spines[sp].set_visible(False)
 for q in range(16):
  y=q+1
  tr=a['truth'][t,l,q];pred=a['delta'][t,l,[0,-1],2,q]
  if np.any((pred<.45)!=(tr<.45)):ax.axhspan(y-.45,y+.45,color='#ffead9',zorder=0.9,lw=0)
  ax.plot(pred,[y-.13,y+.13],lw=.7,color='#94a3b1',zorder=2)
  ax.plot(tr,y,'|',ms=10.6,mew=1.4,c=ink,zorder=3)
  ax.plot(pred[0],y-.13,'o',ms=4.7,mew=.7,mec=green,mfc=green,zorder=4)
  ax.plot(pred[1],y+.13,'D',ms=4.2,mew=1,mec=brown,mfc='white',zorder=5)
 emit(fig,'IJCV_A_field',out)
 bank.close()
if __name__=='__main__':
 out=base
 main_figure(out);empirical(out)
 field(derive(read()),out)
