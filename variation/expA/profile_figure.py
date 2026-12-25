"""Exploratory optics and counting diagnostic at the supplementary level rho=.95."""
from figures import *
from analyze import cfg
def draw_profile(out=base):
 truth=[];err=[];delta=[]
 for i in range(cfg['trials']):
  with np.load(base/'fields'/f'{i:04d}.npz') as a,np.load(base/'fine'/f'{i:04d}.npz') as b:
   truth.append(a['truth'])
   delta.append(b['delta'][:,0,1:3])
   err.append(np.abs(b['eta'][:,0,1:3]-b['true_eta'][:,0,None,:]))
 truth=np.stack(truth).reshape(-1)
 err=np.stack(err).transpose(2,0,1,3).reshape(2,-1)
 delta=np.stack(delta).transpose(2,0,1,3).reshape(2,-1)
 wrong=(truth<.45)!=(delta<.45)
 assert truth.size==24576
 edges=np.arange(40,51)/100
 ns=np.histogram(truth,edges)[0]
 counts=np.array([np.histogram(truth[mask],edges)[0] for mask in wrong])
 rates=100*counts/ns
 assert np.array_equal(counts.sum(1),wrong.sum(1))
 fine=[]
 for j,v in enumerate(ns):
  fine.append(dict(true_lower=edges[j],true_upper=edges[j+1],n=int(v),refined_wrong=counts[0,j],shared_wrong=counts[1,j],
   change=counts[1,j]-counts[0,j],refined_error=counts[0,j]/v,shared_error=counts[1,j]/v))
 write('decision_bins',fine,out)
 fig,axes=plt.subplots(1,2,figsize=(7.22,3.02))
 fig.subplots_adjust(left=.091,right=.98,top=.813,bottom=.19,wspace=.313)
 ax=axes[0];panel(ax,'a')
 ax.grid(axis='y',color=rule,lw=.55)
 ax.set_xlim(.03,10.8);ax.set_ylim(.2,110);ax.set_xscale('log');ax.set_yscale('log')
 ax.set_xticks([.05,.1,.2,.5,1,2,5,10]);ax.set_xticklabels(['0.05','0.1','0.2','0.5','1','2','5','10'])
 ax.set_yticks([.2,.5,1,2,5,10,20,50,100]);ax.set_yticklabels(['0.2','0.5','1','2','5','10','20','50','100'])
 ax.minorticks_off()
 ax.set_xlabel('Absolute PSF width error (%)');ax.set_ylabel('Stamps exceeding the error (%)')
 x=np.geomspace(.03,10.8,540)
 for k,(c,ls,lab) in enumerate([(blue,'--','Refined'),(green,'-','Shared')]):
  size=len(truth);rank=np.searchsorted(np.sort(100*err[k]),x,side='right')
  ax.plot(x,100*(size-rank)/size,ls,color=c,lw=1.32,label=lab)
 ax.legend(loc='lower center',bbox_to_anchor=(.51,1.016),ncol=2,fontsize=8,borderaxespad=0)
 ax=axes[1];panel(ax,'b')
 ax.set_axisbelow(True);ax.grid(axis='y',lw=.55,color=rule)
 ax.axvspan(.44,.46,color='#fff1de',zorder=-3)
 ax.axvline(.45,color=dim,ls=(0,(3,2)),lw=.9,zorder=3)
 for k,(c,name) in enumerate([(blue,'Refined'),(green,'Shared')]):
  ax.bar((edges[:-1]+edges[1:])*.5+(.002 if k else -.002),rates[k],width=.0037,facecolor=c if k else 'white',edgecolor=c,
       label=name,linewidth=.9,zorder=2)
 ax.set_xlim(.399,.501);ax.set_ylim(0,26);ax.set_xticks([.4,.42,.44,.46,.48,.50])
 ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 ax.set_xlabel('True separation in reference FWHM units');ax.set_ylabel('Incorrect decisions (%)')
 ax.legend(loc='lower center',bbox_to_anchor=(.5,1.016),ncol=2,fontsize=8,borderaxespad=0)
 emit(fig,'IJCV_A_profile',out)
 print('Widths / percent, and separation diagnostics at 0.95')
 print(np.percentile(100*err,[50,95,99],axis=1))
 print('Wrong counts, refined then shared',counts)
if __name__=='__main__':draw_profile()
