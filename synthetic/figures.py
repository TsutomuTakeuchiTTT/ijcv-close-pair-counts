"""Recreate the input field (Fig. 2) and paired MAE differences (Fig. 3)."""
from pathlib import Path
from run_ijcv import render, root, np, hashlib
import argparse
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--from-run', type=Path, help='Use an output directory produced by summarize.py')
parser.add_argument('--out', type=Path, default=root / 'artifacts' / 'figures')
args = parser.parse_args()
out = args.out
out.mkdir(exist_ok=True, parents=True)
summaries = args.from_run or (root.parent / 'data' / 'D2')

# Independent replication, trial zero, higher-density independent-mark Cox field.
pixels, info, _ = render(2103, 0, 4)
im = pixels.reshape(16, 13, 13)
if args.from_run:
    with np.load(args.from_run / 'bank/2103/0000.npz') as z:
        assert hashlib.sha256(im.tobytes()).hexdigest() == z['pixel_hash'][4]
        y, pr = z['truth'][4], z['pred'][4, 4:6]
    data = np.vstack([y, pr])
else:
    table = np.loadtxt(root.parent / 'data' / 'Fig2_separations.csv', delimiter=',', skiprows=1)
    np.testing.assert_array_equal(table[:, 0], np.arange(1, 17))
    data = table[:, 1:].T
    np.testing.assert_array_equal((data < .45).sum(-1), [12, 12, 11])
np.testing.assert_allclose(info['delta'], data[0], rtol=0, atol=1e-12)
print('Replication field, truth/refined/shared:', (data < .45).sum(-1), 'stamp 14:', data[:, 13])
plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
fig=plt.figure(figsize=(10,5.46))
gs=fig.add_gridspec(4,4,left=.026,right=.445,top=.88,bottom=.092,hspace=.055,wspace=.055)
for i in range(16):
 ax=fig.add_subplot(gs[i//4,i%4]);m=ax.imshow(im[i],cmap='magma',origin='lower',norm=AsinhNorm(linear_width=40,vmin=-5,vmax=im.max()),interpolation='nearest')
 ax.set_xticks([]);ax.set_yticks([]);ax.text(.03,.96,str(i+1),transform=ax.transAxes,color='white',va='top',fontsize=9,bbox=dict(facecolor='black',edgecolor='none',alpha=.67,pad=1))
 for spine in ax.spines.values():spine.set_visible(False)
c=fig.colorbar(m,cax=fig.add_axes([.458,.092,.012,.788]))
c.set_ticks([0,50,200,1000,4000]);c.set_ticklabels(['0','50','200','1000','4000'])
c.ax.tick_params(labelsize=8)
ax=fig.add_axes([.61,.092,.365,.788]);ax.axhspan(13.51,14.49,color='#ffedd8')
ax.axvline(.45,c='#93482d',ls='--',lw=1.2);ax.set_xlim(.40,.50);ax.set_ylim(16.6,.4);ax.set_yticks(range(1,17));ax.grid(axis='y',alpha=.24)
for row,col,mark,label,yoff in zip(data,['#263a55','#c66a1d','#008481'],['|','o','D'],['Truth','Refined','Shared'],[0,-.16,.16]):
 ax.plot(row,np.arange(1,17)+yoff,marker=mark,ms=5 if mark!='|' else 13,c=col,markeredgewidth=1.5,linestyle='none',label=label)
ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
ax.set_xlabel('Separation / reference FWHM');ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(0,.99),frameon=False,handletextpad=.1,columnspacing=1.15)
fig.text(.028,.937,'(a)   Input images',weight='bold',color='#263a55',size=12)
fig.text(.56,.937,'(b)',weight='bold',color='#263a55',size=12)
for ext in ('png','pdf'):fig.savefig(out/('Fig2_stamps.'+ext),dpi=180,bbox_inches='tight',pad_inches=.04)

plt.close(fig)
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(8,4.35))
ys=[7.6,6,5,4,2.5,1.5,.5]
ax.axhspan(6.95,8.25,color='#e4f1f4',lw=0)
ax.axvline(0,color='0.4',ls='--',lw=1)
for ph,dy,fmt,color,lab in [(2102,.16,'o','#254768','Primary (1,024 trials)'),(2103,-.16,'s','#b64718','Replication (512 trials)')]:
 for i,(y,row) in enumerate(zip(ys,csv.DictReader((summaries / f'IJCV_{ph}_primary.csv').read_text().splitlines()))):
  a,b,c=[float(row[k]) for k in ('difference','lower','upper')]
  ax.errorbar(a,y+dy,xerr=[[a-b],[c-a]],fmt=fmt,ms=5,lw=1.55,color=color,capsize=3,label=lab if not i else None)
ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=2)
ax.set_yticks(ys,['Six-law mean']+[d+'   '+m for d in ['0.04','0.08'] for m in ['Poisson','Cox, independent','Cox, coupled']])
ax.tick_params(axis='y',length=0,pad=10)
ax.set_ylim(-.15,8.25);ax.set_xlim(-.18,.02)
ax.grid(axis='x',alpha=.3);ax.set_axisbelow(True)
ax.set_xlabel('Count MAE difference (Hybrid shared − Hybrid refined), 95% CI')
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(out / ('Fig3_shared_refined.'+ext),dpi=180)

plt.close(fig)
