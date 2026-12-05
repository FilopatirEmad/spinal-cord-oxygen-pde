import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.linewidth':0.6,'figure.dpi':200,'mathtext.fontset':'dejavuserif'})
r=json.load(open('exp2.json'))
fig,axs=plt.subplots(1,3,figsize=(7.4,2.7),sharey=False,gridspec_kw=dict(wspace=0.28))
cols={1:'#bb4444',2:'#ddaa33',4:'#3a7ca5'}; labs={1:'whole-cord mean',2:'2×2 regional means',4:'4×4 regional means'}
for ax,cv in zip(axs,(0.2,0.4,0.6)):
    for li,Lc in enumerate((0.5,1.0,2.0)):
        for ni,n in enumerate((1,2,4)):
            x=[e for e in r if e['cv']==cv and e['Lc']==Lc and e['n']==n][0]; pos=li*4+ni
            bp=ax.boxplot(x['H10_all'],positions=[pos],widths=0.8,patch_artist=True,showfliers=False,whis=(5,95),medianprops=dict(color='k',lw=0.8),boxprops=dict(lw=0.5),whiskerprops=dict(lw=0.5),capprops=dict(lw=0.5))
            bp['boxes'][0].set_facecolor(cols[n])
    ax.set_xticks([1,5,9]); ax.set_xticklabels(['0.5','1.0','2.0']); ax.set_xlabel('correlation length $L_c$ (mm)'); ax.set_title(f'CV = {cv}',fontsize=8); ax.axhline(0,color='k',lw=0.4)
axs[0].set_ylabel('$H_{10}$ (%)'); 
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc=cols[n],ec='k',lw=0.4,label=labs[n]) for n in (1,2,4)],fontsize=7,frameon=False,loc='lower center',ncol=3,bbox_to_anchor=(0.5,-0.1))
fig.savefig('figs/fig5_ensemble.png',bbox_inches='tight')
# verification figure
v=json.load(open('verify2.json'))
fig,ax=plt.subplots(1,2,figsize=(7.2,2.4),gridspec_kw=dict(wspace=0.32))
h=[x[0] for x in v['mms']]; e2=[x[3] for x in v['mms']]; em=[x[2] for x in v['mms']]
ax[0].loglog(h,e2,'o-',label='RMS error'); ax[0].loglog(h,em,'s-',label='max error'); ax[0].loglog(h,[e2[0]*(x/h[0])**2 for x in h],'k:',lw=0.7,label='$O(h^2)$'); ax[0].loglog(h,[e2[0]*(x/h[0]) for x in h],'k--',lw=0.7,label='$O(h)$')
ax[0].set_xticks([0.025,0.05,0.1,0.2]); ax[0].set_xticklabels(['0.025','0.05','0.1','0.2']); ax[0].minorticks_off(); ax[0].set_xlabel('$h$ (mm)'); ax[0].set_ylabel('error in $p$ (mmHg)'); ax[0].legend(fontsize=6,frameon=False); ax[0].set_title('(a) manufactured solution, no-flux disk',fontsize=8)
g=v['gc']; hh=[x['h'] for x in g]
ax[1].plot(hh,[x['H10'] for x in g],'o-',label='$H_{10}$ (%)'); ax[1].set_xlabel('$h$ (mm)'); ax[1].set_ylabel('$H_{10}$ (%)'); ax2=ax[1].twinx(); ax2.plot(hh,[x['pmin'] for x in g],'s--',color='#c55',label='$p_{min}$'); ax2.set_ylabel('$p_{min}$ (mmHg)'); ax[1].set_ylim(4.0,4.4); ax2.set_ylim(2.60,2.70); ax[1].set_title('(b) grid refinement, real cord, Case C',fontsize=8)
fig.savefig('figs/fig6_verif.png',bbox_inches='tight'); print('ok')
