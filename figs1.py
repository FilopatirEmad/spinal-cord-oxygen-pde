from cordpde import *
from patterns import *
import json, pickle
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.linewidth':0.6,'figure.dpi':200,'mathtext.fontset':'dejavuserif'})
res=json.load(open('exp1.json')); fld=pickle.load(open('fields120.pkl','rb'))
imgf=img.astype(np.float32)
def t2section(k,h=0.1,half=(10,8)):
    c,t=cs_full[k],tang[k]; xh=np.array([1.,0,0]); e1=xh-(xh@t)*t; e1/=np.linalg.norm(e1); e2=np.cross(t,e1)
    u=np.arange(-half[0],half[0]+1e-9,h); v=np.arange(-half[1],half[1]+1e-9,h); U,V=np.meshgrid(u,v)
    Pw=c[None,None,:]+U[...,None]*e1+V[...,None]*e2; ijk=((Pw-T3)@Minv.T)
    return ndi.map_coordinates(imgf,[ijk[...,0],ijk[...,1],ijk[...,2]],order=1),u,v
# ---- Fig 1: geometry ----
fig=plt.figure(figsize=(7.2,2.7)); gs=fig.add_gridspec(1,4,width_ratios=[1.0,1.25,1.25,1.25],wspace=0.22)
ax=fig.add_subplot(gs[0]); xm=38
ax.imshow(img[xm].T,origin='lower',cmap='gray',extent=[0,384*0.6068,0,384*0.6045]); 
mm=np.pad((seg[xm]>0).T,1)[1:-1,1:-1]; mm[-1,:]=False; ax.contour(np.linspace(0,384*0.6068,384),np.linspace(0,384*0.6045,384),mm,[0.5],colors='r',linewidths=0.5)
ax.set_xlim(40,150); ax.set_ylim(0,165); ax.set_xlabel('AP (mm)  → anterior'); ax.set_ylabel('SI (mm)'); ax.set_title('(a) sagittal T2w + centreline',fontsize=7.5)
ax.plot((cs_full[:,1]-T3[1])/0.6068*0.6068*1.0+0 if False else (np.array([ (Minv@(cs_full[k]-T3))[1] for k in range(0,257,8)])*0.6068),np.array([ (Minv@(cs_full[k]-T3))[2] for k in range(0,257,8)])*0.6045,'c-',lw=0.8)
for k,col in zip((40,120,190),('#ffcc00','#ff8800','#ff4444')):
    ij=Minv@(cs_full[k]-T3); ax.plot(ij[1]*0.6068,ij[2]*0.6045,'o',ms=3.5,color=col,mec='k',mew=0.3)
for a_,(k,lab) in zip((1,2,3),((40,'(b) level 1'),(120,'(c) level 2'),(190,'(d) level 3'))):
    ax=fig.add_subplot(gs[a_]); Ti,u,v=t2section(k); m,_,_,ang=section(k,0.1)
    ax.imshow(Ti,origin='lower',cmap='gray',extent=[u[0],u[-1],v[0],v[-1]],vmin=0,vmax=np.percentile(Ti,99.5))
    ax.contour(u,v,m,[0.5],colors='r',linewidths=0.7); ax.set_xlim(-9,9); ax.set_ylim(-6.5,6.5)
    ax.set_title(f'{lab}\nA={m.sum()*0.01:.0f} mm$^2$, tilt {ang:.0f}°',fontsize=7.5); ax.set_xlabel('LR (mm)'); 
    if a_==1: ax.set_ylabel('AP (mm), anterior up')
    else: ax.set_yticks([])
    ax.set_yticks([-5,0,5]) if a_==1 else None
fig.savefig('figs/fig1_geometry.png',bbox_inches='tight'); plt.close()
# ---- Fig 2: maps at level 2 ----
names=list(k for k in fld if k!='grid'); g=fld['grid']; U,V=g['U'],g['V']
short=['A: uniform','B: gradient','C: focal stress','D: bilateral (DCM-like)','E: bilateral (deep)']
fig,axs=plt.subplots(2,5,figsize=(7.4,3.1),gridspec_kw=dict(hspace=0.12,wspace=0.06))
ext=[U[0,0],U[0,-1],V[0,0],V[-1,0]]
for j,(n,s) in enumerate(zip(names,short)):
    ex=[-6.5,6.5,-4,4]
    mm=g['m']; rows=np.where(mm.any(1))[0]; cols=np.where(mm.any(0))[0]
    sl=(slice(rows[0]-3,rows[-1]+4),slice(cols[0]-3,cols[-1]+4))
    uu=U[0,:][sl[1]]; vv=V[:,0][sl[0]]
    im0=axs[0,j].imshow(fld[n]['q'][sl],origin='lower',cmap='viridis',vmin=0.2,vmax=1.4,extent=[uu[0],uu[-1],vv[0],vv[-1]])
    im1=axs[1,j].imshow(fld[n]['p'][sl],origin='lower',cmap='magma',vmin=0,vmax=27,extent=[uu[0],uu[-1],vv[0],vv[-1]])
    pp=np.nan_to_num(fld[n]['p'][sl],nan=30); 
    if (pp<10).any(): axs[1,j].contour(uu,vv,pp,[10],colors='c',linewidths=0.8)
    axs[0,j].set_title(s,fontsize=6.8)
    for r in (0,1): axs[r,j].set_xticks([]); axs[r,j].set_yticks([])
axs[0,0].set_ylabel('$q=f/\\bar f$'); axs[1,0].set_ylabel('$p$ (mmHg)')
cb=fig.colorbar(im0,ax=axs[0,:],fraction=0.02,pad=0.01); cb=fig.colorbar(im1,ax=axs[1,:],fraction=0.02,pad=0.01)
fig.savefig('figs/fig2_maps.png',bbox_inches='tight'); plt.close()
# ---- Fig 3: phase diagram ----
ph=res['phase']; s=np.array(ph['s']); d=np.array(ph['d']); Hm=np.array(ph['H10'])
fig,ax=plt.subplots(1,2,figsize=(7.2,2.7),gridspec_kw=dict(wspace=0.5))
im=ax[0].pcolormesh(s,np.arange(len(d)),Hm,cmap='YlOrRd',shading='nearest',vmin=0,vmax=40)
ax[0].set_yticks(range(len(d))); ax[0].set_yticklabels([f'{x:.2f}' for x in d]); 
ax[0].axvline(ph['fstar_over_f0'],color='k',ls='--',lw=0.8); ax[0].text(ph['fstar_over_f0']+0.01,len(d)-0.9,'$f^*/f_0$',fontsize=7)
ax[0].set_xlabel('mean perfusion $\\bar f/f_0$'); ax[0].set_ylabel('deepest local perfusion $q_{min}$ (bilateral horns)'); fig.colorbar(im,ax=ax[0],label='$H_{10}$ (%), capped at 40',extend='max'); ax[0].set_title('(a) hypoxic fraction, equal-mean family',fontsize=8)
for i in (0,3,5,7): ax[1].plot(s,Hm[i],marker='o',ms=2.5,lw=1,label=f'$q_{{min}}$={d[i]:.2f}'+(' (uniform)' if d[i]==1 else ''))
ax[1].axvline(ph['fstar_over_f0'],color='k',ls='--',lw=0.8); ax[1].set_xlabel('mean perfusion $\\bar f/f_0$'); ax[1].set_ylabel('$H_{10}$ (%)'); ax[1].legend(fontsize=6,frameon=False); ax[1].set_title('(b) same mean, different $H$',fontsize=8)
fig.savefig('figs/fig3_phase.png',bbox_inches='tight'); plt.close()
# ---- Fig 4: sensitivity collapse ----
h=0.1; m,u,v,ang=section(120,h); U,V=recentre(m,u,v,h)
qC=dip(U,V,m,[CENTRE],SX,SY,0.32); qE=dip(U,V,m,[(-2.2,1.0),(2.2,1.0)],0.9,1.1,0.40)
rg=np.linspace(0.3,1.0,200); 
fig,ax=plt.subplots(1,2,figsize=(7.2,2.6),gridspec_kw=dict(wspace=0.3))
for q,c,nm,key in ((qC,'C','C focal stress','H_C'),(qE,'E','E bilateral deep','H_E')):
    Fq=[(q[m]<r).mean()*100 for r in rg]; ax[0].plot(rg,Fq,'-',lw=1,label=f'{nm}: $F_q(\\rho)$ (local)')
    sx=[r for r in res['sens'] if r['param']!='baseline' and r['fstar_over_f0']<1.0]; b=[r for r in res['sens'] if r['param']=='baseline'][0]
    ax[0].plot([r['fstar_over_f0'] for r in sx+[b]],[r[key] for r in sx+[b]],'o',ms=3.5,label=f'{nm}: full PDE')
ax[0].set_xlabel('margin ratio $\\rho=f^*/\\bar f$'); ax[0].set_ylabel('$H_{10}$ (%)'); ax[0].legend(fontsize=5.8,frameon=False); ax[0].set_title('(a) collapse onto the perfusion CDF',fontsize=8)
# tornado for C (only parameter values for which the uniform field is itself non-hypoxic)
base=[r for r in res['sens'] if r['param']=='baseline'][0]; pars=['K','kappa','f0','pa','Vmax','Km']; lab={'K':'$K$ ±40%','kappa':'$\\kappa$ 0.7–2.0e-3','f0':'$f_0$ 2–10e-3','pa':'$p_a$ 45–75','Vmax':'$V_{max}$ 2.0–4.75','Km':'$K_m$ 0.4–10.5'}
for i,p_ in enumerate(pars):
    lo,hi=[r for r in res['sens'] if r['param']==p_]
    for r in (lo,hi):
        if r['H_A']>0: ax[1].text(base['H_C']+0.5,i+0.0,'one end: uniform also hypoxic (excluded)',fontsize=5.3,va='center',color='#777'); continue
        ax[1].barh(i,r['H_C']-base['H_C'],left=base['H_C'],color='#cc6644' if r['H_C']>base['H_C'] else '#4477aa',height=0.55)
ax[1].axvline(base['H_C'],color='k',lw=0.8); ax[1].set_yticks(range(len(pars))); ax[1].set_yticklabels([lab[p] for p in pars]); ax[1].set_xlim(-0.5,26); ax[1].set_xlabel('$H_{10}$ (%), Case C  (baseline 4.2%)'); ax[1].set_title('(b) one-at-a-time sensitivity',fontsize=8)
fig.savefig('figs/fig4_sens.png',bbox_inches='tight'); plt.close()
print('ok')
