from cordpde import *
from patterns import *
from scipy.special import j0
import json
out={}
# ---- MMS on disk, no-flux, forced problem ----
Kt=3e-7; Pt=dict(P,K=Kt); R=0.5; lam=3.8317059702
rows=[]
for h in (0.2,0.1,0.05,0.025):
    x=np.arange(-5,5+1e-9,h); X,Y=np.meshgrid(x,x); r=np.hypot(X,Y); disk=r<=5.0
    Lneg,_=build(disk,h*0.1)
    pex=25+8*j0(lam*r[disk]/5.0)
    f=Pt['f0']
    s=Kt*8*(lam/R)**2*j0(lam*r[disk]/5.0) - (Pt['kappa']*f*(Pt['pa']-pex)-Pt['Vmax']*pex/(Pt['Km']+pex))
    p,info=solve(disk,h,np.full(disk.sum(),f),prm=Pt,src=s,Lneg=Lneg)
    e=p-pex; rows.append((h,int(disk.sum()),float(np.abs(e).max()),float(np.sqrt((e**2).mean())),info['balance']))
    print('MMS',rows[-1])
out['mms']=rows
for a,b in zip(rows[:-1],rows[1:]): print('order(L2)',np.log(a[3]/b[3])/np.log(a[0]/b[0]))
# ---- grid convergence real cord, k=120, focal stress pattern ----
gc=[]
for h in (0.2,0.1,0.05,0.033):
    m,u,v,ang=section(120,h); U,V=recentre(m,u,v,h)
    q=dip(U,V,m,[CENTRE],SX,SY,0.32)
    p,info=solve(m,h,P['f0']*q); pu,_=solve(m,h,np.full(m.sum(),P['f0']))
    row=dict(h=h,n=int(m.sum()),area=float(m.sum()*h*h),pmin=float(p.min()),pmean=float(p.mean()),**{f'H{k}':v_ for k,v_ in H(p).items()},iters=info['iters'],res=float(info['res']),bal=float(info['balance']),p_uniform=float(pu.mean()))
    gc.append(row); print(row)
out['gc']=gc
json.dump(out,open('verify2.json','w'),indent=1)
