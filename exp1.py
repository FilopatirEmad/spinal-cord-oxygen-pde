from cordpde import *
from patterns import *
import json, pickle
res={}
HORNS=[(-2.2,1.0),(2.2,1.0)]
def cases(U,V,m):
    return {
     'A uniform': np.ones_like(U),
     'B gradient (g=0.4)': gradient(U,V,m,-0.4),            # ventral deficit
     'C focal stress': dip(U,V,m,[CENTRE],SX,SY,0.32),
     'D bilateral horns (DCM-like, min q=0.72)': dip(U,V,m,HORNS,0.9,1.1,0.72),
     'E bilateral horns (deep, min q=0.40)': dip(U,V,m,HORNS,0.9,1.1,0.40),
    }
fields={}
# ---- Exp 1: three levels, real vs equal-area disk ----
h=0.05
for k in (40,120,190):
    m,u,v,ang=section(k,h); U,V=recentre(m,u,v,h)
    area=m.sum()*h*h; Req=np.sqrt(area/np.pi)
    xs=np.arange(-6.5,6.5+1e-9,h); XX,YY=np.meshgrid(xs,xs); disk=XX**2+YY**2<=Req**2
    Ld,_=build(disk,h*0.1); Lr,_=build(m,h*0.1)
    cr=cases(U,V,m); cd=cases(XX,YY,disk)
    for name in cr:
        pr,ir=solve(m,h,P['f0']*cr[name],Lneg=Lr); pd_,idd=solve(disk,h,P['f0']*cd[name],Lneg=Ld)
        qq=cr[name][m]
        # cov(f,p)
        cov=float(np.mean(qq*pr)-qq.mean()*pr.mean())
        row=dict(level=k,tilt=float(ang),area=float(area),Req=float(Req),case=name,
          pmin=float(pr.min()),pmean=float(pr.mean()),qmin=float(qq.min()),qmean=float(qq.mean()),
          H5=H(pr)[5],H10=H(pr)[10],H15=H(pr)[15],area10=float((pr<10).sum()*h*h),
          cov=cov,sup=ir['supply'],bal=ir['balance'],iters=ir['iters'],res=float(ir['res']),
          disk_pmin=float(pd_.min()),disk_pmean=float(pd_.mean()),disk_H10=H(pd_)[10],disk_area10=float((pd_<10).sum()*h*h))
        res.setdefault('exp1',[]).append(row); print(row['level'],name,round(row['pmin'],2),round(row['pmean'],3),round(row['H10'],2),round(row['disk_H10'],2))
        if k==120:
            fields[name]=dict(q=np.where(m,cr[name],np.nan),p=np.where(m,np.nan,np.nan))
            pf=np.full(m.shape,np.nan); pf[m]=pr; fields[name]['p']=pf
    if k==120: fields['grid']=dict(U=U,V=V,m=m)
pickle.dump(fields,open('fields120.pkl','wb'))

# ---- Exp 2: phase diagram at k=120, h=0.1 ----
h=0.1; m,u,v,ang=section(120,h); U,V=recentre(m,u,v,h); L,_=build(m,h*0.1)
svals=np.round(np.linspace(0.5,1.2,15),3); dvals=[1.0,0.9,0.8,0.72,0.6,0.5,0.4,0.32]
Hm=np.zeros((len(dvals),len(svals))); Pm=np.zeros_like(Hm)
for i,d in enumerate(dvals):
    q=np.ones_like(U) if d==1.0 else dip(U,V,m,HORNS,0.9,1.1,d)
    for j,s in enumerate(svals):
        p,_=solve(m,h,s*P['f0']*q,Lneg=L); Hm[i,j]=H(p)[10]; Pm[i,j]=p.min()
res['phase']=dict(s=svals.tolist(),d=dvals,H10=Hm.tolist(),pmin=Pm.tolist(),fstar_over_f0=fstar(10)/P['f0'])
print('phase done')
# gradient sweep
gs=[0.0,0.2,0.4,0.6,0.8]; res['gradsweep']=[]
for g in gs:
    q=gradient(U,V,m,-g); p,_=solve(m,h,P['f0']*q,Lneg=L); res['gradsweep'].append(dict(g=g,qmin=float(q[m].min()),H10=H(p)[10],pmin=float(p.min()),pmean=float(p.mean())))
print(res['gradsweep'])

# ---- Exp 3: OAT sensitivity ----
qC=dip(U,V,m,[CENTRE],SX,SY,0.32); qD=dip(U,V,m,HORNS,0.9,1.1,0.40)
base=dict(P)
rng={'K':(0.6*P['K'],1.4*P['K']),'kappa':(0.7e-3,2.0e-3),'f0':(2.0e-3,1.0e-2),'pa':(45.,75.),'Vmax':(2.0/6000,4.75/6000),'Km':(0.4,10.5)}
sens=[]
def runall(prm):
    f0=prm['f0']; out={}
    pu,_=solve(m,h,np.full(m.sum(),f0),prm=prm,Lneg=L); out['H_A']=H(pu)[10]; out['p_A']=float(pu.mean())
    for nm,q in (('C',qC),('E',qD)):
        p,_=solve(m,h,f0*q,prm=prm,Lneg=L); out['H_'+nm]=H(p)[10]; out['pmin_'+nm]=float(p.min()); out['pmean_'+nm]=float(p.mean())
    out['fstar_over_f0']=fstar(10,prm)/f0
    return out
sens.append(dict(param='baseline',value=None,**runall(base)))
for k_,(lo,hi) in rng.items():
    for val in (lo,hi):
        prm=dict(base); prm[k_]=val; sens.append(dict(param=k_,value=val,**runall(prm)))
res['sens']=sens
for r in sens: print(r['param'],r['value'],round(r['fstar_over_f0'],3),round(r['H_A'],2),round(r['H_C'],2),round(r['H_E'],2))
json.dump(res,open('exp1.json','w'),indent=1)
