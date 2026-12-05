from cordpde import *
from scipy.optimize import least_squares
import json
h=0.05  # mm, N=201 across 10 mm
x=np.arange(-5,5+1e-9,h); X,Y=np.meshgrid(x,x); disk=(X**2+Y**2)<=25.0
print('unknowns',disk.sum())
Lneg,_=build(disk,h*0.1)
def caseC(sx,sy,qmin=0.32,cx=-1.2,cy=0.5):
    G=np.exp(-((X-cx)**2/(2*sx**2)+(Y-cy)**2/(2*sy**2)))
    # q = (1-a G)/mean ; choose a so min q = qmin after normalisation
    def mk(a): 
        q=1-a*G; return q/q[disk].mean()
    lo,hi=0,0.999
    for _ in range(60):
        a=(lo+hi)/2; q=mk(a)
        if q[disk].min()>qmin: lo=a
        else: hi=a
    return mk(a)
def run(par):
    q=caseC(*par); p,info=solve(disk,h,P['f0']*q,Lneg=Lneg); return p,info
def obj(par):
    p,_=run(par); return [(p.min()-2.592)/0.1, ((p<10).mean()*100-3.97)/0.05]
r=least_squares(obj,[0.6,0.8],bounds=([0.2,0.2],[2,2]),diff_step=0.02)
p,info=run(r.x)
print('fit sigma',r.x,'min',p.min(),'mean',p.mean(),'H',H(p),info)
json.dump(dict(sx=r.x[0],sy=r.x[1],pmin=p.min(),pmean=p.mean(),H=H(p)),open('disk_repro.json','w'))
