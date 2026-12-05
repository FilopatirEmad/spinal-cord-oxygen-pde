import numpy as np
def norm_mean(q,mask): return q/q[mask].mean()
def gauss(U,V,cx,cy,sx,sy): return np.exp(-((U-cx)**2/(2*sx**2)+(V-cy)**2/(2*sy**2)))
def dip(U,V,mask,centres,sx,sy,qmin):
    G=sum(gauss(U,V,cx,cy,sx,sy) for cx,cy in centres); G=np.minimum(G,1)
    lo,hi=0,0.999
    for _ in range(60):
        a=(lo+hi)/2; q=norm_mean(1-a*G,mask)
        if q[mask].min()>qmin: lo=a
        else: hi=a
    return norm_mean(1-a*G,mask)
def gradient(U,V,mask,gamma):
    vmax,vmin=V[mask].max(),V[mask].min(); vn=(V-(vmax+vmin)/2)/((vmax-vmin)/2)
    return norm_mean(np.maximum(1+gamma*vn,0.0),mask)
SX,SY=0.996,1.129   # Gaussian widths (mm) fitted to the paper's Case C on the disk
CENTRE=(-1.2,0.5)   # paper's dip centre (mm)
