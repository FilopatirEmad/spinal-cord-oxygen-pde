import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy import ndimage as ndi
from scipy.signal import savgol_filter
from loadnii import img, seg

# ---------- geometry ----------
A = np.array([[ 5.97717524e-01,-2.59091143e-13, 5.28835431e-02,-3.13385181e+01],
              [ 1.37731779e-16, 6.06770813e-01, 2.97135667e-12,-1.17098045e+02],
              [-5.22934869e-02,-2.95982791e-12, 6.04461908e-01,-1.87298965e+02]])
M3, T3 = A[:,:3], A[:,3]
Minv = np.linalg.inv(M3)
S = ndi.gaussian_filter(seg.astype(np.float32), 0.8)
ks = np.arange(seg.shape[2])
cent = np.full((len(ks),3), np.nan)
for k in ks:
    c = np.argwhere(seg[:,:,k]>0)
    if len(c):
        ij = np.c_[c, np.full(len(c),k)]
        cent[k] = (M3@ij.T).T.mean(0)+T3
valid = ~np.isnan(cent[:,0]); kv = ks[valid]
cs = np.stack([savgol_filter(cent[valid,i], 41, 3) for i in range(3)],1)
cs_full = np.stack([np.interp(ks, kv, cs[:,i]) for i in range(3)],1)
tang = np.gradient(cs_full, axis=0); tang /= np.maximum(np.linalg.norm(tang,axis=1,keepdims=True),1e-12)

def section(k, h=0.1, half=(10,8)):
    """perpendicular cross-section at slice k; returns mask (nv,nu), u, v (mm), tilt angle (deg)"""
    c, t = cs_full[k], tang[k]
    xh = np.array([1.,0,0]); e1 = xh-(xh@t)*t; e1/=np.linalg.norm(e1); e2 = np.cross(t,e1)
    u = np.arange(-half[0],half[0]+1e-9,h); v = np.arange(-half[1],half[1]+1e-9,h)
    U,V = np.meshgrid(u,v)
    P = c[None,None,:]+U[...,None]*e1+V[...,None]*e2
    ijk = ((P-T3)@Minv.T)
    val = ndi.map_coordinates(S, [ijk[...,0],ijk[...,1],ijk[...,2]], order=1, mode='constant')
    m = val>0.5
    lab,n = ndi.label(m)
    if n>1:
        sz = ndi.sum(m,lab,range(1,n+1)); m = lab==(1+np.argmax(sz))
    m = ndi.binary_fill_holes(m)
    ang = np.degrees(np.arccos(abs(t[2])))
    return m,u,v,ang

def recentre(m,u,v,h):
    """shift (u,v) so centroid is origin; return U,V grids (mm)"""
    U,V = np.meshgrid(u,v)
    cu,cv = U[m].mean(), V[m].mean()
    return U-cu, V-cv

# ---------- physics ----------
P = dict(K=9.375e-10, kappa=1.80e-3, f0=7.40e-3, pa=60.0, Vmax=5.00e-4, Km=2.71)

def fstar(pc, p=P):
    return p['Vmax']*pc/(p['kappa']*(p['pa']-pc)*(p['Km']+pc))

def uniform_p(f, p=P):
    # kappa f (pa-p)(Km+p) = Vmax p  -> quadratic
    a=p['kappa']*f; 
    # a(pa-p)(Km+p)-Vmax p=0 -> -a p^2 + (a(pa-Km)-Vmax)p + a pa Km=0
    A2=-a; B=a*(p['pa']-p['Km'])-p['Vmax']; C=a*p['pa']*p['Km']
    r=np.roots([A2,B,C]); return r[r>0].real.max()

def build(mask, h_cm):
    idx = -np.ones(mask.shape,int); n=int(mask.sum()); idx[mask]=np.arange(n)
    rows=[];cols=[]
    for dy,dx in ((0,1),(1,0)):
        a = mask[:mask.shape[0]-dy, :mask.shape[1]-dx]; b = mask[dy:, dx:]
        both = a & b
        ia = idx[:mask.shape[0]-dy, :mask.shape[1]-dx][both]; ib = idx[dy:,dx:][both]
        rows+= [ia,ib]; cols+=[ib,ia]
    r=np.concatenate(rows); c=np.concatenate(cols)
    W = sp.coo_matrix((np.ones(len(r)),(r,c)),shape=(n,n)).tocsr()
    deg = np.asarray(W.sum(1)).ravel()
    Lneg = (sp.diags(deg)-W)/h_cm**2          # -Laplacian, no-flux (missing neighbours dropped)
    return Lneg, idx

def solve(mask, h_mm, f, prm=P, src=None, p0=30.0, tol=1e-10, Lneg=None, maxit=60):
    """f: array (len n) or 2-D map; returns p (n,), info"""
    h = h_mm*0.1
    if Lneg is None: Lneg,_ = build(mask,h)
    n = Lneg.shape[0]
    fv = f[mask] if f.ndim==2 else f
    K,ka,Vm,Km,pa = prm['K'],prm['kappa'],prm['Vmax'],prm['Km'],prm['pa']
    s = np.zeros(n) if src is None else src
    p = np.full(n,p0)
    def res(p): return K*(Lneg@p) - (ka*fv*(pa-p) - Vm*p/(Km+p) + s)
    r = res(p); nr = np.abs(r).max(); it=0
    while nr>tol*max(1,1) and it<maxit:
        J = K*Lneg + sp.diags(ka*fv + Vm*Km/(Km+p)**2)
        dp = spla.spsolve(J.tocsc(), -r)
        lam=1.0
        while True:
            pn = p+lam*dp
            if pn.min()>0:
                rn = res(pn); 
                if np.abs(rn).max() < nr*(1-1e-4*lam) or lam<1e-4: break
            lam*=0.5
            if lam<1e-6: break
        p,r,nr = pn,rn,np.abs(rn).max(); it+=1
    sup = ka*fv*(pa-p); con = Vm*p/(Km+p)
    bal = abs((sup-con+s).sum())/abs(sup.sum())
    return p, dict(iters=it,res=nr,balance=bal,supply=sup.mean(),cons=con.mean())

def H(p, pcs=(5,10,15)): return {pc: float((p<pc).mean()*100) for pc in pcs}
def wmean(x): return x.mean()
