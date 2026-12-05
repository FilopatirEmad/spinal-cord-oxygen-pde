"""Clean solver module (no NIfTI import). Same numerics as cordpde.py (Team Synapse)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla

P = dict(K=9.375e-10, kappa=1.80e-3, f0=7.40e-3, pa=60.0, Vmax=5.00e-4, Km=2.71)

def fstar(pc, p=P):
    return p['Vmax']*pc/(p['kappa']*(p['pa']-pc)*(p['Km']+pc))

def uniform_p(f, p=P):
    a = p['kappa']*f
    r = np.roots([-a, a*(p['pa']-p['Km'])-p['Vmax'], a*p['pa']*p['Km']])
    return float(r[r > 0].real.max())

def build(mask, h_mm):
    """-Laplacian with no-flux boundary (missing neighbours dropped). h in mm -> cm inside."""
    h_cm = h_mm*0.1
    idx = -np.ones(mask.shape, int); n = int(mask.sum()); idx[mask] = np.arange(n)
    rows, cols = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = mask[:mask.shape[0]-dy, :mask.shape[1]-dx]; b = mask[dy:, dx:]
        both = a & b
        ia = idx[:mask.shape[0]-dy, :mask.shape[1]-dx][both]; ib = idx[dy:, dx:][both]
        rows += [ia, ib]; cols += [ib, ia]
    r = np.concatenate(rows); c = np.concatenate(cols)
    W = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    deg = np.asarray(W.sum(1)).ravel()
    return (sp.diags(deg)-W)/h_cm**2

def solve(Lneg, fv, prm=P, p0=30.0, tol=1e-10, maxit=60):
    """Damped Newton. fv: perfusion per unknown (1/s). Returns p (n,), info."""
    n = Lneg.shape[0]
    K, ka, Vm, Km, pa = prm['K'], prm['kappa'], prm['Vmax'], prm['Km'], prm['pa']
    p = np.full(n, p0) if np.isscalar(p0) else p0.copy()
    res = lambda p: K*(Lneg@p) - (ka*fv*(pa-p) - Vm*p/(Km+p))
    r = res(p); nr = np.abs(r).max(); it = 0; converged = True
    while nr > tol and it < maxit:
        J = K*Lneg + sp.diags(ka*fv + Vm*Km/(Km+p)**2)
        dp = spla.spsolve(J.tocsc(), -r)
        lam = 1.0
        while True:
            pn = p+lam*dp
            if pn.min() > 0:
                rn = res(pn)
                if np.abs(rn).max() < nr*(1-1e-4*lam) or lam < 1e-4: break
            lam *= 0.5
            if lam < 1e-6: break
        p, r, nr = pn, rn, np.abs(rn).max(); it += 1
    if nr > tol: converged = nr < 1e-8
    sup = ka*fv*(pa-p); con = Vm*p/(Km+p)
    return p, dict(iters=it, res=float(nr), converged=bool(converged),
                   balance=float(abs((sup-con).sum())/abs(sup.sum())))

def hyp(p, pcs=(5, 10, 15, 20)):
    return {f"H{pc}": float((p < pc).mean()*100) for pc in pcs}
