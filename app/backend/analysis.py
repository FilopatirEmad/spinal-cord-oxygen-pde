import numpy as np, solver, patterns
HORNS = [(-2.2, 1.0), (2.2, 1.0)]

def preset(name, U, V, m):
    U = U.astype(float); V = V.astype(float)
    return {'B': lambda: patterns.gradient(U, V, m, -0.4),
            'C': lambda: patterns.dip(U, V, m, [patterns.CENTRE], patterns.SX, patterns.SY, 0.32),
            'D': lambda: patterns.dip(U, V, m, HORNS, 0.9, 1.1, 0.72),
            'E': lambda: patterns.dip(U, V, m, HORNS, 0.9, 1.1, 0.40)}[name]()

BOX = dict(Vmax=(3.33e-4, 7.92e-4), pa=(45., 75.), Km=(0.4, 10.5))   # paper ranges

def box_around(prm, frac):
    """+-frac uncertainty around the current values (pa kept inside 45-75 is NOT forced)."""
    return {k: (prm[k] * (1 - frac), prm[k] * (1 + frac)) for k in ('Vmax', 'pa', 'Km')}

def run(sec, q0, strokes, mean_scale, pcrit, over, uncertainty=None):
    m, U, V = sec['mask'], sec['U'], sec['V']
    L = sec.get('L')
    if L is None: L = sec['L'] = solver.build(m, sec['h'])
    G = np.zeros(m.shape)
    for s in strokes: G = np.maximum(G, s['depth'] * np.exp(-((U - s['x'])**2 + (V - s['y'])**2) / (2 * (s['r'] / 2)**2)))
    q = np.maximum(q0 * (1 - G), 0.01); q = q / q[m].mean()
    prm = dict(solver.P); prm.update(over); fbar = mean_scale * prm['f0']
    p, inf = solver.solve(L, fbar * q[m], prm=prm)
    rho = solver.fstar(pcrit, prm) / fbar
    # H range over the demand-side parameter box of the paper (Vmax, pa, Km), kappa and f0 fixed
    box = BOX if uncertainty is None else box_around(prm, uncertainty)
    corners = []
    for Vm in box['Vmax']:
        for pa in box['pa']:
            for Km in box['Km']:
                pr = dict(prm, Vmax=Vm, pa=pa, Km=Km); corners.append((solver.fstar(pcrit, pr) / fbar, pr))
    rng = {}
    for name, (r, pr) in (('low', min(corners, key=lambda c: c[0])), ('high', max(corners, key=lambda c: c[0]))):
        pp, _ = solver.solve(L, fbar * q[m], prm=pr)
        rng[name] = dict(rho=float(r), H=float((pp < pcrit).mean() * 100), Fq=float((q[m] < r).mean() * 100))
    pf = np.full(m.shape, np.nan); pf[m] = p; qf = np.where(m, q, np.nan)
    return dict(p=pf, q=qf, pmin=float(p.min()), pmean=float(p.mean()), H=solver.hyp(p, (5, 10, 15, 20)),
                H_pcrit=float((p < pcrit).mean() * 100), qmin=float(q[m].min()), rho=float(rho),
                Fq_rho=float((q[m] < rho).mean() * 100), uniform_p=solver.uniform_p(fbar, prm), solver=inf, range=rng, box={k: list(v) for k, v in box.items()})
