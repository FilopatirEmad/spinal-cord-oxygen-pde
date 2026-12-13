"""exp4.py - margin ratio rho as a function of the baseline tissue PO2 p0 (Section VI-E of the paper).

With p0 the PO2 that uniform perfusion f0 produces, the local balance (4) at p = p0 gives
    Vmax / (kappa f0) = (pa - p0)(Km + p0) / p0,
so the margin ratio depends on the baseline PO2, the capillary pressure, Km and the threshold only:
    rho = [pcrit / ((pa - pcrit)(Km + pcrit))] * [(pa - p0)(Km + p0) / p0].
rho = 1 exactly when p0 = pcrit, i.e. rho >= 1 means that normal tissue is already hypoxic.

Here kappa is re-calibrated for every p0 (Vmax, f0, pa, Km fixed) and Cases C, D, E are solved at k = 120, h = 0.1 mm.

Run:  python exp4.py      Output: exp4.json
"""
import json
import numpy as np
from scipy.optimize import brentq
from cordpde import *
from patterns import *

HORNS = [(-2.2, 1.0), (2.2, 1.0)]
PCRIT = 10.0
P0_LIST = [15.0, 20.0, 26.005, 30.0, 35.0, 40.0]

def rho_of(p0, prm=P, pc=PCRIT):
    return pc / ((prm['pa'] - pc) * (prm['Km'] + pc)) * ((prm['pa'] - p0) * (prm['Km'] + p0) / p0)

def kappa_for(p0, prm=P):
    return prm['Vmax'] * p0 / (prm['f0'] * (prm['pa'] - p0) * (prm['Km'] + p0))

def run(m, q, h):
    """m: mask, q: dict of relative perfusion maps, h in mm. Returns rows for the p0 sweep."""
    L, _ = build(m, h * 0.1)
    rows = []
    for p0 in P0_LIST:
        prm = dict(P); prm['kappa'] = kappa_for(p0)
        rho = rho_of(p0)
        row = {'p0': p0, 'rho': rho, 'kappa': prm['kappa']}
        pu, _ = solve(m, h, np.full(int(m.sum()), prm['f0']), prm)
        row['uniform_mean'] = float(pu.mean()); row['H10_A'] = float((pu < PCRIT).mean() * 100)
        for c in 'CDE':
            p, _ = solve(m, h, prm['f0'] * q[c][m], prm, Lneg=L)
            row['H10_' + c] = float((p < PCRIT).mean() * 100)
            row['Fq_' + c] = float((q[c][m] < rho).mean() * 100)
        rows.append(row)
    return rows

if __name__ == '__main__':
    h = 0.1
    m, u, v, ang = section(120, h)
    U, V = recentre(m, u, v, h)
    q = {'C': dip(U, V, m, [CENTRE], SX, SY, 0.32),
         'D': dip(U, V, m, HORNS, 0.9, 1.1, 0.72),
         'E': dip(U, V, m, HORNS, 0.9, 1.1, 0.40)}
    rows = run(m, q, h)
    # baseline PO2 below which a bilateral deficit of depth qmin is hypoxic at normal mean flow
    thr = {str(qm): float(brentq(lambda x: rho_of(x) - qm, PCRIT + 0.5, 60.0)) for qm in (0.72, 0.40, 0.32)}
    out = {'rows': rows, 'p0_threshold_for_qmin': thr,
           'rho_at_visagan': {'26.8': rho_of(26.8), '32.1': rho_of(32.1)}}
    json.dump(out, open('exp4.json', 'w'), indent=1)
    print('p0     rho    H10_C  H10_D  H10_E   | Fq_C  Fq_D  Fq_E')
    for r in rows:
        print('%-6.1f %.3f  %5.2f  %5.2f  %5.2f   | %5.2f %5.2f %5.2f' % (r['p0'], r['rho'], r['H10_C'], r['H10_D'], r['H10_E'], r['Fq_C'], r['Fq_D'], r['Fq_E']))
    print('p0 thresholds:', thr)
