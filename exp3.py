"""exp3.py - extra analyses reported in the paper.

1. uniform-perfusion check: algebraic solution (uniform_p) vs PDE solver
2. H5/H10/H15/H20 for Cases A-E at k=120 (h=0.05 mm)
3. Table VI: H10 for Cases C, D, E at the extremes of every OAT parameter range (k=120, h=0.1 mm)
4. closed-form lognormal estimate H ~ Phi((ln rho + s^2/2)/s), s^2 = ln(1+CV^2), vs exp2.json whole-cord means

Run:  python exp3.py      (needs exp2.json from exp2.py for part 4)
Output: exp3.json
"""
import json, os
import numpy as np
from scipy.stats import norm
from cordpde import *
from patterns import *

HORNS = [(-2.2, 1.0), (2.2, 1.0)]
out = {}

def make_cases(h, k=120):
    m, u, v, ang = section(k, h)
    U, V = recentre(m, u, v, h)
    q = {'A': np.ones_like(U),
         'B': gradient(U, V, m, -0.4),
         'C': dip(U, V, m, [CENTRE], SX, SY, 0.32),
         'D': dip(U, V, m, HORNS, 0.9, 1.1, 0.72),
         'E': dip(U, V, m, HORNS, 0.9, 1.1, 0.40)}
    return m, q

def frac(p, thr): return float((p < thr).mean() * 100)

# ---- 1. uniform check -------------------------------------------------
m, q = make_cases(0.1)
p, info = solve(m, 0.1, np.full(int(m.sum()), P['f0']))
out['uniform_check'] = {'analytic': float(uniform_p(P['f0'])), 'pde_mean': float(p.mean()),
                        'pde_min': float(p.min()), 'pde_max': float(p.max()),
                        'balance': float(info['balance'])}
print('1. uniform: analytic %.6f  PDE mean %.6f' % (out['uniform_check']['analytic'], p.mean()))

# ---- 2. thresholds at k=120, h=0.05 ----------------------------------
m, q = make_cases(0.05)
L, _ = build(m, 0.05 * 0.1)
out['thresholds_k120_h005'] = {}
print('2. thresholds (k=120, h=0.05)')
for c, qq in q.items():
    p, _i = solve(m, 0.05, P['f0'] * qq, Lneg=L)
    row = {t: frac(p, t) for t in (5, 10, 15, 20)}
    row['pmin'] = float(p.min()); row['pmean'] = float(p.mean())
    out['thresholds_k120_h005'][c] = row
    print('  ', c, {k_: round(v, 2) for k_, v in row.items()})

# ---- 3. Table VI -----------------------------------------------------
m, q = make_cases(0.1)
L, _ = build(m, 0.1 * 0.1)
runs = [('baseline', None)] + [(n, v) for n, vs in
        (('Km', (0.4, 10.5)), ('pa', (45.0, 75.0)), ('Vmax', (2.0 / 6000, 4.75 / 6000)),
         ('kappa', (0.7e-3, 2.0e-3)), ('f0', (2.0e-3, 10.0e-3))) for v in vs]
out['table_VI'] = []
print('3. Table VI (k=120, h=0.1): parameter value rho | H10 C D E')
for name, val in runs:
    prm = dict(P)
    if name != 'baseline': prm[name] = val
    rho = fstar(10, prm) / prm['f0']
    row = {}
    for c in 'CDE':
        p, _i = solve(m, 0.1, prm['f0'] * q[c], prm=prm, Lneg=L)
        row[c] = frac(p, 10)
    out['table_VI'].append({'param': name, 'value': val, 'rho': float(rho), **row})
    print('  ', name, val, round(rho, 3), [round(row[c], 2) for c in 'CDE'])

# ---- 4. lognormal closed form vs ensemble ----------------------------
rho0 = fstar(10) / P['f0']
out['lognormal'] = []
print('4. closed form vs ensemble (whole-cord means), rho = %.3f' % rho0)
if os.path.exists('exp2.json'):
    ens = json.load(open('exp2.json'))
    for cv in (0.2, 0.4, 0.6):
        s2 = np.log(1 + cv ** 2)
        H = float(norm.cdf((np.log(rho0) + s2 / 2) / np.sqrt(s2)) * 100)
        e = [r['mean'] for r in ens if abs(r['cv'] - cv) < 1e-9 and r['n'] == 1]
        out['lognormal'].append({'cv': cv, 'closed_form': H, 'ensemble_means': e})
        print('  CV', cv, 'closed form %.2f' % H, 'ensemble', [round(x, 2) for x in e])
else:
    print('  exp2.json not found - run exp2.py first')

json.dump(out, open('exp3.json', 'w'), indent=1)
print('saved exp3.json')
