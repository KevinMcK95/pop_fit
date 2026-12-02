"""Export a joint fit (TAG, default real2) to the pop_fit calibration JSON (pop_fit_data/gaia_dr3_kernel_v3.json).
Component order in the file: (plx, pmra, pmdec) — gaia_v3.py permutes to pop_fit's (pmra, pmdec, plx).
Units: mas, mas/yr, deg.  Errors (if TAG_errors.csv exists) are written per unconstrained parameter."""
import os, sys, json, numpy as np, pandas as pd
os.environ.setdefault('JOINT_NDEV', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_fit_v4 as V   # real4 copy
TAG = sys.argv[1] if len(sys.argv) > 1 else 'real2'
OUTF = sys.argv[2]   # S1 CV copy: output path required (never the pop_fit_data default)
th = np.load(V.OUT + f'{TAG}_theta.npy'); th = th[-1] if th.ndim == 2 else th
spec = V.param_spec(len(th) - sum(n for n, _ in V.param_spec(0).values())); p = V.unpack(th, spec)
B = {k: (lambda L: (L @ L.T))(np.asarray(V.chol3(p[k]))).tolist() for k in ('Ls', 'Lv', 'Ll')}
out = dict(
    provenance=f'kernel_v3 joint star + QSO calibration, fit {TAG} (pop_fit_review/kernel_v3/joint, LAB_NOTEBOOK 2.38)',
    order='plx, pmra, pmdec', G_ref=19.0, n10_radius_arcsec=10.0, dens='log(1 + n10/10)',
    B_short=B['Ls'], B_mid=B['Lv'], B_large=B['Ll'],
    theta_short_deg=float(V.THETA_S_MIN + np.exp(p['log_theta_s'][0])), theta_mid_deg=float(np.exp(p['log_theta_0'][0])),
    theta_large_deg=12.0, gamma_short=float(p['gamma'][0]), beta_plx=float(p['beta'][0]), beta_pm=float(p['beta'][1]),
    a6=float(np.exp(p['log_a6'][0])), k_plx=p['k_plx'].tolist(), k_pm=p['k_pm'].tolist(), G_bright=float(V.G_BRIGHT),
    floor_plx=float(np.exp(p['log_floor'][0])), floor_pm=float(np.exp(p['log_floor'][1])),
    crowd_plx=p['crowd_plx'].tolist(), crowd_pm=p['crowd_pm'].tolist(),
    zp_nodes=V.ZP_NODES.tolist(), zp=p['zp'].tolist(),
    kernel_forms=dict(short='B_short exp(-θ/θ_short) d_i d_j, d = exp(γ dens)', mid='B_mid / (1 + θ/θ_mid)',
                      large='B_large exp(-θ/θ_large)', amplitude='a_c(G) = exp(β_c (G − 19)) × a6 [6p]',
                      k='log k = k0 + k1 (G−19) + k2 dens + k3 [6p] + k4 (RUWE − 1) + k5 min(G − G_bright, 0)', zp='zp(G) for all stars (subtract), nodes zp_nodes', crowd='σ = exp(c0 + c1 (G−19)) dens'))
ef = V.OUT + f'{TAG}_hess_errors.csv'
if not os.path.exists(ef):
    ef = V.OUT + f'{TAG}_errors.csv'
if os.path.exists(ef):
    E_ = pd.read_csv(ef); E_ = E_[~E_.name.str.startswith('log_sint')]
    out['errors_unconstrained'] = dict(zip(E_.name, E_.err.astype(float)))
    out['errors_note'] = ('FORMAL Laplace errors of the composite (patch-independent) REML likelihood at the L-BFGS cap: '
                          'far too small, some 0 (no curvature); not a realistic calibration uncertainty (LAB_NOTEBOOK 2.39)')
json.dump(out, open(OUTF, 'w'), indent=1)
print('wrote', OUTF, '(errors included)' if 'errors_unconstrained' in out else '(no errors yet)')
