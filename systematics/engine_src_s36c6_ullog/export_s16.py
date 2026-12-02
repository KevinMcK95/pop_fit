"""export_s16.py (gaia-sys instance 3, 2026-11-18): S16 fit -> pop_fit / harness calibration JSON (gaia_v3 format of the published real4c JSON)
plus the S16 blocks in the ab_1119 candidate format (gaia_v3.cand_pm_terms: x_mp, x_gr, c5G, cgG with zero centring means, i.e. uncentred terms) and:
  cand_plx  {x_mp, mp_mean 0, mp_nan 0}
  qso_class {k4_plx, k4_pm, x_mp_pm, x_mp_plx, x_gr} (separate QSO slopes on the same Gaia features; consumers must apply them to QSO rows; NOT read by
            the ab_1119 pop-fit code yet)
  ruwe_term 'all' (quasars use their real RUWE / multi-peak) unless qso_features = 'stars'
  beta3     {beta_pm_mid, beta_pm_large} (kernel amplitude slopes; consumers that ignore it use beta_pm for every component)
  oc_hyper  {f, tau} (OC sigma_int hierarchy; diagnostics only)
Usage: JOINT_OUT=<dir>/ JOINT_S16=<cfg> python -I export_s16.py TAG OUT.json"""
import os, sys, json, numpy as np
os.environ.setdefault('JOINT_NDEV', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_fit_v4 as V
TAG, OUTF = sys.argv[1], sys.argv[2]
res = json.load(open(V.OUT + f'{TAG}_result.json')); labels = res['labels']
th = np.load(V.OUT + f'{TAG}_theta.npy'); spec = V.param_spec(len(labels)); assert len(th) == sum(n for n, _ in spec.values())
p = V.unpack(th, spec)
B = {k: (lambda L: (L @ L.T))(np.asarray(V.chol3(p[k]))).tolist() for k in ('Ls', 'Lv', 'Ll')}
out = dict(
    provenance=f'S16 Gaia-only joint refit of the real4c objective, fit {TAG} (pop_fit_review/s16; options {json.dumps(V.S16)}); no HST input',
    order='plx, pmra, pmdec', G_ref=19.0, n10_radius_arcsec=10.0, dens='log(1 + n10/10)',
    B_short=B['Ls'], B_mid=B['Lv'], B_large=B['Ll'],
    theta_short_deg=float(V.THETA_S_MIN + np.exp(p['log_theta_s'][0])), theta_mid_deg=float(np.exp(p['log_theta_0'][0])),
    theta_large_deg=12.0, gamma_short=float(p['gamma'][0]), beta_plx=float(p['beta'][0]), beta_pm=float(p['beta'][1]),
    a6=float(np.exp(p['log_a6'][0])), k_plx=np.asarray(p['k_plx']).tolist(), k_pm=np.asarray(p['k_pm']).tolist(), G_bright=float(V.G_BRIGHT),
    floor_plx=float(np.exp(p['log_floor'][0])), floor_pm=float(np.exp(p['log_floor'][1])),
    crowd_plx=np.asarray(p['crowd_plx']).tolist(), crowd_pm=np.asarray(p['crowd_pm']).tolist(),
    zp_nodes=V.ZP_NODES.tolist(), zp=np.asarray(p['zp']).tolist(),
    n10_sources='all', ruwe_term=('stars' if V.S16_QSO == 'stars' else 'all'),
    kernel_forms=dict(short='B_short exp(-θ/θ_short) d_i d_j, d = exp(γ dens)', mid='B_mid / (1 + θ/θ_mid)',
                      large='B_large exp(-θ/θ_large)', amplitude='a_c(G) = exp(β_c (G − 19)) × a6 [6p]' + (' (PM: β per component, beta3)' if V.S16_BETA3 else ''),
                      k='log k = k0 + k1 (G−19) + k2 dens + k3 [6p] + k4 (RUWE − 1) + k5 min(G − G_bright, 0) + cand terms',
                      zp='zp(G) for all stars (subtract), nodes zp_nodes', crowd='σ = exp(c0 + c1 (G−19) [+ cgG spline]) dens'),
    bright_frame='CG&B21 + J2 (S22 d / S27: extra spin at G < 13 and ramp spin at 13-14.5, referenced to G >= 14.5 OC members) on the PMs of all calibration stars')
cp = {'name': f'S16 {TAG}', 'source': 'S16 joint fit (uncentred terms: means 0)', 'mp_nan': 0.0}
if V.S16_MP:
    cp.update(x_mp=float(p['xmp'][0]), mp_mean=0.0)
    out['cand_plx'] = dict(name=f'S16 {TAG} multi-peak on k_plx', x_mp=float(p['xmp'][1]), mp_mean=0.0, mp_nan=0.0)
if V.S16_GR:
    cp.update(x_gr=float(p['xgr'][0]), gr_mean=0.0)
if V.P5 is not None:
    cp['c5G'] = dict(knots=V.S16_C5G.tolist(), mean=[0.0] * V.P5.shape[0], coef=(V.P5 @ np.asarray(p['c5g'])).tolist())
if V.PC is not None:
    cp['cgG'] = dict(knots=V.S16_CGG.tolist(), mean=[0.0] * V.PC.shape[0], coef=(V.PC @ np.asarray(p['cgg'])).tolist())
if len(cp) > 3:
    out['cand_pm'] = cp
if V.S16_QSO == 'class':
    q = np.asarray(p['qcls']).tolist(); qc = dict(k4_plx=q[0], k4_pm=q[1]); j = 2
    if V.S16_MP:
        qc.update(x_mp_pm=q[j], x_mp_plx=q[j + 1]); j += 2
    if V.S16_GR:
        qc['x_gr'] = q[j]
    qc['note'] = 'QSO rows use these slopes on their REAL RUWE / multi-peak instead of the stellar k4 / x_mp / x_gr'
    out['qso_class'] = qc
if V.S16_BETA3:
    out['beta3'] = dict(beta_pm_mid=float(p['beta3'][0]), beta_pm_large=float(p['beta3'][1]))
if V.S16_OCHIER:
    out['oc_hyper'] = dict(f=float(np.exp(p['oc_hyp'][0])), tau=float(np.exp(p['oc_hyp'][1])))
json.dump(out, open(OUTF, 'w'), indent=1)
print('wrote', OUTF)
