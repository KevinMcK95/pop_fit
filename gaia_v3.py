# ab_1122 copy (gaia-sys instance 3, 2026-11-18): S16 support (qso_class, beta3) by patch_s16pop.py
# prod_v3j2cand11 (staging_v3j2cand_1.1, 2026-11-20): v3j2cand 1.1 law, driven by the calibration JSON (schema-2 keys; absent = the 1.0.0 law, bit for bit):
#   cand_pm.c5G.off_below_G  5p rows with G < off_below_G get the 6p (zero) c5G basis row;  cand_pm.cgG.clamp_max_G  crowding-G spline at min(G, clamp);
#   quality_terms {multi_peak, ruwe, n10}: rows flagged as quasars (noise_cov qrows; build_gp_v3 conditioning QSOs) use RUWE := 1 and n10 := 0
#   (stars_only) and their REAL multi-peak if multi_peak == 'shared' (0 if 'stars_only').  See quality_inputs().
"""
Kernel v3 Gaia DR3 error / systematics model for pop_fit (LAB_NOTEBOOK 2.38): the joint star + QSO calibration
(pop_fit_review/kernel_v3/joint, fit real2) applied exactly as it was trained.

Per source (production-corrected astrometry: L21, 6p conditioning, qso_sys; pop_fit order pmra, pmdec, plx):
  noise   S_tot = D S D + diag(floor²) + diag(σ_crowd²) + a aᵀ ∘ B_short d²
          D = diag(k_pm, k_pm, k_plx), log k = k0 + k1 (G − 19) + k2 dens + k3 [6p],  dens = log(1 + n10/10),
          real4 calibrations (6 coefficients, 11-04): + k4 (RUWE − 1) + k5 min(G − G_bright, 0), G_bright = 13 (RUWE needed),
          n10 = Gaia 5p/6p sources within 10″ in the field's own (full) download (pop_fit downloads hold no 2p sources),
          σ_crowd = exp(c0 + c1 (G − 19)) dens,  a_c = exp(β_c (G − 19)) × a6 [6p],  d = exp(γ dens).
          The ~3″ short-range term enters as per-source variance (its correlation between distinct members is
          dropped; pairs closer than ~10″ are rare outside crowded cores — report_close_pairs()).
  field   s(x) = a ∘ f(x), f ~ GP(0, B_mid / (1 + θ/θ_mid) + B_large exp(−θ/θ_large)) with the ϖ–PM cross terms;
          represented at inducing points Z (gp_sys.inducing_points), conditioned analytically on the field's QSOs
          (residual = a_q ∘ f(x_q) + noise_q, noise_q = S_tot of the QSO with n10 = 0), projected to the sources
          by kriging (W = K_xZ K_ZZ⁻¹) with the FITC remainder added to S_tot.
  zp      stars' parallax offset zp(G) relative to L21 + qso_sys (piecewise linear), applied to the member class
          only: the QSO class has zp = 0 by construction, and the MW class is trained on the field's own stars
          (its XD model already contains their offset).
"""
import json
import numpy as np
from config import popfit_data_path

DEFAULT_PATH = popfit_data_path('systematics_models/gaia_dr3_kernel_v3.json', must_exist=False)   # portable build; NOT shipped
PERM = [1, 2, 0]           # pop_fit component j = calibration component PERM[j]  (calibration order plx, pmra, pmdec)
DEG = np.pi / 180


def load(path=None):
    c = json.load(open(path or DEFAULT_PATH))
    for k in ('B_short', 'B_mid', 'B_large'):
        c[k + '_pop'] = np.asarray(c[k], float)[np.ix_(PERM, PERM)]
    c['path'] = path or DEFAULT_PATH
    # 6-coefficient noise models (real4+) must say which sources the RUWE term applies to (real4b: 'stars' - QSOs get
    # RUWE := 1, as in the calibration's build_patch; kernel_v3/joint_real4b, LAB_NOTEBOOK 11-04)
    if any(len(c[k]) == 6 for k in ('k_plx', 'k_pm')) and c.get('ruwe_term') not in ('stars', 'all'):
        raise ValueError(f"{c['path']}: 6-term noise model without 'ruwe_term' ('stars' or 'all')")
    _check_v11(c)
    return c


QUALITY_FEATURES = {'multi_peak': ('shared', 'stars_only'), 'ruwe': ('stars_only',), 'n10': ('stars_only',)}
_SPLINE_KEYS = {'c5G': {'knots', 'mean', 'coef'}, 'cgG': {'knots', 'mean', 'coef'}}
_EDGE_KEY = {'c5G': 'off_below_G', 'cgG': 'clamp_max_G'}


def _check_v11(c):
    """v3j2cand 1.1 keys (prod_v3j2cand11): strict vocabulary; a calibration with quality_terms must carry both spline-edge keys (null allowed)."""
    qt = c.get('quality_terms')
    if qt is not None:
        if not isinstance(qt, dict) or set(qt) != set(QUALITY_FEATURES):
            raise ValueError(f"{c['path']}: quality_terms must have exactly the keys {sorted(QUALITY_FEATURES)}, got {qt!r}")
        for k, v in qt.items():
            if v not in QUALITY_FEATURES[k]:
                raise ValueError(f"{c['path']}: quality_terms.{k} = {v!r} not implemented ({QUALITY_FEATURES[k]})")
        if c.get('ruwe_term') != 'stars':
            raise ValueError(f"{c['path']}: quality_terms needs ruwe_term 'stars'")
    cp = c.get('cand_pm')
    if cp is not None:
        for s, base in _SPLINE_KEYS.items():
            if s not in cp:
                continue
            extra = set(cp[s]) - base - {_EDGE_KEY[s]}
            if extra:
                raise ValueError(f"{c['path']}: cand_pm.{s}: unknown key(s) {sorted(extra)}")
            if qt is not None and _EDGE_KEY[s] not in cp[s]:
                raise ValueError(f"{c['path']}: cand_pm.{s}.{_EDGE_KEY[s]} missing (a 1.1 calibration states its edges explicitly; null = none)")
            v = cp[s].get(_EDGE_KEY[s])
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v)):
                raise ValueError(f"{c['path']}: cand_pm.{s}.{_EDGE_KEY[s]} must be a number or null")


def quality_inputs(cal, n10, ruwe, mp, qrows):
    """v3j2cand 1.1 quasar rule: the (n10, ruwe, mp) the law uses.  Calibration without quality_terms (1.0.0 and earlier): inputs unchanged.
    With quality_terms: qrows (bool, N) = quasar rows (required); ruwe / n10 'stars_only' -> 1 / 0 on quasar rows; multi_peak 'shared' -> the real
    value (finite required on every row), 'stars_only' -> 0 on quasar rows."""
    qt = cal.get('quality_terms')
    if qt is None:
        return n10, ruwe, mp
    n10a = np.asarray(n10, float); N = len(n10a)
    if qrows is None or len(qrows) != N:
        raise ValueError('v3j2cand 1.1 calibration (quality_terms): noise_cov needs qrows (the quasar rows), one per source')
    q = np.asarray(qrows, bool)
    n10e = np.where(q, 0.0, n10a)
    ruwee = None if ruwe is None else np.where(q, 1.0, np.asarray(ruwe, float))
    if ruwee is None and q.all():
        ruwee = np.ones(N)
    mpe = mp
    if cal.get('cand_pm') is not None or cal.get('cand_plx') is not None:
        if mp is None:
            raise ValueError('v3j2cand 1.1 calibration: the multi-peak terms need ipd_frac_multi_peak')
        mpa = np.asarray(mp, float)
        if qt['multi_peak'] == 'shared':
            if not np.isfinite(mpa).all():
                raise ValueError(f'v3j2cand 1.1 (multi_peak shared): {int((~np.isfinite(mpa)).sum())} non-finite ipd_frac_multi_peak (stars or quasars)')
            mpe = mpa
        else:
            mpe = np.where(q, 0.0, mpa)
    return n10e, ruwee, mpe


def dens_from_n10(n10):
    return np.log1p(np.nan_to_num(np.asarray(n10, float), nan=0.0) / 10.0)


def count_n10(ra, dec, all_ra, all_dec, radius_arcsec=10.0):
    """Number of OTHER sources of the full download within radius of each (ra, dec)."""
    from scipy.spatial import cKDTree
    c0 = np.cos(np.radians(np.nanmedian(all_dec)))
    T = cKDTree(np.column_stack([np.asarray(all_ra) * c0, np.asarray(all_dec)]) * 3600)
    q = np.column_stack([np.asarray(ra) * c0, np.asarray(dec)]) * 3600
    return np.array([len(i) - 1 for i in T.query_ball_point(q, radius_arcsec)], float)


def amplitude(cal, G, sol):
    """(N, 3) amplitude factors a_c in pop order (pmra, pmdec, plx)."""
    g = np.where(np.isfinite(G), np.asarray(G, float), cal['G_ref']) - cal['G_ref']
    six = np.asarray(sol) == 95
    a = np.stack([np.exp(cal['beta_pm'] * g), np.exp(cal['beta_pm'] * g), np.exp(cal['beta_plx'] * g)], 1)
    return a * np.where(six, cal['a6'], 1.0)[:, None]


def log_k(cal, v, G, n10, sol, ruwe=None):
    """log error-inflation factor for coefficient list v (k_plx or k_pm): 4 terms (real2/real3) or 6 (real4: + RUWE, G < 13)."""
    Gf = np.where(np.isfinite(G), np.asarray(G, float), cal['G_ref'])
    g = Gf - cal['G_ref']; six = (np.asarray(sol) == 95).astype(float); dens = dens_from_n10(n10)
    out = v[0] + v[1] * g + v[2] * dens + v[3] * six
    if len(v) == 6:
        if ruwe is None:
            raise ValueError(f"{cal.get('path', 'calibration')}: RUWE / bright noise terms need the sources' RUWE")
        r = np.asarray(ruwe, float)
        if not np.isfinite(r).all():
            raise ValueError('noise model: non-finite RUWE')
        out = out + v[4] * (r - 1.0) + v[5] * np.minimum(Gf - cal.get('G_bright', 13.0), 0.0)
    elif len(v) != 4:
        raise ValueError(f'noise model: {len(v)} k coefficients (expected 4 or 6)')
    return out


def _bsp(x, knots):
    from scipy.interpolate import BSpline
    kn = np.asarray(knots, float); t = np.r_[[kn[0]] * 3, kn, [kn[-1]] * 3]
    return BSpline.design_matrix(np.clip(np.asarray(x, float), kn[0], kn[-1] - 1e-9), t, 3).toarray()


def cand_pm_terms(cal, G, sol, ruwe, mp):
    """A/B 11-18 (gaia-sys; ab_1118 copy only): candidate PM noise pieces fitted in the Gaia-only harness (checks_1117/gh, REML):
    returns (dlk, dcr): added to log k_pm and to the log crowding amplitude (pm).  Bases exactly as gh_bases*.parquet (centred with the
    harness means stored in cal['cand_pm'])."""
    c = cal['cand_pm']; Gf = np.where(np.isfinite(G), np.asarray(G, float), cal['G_ref']); g = Gf - cal['G_ref']
    five = (np.asarray(sol) != 95).astype(float); dlk = np.zeros(len(Gf)); dcr = np.zeros(len(Gf))
    if 'x_mp' in c:
        if mp is None:
            raise ValueError('candidate noise law: multi-peak term needs ipd_frac_multi_peak')
        x = np.log1p(np.asarray(mp, float)); x = np.where(np.isfinite(x), x, c['mp_nan'])
        dlk += c['x_mp'] * (x - c['mp_mean'])
    if 'x_gr' in c:
        r = np.asarray(ruwe, float)
        dlk += c['x_gr'] * (g * (r - 1.0) - c['gr_mean'])
    if 'c5G' in c:
        _e5 = c['c5G'].get('off_below_G')                     # v3j2cand 1.1 bright edge: 5p rows below it get the 6p (zero) basis row
        _on = five if _e5 is None else five * (Gf >= _e5)
        B = _bsp(Gf, c['c5G']['knots']) * _on[:, None]; dlk += (B - np.asarray(c['c5G']['mean'])) @ np.asarray(c['c5G']['coef'])
    if 'cgG' in c:
        _eg = c['cgG'].get('clamp_max_G')                     # v3j2cand 1.1 faint edge: spline argument clamped
        B = _bsp(Gf if _eg is None else np.minimum(Gf, _eg), c['cgG']['knots']); dcr += (B - np.asarray(c['cgG']['mean'])) @ np.asarray(c['cgG']['coef'])
    return dlk, dcr


def noise_cov(cal, S, G, n10, sol, ruwe=None, mp=None, isq=None, qrows=None):
    """(N, 3, 3) total per-source noise covariance (pop order), excluding the member intrinsic dispersion.
    ab_1118: if cal has 'cand_pm', the candidate PM pieces (cand_pm_terms) modify k_pm and the PM crowding amplitude.
    prod_v3j2cand11: qrows = quasar rows for the v3j2cand 1.1 quality-term rule (required when cal has quality_terms; quality_inputs())."""
    S = np.asarray(S, float); N = len(S)
    n10, ruwe, mp = quality_inputs(cal, n10, ruwe, mp, qrows)
    g = np.where(np.isfinite(G), np.asarray(G, float), cal['G_ref']) - cal['G_ref']
    dens = dens_from_n10(n10)
    lk = lambda v: log_k(cal, v, G, n10, sol, ruwe)
    kpm, kplx = np.exp(lk(cal['k_pm'])), np.exp(lk(cal['k_plx']))
    dcr = np.zeros(N)
    if cal.get('cand_pm') is not None:
        _r = np.ones(N) if ruwe is None else np.asarray(ruwe, float)
        dlk, dcr = cand_pm_terms(cal, G, sol, _r, mp); kpm = kpm * np.exp(dlk)
    if cal.get('cand_plx') is not None:                  # ab_1119 (gaia-sys 11-18, user-approved (i)): multi-peak term on k_plx
        if mp is None:
            raise ValueError('candidate noise law: the k_plx multi-peak term needs ipd_frac_multi_peak')
        _c = cal['cand_plx']; _x = np.log1p(np.asarray(mp, float)); _x = np.where(np.isfinite(_x), _x, _c['mp_nan'])
        kplx = kplx * np.exp(_c['x_mp'] * (_x - _c['mp_mean']))
    if cal.get('qso_class') is not None and isq is not None and np.any(isq):   # ab_1122 (S16): QSO slopes on the real features
        if ruwe is None:
            raise ValueError('qso_class calibration: noise_cov needs the real RUWE')
        q = cal['qso_class']; iq = np.asarray(isq, bool); r1 = np.asarray(ruwe, float) - 1.0
        _x = np.zeros(N) if mp is None else np.log1p(np.asarray(mp, float)); _x = np.where(np.isfinite(_x), _x, 0.0)
        gq = np.where(np.isfinite(G), np.asarray(G, float), cal['G_ref']) - cal['G_ref']
        dpm = (q['k4_pm'] - cal['k_pm'][4]) * r1 + (q.get('x_mp_pm', 0.0) - cal.get('cand_pm', {}).get('x_mp', 0.0)) * _x \
            + (q.get('x_gr', 0.0) - cal.get('cand_pm', {}).get('x_gr', 0.0)) * gq * r1
        dpx = (q['k4_plx'] - cal['k_plx'][4]) * r1 + (q.get('x_mp_plx', 0.0) - cal.get('cand_plx', {}).get('x_mp', 0.0)) * _x
        kpm = np.where(iq, kpm * np.exp(dpm), kpm); kplx = np.where(iq, kplx * np.exp(dpx), kplx)
    D = np.stack([kpm, kpm, kplx], 1)
    out = S * D[:, :, None] * D[:, None, :]
    cr = lambda v: np.exp(v[0] + v[1] * g) * dens
    var = np.stack([cal['floor_pm']**2 + (cr(cal['crowd_pm']) * np.exp(dcr))**2, cal['floor_pm']**2 + (cr(cal['crowd_pm']) * np.exp(dcr))**2,
                    cal['floor_plx']**2 + cr(cal['crowd_plx'])**2], 1)
    out = out + np.einsum('ni,ij->nij', var, np.eye(3))
    return out + short_cov(cal, G, n10, sol)


def short_cov(cal, G, n10, sol):
    """(N, 3, 3) per-source variance of the ~3″ short-range term, a aᵀ ∘ B_short d² (pop order; part of noise_cov)."""
    a = amplitude(cal, G, sol); d2 = np.exp(2 * cal['gamma_short'] * dens_from_n10(n10))
    return np.einsum('ni,nj->nij', a, a) * cal['B_short_pop'][None] * d2[:, None, None]


def zp_star(cal, G):
    """Stars' parallax offset (mas) to SUBTRACT, relative to L21 + qso_sys."""
    return np.interp(np.where(np.isfinite(G), np.asarray(G, float), cal['G_ref']), cal['zp_nodes'], cal['zp'])


def _unit(ra, dec):
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def _theta(u1, u2):
    ch = np.sqrt(np.clip(((u1[:, None, :] - u2[None, :, :])**2).sum(-1), 0, None))
    return 2 * np.arcsin(np.clip(ch / 2, 0, 1)) / DEG


def smooth_cov(cal, u1, u2):
    """(n1, 3, n2, 3) unit-amplitude smooth-field covariance (pop order)."""
    t = _theta(u1, u2)
    k = (1.0 / (1.0 + t / cal['theta_mid_deg']))[:, :, None, None] * cal['B_mid_pop'] \
        + np.exp(-t / cal['theta_large_deg'])[:, :, None, None] * cal['B_large_pop']
    return np.transpose(k, (0, 2, 1, 3))


def build_gp_v3(cal, center, extent_deg, star_ra, star_dec, star_G, star_sol, q_ra, q_dec, q_resid, q_S, q_G, q_sol,
                n_rings=3, max_qso=1500, jitter=1e-12, q_ruwe=None, q_mp=None):
    """
    QSO-conditioned smooth field at inducing points and the projection to the sources.
    q_resid (M, 3): QSO pmra − drift, pmdec − drift, plx (pop order); q_S (M, 3, 3) their raw Gaia covariances
    (the v3 noise model with n10 = 0 is applied here).  Returns dict(mode='v3', m_Z, L_Z, W3 (N, 3, 3nz) incl. the
    sources' amplitudes, Wc (3, 3nz) at the centre for G = 19 5p, fitc (N, 3, 3), q_loo_mean, q_loo_var_s, ...).
    """
    from gp_sys import inducing_points
    zra, zde = inducing_points(center[0], center[1], extent_deg, n_rings=n_rings)
    uZ = _unit(zra, zde); nz = len(zra)
    uq = _unit(q_ra, q_dec)
    if len(uq) > max_qso:                                        # nearest QSOs to the centre
        dq = _theta(_unit([center[0]], [center[1]]), uq)[0]
        keep = np.argsort(dq)[:max_qso]
        uq, q_resid, q_S, q_G, q_sol = uq[keep], q_resid[keep], q_S[keep], q_G[keep], np.asarray(q_sol)[keep]
        q_ruwe = None if q_ruwe is None else np.asarray(q_ruwe)[keep]
        q_mp = None if q_mp is None else np.asarray(q_mp)[keep]
    M = len(uq)
    if cal.get('ruwe_term') == 'stars':                          # the calibration's RUWE term is for stars only
        q_ruwe = np.ones(M)
    aq = amplitude(cal, q_G, q_sol)
    # ab_1118: the QSO cache has no ipd_frac_multi_peak -> conditioning QSOs get mp = 0 under a candidate law (7.7 % of harness QSOs
    # have mp > 0; documented approximation of the A/B, LAB_NOTEBOOK 11-18)
    if cal.get('quality_terms') is not None:                     # prod_v3j2cand11 (v3j2cand 1.1): quasar rule from the calibration; real multi-peak if shared
        if cal['quality_terms']['multi_peak'] == 'shared' and (q_mp is None or len(q_mp) != M):
            raise ValueError('v3j2cand 1.1 (multi_peak shared): build_gp_v3 needs q_mp (ipd_frac_multi_peak of every conditioning QSO)')
        Nq = noise_cov(cal, q_S, q_G, np.zeros(M), q_sol, q_ruwe, mp=(np.zeros(M) if q_mp is None else np.asarray(q_mp, float)),
                       isq=(np.ones(M, bool) if cal.get('qso_class') is not None else None), qrows=np.ones(M, bool))
    else:
        Nq = noise_cov(cal, q_S, q_G, np.zeros(M), q_sol, q_ruwe, mp=(np.zeros(M) if (cal.get('cand_pm') is not None or cal.get('cand_plx') is not None) else None),
                       isq=(np.ones(M, bool) if cal.get('qso_class') is not None else None))
    if cal.get('beta3') is not None:                             # ab_1122 (S16): per-component PM amplitude slopes
        return _gp_v3_beta3(cal, center, uZ, nz, uq, q_resid, q_G, q_sol, Nq, M, star_ra, star_dec, star_G, star_sol, jitter)
    Kqq = smooth_cov(cal, uq, uq) * aq[:, :, None, None] * aq[None, None, :, :]
    Kqq = Kqq.reshape(3 * M, 3 * M)
    Nblk = np.zeros((M, 3, M, 3)); Nblk[np.arange(M), :, np.arange(M), :] = Nq
    Kt = Kqq + Nblk.reshape(3 * M, 3 * M) + jitter * np.eye(3 * M)
    r = np.asarray(q_resid, float).reshape(-1)
    ok = np.isfinite(r)
    Kt = Kt[np.ix_(ok, ok)]; r = r[ok]
    L = np.linalg.cholesky(Kt)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, r))
    KZq = (smooth_cov(cal, uZ, uq) * aq[None, None, :, :]).reshape(3 * nz, 3 * M)[:, ok]
    KZZ = smooth_cov(cal, uZ, uZ).reshape(3 * nz, 3 * nz) + jitter * np.eye(3 * nz)
    m_Z = KZq @ alpha
    V_ = np.linalg.solve(L, KZq.T)
    C_Z = KZZ - V_.T @ V_
    C_Z = 0.5 * (C_Z + C_Z.T) + 1e-14 * np.eye(3 * nz)
    L_Z = np.linalg.cholesky(C_Z)
    # leave-one-out predictive mean / variance of the systematic at each QSO (diagnostics)
    Kinv_diag = np.einsum('ij,ij->j', np.linalg.inv(L), np.linalg.inv(L))
    loo = np.full(3 * M, np.nan); loo[ok] = r - alpha / Kinv_diag
    # projection to the sources
    us = _unit(star_ra, star_dec); N = len(us)
    a = amplitude(cal, star_G, star_sol)
    KxZ = smooth_cov(cal, us, uZ).reshape(3 * N, 3 * nz)
    LZZ = np.linalg.cholesky(KZZ)
    W = np.linalg.solve(LZZ.T, np.linalg.solve(LZZ, KxZ.T)).T          # (3N, 3nz) unit field
    # FITC remainder: Kxx − KxZ KZZ⁻¹ KZx per source (3x3), times amplitudes
    Kxx = np.repeat((cal['B_mid_pop'] + cal['B_large_pop'])[None], N, 0)
    Q = np.einsum('nia,nja->nij', KxZ.reshape(N, 3, 3 * nz), W.reshape(N, 3, 3 * nz))
    fitc = (Kxx - Q) * a[:, :, None] * a[:, None, :]
    W3 = W.reshape(N, 3, 3 * nz) * a[:, :, None]
    uc = _unit([center[0]], [center[1]])
    Wc = np.linalg.solve(LZZ.T, np.linalg.solve(LZZ, smooth_cov(cal, uc, uZ).reshape(3, 3 * nz).T)).T
    # free-amplitude form (--v3-free-amp): prior f_Z = λ chol(K_ZZ) z, the QSOs enter the model's likelihood directly
    # (DTC projection Wq of the inducing values + their noise and FITC remainder) instead of the analytic conditioning
    KqZ = (smooth_cov(cal, uq, uZ) * aq[:, :, None, None]).reshape(3 * M, 3 * nz)
    Wq = np.linalg.solve(LZZ.T, np.linalg.solve(LZZ, KqZ.T)).T                     # (3M, 3nz), amplitudes included
    Qq = np.einsum('mia,mja->mij', KqZ.reshape(M, 3, 3 * nz), Wq.reshape(M, 3, 3 * nz))
    Kqq_d = np.repeat((cal['B_mid_pop'] + cal['B_large_pop'])[None], M, 0) * aq[:, :, None] * aq[:, None, :]
    q_cov = Nq + (Kqq_d - Qq)
    return dict(mode='v3', m_Z=m_Z, L_Z=L_Z, W3=W3, Wc=Wc, fitc=fitc, n_z=nz, n_qso=M,
                LZZ=LZZ, Wq3=Wq.reshape(M, 3, 3 * nz), q_resid=np.asarray(q_resid, float), q_cov=q_cov,
                q_loo_mean=loo.reshape(M, 3), prior_sd_center=np.sqrt(np.diag(cal['B_mid_pop'] + cal['B_large_pop'])),
                post_sd_center=np.sqrt(np.clip(np.diag(Wc @ C_Z @ Wc.T), 0, None)), post_mean_center=Wc @ m_Z)


def report_close_pairs(ra, dec, radius_arcsec=10.0):
    """Fraction of sources with another source within radius (where dropping the short-range correlation matters)."""
    n = count_n10(ra, dec, ra, dec, radius_arcsec)
    return float(np.mean(n > 0)), int(np.sum(n)) // 2


def _amp_comp(cal, G, sol, comp):
    """ab_1122: (N, 3) amplitude of field component comp ('mid' / 'large') in pop order; PM slope beta3, parallax beta_plx, a6 [6p]."""
    g = np.where(np.isfinite(G), np.asarray(G, float), cal['G_ref']) - cal['G_ref']
    bpm = cal['beta3']['beta_pm_mid'] if comp == 'mid' else cal['beta3']['beta_pm_large']
    a = np.stack([np.exp(bpm * g), np.exp(bpm * g), np.exp(cal['beta_plx'] * g)], 1)
    return a * np.where(np.asarray(sol) == 95, cal['a6'], 1.0)[:, None]


def _kcomp(cal, u1, u2, comp):
    """(n1, 3, n2, 3) unit-amplitude covariance of ONE smooth component (pop order)."""
    t = _theta(u1, u2)
    k = ((1.0 / (1.0 + t / cal['theta_mid_deg']))[:, :, None, None] * cal['B_mid_pop'] if comp == 'mid'
         else np.exp(-t / cal['theta_large_deg'])[:, :, None, None] * cal['B_large_pop'])
    return np.transpose(k, (0, 2, 1, 3))


def _gp_v3_beta3(cal, center, uZ, nz, uq, q_resid, q_G, q_sol, Nq, M, star_ra, star_dec, star_G, star_sol, jitter):
    """build_gp_v3 with separate inducing values for the mid and large components (each scaled by its own amplitude law)."""
    C = ('mid', 'large')
    aq = {c: _amp_comp(cal, q_G, q_sol, c) for c in C}
    Kqq = sum(_kcomp(cal, uq, uq, c) * aq[c][:, :, None, None] * aq[c][None, None, :, :] for c in C).reshape(3 * M, 3 * M)
    Nblk = np.zeros((M, 3, M, 3)); Nblk[np.arange(M), :, np.arange(M), :] = Nq
    Kt = Kqq + Nblk.reshape(3 * M, 3 * M) + jitter * np.eye(3 * M)
    r = np.asarray(q_resid, float).reshape(-1); ok = np.isfinite(r)
    Kt = Kt[np.ix_(ok, ok)]; r = r[ok]
    L = np.linalg.cholesky(Kt); alpha = np.linalg.solve(L.T, np.linalg.solve(L, r))
    KZq = np.concatenate([(_kcomp(cal, uZ, uq, c) * aq[c][None, None, :, :]).reshape(3 * nz, 3 * M) for c in C], 0)[:, ok]
    KZZc = {c: _kcomp(cal, uZ, uZ, c).reshape(3 * nz, 3 * nz) + jitter * np.eye(3 * nz) for c in C}
    KZZ = np.zeros((6 * nz, 6 * nz)); KZZ[:3 * nz, :3 * nz] = KZZc['mid']; KZZ[3 * nz:, 3 * nz:] = KZZc['large']
    m_Z = KZq @ alpha; V_ = np.linalg.solve(L, KZq.T); C_Z = KZZ - V_.T @ V_
    C_Z = 0.5 * (C_Z + C_Z.T) + 1e-14 * np.eye(6 * nz); L_Z = np.linalg.cholesky(C_Z)
    Kinv_diag = np.einsum('ij,ij->j', np.linalg.inv(L), np.linalg.inv(L))
    loo = np.full(3 * M, np.nan); loo[ok] = r - alpha / Kinv_diag
    us = _unit(star_ra, star_dec); N = len(us)
    LZc = {c: np.linalg.cholesky(KZZc[c]) for c in C}
    W3s, fitc, Wcs, Wqs, Qq, Kqq_d = [], 0.0, [], [], 0.0, 0.0
    uc = _unit([center[0]], [center[1]])
    for c in C:
        a = _amp_comp(cal, star_G, star_sol, c); B = cal['B_mid_pop'] if c == 'mid' else cal['B_large_pop']
        KxZ = _kcomp(cal, us, uZ, c).reshape(3 * N, 3 * nz)
        W = np.linalg.solve(LZc[c].T, np.linalg.solve(LZc[c], KxZ.T)).T
        Q = np.einsum('nia,nja->nij', KxZ.reshape(N, 3, 3 * nz), W.reshape(N, 3, 3 * nz))
        fitc = fitc + (B[None] - Q) * a[:, :, None] * a[:, None, :]
        W3s.append(W.reshape(N, 3, 3 * nz) * a[:, :, None])
        Wcs.append(np.linalg.solve(LZc[c].T, np.linalg.solve(LZc[c], _kcomp(cal, uc, uZ, c).reshape(3, 3 * nz).T)).T)
        KqZ = (_kcomp(cal, uq, uZ, c) * aq[c][:, :, None, None]).reshape(3 * M, 3 * nz)
        Wq = np.linalg.solve(LZc[c].T, np.linalg.solve(LZc[c], KqZ.T)).T
        Qq = Qq + np.einsum('mia,mja->mij', KqZ.reshape(M, 3, 3 * nz), Wq.reshape(M, 3, 3 * nz))
        Kqq_d = Kqq_d + B[None] * aq[c][:, :, None] * aq[c][:, None, :]
        Wqs.append(Wq.reshape(M, 3, 3 * nz))
    W3 = np.concatenate(W3s, 2); Wc = np.concatenate(Wcs, 1); Wq3 = np.concatenate(Wqs, 2)
    LZZ = np.zeros((6 * nz, 6 * nz)); LZZ[:3 * nz, :3 * nz] = LZc['mid']; LZZ[3 * nz:, 3 * nz:] = LZc['large']
    q_cov = Nq + (Kqq_d - Qq)
    return dict(mode='v3', m_Z=m_Z, L_Z=L_Z, W3=W3, Wc=Wc, fitc=fitc, n_z=2 * nz, n_qso=M, LZZ=LZZ, Wq3=Wq3,
                q_resid=np.asarray(q_resid, float), q_cov=q_cov, q_loo_mean=loo.reshape(M, 3),
                prior_sd_center=np.sqrt(np.diag(cal['B_mid_pop'] + cal['B_large_pop'])),
                post_sd_center=np.sqrt(np.clip(np.diag(Wc @ C_Z @ Wc.T), 0, None)), post_mean_center=Wc @ m_Z)
