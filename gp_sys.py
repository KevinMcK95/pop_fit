"""
Spatially correlated Gaia DR3 astrometric systematics as a Gaussian process.

Gaia's systematic PM / parallax errors are correlated on the sky.  Averaging the members of
a compact system cannot reduce them, and they are degenerate with the system's mean motion.
Vasiliev & Baumgardt (2021, MNRAS 505, 5978; Eqs. 1–2) fit their angular covariance:

    V_µ(θ) = 400 / (1 + θ/0.3°) + 300 exp(−θ/12°)                      µas² yr⁻²  (per component)
    V_ϖ(θ) = {50 / (1 + θ/0.3°) + 70 exp[−θ/30° − (θ/50°)²]} max(G−17, 1)    µas²

i.e. ≈ 26 µas/yr and ≈ 11 µas at zero separation.  The QSOs constrain the field: with ~60–100
QSOs/deg² at σ_µ ≈ 0.3–1 mas/yr each they pin down the large-scale term, but the sub-degree term
stays close to its prior — an irreducible error on any Gaia-only bulk PM.

Model (used by joint.build_joint_model when gp_sys is given):
  s(x) = (s_µα*, s_µδ, s_ϖ)(x) ~ GP(0, V(θ)), independent components.
  QSOs:      y_q − (drift_q, 0) = s(x_q) + e_q.
  Members (and main-field QSOs): observed = intrinsic + s(x_i) + e_i.
  s is represented by its values s_Z at inducing points Z covering the system, with the
  QSO-conditioned prior N(m_Z, C_Z) computed here analytically, and s(x_i) = W_i s_Z by kriging.
"""

import numpy as np

DEG = np.pi / 180.0


def _unitvec(ra, dec):
    ra, dec = np.asarray(ra, float) * DEG, np.asarray(dec, float) * DEG
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def angsep_deg(ra1, dec1, ra2, dec2):
    """Pairwise angular separation (deg) between two sets of positions → (n1, n2)."""
    u1, u2 = _unitvec(ra1, dec1), _unitvec(ra2, dec2)
    c = np.clip(u1 @ u2.T, -1.0, 1.0)
    return np.arccos(c) / DEG


def k_pm(theta_deg):
    """VB21 Eq. 2: PM systematic covariance per component, mas²/yr²."""
    t = np.asarray(theta_deg, float)
    return (400.0 / (1.0 + t / 0.3) + 300.0 * np.exp(-t / 12.0)) * 1e-6


def k_plx_unit(theta_deg):
    """VB21 Eq. 1 without the magnitude factor, mas²."""
    t = np.asarray(theta_deg, float)
    return (50.0 / (1.0 + t / 0.3) + 70.0 * np.exp(-t / 30.0 - (t / 50.0)**2)) * 1e-6


def plx_mag_factor(g):
    """VB21 Eq. 1 magnitude factor max(G − 17, 1); NaN G → 1."""
    g = np.asarray(g, float)
    return np.maximum(np.nan_to_num(g - 17.0, nan=0.0), 1.0)


# --- kernel sets -------------------------------------------------------------------------
# Each set gives, per component c ∈ (µα*, µδ, ϖ), an angular kernel k_c(θ) (mas² [yr⁻²]) and a
# per-star amplitude factor a_c(G) such that Cov(s_i, s_j) = a_c(G_i) a_c(G_j) k_c(θ_ij).
#   vb21: Vasiliev & Baumgardt (2021) Eqs. 1-2; PM amplitude independent of G; parallax factor
#         sqrt(max(G−17, 1)).
#   crf3: fitted to 1.36M Gaia-CRF3 QSOs (pop_fit_review/kernel/fit_kernel.py):
#         PM  k_c(θ) = A_c/(1+θ/0.3°) + B_c exp(−θ/θ1_c) at G = 20, a_c(G) = exp[β_c (G−20)],
#             G clipped to [18.5, 21] (QSO support: bin medians 18.8–20.7 — no extrapolation);
#         ϖ   VB21 form refitted, with the VB21 magnitude factor.
from config import popfit_data_path   # portable build: $POPFIT_DATA/systematics_models/ (NOT shipped)
CRF3_KERNEL_PATH = popfit_data_path('systematics_models/gaia_dr3_sys_kernel_crf3.json', must_exist=False)
CRF3_G_RANGE = (18.5, 21.0)


def kernel_set(name='vb21'):
    """Returns (k, a): lists of 3 callables, k[c](θ_deg) and a[c](G)."""
    unit = lambda g: np.ones_like(np.asarray(g, float))
    plx_a = lambda g: np.sqrt(plx_mag_factor(g))
    if name == 'vb21':
        return [k_pm, k_pm, k_plx_unit], [unit, unit, plx_a]
    if name == 'crf3':
        import json
        p = json.load(open(CRF3_KERNEL_PATH))
        def kpm(o):
            return lambda t: (o['A'] / (1 + np.asarray(t, float) / o['theta0'])
                              + o['B'] * np.exp(-np.asarray(t, float) / o['theta1'])) * 1e-6
        def apm(o):
            return lambda g: np.exp(o['beta'] * (np.clip(np.nan_to_num(np.asarray(g, float), nan=20.0),
                                                         *CRF3_G_RANGE) - 20.0))
        q = p['plx_unit']
        kplx = lambda t: (q['A'] / (1 + np.asarray(t, float) / q['theta0'])
                          + q['B'] * np.exp(-np.asarray(t, float) / q['theta1'] - (np.asarray(t, float) / 50.0)**2)) * 1e-6
        return [kpm(p['pmra']), kpm(p['pmdec']), kplx], [apm(p['pmra']), apm(p['pmdec']), plx_a]
    raise ValueError(f'unknown GP kernel {name!r}')


def inducing_points(ra0, dec0, extent_deg, n_rings=3, min_spacing_deg=0.1):
    """
    Hexagonal set of inducing points: the centre plus n_rings rings (6, 12, 18 points),
    spacing extent/n_rings (≥ min_spacing_deg).  Returns (ra, dec) arrays.
    """
    sp = max(extent_deg / max(n_rings, 1), min_spacing_deg)
    xs, ys = [0.0], [0.0]
    for k in range(1, n_rings + 1):
        for j in range(6 * k):
            a = 2 * np.pi * j / (6 * k)
            xs.append(k * sp * np.cos(a)); ys.append(k * sp * np.sin(a))
    xs, ys = np.array(xs), np.array(ys)
    return ra0 + xs / np.cos(dec0 * DEG), dec0 + ys


def condition_on_qsos(z_ra, z_dec, q_ra, q_dec, q_resid, q_var, q_g=None, jitter=1e-10, kernel='vb21'):
    """
    GP posterior of the systematic field at the inducing points given the QSO residuals.

    q_resid : (M, 3) QSO (µα* − drift, µδ − drift, ϖ) in mas(/yr)
    q_var   : (M, 3) their measurement variances (e.g. 1.2² σ²)
    q_g     : (M,) QSO G (amplitude factors); None → G = 20 for every QSO
    The inducing-point values are the unit-amplitude field (a_c = 1).
    Returns dict with
      m_Z (n_z, 3), C_Z (3, n_z, n_z)  posterior mean / covariance at the inducing points
      loo_mean (M, 3), loo_var_s (M, 3) leave-one-out predictive mean and SYSTEMATIC variance
                                        of s at each QSO (measurement variance excluded)
    """
    ks, amps = kernel_set(kernel)
    th_qq = angsep_deg(q_ra, q_dec, q_ra, q_dec)
    th_zq = angsep_deg(z_ra, z_dec, q_ra, q_dec)
    th_zz = angsep_deg(z_ra, z_dec, z_ra, z_dec)
    gq = np.full(len(q_ra), 20.0) if q_g is None else np.asarray(q_g, float)
    nz, M = len(z_ra), len(q_ra)
    m_Z = np.zeros((nz, 3)); C_Z = np.zeros((3, nz, nz))
    loo_mean = np.zeros((M, 3)); loo_var_s = np.zeros((M, 3))
    for c in range(3):
        fq = amps[c](gq)
        Kqq = ks[c](th_qq) * np.outer(fq, fq)
        Kzq = ks[c](th_zq) * fq[None, :]
        Kzz = ks[c](th_zz)
        r = q_resid[:, c]
        good = np.isfinite(r) & np.isfinite(q_var[:, c]) & (q_var[:, c] > 0)
        A = Kqq[np.ix_(good, good)] + np.diag(q_var[good, c])
        L = np.linalg.cholesky(A + jitter * np.eye(good.sum()))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, r[good]))
        V = np.linalg.solve(L, Kzq[:, good].T)              # (Mg, nz)
        m_Z[:, c] = Kzq[:, good] @ alpha
        C_Z[c] = Kzz - V.T @ V + jitter * np.eye(nz)
        # leave-one-out (Rasmussen & Williams §5.4.2): with A^-1 = (L L^T)^-1
        Ainv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(good.sum())))
        d = np.diag(Ainv)
        lm = np.full(M, np.nan); lv = np.full(M, np.nan)
        lm[good] = r[good] - alpha / d                       # predictive mean of y_i
        lv[good] = 1.0 / d - q_var[good, c]                  # predictive var of s_i (noise removed)
        loo_mean[:, c] = lm
        loo_var_s[:, c] = np.maximum(lv, 1e-12)
    return dict(m_Z=m_Z, C_Z=C_Z, loo_mean=loo_mean, loo_var_s=loo_var_s)


def kriging_weights(x_ra, x_dec, z_ra, z_dec, x_g=None, jitter=1e-10, kernel='vb21'):
    """
    Interpolation weights per component, s_c(x) = W_c s_Z,c (simple kriging of the unit-amplitude
    field, times each star's amplitude factor a_c(G)).  Returns a list of three (N, n_z) arrays.
    """
    ks, amps = kernel_set(kernel)
    th_xz = angsep_deg(x_ra, x_dec, z_ra, z_dec)
    th_zz = angsep_deg(z_ra, z_dec, z_ra, z_dec)
    nz = len(z_ra)
    out = []
    for c in range(3):
        W = np.linalg.solve(ks[c](th_zz) + jitter * np.eye(nz), ks[c](th_xz).T).T
        if x_g is not None:
            W = W * amps[c](x_g)[:, None]
        out.append(W)
    return out


def build_gp_sys(center, extent_deg, star_ra, star_dec, star_g, q_ra, q_dec, q_resid, q_var,
                 q_g=None, n_rings=3, verbose=True, kernel='vb21'):
    """
    Everything joint.build_joint_model needs: inducing points, QSO-conditioned prior, kriging
    weights for the stars, and the QSO leave-one-out moments.
    """
    z_ra, z_dec = inducing_points(center[0], center[1], extent_deg, n_rings=n_rings)
    post = condition_on_qsos(z_ra, z_dec, q_ra, q_dec, q_resid, q_var, q_g=q_g, kernel=kernel)
    W = kriging_weights(star_ra, star_dec, z_ra, z_dec, x_g=star_g, kernel=kernel)
    Wc = [w[0] for w in kriging_weights(np.array([center[0]]), np.array([center[1]]), z_ra, z_dec, kernel=kernel)]
    L_Z = np.stack([np.linalg.cholesky(post['C_Z'][c]) for c in range(3)])
    out = dict(z_ra=z_ra, z_dec=z_dec, m_Z=post['m_Z'], L_Z=L_Z, W=W, Wc=Wc, kernel=kernel,
               W_pm=W[0], W_plx=W[2], Wc_pm=Wc[0], Wc_plx=Wc[2],
               q_loo_mean=post['loo_mean'], q_loo_var_s=post['loo_var_s'])
    if verbose:
        ks, amps = kernel_set(kernel)
        mc = np.array([Wc[c] @ post['m_Z'][:, c] for c in range(3)])
        vc = np.array([Wc[c] @ post['C_Z'][c] @ Wc[c] for c in range(3)])
        g_med = float(np.nanmedian(star_g)) if star_g is not None else 20.0
        a_med = [float(amps[c](np.array([g_med]))[0]) for c in range(3)]
        print(f'  GP systematics ({kernel} kernels): {len(z_ra)} inducing points over {extent_deg:.2f} deg; '
              f'{len(q_ra):,} QSOs.  Unit-amplitude field at the centre: s = ({mc[0] * 1e3:+.1f} ± {np.sqrt(vc[0]) * 1e3:.1f}, '
              f'{mc[1] * 1e3:+.1f} ± {np.sqrt(vc[1]) * 1e3:.1f}) uas/yr, s_plx = {mc[2] * 1e3:+.1f} ± {np.sqrt(vc[2]) * 1e3:.1f} uas; '
              f'prior sigma ({np.sqrt(ks[0](0.0)) * 1e3:.1f}, {np.sqrt(ks[1](0.0)) * 1e3:.1f}) uas/yr; '
              f'member median G {g_med:.2f} -> amplitude factors ({a_med[0]:.2f}, {a_med[1]:.2f}, {a_med[2]:.2f})')
    return out


# =========================================================================================
# Sky x magnitude GP ('crf3g'): the systematic field depends on position AND magnitude.
#   Cov[s_i, s_j] = h(G_i) a_i h(G_j) a_j k(θ_ij) ρ(|G_i − G_j|),  ρ = exp(−ΔG / L)
# (pop_fit_review/kernel/fit_kernel_g.py).  a = 1 for 5p, a6 for 6p solutions (same field,
# amplified).  Latent unit-amplitude field f(x, G) at inducing points Z_sky × G_nodes; the
# covariance between inducing points is Kronecker, K_ZZ = K_sky ⊗ R_G.  The bright node
# (G = 16.5) is constrained only by its prior (QSOs do not reach it), so bright members get a
# field partly correlated with the faint QSO-constrained nodes, with that uncertainty carried
# by the shared latent values.  Parallax: one magnitude node (ρ = 1), crf3 parallax kernel.
# =========================================================================================
CRF3G_KERNEL_PATH = popfit_data_path('systematics_models/gaia_dr3_sys_kernel_crf3g.json', must_exist=False)
G_NODES = np.array([16.5, 18.5, 19.5, 20.25, 21.0])


def crf3g_components():
    """Per component: dict(k=callable θ→mas², h=callable G→amplitude, L=mag or None, a6=float, nodes=array)."""
    import json
    p = json.load(open(CRF3G_KERNEL_PATH))
    comps = []
    for cn in ('pmra', 'pmdec'):
        o = p[cn]
        gn, lh = np.array(o['G_nodes']), np.array(o['log_h'])
        comps.append(dict(
            k=(lambda A, B, t1: (lambda t: (A / (1 + np.asarray(t, float) / 0.3)
                                            + B * np.exp(-np.asarray(t, float) / t1)) * 1e-6))(o['A'], o['B'], o['theta1']),
            h=(lambda gn, lh: (lambda g: np.exp(np.interp(np.nan_to_num(np.asarray(g, float), nan=20.0), gn, lh))))(gn, lh),
            L=float(o['L']), a6=float(o['a6']), nodes=G_NODES))
    q = p['plx_unit']
    comps.append(dict(
        k=lambda t: (q['A'] / (1 + np.asarray(t, float) / q['theta0'])
                     + q['B'] * np.exp(-np.asarray(t, float) / q['theta1'] - (np.asarray(t, float) / 50.0)**2)) * 1e-6,
        h=lambda g: np.sqrt(plx_mag_factor(g)), L=None, a6=1.0, nodes=np.array([20.0])))
    return comps


def _rho(g1, g2, L):
    if L is None:
        return np.ones((len(g1), len(g2)))
    return np.exp(-np.abs(np.asarray(g1, float)[:, None] - np.asarray(g2, float)[None, :]) / L)


def build_gp_sys_g(center, extent_deg, star_ra, star_dec, star_g, star_sol, q_ra, q_dec, q_resid, q_var,
                   q_g, q_sol, n_rings=3, jitter=1e-10, verbose=True):
    """
    Sky x magnitude GP.  Returns per-component lists: m_Z, L_Z (Cholesky of the QSO-conditioned
    posterior at the inducing points), W (N, n_Z) star weights including h(G_i) a_i, Wc (center,
    G = 20, unit amplitude, 5p), and the QSO leave-one-out moments (q_loo_mean, q_loo_var_s).
    """
    comps = crf3g_components()
    z_ra, z_dec = inducing_points(center[0], center[1], extent_deg, n_rings=n_rings)
    nz = len(z_ra)
    th_zz = angsep_deg(z_ra, z_dec, z_ra, z_dec)
    th_zq = angsep_deg(z_ra, z_dec, q_ra, q_dec)
    th_qq = angsep_deg(q_ra, q_dec, q_ra, q_dec)
    th_xz = angsep_deg(star_ra, star_dec, z_ra, z_dec)
    th_cz = angsep_deg(np.array([center[0]]), np.array([center[1]]), z_ra, z_dec)
    gq = np.where(np.isfinite(q_g), q_g, 20.0); gx = np.where(np.isfinite(star_g), star_g, 20.0)
    M, N = len(q_ra), len(star_ra)
    out = dict(m_Z=[], L_Z=[], W=[], Wc=[], kernel='crf3g', z_ra=z_ra, z_dec=z_dec, G_nodes=G_NODES)
    loo_mean = np.zeros((M, 3)); loo_var = np.zeros((M, 3))
    for c, cp in enumerate(comps):
        gn = cp['nodes']; ng = len(gn)
        aq = np.where(np.asarray(q_sol) == 95, cp['a6'], 1.0) * cp['h'](gq)
        ax = np.where(np.asarray(star_sol) == 95, cp['a6'], 1.0) * cp['h'](gx)
        Ks = cp['k'](th_zz); Rg = _rho(gn, gn, cp['L'])
        Kzz = np.kron(Ks, Rg) + jitter * np.eye(nz * ng)
        Kzq = (cp['k'](th_zq)[:, None, :] * _rho(gn, gq, cp['L'])[None, :, :]).reshape(nz * ng, M) * aq[None, :]
        Kqq = cp['k'](th_qq) * _rho(gq, gq, cp['L']) * np.outer(aq, aq)
        r = q_resid[:, c]
        good = np.isfinite(r) & np.isfinite(q_var[:, c]) & (q_var[:, c] > 0)
        A = Kqq[np.ix_(good, good)] + np.diag(q_var[good, c])
        L = np.linalg.cholesky(A + jitter * np.eye(good.sum()))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, r[good]))
        V = np.linalg.solve(L, Kzq[:, good].T)
        m_Z = Kzq[:, good] @ alpha
        C_Z = Kzz - V.T @ V
        C_Z = 0.5 * (C_Z + C_Z.T) + 1e-6 * np.mean(np.diag(Kzz)) * np.eye(nz * ng)
        Ainv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(good.sum())))
        d = np.diag(Ainv)
        lm = np.full(M, np.nan); lv = np.full(M, np.nan)
        lm[good] = r[good] - alpha / d; lv[good] = 1.0 / d - q_var[good, c]
        loo_mean[:, c] = lm; loo_var[:, c] = np.maximum(lv, 1e-12)
        # kriging weights (Kronecker): W_i = [k_i K_sky^-1] ⊗ [r_i R_G^-1], times h(G_i) a_i
        Ws = np.linalg.solve(Ks + jitter * np.eye(nz), cp['k'](th_xz).T).T                    # (N, nz)
        Wg = np.linalg.solve(Rg + 1e-9 * np.eye(ng), _rho(gn, gx, cp['L'])).T                 # (N, ng)
        W = (Ws[:, :, None] * Wg[:, None, :]).reshape(N, nz * ng) * ax[:, None]
        Wcs = np.linalg.solve(Ks + jitter * np.eye(nz), cp['k'](th_cz).T).T[0]
        Wcg = np.linalg.solve(Rg + 1e-9 * np.eye(ng), _rho(gn, np.array([20.0]), cp['L'])).T[0]
        out['m_Z'].append(m_Z); out['L_Z'].append(np.linalg.cholesky(C_Z)); out['W'].append(W)
        out['Wc'].append(np.outer(Wcs, Wcg).ravel())
    out['q_loo_mean'] = loo_mean; out['q_loo_var_s'] = loo_var
    if verbose:
        mc = [out['Wc'][c] @ out['m_Z'][c] for c in range(3)]
        vc = [out['Wc'][c] @ (out['L_Z'][c] @ out['L_Z'][c].T) @ out['Wc'][c] for c in range(3)]
        print(f'  GP systematics (crf3g: sky x magnitude): {nz} sky x {len(G_NODES)} magnitude inducing points '
              f'over {extent_deg:.2f} deg; {M:,} QSOs ({int(np.sum(np.asarray(q_sol) == 95))} 6p).  Field at the centre, '
              f'G = 20: ({mc[0] * 1e3:+.1f} ± {np.sqrt(vc[0]) * 1e3:.1f}, {mc[1] * 1e3:+.1f} ± {np.sqrt(vc[1]) * 1e3:.1f}) uas/yr; '
              f'members: median G {np.nanmedian(star_g):.2f}, {int(np.sum(np.asarray(star_sol) == 95))} 6p of {N:,}')
    return out
