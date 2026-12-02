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


def condition_on_qsos(z_ra, z_dec, q_ra, q_dec, q_resid, q_var, q_g=None, jitter=1e-10):
    """
    GP posterior of the systematic field at the inducing points given the QSO residuals.

    q_resid : (M, 3) QSO (µα* − drift, µδ − drift, ϖ) in mas(/yr)
    q_var   : (M, 3) their measurement variances (e.g. 1.2² σ²)
    q_g     : (M,) QSO G (parallax kernel amplitude); None → factor 1
    Returns dict with
      m_Z (n_z, 3), C_Z (3, n_z, n_z)  posterior mean / covariance at the inducing points
      loo_mean (M, 3), loo_var_s (M, 3) leave-one-out predictive mean and SYSTEMATIC variance
                                        of s at each QSO (measurement variance excluded)
    """
    th_qq = angsep_deg(q_ra, q_dec, q_ra, q_dec)
    th_zq = angsep_deg(z_ra, z_dec, q_ra, q_dec)
    th_zz = angsep_deg(z_ra, z_dec, z_ra, z_dec)
    fq = np.sqrt(plx_mag_factor(q_g)) if q_g is not None else np.ones(len(q_ra))
    nz, M = len(z_ra), len(q_ra)
    m_Z = np.zeros((nz, 3)); C_Z = np.zeros((3, nz, nz))
    loo_mean = np.zeros((M, 3)); loo_var_s = np.zeros((M, 3))
    for c in range(3):
        if c < 2:
            Kqq, Kzq, Kzz = k_pm(th_qq), k_pm(th_zq), k_pm(th_zz)
        else:   # parallax: amplitude ∝ sqrt(f_i f_j) for QSOs; inducing values are unit-amplitude
            Kqq = k_plx_unit(th_qq) * np.outer(fq, fq)
            Kzq = k_plx_unit(th_zq) * fq[None, :]
            Kzz = k_plx_unit(th_zz)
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


def kriging_weights(x_ra, x_dec, z_ra, z_dec, x_g=None, jitter=1e-10):
    """
    Interpolation weights W (N, n_z) with s(x) = W s_Z (simple kriging), for the PM kernel and
    for the parallax kernel (the latter including each star's magnitude amplitude sqrt(f_i)).
    Returns (W_pm, W_plx).
    """
    th_xz = angsep_deg(x_ra, x_dec, z_ra, z_dec)
    th_zz = angsep_deg(z_ra, z_dec, z_ra, z_dec)
    nz = len(z_ra)
    W_pm = np.linalg.solve(k_pm(th_zz) + jitter * np.eye(nz), k_pm(th_xz).T).T
    W_plx = np.linalg.solve(k_plx_unit(th_zz) + jitter * np.eye(nz), k_plx_unit(th_xz).T).T
    if x_g is not None:
        W_plx = W_plx * np.sqrt(plx_mag_factor(x_g))[:, None]
    return W_pm, W_plx


def build_gp_sys(center, extent_deg, star_ra, star_dec, star_g, q_ra, q_dec, q_resid, q_var,
                 q_g=None, n_rings=3, verbose=True):
    """
    Everything joint.build_joint_model needs: inducing points, QSO-conditioned prior, kriging
    weights for the stars, and the QSO leave-one-out moments.
    """
    z_ra, z_dec = inducing_points(center[0], center[1], extent_deg, n_rings=n_rings)
    post = condition_on_qsos(z_ra, z_dec, q_ra, q_dec, q_resid, q_var, q_g=q_g)
    W_pm, W_plx = kriging_weights(star_ra, star_dec, z_ra, z_dec, x_g=star_g)
    Wc_pm, Wc_plx = kriging_weights(np.array([center[0]]), np.array([center[1]]), z_ra, z_dec)
    L_Z = np.stack([np.linalg.cholesky(post['C_Z'][c]) for c in range(3)])
    out = dict(z_ra=z_ra, z_dec=z_dec, m_Z=post['m_Z'], L_Z=L_Z, W_pm=W_pm, W_plx=W_plx,
               Wc_pm=Wc_pm[0], Wc_plx=Wc_plx[0],
               q_loo_mean=post['loo_mean'], q_loo_var_s=post['loo_var_s'])
    if verbose:
        mc = np.array([Wc_pm[0] @ post['m_Z'][:, 0], Wc_pm[0] @ post['m_Z'][:, 1],
                       Wc_plx[0] @ post['m_Z'][:, 2]])
        vc = np.array([Wc_pm[0] @ post['C_Z'][0] @ Wc_pm[0], Wc_pm[0] @ post['C_Z'][1] @ Wc_pm[0],
                       Wc_plx[0] @ post['C_Z'][2] @ Wc_plx[0]])
        print(f'  GP systematics (VB21 kernels): {len(z_ra)} inducing points over {extent_deg:.2f} deg; '
              f'{len(q_ra):,} QSOs.  At the centre: s = ({mc[0] * 1e3:+.1f} ± {np.sqrt(vc[0]) * 1e3:.1f}, '
              f'{mc[1] * 1e3:+.1f} ± {np.sqrt(vc[1]) * 1e3:.1f}) uas/yr, '
              f's_plx = {mc[2] * 1e3:+.1f} ± {np.sqrt(vc[2]) * 1e3:.1f} uas (unit amplitude); '
              f'prior sigma {np.sqrt(k_pm(0.0)) * 1e3:.1f} uas/yr')
    return out
