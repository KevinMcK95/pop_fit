"""
Joint (extended) likelihood for dwarf / MW / QSO membership.

Every source i in the Gaia cone (the member region AND the outer annulus)
contributes

    λ(x_i) = Σ_c N_c · S_c(pos_i) · K_c(PM, ϖ_i) · C_c(G, BP, RP_i) · F_c(flag_i)

with c ∈ {dwarf, MW, QSO}, and log L = Σ_i log λ(x_i) − Σ_c N_c.

  N_c  expected number of class-c sources in this sample (Gaia 5p/6p after the
       quality cuts, inside the cone).  π_c = N_c / Σ N_c is the fraction of
       the sample in class c — directly interpretable, and each count gets a
       physically motivated prior (QSO surface density, annulus-subtracted
       excess for the dwarf).
  S_c  sky density, each normalised over the cone.  The dwarf profile is
       normalised numerically (mass outside the cone removed), so a larger
       scale radius has to predict members in the annulus.
  K_c  kinematic density; all classes are convolved with the same per-star
       k(G)² S_i + S_floor (the MW model should be the XD background).
  C_c  CMD density in (G, BP, RP), each normalised: dwarf from the
       background-subtracted member KDE, MW from ALL annulus stars, QSO from
       the QSO training KDE.  Sources without BP/RP use G-only densities.
  F_c  probability of the catalogue flag (MILLIQUAS / Gaia-only QSO candidate /
       neither) given the class, replacing the old ad-hoc 0.99/0.50/0.01 priors.

Unlike the conditional model (models.build_gmm_model), there is no division by
a CMD marginal, so the counts are fixed by the numbers of stars, the outer
annulus measures the MW (and QSO) surface density directly, and trading a
larger dwarf radius for more "members" costs likelihood.
"""

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt

from models import (_mvn3_logp, _bg_mixture_logp, _log_spatial_dwarf_pt, _B1)
from photometry import _kde_logpdf_3d, _weighted_log_sum, _logsubexp, _self_kernel_log
from utils import get_packed_init
from config import JOINT_FLAG_P_QSO, JOINT_FLAG_P_STAR_MQ, JOINT_CMD_LOG_FLOOR

CLASSES = ('dwarf', 'mw', 'qso')


# ---------------------------------------------------------------------------
# Precomputed per-source densities (numpy)
# ---------------------------------------------------------------------------

def _kde1d_log_sum(q_g, q_e, t_g, t_e, w=None, min_bw=0.15, self_mask=None):
    """Unnormalised log Σ_j w_j N(q; t_j, sqrt(q_e² + t_e² + min_bw²)) in G only.

    self_mask (N_q, bool) marks queries that are themselves training rows in
    the same order as t (used for leave-one-out when query == training set)."""
    from scipy.special import logsumexp
    w = np.ones(len(t_g)) if w is None else np.asarray(w, float)
    out = np.empty(len(q_g))
    for s in range(0, len(q_g), 2000):
        sl = slice(s, s + 2000)
        bw = np.sqrt(q_e[sl, None]**2 + t_e[None, :]**2 + min_bw**2)
        lk = (np.log(np.maximum(w, 1e-300))[None, :]
              - 0.5 * ((q_g[sl, None] - t_g[None, :]) / bw)**2 - np.log(bw * np.sqrt(2 * np.pi)))
        out[sl] = logsumexp(lk, axis=1)
    return out


def cmd_log_densities(gmags, bpmags, rpmags, member_sel, bg_region, pm_ok, area_ratio,
                      qso_g, qso_bp, qso_rp, qso_ge, qso_bpe, qso_rpe,
                      min_bw_g=0.15, min_bw_c=0.05, verbose=True, dwarf_override=None):
    """
    Normalised log CMD densities log C_c for every source, c = dwarf, MW, QSO.

    dwarf : background-subtracted KDE — member-region stars passing the PM cut
            (member_sel) minus area_ratio × the annulus stars passing the same
            cut (bg_region & pm_ok); normalised by its importance-sampled
            integral.  Leave-one-out for training stars.
    MW    : KDE of ALL annulus stars (bg_region) — the unconditional MW CMD
            density that the joint likelihood needs.  Leave-one-out.
    QSO   : KDE of the cleaned QSO training sample.
    Sources lacking BP or RP get the corresponding G-only (1-D) densities.
    Returns (N, 3) array; rows with no G at all are 0 (uninformative).
    """
    N = len(gmags)
    g, bp, rp = gmags[:, 0], bpmags[:, 0], rpmags[:, 0]
    has3 = np.isfinite(g) & np.isfinite(bp) & np.isfinite(rp)
    hasg = np.isfinite(g)
    only_g = hasg & ~has3
    kw = dict(min_bw_g=min_bw_g, min_bw_bp=min_bw_c, min_bw_rp=min_bw_c)
    mags = (gmags, bpmags, rpmags)
    ge = np.clip(np.nan_to_num(gmags[:, 1], nan=0.01), 1e-3, None)
    out = np.zeros((N, 3))

    q3 = np.where(has3)[0]
    m_idx = np.where(member_sel & has3)[0]
    bpm_idx = np.where(bg_region & pm_ok & has3)[0]
    bg_idx = np.where(bg_region & has3)[0]
    # --- 3-D densities ------------------------------------------------------
    lm = _weighted_log_sum(q3, m_idx, np.ones(len(m_idx)), mags, kw)
    lbpm = _weighted_log_sum(q3, bpm_idx, np.ones(len(bpm_idx)), mags, kw)
    sub = _logsubexp(lm, np.log(area_ratio) + lbpm)
    pos = np.searchsorted(q3, m_idx)
    frac = 1.0 - np.exp(np.clip(np.log(area_ratio) + lbpm[pos] - lm[pos], -50, 50))
    n_eff = max(float(np.sum(np.clip(frac, 0, 1))), 1.0)
    floor = lm - np.log(len(m_idx)) + np.log(0.01)
    out[q3, 0] = np.maximum(sub - np.log(n_eff), floor)
    out[q3, 1] = _weighted_log_sum(q3, bg_idx, np.ones(len(bg_idx)), mags, kw) - np.log(len(bg_idx))
    fq = np.isfinite(qso_g) & np.isfinite(qso_bp) & np.isfinite(qso_rp)
    e = lambda a: np.where(np.isfinite(a) & (a > 0), a, 0.02)
    out[q3, 2] = _kde_logpdf_3d(g[q3], bp[q3], rp[q3], ge[q3],
                                np.clip(bpmags[q3, 1], 1e-3, None), np.clip(rpmags[q3, 1], 1e-3, None),
                                qso_g[fq], qso_bp[fq], qso_rp[fq], e(qso_ge[fq]), e(qso_bpe[fq]), e(qso_rpe[fq]),
                                **kw)
    if verbose:
        print(f'    joint CMD: dwarf KDE {len(m_idx)} selected − {area_ratio * len(bpm_idx):.1f} '
              f'expected contaminants → {n_eff:.1f} net; MW KDE {len(bg_idx):,} annulus stars; '
              f'QSO KDE {fq.sum():,}')
    # --- G-only densities for sources without BP/RP --------------------------
    if only_g.any():
        qg = np.where(only_g)[0]
        tg = lambda idx: (g[idx], ge[idx])
        l1m = _kde1d_log_sum(g[qg], ge[qg], *tg(np.where(member_sel & hasg)[0]), min_bw=min_bw_g)
        l1b = _kde1d_log_sum(g[qg], ge[qg], *tg(np.where(bg_region & pm_ok & hasg)[0]), min_bw=min_bw_g)
        n1m = (member_sel & hasg).sum()
        n1c = area_ratio * (bg_region & pm_ok & hasg).sum()
        out[qg, 0] = np.maximum(_logsubexp(l1m, np.log(area_ratio) + l1b) - np.log(max(n1m - n1c, 1.0)),
                                l1m - np.log(max(n1m, 1)) + np.log(0.01))
        bgi = np.where(bg_region & hasg)[0]
        out[qg, 1] = _kde1d_log_sum(g[qg], ge[qg], g[bgi], ge[bgi], min_bw=min_bw_g) - np.log(len(bgi))
        fqg = np.isfinite(qso_g)
        out[qg, 2] = (_kde1d_log_sum(g[qg], ge[qg], qso_g[fqg], e(qso_ge[fqg]), min_bw=min_bw_g)
                      - np.log(fqg.sum()))
    if dwarf_override is not None:
        # e.g. the empirical template density (templates.target_template_density)
        out[:, 0] = np.where(np.isfinite(dwarf_override), dwarf_override, JOINT_CMD_LOG_FLOOR)
        if verbose:
            print('    joint CMD: dwarf density from the empirical template')
    out = np.maximum(out, JOINT_CMD_LOG_FLOOR)
    out[~hasg] = 0.0
    return out


def flag_log_probs(is_milliquas, is_gaia_only, n_qso_expected, n_sample):
    """
    log F_c(flag) for flag ∈ {neither, Gaia-only candidate, MILLIQUAS}.

    QSO class: P(MILLIQUAS | QSO) from the observed MILLIQUAS count relative to
    the expected number of QSOs (capped), P(Gaia-only | QSO) = the remainder of
    JOINT_FLAG_P_QSO (the in_qso_candidates completeness).  Stars:
    P(MILLIQUAS | star) = JOINT_FLAG_P_STAR_MQ; P(Gaia-only | star) from the
    Gaia-only candidates not accounted for by QSOs.
    Returns (N, 3) log-probabilities in CLASSES order.
    """
    n_mq, n_go = int(is_milliquas.sum()), int(is_gaia_only.sum())
    nq = max(float(n_qso_expected), 1.0)
    p_mq_q = float(np.clip(n_mq / nq, 0.05, JOINT_FLAG_P_QSO - 0.05))
    p_go_q = JOINT_FLAG_P_QSO - p_mq_q
    p_mq_s = JOINT_FLAG_P_STAR_MQ
    p_go_s = float(np.clip((n_go - p_go_q * nq) / max(n_sample - nq, 1.0), 1e-4, 0.2))
    Pq = np.array([1 - p_mq_q - p_go_q, p_go_q, p_mq_q])
    Ps = np.array([1 - p_mq_s - p_go_s, p_go_s, p_mq_s])
    flag = np.where(is_milliquas, 2, np.where(is_gaia_only, 1, 0))
    print(f'    joint flags: P(MQ|Q)={p_mq_q:.2f} P(GO|Q)={p_go_q:.2f} | '
          f'P(MQ|star)={p_mq_s:.1e} P(GO|star)={p_go_s:.3f}  ({n_mq} MQ, {n_go} GO in sample)')
    out = np.empty((len(flag), 3))
    out[:, 0] = np.log(Ps[flag]); out[:, 1] = np.log(Ps[flag]); out[:, 2] = np.log(Pq[flag])
    return out, flag, {'star': Ps, 'qso': Pq}


def flag_conditional_logp(gmags, bpmags, rpmags, flag, member_sel, bg_region, pm_ok,
                          area_ratio, mw_weight_go, n_pseudo=2.0, p_hp_star=JOINT_FLAG_P_STAR_MQ,
                          min_bw_g=0.15, min_bw_c=0.05, verbose=True):
    """
    log P(flag_i | CMD_i, class) for the dwarf and MW classes → (N, 2).

    flag ∈ {0 neither, 1 Gaia-only QSO candidate, 2 high-purity QSO (CRF3 / MILLIQUAS)}.
    Gaia's in_qso_candidates flags real stars in a CMD-dependent way (e.g. 30-60% of
    Sculptor members at its HB magnitude, ≤ 1% of field stars), so a single per-class
    rate is misspecified: a free dwarf rate learnt from HB members up-weights every
    uniform, faint, near-zero-PM Gaia-only candidate toward the dwarf (Boötes I).
    Instead the rate is measured as a function of CMD position, by kernel counts:

      P(f | x) = (n_f(x) + a θ̄_f) / (n_0(x) + n_1(x) + a),   f ∈ {0, 1}

    n_f(x) = Σ_j [f_j = f] K(x, x_j) / K(x, x) is the effective number of class training
    stars with flag f within ~1 kernel width of x (leave-one-out), θ̄_f the class's global
    rate and a = n_pseudo pseudo-counts.  The high-purity flag gets the chance-coincidence
    rate p_hp_star and the other two are scaled by (1 − p_hp_star).

    dwarf : background-subtracted counts — member-region stars passing the PM cut minus
            area_ratio × annulus stars passing the same cut, per flag — so the uniform
            Gaia-only population (QSOs, galaxies, odd stars) cancels.
    MW    : annulus stars (bg_region) weighted by mw_weight_go for Gaia-only candidates
            (0 for those consistent with zero motion, i.e. likely extragalactic) and 1 otherwise.
    Training rows must exclude the high-purity QSOs.  Sources without BP/RP get θ̄_f.
    """
    N = len(gmags)
    g, bp, rp = gmags[:, 0], bpmags[:, 0], rpmags[:, 0]
    has3 = np.isfinite(g) & np.isfinite(bp) & np.isfinite(rp)
    kw = dict(min_bw_g=min_bw_g, min_bw_bp=min_bw_c, min_bw_rp=min_bw_c)
    mags = (gmags, bpmags, rpmags)
    e = lambda a, i: np.clip(np.nan_to_num(a[i, 1], nan=0.02), 1e-3, None)
    q3 = np.where(has3)[0]
    lpeak = _self_kernel_log(e(gmags, q3), e(bpmags, q3), e(rpmags, q3), min_bw_g, min_bw_c, min_bw_c)
    out = np.zeros((N, 2, 3))
    with np.errstate(divide='ignore'):
        # --- dwarf: background-subtracted, per flag ---------------------------
        m_idx = np.where(member_sel & has3 & (flag < 2))[0]
        b_idx = np.where(bg_region & pm_ok & has3 & (flag < 2))[0]
        n_d, ne = [], []
        for f in (0, 1):
            lm = _weighted_log_sum(q3, m_idx, (flag[m_idx] == f).astype(float), mags, kw)
            lb = _weighted_log_sum(q3, b_idx, (flag[b_idx] == f).astype(float), mags, kw)
            n_d.append(np.exp(_logsubexp(lm, np.log(area_ratio) + lb) - lpeak))
            pos = np.searchsorted(q3, m_idx[flag[m_idx] == f])
            ne.append(float(np.sum(np.clip(1.0 - np.exp(np.clip(
                np.log(area_ratio) + lb[pos] - lm[pos], -50, 50)), 0, 1))))
        th_d = (ne[1] + 0.5) / (ne[0] + ne[1] + 1.0)
        # --- MW: annulus stars, extragalactic-looking Gaia-only removed --------
        a_idx = np.where(bg_region & has3 & (flag < 2))[0]
        wa = np.where(flag[a_idx] == 1, mw_weight_go[a_idx], 1.0)
        n_m = [np.exp(_weighted_log_sum(q3, a_idx, wa * (flag[a_idx] == f), mags, kw) - lpeak)
               for f in (0, 1)]
        th_m = float(np.sum(wa * (flag[a_idx] == 1)) / max(np.sum(wa), 1.0))
    for c, (nn, th) in enumerate(((n_d, th_d), (n_m, th_m))):
        p1 = np.full(N, th)
        p1[q3] = (nn[1] + n_pseudo * th) / (nn[0] + nn[1] + n_pseudo)
        p1 = np.clip(p1, 1e-4, 1 - 1e-4)
        out[:, c, 0] = (1 - p1) * (1 - p_hp_star)
        out[:, c, 1] = p1 * (1 - p_hp_star)
        out[:, c, 2] = p_hp_star
    lf = np.log(out[np.arange(N), :, np.clip(flag, 0, 2)])
    if verbose:
        def _q(c, f):
            k = has3 & (flag == f)
            return np.exp(np.median(lf[k, c])) if k.any() else np.nan
        print(f'    joint flags (CMD-conditional): dwarf net Gaia-only rate {th_d:.3f} '
              f'({ne[1]:.1f} of {ne[0] + ne[1]:.1f} net members); MW {th_m:.4f} '
              f'({len(a_idx):,} annulus stars, {int(np.sum((flag[a_idx] == 1) & (wa == 0)))} '
              f'zero-motion Gaia-only candidates dropped); median P(Gaia-only | x) at the '
              f'Gaia-only sources: dwarf {_q(0, 1):.3f}, MW {_q(1, 1):.3f}')
    return lf, {'dwarf_go': th_d, 'mw_go': th_m}


def zero_motion_chi2(y, S, k=1.2):
    """χ² of (µα*, µδ, ϖ) against zero motion with covariance k² S (per source)."""
    Sk = k**2 * S
    return np.einsum('ni,nij,nj->n', y, np.linalg.inv(Sk), y)


def flag_dirichlet_alphas(rates, conc_qso=20.0, dwarf_go_beta=(1.0, 3.0)):
    """
    Priors for the per-class flag probabilities θ_c over (neither, Gaia-only, MILLIQUAS).

    dwarf : Gaia-only rate free, Beta(1, 3) — broad, mean 0.25 (≈30% of NGC 55/300
            members are in in_qso_candidates; Boötes I members essentially never);
            MILLIQUAS rate fixed at the star chance-coincidence rate.
    mw    : fixed at the measured rates (well determined by the ~10⁴ field stars).
    qso   : Dirichlet centred on the estimated rates, concentration conc_qso, every α ≥ 1.
    All free parameters have concentrations ≥ 1: α < 1 piles prior mass on the simplex
    edge, which made NUTS crawl (NGC 55/300 GMM step > 40 min instead of ~5).
    """
    return {'dwarf_go_beta': tuple(dwarf_go_beta), 'dwarf_mq': float(rates['star'][2]),
            'mw': np.asarray(rates['star'], float),
            'qso_alpha': np.maximum(conc_qso * np.asarray(rates['qso'], float), 1.0)}


def _outer_polar_grid(cone_radius, a_max_deg, n_r=64, n_phi=96):
    """Polar grid (cone-centred) covering ρ ∈ [R, R + 25 a_max] for the mass outside the cone."""
    u = np.linspace(0, 1, n_r + 1)
    rho_e = cone_radius + (25 * a_max_deg) * u**2           # denser near the cone edge
    rho = 0.5 * (rho_e[1:] + rho_e[:-1]); drho = np.diff(rho_e)
    phi = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    R, P = np.meshgrid(rho, phi, indexing='ij')
    dA = (rho * drho)[:, None] * (2 * np.pi / n_phi) * np.ones_like(P)
    return np.column_stack([(R * np.cos(P)).ravel(), (R * np.sin(P)).ravel()]), dA.ravel()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_joint_model(pos, y, S, gmags, log_cmd, log_flag, cone_offset, cone_radius,
                      priors, sp, bg_model, spatial_profile='sersic', fixed_spatial=None,
                      logN_prior=None, delta_pm_sys_init=None, flag_idx=None, flag_alpha=None,
                      y_obs_qso=None, S_obs_qso=None, gmags_qso=None, log_prior_qso_train=None,
                      mw_joint=None, qso_drift=None, qso_drift_train=None, gp_sys=None,
                      log_flag_cond=None):
    """
    Build the joint extended-likelihood model.

    pos (N,2) sky offsets in deg; y (N,3), S (N,3,3) Gaia PM+parallax and
    covariances; gmags (N,); log_cmd, log_flag (N,3) from cmd_log_densities /
    flag_log_probs; cone_offset (2,) and cone_radius (deg) define the fitted
    region; logN_prior dict {class: (mean, sigma)} for log N_c.
    flag_idx (N,) ∈ {0 neither, 1 Gaia-only, 2 MILLIQUAS} with flag_alpha {class: (3,)}
    makes the per-class flag probabilities free Dirichlet parameters (flag_theta_<class>);
    otherwise the fixed log_flag columns are used.

    qso_drift / qso_drift_train: (N,2) / (M,2) secular-aberration PM (mas/yr) at each
    source — the QSO class's expected apparent PM (bp3m convention), so delta_pm_sys
    measures only the Gaia systematic and mu_dwarf stays in the Gaia frame (drift
    included).  None → zero.
    gp_sys: dict from gp_sys.build_gp_sys — spatially correlated Gaia systematics as a GP
    (replaces delta_pm_sys; the per-star floor prior then only covers per-star excess).
    mw_joint: (logc, mu, A) from mw_joint_per_star — the MW class then uses the joint
    astrometry+photometry background, which REPLACES both K_mw and C_mw (the caller's
    log_cmd[:, 1] is ignored).

    Returns (model, terms) where terms is the (3, N) tensor of per-class
    log[N_c S_c K_c C_c F_c]; posterior class probabilities are its softmax.
    """
    N = len(y)
    A_cone = np.pi * cone_radius**2
    G_ref = float(np.nanmedian(gmags))
    dG = np.where(np.isfinite(gmags), gmags, G_ref) - G_ref
    # With the GP the correlated V&B systematic is modelled explicitly, so the per-star floor
    # only represents per-star excess scatter.
    pm_sys_errs = np.array([0.003, 0.003, 0.002]) if gp_sys is not None else np.array([0.026, 0.026, 0.011])
    floor_sd = 0.5 if gp_sys is not None else 0.3
    rh = priors['rhalf_mean'] / (_B1 if spatial_profile == 'sersic' else 1.0)
    grid_out, dA_out = _outer_polar_grid(cone_radius, 4 * rh / 60.0)
    grid_out = grid_out + np.asarray(cone_offset)[None, :]

    with pm.Model() as model:
        # --- counts --------------------------------------------------------
        logN = {}
        for c in CLASSES:
            mu_, sd_ = logN_prior[c]
            logN[c] = pm.Normal(f'logN_{c}', mu=mu_, sigma=sd_, initval=mu_)
        N_tot = sum(pt.exp(logN[c]) for c in CLASSES)
        for c in CLASSES:
            pm.Deterministic(f'N_{c}', pt.exp(logN[c]))
            pm.Deterministic(f'pi_{c}', pt.exp(logN[c]) / N_tot)

        # --- spatial -------------------------------------------------------
        if fixed_spatial is not None:
            _c = lambda v: pt.as_tensor_variable(np.float64(v))
            dra  = pm.Deterministic('delta_ra_center',  _c(fixed_spatial['new_delta_ra_center']))
            ddec = pm.Deterministic('delta_dec_center', _c(fixed_spatial['new_delta_dec_center']))
            a_pl = pm.Deterministic('a_plummer',        _c(fixed_spatial['new_a_plummer']))
            ell  = pm.Deterministic('ellipticity',      _c(fixed_spatial['new_ellipticity']))
            pa_deg = _c(fixed_spatial['new_pa_deg'])
        else:
            # Weakly informative: centred on the catalogue / spatial fit, but
            # wide — the annulus in the likelihood now constrains the radius.
            dra  = pm.Normal('delta_ra_center',  mu=sp['new_delta_ra_center'],
                             sigma=max(5 * sp['new_delta_ra_center_err'], 1.0))
            ddec = pm.Normal('delta_dec_center', mu=sp['new_delta_dec_center'],
                             sigma=max(5 * sp['new_delta_dec_center_err'], 1.0))
            a_pl = pm.LogNormal('a_plummer', mu=np.log(sp['new_a_plummer']), sigma=0.5,
                                initval=float(sp['new_a_plummer']))
            ell  = pm.TruncatedNormal('ellipticity', mu=sp['new_ellipticity'],
                                      sigma=max(5 * sp['new_ellipticity_err'], 0.1),
                                      lower=0, upper=0.95,
                                      initval=float(np.clip(sp['new_ellipticity'], 0.02, 0.9)))
            _sig_pa = max(float(sp['new_pa_deg_err']) * 5, 10.0)
            dpa = pm.VonMises('dpa_rad', mu=0, kappa=1.0 / np.radians(_sig_pa * 2)**2, initval=0)
            pa_deg = sp['new_pa_deg'] % 180 + 0.5 * dpa * 180.0 / np.pi
        pm.Deterministic('pa_deg', pa_deg)
        q = 1.0 - ell
        th = (pa_deg + 90.0) * np.pi / 180.0
        a_deg = a_pl / 60.0

        def _r_ell(p):
            x = p[:, 0] - dra / 60.0
            yy = p[:, 1] - ddec / 60.0
            X = -x * pt.cos(th) + yy * pt.sin(th)
            Y = x * pt.sin(th) + yy * pt.cos(th)
            return pt.sqrt(X**2 + (Y / q)**2)

        log_sig_d = _log_spatial_dwarf_pt(_r_ell(pos), a_deg, q, spatial_profile)
        mass_out = pt.sum(pt.exp(_log_spatial_dwarf_pt(_r_ell(grid_out), a_deg, q,
                                                       spatial_profile)) * dA_out)
        frac_in = pt.clip(1.0 - mass_out, 1e-6, 1.0)
        pm.Deterministic('dwarf_frac_in_cone', frac_in)
        log_S_dwarf = log_sig_d - pt.log(frac_in)          # normalised over the cone
        log_S_unif = -np.log(A_cone)

        # --- error model (shared by every class) -----------------------------
        k = pm.LogNormal('k', mu=np.log(1.2), sigma=0.5, initval=1.2)
        k_1 = pm.Normal('k_1', mu=0.0, sigma=0.2, initval=0.0)
        k_i = pt.maximum(k * pt.exp(pt.clip(k_1 * dG, -6.0, 6.0)), 0.1)
        L_f, corr_f, std_f = pm.LKJCholeskyCov(
            'chol_floor', n=3, eta=2.0,
            sd_dist=pm.LogNormal.dist(mu=np.log(pm_sys_errs), sigma=floor_sd),
            initval=get_packed_init(pm_sys_errs, [0, 0, 0]))
        S_floor = L_f @ L_f.T
        S_tot = k_i[:, None, None]**2 * S + S_floor

        has_qso_train = y_obs_qso is not None and len(y_obs_qso) > 0
        if gp_sys is not None:
            # correlated systematic field at the inducing points (non-centred)
            nz = gp_sys['m_Z'].shape[0]
            z_gp = pm.Normal('gp_sys_z', 0.0, 1.0, shape=(3, nz), initval=np.zeros((3, nz)))
            sZ = [gp_sys['m_Z'][:, c] + pt.dot(gp_sys['L_Z'][c], z_gp[c]) for c in range(3)]
            shift_i = pt.stack([pt.dot(gp_sys['W_pm'], sZ[0]), pt.dot(gp_sys['W_pm'], sZ[1]),
                                pt.dot(gp_sys['W_plx'], sZ[2])], axis=1)          # (N, 3)
            pm.Deterministic('gp_sys_center', pt.stack([pt.dot(gp_sys['Wc_pm'], sZ[0]),
                                                        pt.dot(gp_sys['Wc_pm'], sZ[1]),
                                                        pt.dot(gp_sys['Wc_plx'], sZ[2])]))
            y_eff = y - shift_i
            shift = pt.zeros(3)
        elif has_qso_train:
            _d0 = np.zeros(2) if delta_pm_sys_init is None else np.asarray(delta_pm_sys_init, float)
            dpm = pm.Normal('delta_pm_sys', mu=0.0, sigma=0.1, shape=2, initval=_d0)
            shift = pt.concatenate([dpm, pt.zeros(1)])
            y_eff = y - shift[None, :]
        else:
            shift = pt.zeros(3)
            y_eff = y - shift[None, :]

        # --- dwarf kinematics ------------------------------------------------
        mu_d = pm.Normal('mu_dwarf', mu=priors['pm_and_para_mean'],
                         sigma=priors['pm_and_para_mean_scatters'], shape=3,
                         initval=np.array(priors['pm_and_para_mean']))
        _sp = max(float(priors['vlos_implied_pm_sig']), 1e-3)
        _sx = max(float(priors['mean_parallax_err']), 1e-3)
        L_d, corr_d, std_d = pm.LKJCholeskyCov(
            'chol_intrinsic_dwarf', n=3, eta=2.0,
            sd_dist=pm.LogNormal.dist(mu=np.log([_sp, _sp, _sx]), sigma=0.3),
            initval=get_packed_init([_sp, _sp, _sx], [0, 0, 0]))
        K_dwarf = _mvn3_logp(y_eff, mu_d, L_d @ L_d.T + S_tot)
        if mw_joint is not None:
            K_mw = _mw_joint_logp(mw_joint, y, S_tot)          # includes the MW CMD density
            log_cmd = log_cmd.copy(); log_cmd[:, 1] = 0.0
        else:
            K_mw = _bg_mixture_logp(bg_model, y, gmags, S_tot)
        _qmu = (np.column_stack([qso_drift, np.zeros(len(qso_drift))])
                if qso_drift is not None else np.zeros((1, 3)))
        K_qso = _mvn3_logp(y_eff, _qmu, S_tot)

        if flag_idx is not None and log_flag_cond is not None:
            # dwarf / MW: CMD-conditional flag probabilities (flag_conditional_logp), fixed;
            # QSO: free flag rates
            qa = flag_alpha['qso_alpha']
            th_q = pm.Dirichlet('flag_theta_qso', a=qa, initval=qa / qa.sum())
            lf = [pt.as_tensor_variable(log_flag_cond[:, 0]), pt.as_tensor_variable(log_flag_cond[:, 1]),
                  pt.log(th_q)[flag_idx]]
        elif flag_idx is not None:
            ga, gb = flag_alpha['dwarf_go_beta']
            go_d = pm.Beta('flag_go_dwarf', alpha=ga, beta=gb, initval=ga / (ga + gb))
            mq_d = flag_alpha['dwarf_mq']
            th_d = pm.Deterministic('flag_theta_dwarf', pt.stack(
                [(1.0 - go_d) * (1.0 - mq_d), go_d * (1.0 - mq_d), pt.as_tensor_variable(mq_d)]))
            th_m = pm.Deterministic('flag_theta_mw', pt.as_tensor_variable(flag_alpha['mw']))
            qa = flag_alpha['qso_alpha']
            th_q = pm.Dirichlet('flag_theta_qso', a=qa, initval=qa / qa.sum())
            lf = [pt.log(th)[flag_idx] for th in (th_d, th_m, th_q)]
        else:
            lf = [log_flag[:, j] for j in range(3)]
        terms = pt.stack([
            logN['dwarf'] + log_S_dwarf + K_dwarf + log_cmd[:, 0] + lf[0],
            logN['mw'] + log_S_unif + K_mw + log_cmd[:, 1] + lf[1],
            logN['qso'] + log_S_unif + K_qso + log_cmd[:, 2] + lf[2],
        ])
        pm.Potential('likelihood', pm.math.logsumexp(terms, axis=0).sum() - N_tot)

        # --- QSO training sample: constrains delta_pm_sys, k, k_1, floor -----
        if has_qso_train:
            G_q = np.where(np.isfinite(gmags_qso), gmags_qso, G_ref) - G_ref
            k_q = pt.maximum(k * pt.exp(pt.clip(k_1 * G_q, -6.0, 6.0)), 0.1)
            S_q = k_q[:, None, None]**2 * S_obs_qso + S_floor
            _qmu_t = (np.column_stack([qso_drift_train, np.zeros(len(qso_drift_train))])
                      if qso_drift_train is not None else 0.0)
            if gp_sys is not None:
                # leave-one-out GP prediction of each QSO's systematic; its variance adds to the
                # measurement covariance, so the training QSOs calibrate k, k_1 and the floor only
                _loo = np.nan_to_num(gp_sys['q_loo_mean'])
                _lv = np.nan_to_num(gp_sys['q_loo_var_s'], nan=1e-6)
                lq = _mvn3_logp(y_obs_qso, _qmu_t + _loo,
                                S_q + np.einsum('ni,ij->nij', _lv, np.eye(3)))
            else:
                lq = _mvn3_logp(y_obs_qso, shift + _qmu_t, S_q)
            lpq = np.asarray(log_prior_qso_train, float)
            lb = _bg_mixture_logp(bg_model, y_obs_qso, gmags_qso, S_q)
            pm.Potential('qso_likelihood', pm.math.logsumexp(
                pt.stack([lpq + lq, np.log1p(-np.exp(lpq)) + lb]), axis=0).sum())

        pm.Deterministic('sigma_intrinsic_dwarf', std_d)
        pm.Deterministic('rho_pm_intrinsic_dwarf', corr_d[0, 1])
        pm.Deterministic('sigma_floor', std_f)
        pm.Deterministic('rho_pm_floor', corr_f[0, 1])
    return model, terms


def joint_membership(model, terms, trace, n_samples=1000, seed=42):
    """
    Posterior-mean class probabilities (N, 3) from the model's own terms.

    The (3, N) term graph is compiled with each free random variable replaced
    by a placeholder, and evaluated at constrained posterior draws — so the
    membership calculation cannot drift from the likelihood that was sampled.
    """
    from pytensor.graph.replace import graph_replace
    post = trace.posterior
    post = post.ds if hasattr(post, 'ds') else post
    rvs = list(model.free_RVs)
    ph = [rv.type() for rv in rvs]
    f = pytensor.function(ph, graph_replace(terms, dict(zip(rvs, ph)), strict=False),
                          mode='JAX', on_unused_input='ignore')
    st = post.stack(sample=('chain', 'draw'))
    n_tot = st.sizes['sample']
    idx = np.sort(np.random.default_rng(seed).choice(n_tot, min(n_samples, n_tot), replace=False))
    vals = [np.asarray(st[rv.name].values) for rv in rvs]         # (..., sample)
    acc = None
    for j in idx:
        args = [np.asarray(v[..., j], dtype=rv.type.dtype) for v, rv in zip(vals, rvs)]
        t = np.asarray(f(*args))
        r = np.exp(t - np.logaddexp.reduce(t, axis=0))
        acc = r if acc is None else acc + r
    return (acc / len(idx)).T


def mw_joint_per_star(bgj, gmags, bpmags, rpmags, gmax=21.0, prune_tol=1e-2):
    """
    Precompute, per star and component, the photometric log-weight and the conditional
    Gaussian of (μ_α*, μ_δ, ϖ) given the star's observed photometry.

    log c_ik = log w_k + log N(x_c,i; m_c,k, V_cc,k + S_c,i) − log Σ_k' w_k' P_k'(G < gmax)
    μ_ik     = m_a,k + V_ac,k (V_cc,k + S_c,i)^-1 (x_c,i − m_c,k)
    A_ik     = V_aa,k − V_ac,k (V_cc,k + S_c,i)^-1 V_ca,k
    The photometric block is (G, BP, RP), or G alone for sources without BP/RP.  The
    window normalisation makes the MW photometric density integrate to one over the
    observable G range, like the dwarf's template / KDE density.
    Returns logc (N,K), mu (N,K,3), A (N,K,3,3); the astrometric measurement covariance
    k(G)² S_i + S_floor is added inside the model.
    """
    from scipy.stats import norm
    m, V, w = bgj['means'], bgj['covs'], bgj['weights']
    K = len(w)
    N = len(gmags)
    g = gmags[:, 0]
    has3 = np.isfinite(g) & np.isfinite(bpmags[:, 0]) & np.isfinite(rpmags[:, 0])
    logc = np.full((N, K), -np.inf)
    mu = np.zeros((N, K, 3))
    A = np.tile(np.eye(3), (N, K, 1, 1))
    # window normalisation: mass of each component with G < gmax
    mass = norm.cdf((gmax - m[:, 3]) / np.sqrt(V[:, 3, 3]))
    lnorm = np.log(np.sum(w * mass))
    for sel, cidx in ((has3, [3, 4, 5]), (np.isfinite(g) & ~has3, [3])):
        idx = np.where(sel)[0]
        if len(idx) == 0:
            continue
        xc = np.column_stack([gmags[idx, 0], bpmags[idx, 0], rpmags[idx, 0]])[:, :len(cidx)]
        ec = np.column_stack([gmags[idx, 1], bpmags[idx, 1], rpmags[idx, 1]])[:, :len(cidx)]
        Sc = np.nan_to_num(ec, nan=0.02)**2 + 0.01**2
        for k in range(K):
            Vcc = V[k][np.ix_(cidx, cidx)][None] + np.einsum('ni,ij->nij', Sc, np.eye(len(cidx)))
            Vac = V[k][np.ix_([0, 1, 2], cidx)]
            Vinv = np.linalg.inv(Vcc)
            d = xc - m[k, cidx][None]
            logc[idx, k] = (np.log(max(w[k], 1e-300))
                            - 0.5 * (len(cidx) * np.log(2 * np.pi) + np.linalg.slogdet(Vcc)[1]
                                     + np.einsum('ni,nij,nj->n', d, Vinv, d)))
            G_ = np.einsum('ij,njk->nik', Vac, Vinv)              # V_ac (V_cc)^-1
            mu[idx, k] = m[k, :3][None] + np.einsum('nij,nj->ni', G_, d)
            A[idx, k] = V[k][:3, :3][None] - np.einsum('nij,kj->nik', G_, Vac)
    # sources without G: no photometric information — unconditional component weights and
    # astrometric moments, so the MW term is finite (an all -inf row gives a NaN gradient)
    no_g = ~np.isfinite(g)
    if no_g.any():
        logc[no_g] = np.log(np.maximum(w, 1e-300))[None] + lnorm
        mu[no_g] = m[None, :, :3]
        A[no_g] = V[None, :, :3, :3]
    logc -= lnorm
    logc = np.maximum(logc, -1.0e4)               # finite floor for extreme photometric outliers
    # keep the conditional covariances symmetric positive definite
    A = 0.5 * (A + np.swapaxes(A, -1, -2)) + 1e-8 * np.eye(3)
    # Prune: conditioned on its photometry a star draws most of its MW weight from a few
    # components.  Keep each star's top-M components (by photometric weight), with M the
    # smallest value for which NO star drops more than prune_tol of its weight — at most a
    # ~prune_tol change in any star's log-likelihood (the dropped components are the
    # photometrically least likely).  The MW-term cost scales with M (K=20 unpruned is
    # ~6.5x the per-bin XD's K=5 per gradient evaluation).
    K = logc.shape[1]
    if prune_tol and K > 1:
        order = np.argsort(-logc, axis=1)
        lcs = np.take_along_axis(logc, order, axis=1)
        w = np.exp(lcs - lcs[:, :1])
        cum = np.cumsum(w, axis=1) / w.sum(axis=1, keepdims=True)
        drop = 1.0 - cum                                     # (N, K): dropped fraction keeping M=j+1
        M = K
        for m in range(1, K + 1):
            d = drop[:, m - 1]
            if d.max() < prune_tol:
                M = m
                break
        sel = order[:, :M]
        logc = np.take_along_axis(logc, sel, axis=1)
        mu = np.take_along_axis(mu, sel[:, :, None], axis=1)
        A = np.take_along_axis(A, sel[:, :, None, None], axis=1)
        print(f'    joint MW background: kept the top {M} of {K} components per star '
              f'(max dropped weight {drop[:, M - 1].max():.1e})')
    return logc, mu, A


def _mw_joint_logp(ps, y, S_tot):
    """Σ_k exp(logc_k) N(y; μ_k, A_k + S_tot) per star (PyTensor)."""
    logc, mu, A = ps
    parts = [logc[:, k] + _mvn3_logp(y, mu[:, k], pt.as_tensor_variable(A[:, k]) + S_tot)
             for k in range(logc.shape[1]) if np.any(np.isfinite(logc[:, k]))]
    return pm.math.logsumexp(pt.stack(parts), axis=0)
