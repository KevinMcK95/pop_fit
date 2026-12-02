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
from photometry import _kde_logpdf_3d, _weighted_log_sum, _logsubexp, _self_kernel_log, run_chunks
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

    def _chunk(s):                                # src_v8_dev: same 2000-query chunks, threaded (photometry.run_chunks)
        sl = slice(s, s + 2000)
        bw = np.sqrt(q_e[sl, None]**2 + t_e[None, :]**2 + min_bw**2)
        lk = (np.log(np.maximum(w, 1e-300))[None, :]
              - 0.5 * ((q_g[sl, None] - t_g[None, :]) / bw)**2 - np.log(bw * np.sqrt(2 * np.pi)))
        out[sl] = logsumexp(lk, axis=1)
    run_chunks(_chunk, range(0, len(q_g), 2000), mem_per_chunk=5 * 8 * len(t_g) * 2000)   # src_v8_dev_mem: memory-budgeted workers
    return out


def cmd_log_densities(gmags, bpmags, rpmags, member_sel, bg_region, pm_ok, area_ratio,
                      qso_g, qso_bp, qso_rp, qso_ge, qso_bpe, qso_rpe,
                      min_bw_g=0.15, min_bw_c=0.05, verbose=True, dwarf_override=None, bg_weight=None, member_weight=None):
    """
    Normalised log CMD densities log C_c for every source, c = dwarf, MW, QSO.

    member_weight (src_v10_dev --member-cmd-weight inv-completeness; synthdiag_1125): (N,) weights of the member-region
    (member_sel) training stars, 1 / c(G, n10) from the --completeness law (capped), so the background-subtracted dwarf KDE
    estimates the intrinsic (completeness-corrected) member CMD / LF.  The annulus subtraction is unchanged (c ~ 1 there; the
    region's contaminants are thinned like the members, so the weighted region KDE minus area_ratio x annulus KDE is the
    intrinsic member density).  Normalisation n_eff = sum_i w_i frac_i (importance-sampled integral of the weighted
    difference), floor uses sum w.  None = the original unweighted code path (identical numbers).

    bg_weight (src_v8_dev --bg-train-weight first-pass; synthdiag_1125): (N,) weights of the annulus (bg_region) training stars,
    1 - P_dwarf from a first-pass fit, used in the MW KDE and in the background subtraction of the dwarf KDE.  None = all 1
    (identical numbers: sums of ones are exact).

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
    if member_weight is None:
        lm = _weighted_log_sum(q3, m_idx, np.ones(len(m_idx)), mags, kw)
    else:                                            # src_v10_dev --member-cmd-weight
        _wm = np.asarray(member_weight, float)
        lm = _weighted_log_sum(q3, m_idx, _wm[m_idx], mags, kw)
    _wb = np.ones(N) if bg_weight is None else np.asarray(bg_weight, float)
    lbpm = _weighted_log_sum(q3, bpm_idx, _wb[bpm_idx], mags, kw)
    sub = _logsubexp(lm, np.log(area_ratio) + lbpm)
    pos = np.searchsorted(q3, m_idx)
    frac = 1.0 - np.exp(np.clip(np.log(area_ratio) + lbpm[pos] - lm[pos], -50, 50))
    if member_weight is None:
        n_eff = max(float(np.sum(np.clip(frac, 0, 1))), 1.0)
        floor = lm - np.log(len(m_idx)) + np.log(0.01)
    else:
        n_eff = max(float(np.sum(_wm[m_idx] * np.clip(frac, 0, 1))), 1.0)
        floor = lm - np.log(np.sum(_wm[m_idx])) + np.log(0.01)
    out[q3, 0] = np.maximum(sub - np.log(n_eff), floor)
    out[q3, 1] = _weighted_log_sum(q3, bg_idx, _wb[bg_idx], mags, kw) - np.log(np.sum(_wb[bg_idx]))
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
        if member_weight is not None:
            _w3 = _wm[m_idx]
            print(f'    joint CMD (src_v10_dev --member-cmd-weight): member-region weights sum {_w3.sum():.1f} over {len(m_idx)} stars '
                  f'(mean {_w3.mean():.3f}, max {_w3.max():.2f}, ESS {_w3.sum()**2 / np.sum(_w3**2):.1f}) -> {n_eff:.1f} net (weighted)')
    # --- G-only densities for sources without BP/RP --------------------------
    if only_g.any():
        qg = np.where(only_g)[0]
        tg = lambda idx: (g[idx], ge[idx])
        if member_weight is None:
            l1m = _kde1d_log_sum(g[qg], ge[qg], *tg(np.where(member_sel & hasg)[0]), min_bw=min_bw_g)
        else:                                        # src_v10_dev --member-cmd-weight
            _i1m = np.where(member_sel & hasg)[0]
            l1m = _kde1d_log_sum(g[qg], ge[qg], *tg(_i1m), w=_wm[_i1m], min_bw=min_bw_g)
        _i1b = np.where(bg_region & pm_ok & hasg)[0]
        l1b = _kde1d_log_sum(g[qg], ge[qg], *tg(_i1b), w=_wb[_i1b], min_bw=min_bw_g)
        n1m = (member_sel & hasg).sum() if member_weight is None else float(np.sum(_wm[_i1m]))
        n1c = area_ratio * np.sum(_wb[_i1b])
        out[qg, 0] = np.maximum(_logsubexp(l1m, np.log(area_ratio) + l1b) - np.log(max(n1m - n1c, 1.0)),
                                l1m - np.log(max(n1m, 1)) + np.log(0.01))
        bgi = np.where(bg_region & hasg)[0]
        out[qg, 1] = _kde1d_log_sum(g[qg], ge[qg], g[bgi], ge[bgi], w=_wb[bgi], min_bw=min_bw_g) - np.log(np.sum(_wb[bgi]))
        fqg = np.isfinite(qso_g)
        out[qg, 2] = (_kde1d_log_sum(g[qg], ge[qg], qso_g[fqg], e(qso_ge[fqg]), min_bw=min_bw_g)
                      - np.log(fqg.sum()))
    if len(m_idx) < 5 and dwarf_override is None:
        # no usable member CMD training set (e.g. distant dwarfs with ~no Gaia members passing the
        # initial selection: Cetus): the dwarf CMD density cannot be estimated (log 0 -> NaN).  Use the MW
        # density, i.e. no CMD discrimination; membership then rests on astrometry, flags and position.
        print(f'    WARNING: only {len(m_idx)} member CMD training stars -> dwarf CMD density = MW density '
              f'(no CMD discrimination)')
        out[:, 0] = out[:, 1]
    bad = ~np.isfinite(out[:, 0]) & hasg
    if bad.any():
        print(f'    WARNING: {int(bad.sum())} non-finite dwarf CMD densities set to the floor')
        out[bad, 0] = JOINT_CMD_LOG_FLOOR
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
                          min_bw_g=0.15, min_bw_c=0.05, verbose=True, bg_weight=None):
    """
    log P(flag_i | CMD_i, class) for the dwarf and MW classes → (N, 2).
    bg_weight (src_v8_dev --bg-train-weight first-pass): (N,) weights 1 - P_dwarf of the annulus training stars (dwarf background
    subtraction and MW rate); None = 1 (identical).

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
    _wb = np.ones(N) if bg_weight is None else np.asarray(bg_weight, float)
    lpeak = _self_kernel_log(e(gmags, q3), e(bpmags, q3), e(rpmags, q3), min_bw_g, min_bw_c, min_bw_c)
    out = np.zeros((N, 2, 3))
    with np.errstate(divide='ignore'):
        # --- dwarf: background-subtracted, per flag ---------------------------
        m_idx = np.where(member_sel & has3 & (flag < 2))[0]
        b_idx = np.where(bg_region & pm_ok & has3 & (flag < 2))[0]
        n_d, ne = [], []
        for f in (0, 1):
            lm = _weighted_log_sum(q3, m_idx, (flag[m_idx] == f).astype(float), mags, kw)
            lb = _weighted_log_sum(q3, b_idx, (flag[b_idx] == f).astype(float) * _wb[b_idx], mags, kw)
            n_d.append(np.exp(_logsubexp(lm, np.log(area_ratio) + lb) - lpeak))
            pos = np.searchsorted(q3, m_idx[flag[m_idx] == f])
            ne.append(float(np.sum(np.clip(1.0 - np.exp(np.clip(
                np.log(area_ratio) + lb[pos] - lm[pos], -50, 50)), 0, 1))))
        th_d = (ne[1] + 0.5) / (ne[0] + ne[1] + 1.0)
        if not np.isfinite(th_d):
            # no usable background-subtracted member set (e.g. a cluster whose 'annulus' is still
            # inside its tidal radius): fall back to the field rate instead of NaN log-probabilities
            print('    WARNING: dwarf Gaia-only flag rate undefined (empty net member set); using the MW rate')
            th_d = np.nan
        # --- MW: annulus stars, extragalactic-looking Gaia-only removed --------
        a_idx = np.where(bg_region & has3 & (flag < 2))[0]
        wa = np.where(flag[a_idx] == 1, mw_weight_go[a_idx], 1.0) * _wb[a_idx]
        n_m = [np.exp(_weighted_log_sum(q3, a_idx, wa * (flag[a_idx] == f), mags, kw) - lpeak)
               for f in (0, 1)]
        th_m = float(np.sum(wa * (flag[a_idx] == 1)) / max(np.sum(wa), 1.0))
    if not np.isfinite(th_d):
        th_d, n_d = th_m, n_m
    for c, (nn, th) in enumerate(((n_d, th_d), (n_m, th_m))):
        p1 = np.full(N, th)
        p1[q3] = (np.nan_to_num(nn[1]) + n_pseudo * th) / (np.nan_to_num(nn[0]) + np.nan_to_num(nn[1]) + n_pseudo)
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


def find_neighbours(target_key, center, cone_offset, cone_radius, lvd_path, d_max_kpc=4000.0,
                    overlap_rh=3.0, self_keys=()):
    """
    Other LVD systems (dwarfs and star clusters, comb_all) whose 3 r_h extent overlaps the cone.
    Skips the target itself, anything it hosts (its own GCs belong to the target class), systems
    without a distance, and systems beyond d_max_kpc (no resolved Gaia stars).
    Returns a list of dicts with the LVD parameters and the centre offset (deg, same projection
    as the stars: Δα cos δ0, Δδ relative to `center`).
    """
    import pandas as pd
    lvd = pd.read_csv(lvd_path)
    lvd = lvd[np.isfinite(lvd.ra) & np.isfinite(lvd.dec) & np.isfinite(lvd.distance)]
    host = lvd['host'].astype(str) if 'host' in lvd.columns else pd.Series([''] * len(lvd), index=lvd.index)
    _gal = (lvd['confirmed_galaxy'].to_numpy(float) == 1) if 'confirmed_galaxy' in lvd.columns else np.zeros(len(lvd), bool)
    lvd = lvd[(lvd.key != target_key) & ((host != target_key) | _gal) & ~lvd.key.str.startswith(target_key + '-')
              & (lvd.distance < d_max_kpc)]
    if self_keys:
        # dev_1123 W4 (custom fields, --self-lvd-key): the target's own LVD row(s) and their own star clusters (<key>-*)
        # are the target, not neighbours.  Systems merely HOSTED by it (M32, NGC 205 for M31) stay.
        _h = lvd['host'].astype(str) if 'host' in lvd.columns else pd.Series([''] * len(lvd), index=lvd.index)
        _self = lvd.key.isin(list(self_keys))
        for _k in self_keys:
            _self |= lvd.key.str.startswith(_k + '-')
        lvd = lvd[~_self]
    ra0, dec0 = center
    off = np.column_stack([((lvd.ra.to_numpy() - ra0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0)),
                           lvd.dec.to_numpy() - dec0])
    rh = np.nan_to_num(lvd.rhalf.to_numpy(float), nan=1.0) / 60.0
    sep = np.hypot(*(off - np.asarray(cone_offset)[None, :]).T)
    keep = sep - overlap_rh * rh < cone_radius
    out = []
    for (_, r), o, rh_, sp in zip(lvd[keep].iterrows(), off[keep], rh[keep], sep[keep]):
        g = lambda c, d=np.nan: float(r[c]) if c in r and np.isfinite(r[c]) else d
        out.append(dict(key=r.key, name=r['name'], offset=o, sep_deg=sp, rhalf_deg=rh_,
                        ell=g('ellipticity', 0.0), pa=g('position_angle', 0.0), distance=float(r.distance),
                        pmra=g('pmra'), pmdec=g('pmdec'), vlos_sigma=g('vlos_sigma', 5.0),
                        host=str(r['host']) if 'host' in r else ''))
    if self_keys:
        # star clusters hosted by another neighbour in the list belong to that neighbour's class (NGC 205's GCs)
        _nk = {o['key'] for o in out}
        _drop = [o for o in out if o['host'] in _nk]
        for o in _drop:
            print(f"  Neighbour {o['name']} ({o['key']}) is hosted by neighbour {o['host']} -> part of its class (--self-lvd-key mode)")
        out = [o for o in out if o['host'] not in _nk]
    return out


def neighbour_r_ell(pos, nb):
    """Elliptical radius of each star in units of the neighbour's r_h."""
    th = np.radians(nb['pa'] + 90.0); q = max(1.0 - nb['ell'], 0.05)
    x = pos[:, 0] - nb['offset'][0]; y = pos[:, 1] - nb['offset'][1]
    X = -x * np.cos(th) + y * np.sin(th); Y = x * np.sin(th) + y * np.cos(th)
    return np.sqrt(X**2 + (Y / q)**2) / nb['rhalf_deg']


def neighbour_log_sky(pos, nb, cone_offset, cone_radius, n_r=256, n_phi=256):
    """Fixed Plummer profile (a = LVD r_h, LVD ellipticity / PA) normalised over the cone."""
    a = nb['rhalf_deg']; q = max(1.0 - nb['ell'], 0.05)
    lp = lambda p: -np.log(np.pi * a**2 * q) - 2 * np.log1p(neighbour_r_ell(p, nb)**2)
    rr = (np.arange(n_r) + 0.5) / n_r * cone_radius; ph = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    R, P = np.meshgrid(rr, ph, indexing='ij')
    grid = np.column_stack([(R * np.cos(P)).ravel(), (R * np.sin(P)).ravel()]) + np.asarray(cone_offset)[None, :]
    dA = (R * (cone_radius / n_r) * (2 * np.pi / n_phi)).ravel()
    frac_in = float(np.sum(np.exp(lp(grid)) * dA))
    return lp(pos) - np.log(max(frac_in, 1e-12)), frac_in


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
                      log_flag_cond=None, neighbours=None, mw_joint_conditional=False,
                      mag_trend=False, rotation=None, plx_pop_offset=0.0, pm6p_offset=0.0, is6p=None,
                      keep_floor_prior=False, gp_qso_shift=True,
                      thin_frac=1.0, thin_p_flag=None, g_ref=None, bg_gradient=False,
                      mag_trend_sigma=0.02, qsosys_D=None, gaia_v3=None, colour_trend=None, mw_tail=None,
                      disp_profile=None, perspective=None, cmd_mix=None, core_exclude=None, completeness=None,
                      host_shape=None):
    """
    Build the joint extended-likelihood model.

    cmd_mix (2026-11-09, pop_fit_dev_mix; dev_1123 port): dict(L=(N, K) per-component member log CMD densities, alpha=(K,), names) - the
    member CMD density is the mixture C_dwarf = Σ_k w_k C_k with w ~ Dirichlet(alpha) free ('cmd_mix_w'), replacing
    log_cmd[:, 0].  Each C_k is normalised; the components are the target's own KDE, empirical templates (GC, SMC) and a
    'broad' component = the MW CMD density (a CMD-agnostic fraction of members: astrometry decides).  Rows with no G are 0
    in every component (uninformative), as in cmd_log_densities.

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

    thin_frac / thin_p_flag: crowded fields.  Sources with a flag in thin_p_flag['keep_flags']
    (default (1, 2): every QSO candidate; (2,): high-purity only) are kept and the rest are a
    uniform random fraction thin_frac.  The kept set is a Poisson
    process with intensity s(flag) λ(x), s = 1 for flagged and thin_frac for unflagged sources, so
    the extended likelihood is Σ log λ(x_i) − Σ_c N_c [f + (1 − f) P_c(flagged)] and every N_c
    keeps its full-density meaning (the count priors are built from the full sample).
    P_c(flagged): QSO class from its free flag rates; dwarf / MW / neighbour j from thin_p_flag
    {'dwarf': p, 'mw': p, 'nb': [p_j]} (class-average rates of the flag model), or, for the
    free-rate flag model (no log_flag_cond), the dwarf / MW rates of that model.
    bg_gradient: MW and QSO surface densities get a free planar gradient across the cone,
    S_c(x) = [1 + u_c · (x − x_cone) / R] / (π R²), u_c ~ N(0, 0.3) the fractional density change
    from the centre to the cone edge (bg_grad_mw, bg_grad_qso).  Normalised over the cone by
    construction (the offsets average to zero over the disk), so the thinning normalisation and
    N_c are unchanged.
    g_ref: reference magnitude of the k(G) error scaling; pass it when the same model is built
    for different subsets of one field (membership for the sources left out of the fit).

    gaia_v3: kernel-v3 Gaia model (gaia_v3.py; LAB_NOTEBOOK 2.38): dict(S_tot (N,3,3) fixed calibrated noise incl. the
    GP FITC remainder, zp (N,) stars' parallax offset; optional S_short (N,3,3) + short_prior (mu, tau): S_tot then
    excludes the calibrated short-range term and it enters as exp(2 v3_short_logfac) S_short).  Replaces k, k_1 and the
    floor (no free error parameters, as in the calibration); zp is subtracted for the member classes (dwarf, neighbours) only; the QSO training term (which
    only calibrated k / floor) is dropped.  Use with gp_sys from gaia_v3.build_gp_v3 (mode 'v3').

    disp_profile: internal kinematics in projected-radius bins (disp_profile.py; LAB_NOTEBOOK 2.43): dict(A (N,2,2), c (N,2)
    exact rigid-body perspective, µ_i = A_i µ_dwarf + c_i; eR, eT (N,2) radial / tangential unit vectors; bin (N,) bin
    index; edges (K+1,) arcmin; mode 'rt' (σ_R, σ_T per bin) or 'iso' (one σ per bin); sig_prior (median, ln-sd) of each
    σ; rot_sd: prior s.d. of a mean tangential PM per bin (0 = no rotation)).  The member PM covariance becomes
    σ_R,b² ê_R ê_Rᵀ + σ_T,b² ê_T ê_Tᵀ (parallax: its own σ, no PM-parallax correlation); replaces the constant LKJ block.
    Smooth profiles instead of bins (user 10-30): basis (N,K) B-splines in the member fraction u = F(R), grid_basis (G,K) and
    grid_R (G,) arcmin for the output; log σ_R, log σ_T and v_T are B · coef with P-spline (second-order random walk)
    priors - level ~ N(log median, ln-sd), slope per knot step ~ N(0, ln-sd), second differences ~ N(0, τ²),
    τ ~ HalfNormal(ln-sd / 2); rotation: no level (v_T(0) = 0), slope / τ scales rot_sd and rot_sd / 2.  Outputs
    disp_prof_{sigma_R, sigma_T, sigma_T_over_R, rot_T} on grid_R (disp_prof_R_arcmin).

    perspective: dict(A (N,2,2), c (N,2)) exact rigid-body perspective field without the dispersion profile (--perspective,
    user 11-04): member mean PM µ_i = A_i µ_dwarf + c_i, µ_dwarf = the PM at the centre; dispersion unchanged (LKJ).
    Ignored when disp_profile is given (it carries its own A, c).

    core_exclude (src_v8_dev, --spatial-exclude-core; synthdiag_1125): dict(radius_deg=R).  The likelihood region becomes the cone
    minus the disc of radius R about the cone centre (cone_offset): the dwarf profile is normalised over that region (mass outside
    the cone AND mass inside the disc removed, polar grid), MW / QSO uniform densities over its area π(R_c² − R²).  N_c are then the
    expected counts in that region.  The caller leaves the disc's sources out of the likelihood rows and evaluates their memberships
    with the same terms (the intensities N_c S_c(x) are defined everywhere).  None: identical graph to src_v7.

    completeness (src_v8_dev, --completeness): dict(log_c (N,) log detection fraction at each row, grid (M,2) positions [deg, same
    frame as pos] and dA (M,) of a grid covering every part of the likelihood region where c < 1, log_c_grid (M,)).  The member
    sky density becomes S(x) c(x) / Z with Z = ∫_region S c dA = frac_in − Σ_grid S (1 − c) dA (exact elsewhere, c = 1);
    N_dwarf stays the expected number of DETECTED members in the sample; N_dwarf_intrinsic = N_dwarf frac_in / Z is the
    completeness-corrected expectation.  None: identical graph to src_v7.

    Returns (model, terms) where terms is the (3, N) tensor of per-class
    log[N_c S_c K_c C_c F_c]; posterior class probabilities are its softmax.
    """
    N = len(y)
    A_cone = np.pi * cone_radius**2
    G_ref = float(g_ref) if g_ref is not None else float(np.nanmedian(gmags))
    dG = np.where(np.isfinite(gmags), gmags, G_ref) - G_ref
    # With the GP the correlated V&B systematic is modelled explicitly, so the per-star floor
    # only represents per-star excess scatter.
    # keep_floor_prior: keep the no-GP prior even with the GP (2026-10-06: with the tight floor, 12k M3 members drove the
    # GP latent 16 sigma from its QSO-conditioned prior to fit a magnitude-dependent crowding offset via h(G))
    tight = gp_sys is not None and not keep_floor_prior
    pm_sys_errs = np.array([0.003, 0.003, 0.002]) if tight else np.array([0.026, 0.026, 0.011])
    floor_sd = 0.5 if tight else 0.3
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
        if core_exclude is None:
            frac_in = pt.clip(1.0 - mass_out, 1e-6, 1.0)
        else:
            _Rc = float(core_exclude['radius_deg'])
            _nr, _np = int(core_exclude.get('n_r', 96)), int(core_exclude.get('n_phi', 96))
            _rr = (np.arange(_nr) + 0.5) / _nr * _Rc; _ph = (np.arange(_np) + 0.5) * 2 * np.pi / _np
            _RR, _PH = np.meshgrid(_rr, _ph, indexing='ij')
            grid_core = np.column_stack([(_RR * np.cos(_PH)).ravel(), (_RR * np.sin(_PH)).ravel()]) + np.asarray(cone_offset)[None, :]
            dA_core = (_RR * (_Rc / _nr) * (2 * np.pi / _np)).ravel()
            mass_core = pt.sum(pt.exp(_log_spatial_dwarf_pt(_r_ell(grid_core), a_deg, q, spatial_profile)) * dA_core)
            pm.Deterministic('dwarf_frac_core', mass_core)
            frac_in = pt.clip(1.0 - mass_out - mass_core, 1e-6, 1.0)
        pm.Deterministic('dwarf_frac_in_cone', frac_in)
        if completeness is None:
            log_S_dwarf = log_sig_d - pt.log(frac_in)          # normalised over the cone
        else:
            _g = np.asarray(completeness['grid'], float); _dAg = np.asarray(completeness['dA'], float)
            _omc = 1.0 - np.exp(np.asarray(completeness['log_c_grid'], float))
            loss = pt.sum(pt.exp(_log_spatial_dwarf_pt(_r_ell(_g), a_deg, q, spatial_profile)) * (_dAg * _omc))
            Z = pt.clip(frac_in - loss, 1e-6, 1.0)
            pm.Deterministic('dwarf_completeness_mean', Z / frac_in)
            pm.Deterministic('N_dwarf_intrinsic', pt.exp(logN['dwarf']) * frac_in / Z)
            log_S_dwarf = log_sig_d + np.asarray(completeness['log_c'], float) - pt.log(Z)
        log_S_unif = -np.log(A_cone if core_exclude is None else A_cone - np.pi * float(core_exclude['radius_deg'])**2)
        log_S_mw = log_S_qso = log_S_unif
        if bg_gradient:
            d_cone = (np.asarray(pos, float) - np.asarray(cone_offset, float)[None, :]) / float(cone_radius)
            u_mw = pm.Normal('bg_grad_mw', 0.0, 0.3, shape=2, initval=np.zeros(2))
            u_q = pm.Normal('bg_grad_qso', 0.0, 0.3, shape=2, initval=np.zeros(2))
            log_S_mw = log_S_unif + pt.log(pt.clip(1.0 + pt.dot(d_cone, u_mw), 1e-3, np.inf))
            log_S_qso = log_S_unif + pt.log(pt.clip(1.0 + pt.dot(d_cone, u_q), 1e-3, np.inf))
        if host_shape is not None:
            # src_v12h_dev (S10 host fix, arm G): MW surface density x (1 + A s), s = fixed host (M31) sky shape normalised to cone
            # mean 1, A >= 0 free; normaliser over the cone <(1 + d.u)(1 + A s)> = 1 + A + A <s d>.u  (<d> = 0, <s> = 1)
            if core_exclude is not None:
                raise ValueError('host_shape: not implemented with core_exclude')
            A_h = pm.HalfNormal('bg_host_A', 10.0, initval=1.0)
            Z_h = 1.0 + A_h
            if bg_gradient:
                Z_h = Z_h + A_h * pt.dot(np.asarray(host_shape['sd'], float), u_mw)
            log_S_mw = log_S_mw + pt.log1p(A_h * np.asarray(host_shape['s'], float)) - pt.log(pt.clip(Z_h, 1e-6, np.inf))

        # --- error model (shared by every class) -----------------------------
        if gaia_v3 is not None:
            # kernel v3: fixed calibrated noise (k(G, n10, 6p), crowding noise, floors, short-range term, FITC)
            S_tot = pt.as_tensor_variable(np.asarray(gaia_v3['S_tot'], float))
            if gaia_v3.get('S_short') is not None:
                # free short-range amplitude of this target (LAB_NOTEBOOK 2.42): S_tot excludes the calibrated short
                # term, which comes back scaled by exp(2 s); prior N(mu, tau) from the OTHER calibration systems
                _mu, _tau = gaia_v3['short_prior']
                s_short = pm.Normal('v3_short_logfac', mu=_mu, sigma=_tau, initval=_mu)
                S_tot = S_tot + pt.exp(2 * s_short) * pt.as_tensor_variable(np.asarray(gaia_v3['S_short'], float))
        else:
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
            if gp_sys.get('mode') == 'v3' and gp_sys.get('free_amp'):
                # kernel v3 with a free field amplitude λ (shape fixed); the QSOs enter the likelihood directly
                n3 = gp_sys['LZZ'].shape[0]
                lam = pm.LogNormal('gp_amp', mu=0.0, sigma=1.0, initval=1.0)
                z3 = pm.Normal('gp_sys_z', 0.0, 1.0, shape=n3, initval=np.zeros(n3))
                sZ3 = lam * pt.dot(gp_sys['LZZ'], z3)
                W3 = np.asarray(gp_sys['W3'], float)
                shift_i = pt.dot(W3.reshape(-1, n3), sZ3).reshape((N, 3))
                pm.Deterministic('gp_sys_center', pt.dot(gp_sys['Wc'], sZ3))
                _Mq = gp_sys['q_resid'].shape[0]
                _okq = np.all(np.isfinite(gp_sys['q_resid']), axis=1)
                _qm = pt.dot(np.asarray(gp_sys['Wq3'], float)[_okq].reshape(-1, n3), sZ3).reshape((int(_okq.sum()), 3))
                pm.Potential('gp_qso_likelihood', _mvn3_logp(gp_sys['q_resid'][_okq], _qm, gp_sys['q_cov'][_okq]).sum())
            elif gp_sys.get('mode') == 'v3':               # kernel v3: one coregionalised (ϖ, PM) field
                n3 = len(gp_sys['m_Z'])
                z3 = pm.Normal('gp_sys_z', 0.0, 1.0, shape=n3, initval=np.zeros(n3))
                sZ3 = gp_sys['m_Z'] + pt.dot(gp_sys['L_Z'], z3)
                W3 = np.asarray(gp_sys['W3'], float)
                shift_i = pt.dot(W3.reshape(-1, n3), sZ3).reshape((N, 3))
                pm.Deterministic('gp_sys_center', pt.dot(gp_sys['Wc'], sZ3))
            elif isinstance(gp_sys['m_Z'], list):          # crf3g: per-component sizes (sky x magnitude)
                sZ = []
                for c in range(3):
                    nzc = len(gp_sys['m_Z'][c])
                    zc = pm.Normal(f'gp_sys_z{c}', 0.0, 1.0, shape=nzc, initval=np.zeros(nzc))
                    sZ.append(gp_sys['m_Z'][c] + pt.dot(gp_sys['L_Z'][c], zc))
            else:
                nz = gp_sys['m_Z'].shape[0]
                z_gp = pm.Normal('gp_sys_z', 0.0, 1.0, shape=(3, nz), initval=np.zeros((3, nz)))
                sZ = [gp_sys['m_Z'][:, c] + pt.dot(gp_sys['L_Z'][c], z_gp[c]) for c in range(3)]
            if gp_sys.get('mode') != 'v3':
                shift_i = pt.stack([pt.dot(gp_sys['W'][c], sZ[c]) for c in range(3)], axis=1)   # (N, 3)
                # unit-amplitude field at the centre (crf3: the systematic of a G = 20 source there)
                pm.Deterministic('gp_sys_center', pt.stack([pt.dot(gp_sys['Wc'][c], sZ[c]) for c in range(3)]))
            # posterior mean field over source subsets (diagnostic of GP/mu degeneracies, 2026-10-06 M3 runaway)
            _gd = np.where(np.isfinite(gmags), gmags, G_ref); _i6 = np.asarray(is6p, bool) if is6p is not None else np.zeros(N, bool)
            for _nm, _mk in (('all', np.ones(N, bool)), ('bright', _gd < 18.0), ('faint', _gd > 19.5), ('5p', ~_i6), ('6p', _i6)):
                if _mk.sum() > 0:
                    pm.Deterministic(f'gp_sys_mean_{_nm}', pt.mean(shift_i[np.flatnonzero(_mk)], axis=0))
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

        if qsosys_D is not None:
            # QSO-calibrated magnitude-dependent PM correction already subtracted from the data; its amplitude
            # is free here: y_eff -> y_eff - (s - 1) D
            s_q = pm.Normal('qso_sys_scale', mu=1.0, sigma=0.3, shape=2, initval=np.ones(2))
            Dq = np.column_stack([np.asarray(qsosys_D, float), np.zeros(len(qsosys_D))])
            y_eff = y_eff - pt.concatenate([s_q - 1.0, pt.zeros(1)])[None, :] * Dq

        # --- dwarf kinematics ------------------------------------------------
        mu_d = pm.Normal('mu_dwarf', mu=priors['pm_and_para_mean'],
                         sigma=priors['pm_and_para_mean_scatters'], shape=3,
                         initval=np.array(priors['pm_and_para_mean']))
        _sp = max(float(priors['vlos_implied_pm_sig']), 1e-3)
        _sx = max(float(priors['mean_parallax_err']), 1e-3)
        if disp_profile is None:
            L_d, corr_d, std_d = pm.LKJCholeskyCov(
                'chol_intrinsic_dwarf', n=3, eta=2.0,
                sd_dist=pm.LogNormal.dist(mu=np.log([_sp, _sp, _sx]), sigma=0.3),
                initval=get_packed_init([_sp, _sp, _sx], [0, 0, 0]))
            C_int = L_d @ L_d.T
            if perspective is None:
                mu_i = mu_d[None, :] + pt.zeros((N, 3))
            else:
                # rigid-body perspective: µ_i = A_i µ_dwarf + c_i (µ_dwarf = the PM at the centre)
                _A = np.asarray(perspective['A'], float)
                mu_pm = _A[:, :, 0] * mu_d[0] + _A[:, :, 1] * mu_d[1] + np.asarray(perspective['c'], float)
                mu_i = pt.concatenate([mu_pm, mu_d[2] + pt.zeros((N, 1))], axis=1)
        else:
            dp = disp_profile
            eR, eT = np.asarray(dp['eR'], float), np.asarray(dp['eT'], float)
            _m, _s = dp['sig_prior']
            s_x = pm.LogNormal('disp_sigma_plx', mu=np.log(_sx), sigma=0.3, initval=_sx)
            spline = dp.get('basis') is not None
            if spline:
                # smooth profiles: f(R_i) = B_i · coef, B = clamped cubic B-splines in the member fraction u = F(R);
                # coef ~ second-order random walk (P-spline): level, slope, then second differences ~ N(0, τ²) with a
                # learned smoothness τ (non-centred).  v_T has no level term: rotation vanishes at the centre (u = 0).
                Bm = np.asarray(dp['basis'], float)                                # (N, K)
                Bg = np.asarray(dp['grid_basis'], float)                           # (G, K) for the output profiles
                K_b = Bm.shape[1]

                def _rw2(name, level_mu, level_sd, step_sd, tau_sd, has_level=True):
                    z = pm.Normal(f'{name}_z', 0.0, 1.0, shape=K_b - (0 if has_level else 1),
                                  initval=np.zeros(K_b - (0 if has_level else 1)))
                    tau = pm.HalfNormal(f'{name}_tau', sigma=tau_sd, initval=0.5 * tau_sd)
                    zz = z if has_level else pt.concatenate([pt.zeros(1), z])
                    inc = step_sd * zz[1] + pt.concatenate([pt.zeros(1), pt.cumsum(tau * zz[2:])])   # K-1 increments
                    lvl = level_mu + level_sd * zz[0] if has_level else 0.0
                    return lvl + pt.concatenate([pt.zeros(1), pt.cumsum(inc)])

                c_R = _rw2('disp_spl_log_sigma_R', np.log(_m), _s, _s, 0.5 * _s)
                c_T = _rw2('disp_spl_log_sigma_T', np.log(_m), _s, _s, 0.5 * _s) if dp['mode'] == 'rt' else c_R
                ls_R, ls_T = pt.dot(Bm, c_R), pt.dot(Bm, c_T)                      # (N,)
                gR, gT = pt.exp(pt.dot(Bg, c_R)), pt.exp(pt.dot(Bg, c_T))
                pm.Deterministic('disp_prof_R_arcmin', pt.as_tensor_variable(np.asarray(dp['grid_R'], float)))
                pm.Deterministic('disp_prof_sigma_R', gR)
                pm.Deterministic('disp_prof_sigma_T', gT)
                pm.Deterministic('disp_prof_sigma_T_over_R', gT / gR)
                sR, sT = pt.exp(ls_R), pt.exp(ls_T)
                vR, vT = sR**2, sT**2
            else:
                K_b = len(dp['edges']) - 1
                b_i = np.asarray(dp['bin'], int)
                ls_R = pm.Normal('disp_log_sigma_R', mu=np.log(_m), sigma=_s, shape=K_b, initval=np.full(K_b, np.log(_m)))
                ls_T = (pm.Normal('disp_log_sigma_T', mu=np.log(_m), sigma=_s, shape=K_b, initval=np.full(K_b, np.log(_m)))
                        if dp['mode'] == 'rt' else ls_R)
                sR, sT = pt.exp(ls_R), pt.exp(ls_T)
                pm.Deterministic('disp_sigma_R', sR)
                pm.Deterministic('disp_sigma_T', sT)
                pm.Deterministic('disp_sigma_T_over_R', sT / sR)
                pm.Deterministic('disp_bin_edges_arcmin', pt.as_tensor_variable(np.asarray(dp['edges'], float)))
                vR, vT = sR[b_i]**2, sT[b_i]**2                                    # (N,)
            C_pm = (vR[:, None, None] * np.einsum('ni,nj->nij', eR, eR) +
                    vT[:, None, None] * np.einsum('ni,nj->nij', eT, eT))           # (N, 2, 2)
            C_int = pt.zeros((N, 3, 3))
            C_int = pt.set_subtensor(C_int[:, :2, :2], C_pm)
            C_int = pt.set_subtensor(C_int[:, 2, 2], s_x**2)
            # rigid-body perspective: µ_i = A_i µ_dwarf + c_i (µ_dwarf = the PM at the centre)
            _A = np.asarray(dp['A'], float)
            mu_pm = _A[:, :, 0] * mu_d[0] + _A[:, :, 1] * mu_d[1] + np.asarray(dp['c'], float)
            if dp.get('rot_sd', 0) > 0:
                if spline:
                    _rs = float(dp['rot_sd'])
                    c_v = _rw2('disp_spl_rot_T', 0.0, 0.0, _rs, 0.5 * _rs, has_level=False)
                    pm.Deterministic('disp_prof_rot_T', pt.dot(Bg, c_v))
                    mu_pm = mu_pm + pt.dot(Bm, c_v)[:, None] * eT
                else:
                    v_rot = pm.Normal('disp_rot_T', mu=0.0, sigma=float(dp['rot_sd']), shape=K_b, initval=np.zeros(K_b))
                    mu_pm = mu_pm + v_rot[b_i][:, None] * eT
            mu_i = pt.concatenate([mu_pm, mu_d[2] + pt.zeros((N, 1))], axis=1)
            # compatibility summaries: member-count-weighted rms dispersion per axis (not a fitted parameter)
            if spline:
                _rms = pt.sqrt(pt.mean(0.5 * (vR + vT)))
            else:
                _w = np.bincount(b_i, minlength=K_b) / len(b_i)
                _rms = pt.sqrt(pt.sum(_w * 0.5 * (sR**2 + sT**2)))
            std_d = pt.stack([_rms, _rms, s_x])
            corr_d = pt.eye(3)
        if plx_pop_offset and plx_pop_offset > 0:
            # population parallax offset: the members' Gaia parallax systematic (zero-point residuals),
            # separate from the tight distance prior on mu_dwarf[2]; observed mean parallax is
            # mu_dwarf[2] + delta_plx_pop
            dplx = pm.Normal('delta_plx_pop', mu=0.0, sigma=float(plx_pop_offset), initval=0.0)
            mu_i = mu_i + pt.stack([pt.zeros(N), pt.zeros(N), pt.ones(N) * dplx], axis=1)
        if pm6p_offset and pm6p_offset > 0 and is6p is not None:
            # 6p members' mean PM offset (pseudocolour-solution systematics), constrained by the 5p members
            d6 = pm.Normal('delta_pm_6p', mu=0.0, sigma=float(pm6p_offset), shape=2, initval=np.zeros(2))
            f6 = np.asarray(is6p, float)
            mu_i = mu_i + pt.concatenate([f6[:, None] * d6[None, :], pt.zeros((N, 1))], axis=1)
        C_extra = 0.0
        if rotation is not None:
            # disk rotation (rotation.py): f_young = F (sign = near side), f_old = F r;
            # global ΔPA / Δi through a quadratic expansion of the precomputed offsets;
            # the along-LOS spread of rotation PMs (depth) adds f² V0 to each star's covariance
            F = pm.Uniform('rot_f_young', lower=-1.0, upper=1.0, initval=float(rotation.get('F_init', 0.5)))
            r_old = pm.Uniform('rot_f_old_ratio', lower=0.0, upper=1.0, initval=0.5)
            dpa = pm.Normal('rot_dpa_deg', 0.0, 5.0, initval=0.0)
            dinc = pm.Normal('rot_dinc_deg', 0.0, 3.0, initval=0.0)
            pm.Deterministic('rot_f_old', F * r_old)
            fi = F * (rotation['young'] + (1.0 - rotation['young']) * r_old)            # (N,)
            u = (rotation['u0'] + dpa * rotation['a_p'] + dinc * rotation['a_i']
                 + 0.5 * dpa**2 * rotation['b_pp'] + 0.5 * dinc**2 * rotation['b_ii'] + dpa * dinc * rotation['b_pi'])
            mu_i = mu_i + pt.concatenate([fi[:, None] * u, pt.zeros((N, 1))], axis=1)
            V3 = np.zeros((N, 3, 3)); V3[:, :2, :2] = rotation['V0']
            C_extra = (fi**2)[:, None, None] * V3
        if mag_trend:
            # magnitude-dependent mean PM: mu_dwarf is the PM at G = 20 (the QSO calibration's
            # magnitude); gamma = d(mu)/dG measures the magnitude-dependent part of the systematics
            # prior: N(0, mag_trend_sigma) per component, or a (mu, sigma) pair of 2-vectors (population prior from the
            # other dense targets, LAB_NOTEBOOK 2.45)
            _gm, _gs = (mag_trend_sigma if isinstance(mag_trend_sigma, tuple) else (np.zeros(2), mag_trend_sigma))
            gam = pm.Normal('mag_trend_gamma', mu=np.asarray(_gm, float) * np.ones(2), sigma=np.asarray(_gs, float) * np.ones(2),
                            shape=2, initval=np.asarray(_gm, float) * np.ones(2))
            dG20 = np.where(np.isfinite(gmags), gmags, 20.0) - 20.0
            mu_i = mu_i + pt.concatenate([gam[None, :] * dG20[:, None], pt.zeros((N, 1))], axis=1)
        if colour_trend is not None:
            # colour-dependent mean PM of the members (2026-10-21, LAB_NOTEBOOK 2.39: Sculptor's colour groups differ by
            # 10–20 µas/yr): µ_i += η (BP−RP_i − c_ref); members without a usable colour (C*-masked) get their own free
            # offset instead.  mu_dwarf is then the PM at c_ref.
            _c = np.asarray(colour_trend['c'], float); _has = np.isfinite(_c)
            _dc = np.where(_has, np.clip(_c, -0.5, 3.0) - float(colour_trend['c_ref']), 0.0)
            _em = np.asarray(colour_trend.get('mu', 0.0), float) * np.ones(2)
            eta = pm.Normal('colour_trend_eta', mu=_em, sigma=np.asarray(colour_trend['sigma'], float) * np.ones(2), shape=2,
                            initval=_em)
            mu_i = mu_i + pt.concatenate([eta[None, :] * _dc[:, None], pt.zeros((N, 1))], axis=1)
            if (~_has).sum() > 0 and _has.sum() > 0:
                dnc = pm.Normal('nocolour_offset', mu=0.0, sigma=float(colour_trend['sigma_nocol']), shape=2, initval=np.zeros(2))
                mu_i = mu_i + pt.concatenate([(~_has).astype(float)[:, None] * dnc[None, :], pt.zeros((N, 1))], axis=1)
        # kernel v3: stars' parallax offset zp(G) for the member classes (QSO class: 0; MW: trained on field stars)
        if gaia_v3 is not None and gaia_v3.get('zp') is not None:
            y_mem = y_eff - pt.as_tensor_variable(np.column_stack([np.zeros((N, 2)), np.asarray(gaia_v3['zp'], float)]))
        else:
            y_mem = y_eff
        if gaia_v3 is not None and gaia_v3.get('tail_logw') is not None:
            # ab_1119 (gaia-sys 11-18, S26): per-star heavy-tail mixture of the member likelihood only: states k with weights
            # w_ik (tail_logw, (N, K)) and noise scalings d_k (tail_d, (K, 3)): N(y; mu_i, C_int + C_extra + (d_k d_kᵀ) ∘ S_tot)
            _lw = np.asarray(gaia_v3['tail_logw'], float); _dk = np.asarray(gaia_v3['tail_d'], float)
            K_dwarf = pm.math.logsumexp(pt.stack([
                _lw[:, k_] + _mvn3_logp(y_mem, mu_i, C_int + C_extra + S_tot * np.outer(_dk[k_], _dk[k_])[None])
                for k_ in range(_dk.shape[0])]), axis=0)
        else:
            K_dwarf = _mvn3_logp(y_mem, mu_i, C_int + S_tot + C_extra)
        if mw_joint is not None:
            K_mw = _mw_joint_logp(mw_joint, y, S_tot)
            if not mw_joint_conditional:                       # 6-D XD includes the MW CMD density
                log_cmd = log_cmd.copy(); log_cmd[:, 1] = 0.0
        else:
            K_mw = _bg_mixture_logp(bg_model, y, gmags, S_tot)
        if mw_tail is not None:
            # broad MW tail (2026-10-23): the annulus-trained mixture has no support for rare nearby / high-PM stars
            # (white dwarfs, ϖ ~ 10-20 mas, PM ~ 40-180 mas/yr); without a tail such a star's MW density is ~e^-500
            # and, with the fixed v3 noise model, the cheapest home is an inflated dwarf dispersion (CVn II, NGC 6864,
            # NGC 5904 in r3).  Tail = MW CMD density x broad astrometry N(0, diag(sd_pm², sd_pm², sd_plx²)), weight w.
            if mw_joint is not None and not mw_joint_conditional:
                from scipy.special import logsumexp as _lse
                _lc = _lse(np.where(np.isfinite(mw_joint[0]), mw_joint[0], -np.inf), axis=1)
            else:
                _lc = np.zeros(N)
            _At = np.diag([mw_tail['sd_pm']**2, mw_tail['sd_pm']**2, mw_tail['sd_plx']**2])
            K_tail = _mvn3_logp(y, np.zeros((1, 3)), pt.as_tensor_variable(_At) + S_tot)
            K_mw = pm.math.logaddexp(np.log1p(-mw_tail['w']) + K_mw, np.log(mw_tail['w']) + _lc + K_tail)
        _qmu = (np.column_stack([qso_drift, np.zeros(len(qso_drift))])
                if qso_drift is not None else np.zeros((1, 3)))
        # gp_qso_shift=False: the QSO class does not follow the GP field (test of the M3 runaway, 2026-10-06: faint
        # cluster stars in the QSO class let the field drag the class mean toward them)
        K_qso = _mvn3_logp(y_eff if (gp_sys is None or gp_qso_shift) else y, _qmu, S_tot)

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
        tf = float(thin_frac)
        if tf < 1.0:
            if flag_idx is None:
                raise ValueError('likelihood thinning keeps the QSO candidates and needs flag_idx')
            tp = thin_p_flag or {}
            kf = list(tp.get('keep_flags', (1, 2)))          # flag values kept with s = 1
            p_q = sum(th_q[k_] for k_ in kf)
            if log_flag_cond is not None:
                p_d, p_m = float(tp['dwarf']), float(tp['mw'])
            else:
                p_d, p_m = sum(th_d[k_] for k_ in kf), sum(th_m[k_] for k_ in kf)
            if 'qso_box' in tp:                               # dev_1123 --thin-pm-box: box OR flag for the QSO class
                p_q = float(tp['qso_box']) + (1.0 - float(tp['qso_box'])) * p_q
            eff = {'dwarf': tf + (1 - tf) * p_d, 'mw': tf + (1 - tf) * p_m, 'qso': tf + (1 - tf) * p_q}
            for c in CLASSES:
                pm.Deterministic(f'thin_keep_{c}', pt.as_tensor_variable(eff[c]))
            N_norm = sum(eff[c] * pt.exp(logN[c]) for c in CLASSES)
        else:
            tp = {}
            N_norm = N_tot
        if cmd_mix is not None:
            _L = np.asarray(cmd_mix['L'], float); _a = np.asarray(cmd_mix['alpha'], float)
            if _L.shape != (N, len(_a)) or not np.all(np.isfinite(_L)):
                raise ValueError(f'cmd_mix: L must be finite with shape ({N}, {len(_a)}), got {_L.shape}')
            w_mix = pm.Dirichlet('cmd_mix_w', a=_a, initval=_a / _a.sum())
            lc_dwarf = pt.logsumexp(pt.log(w_mix)[None, :] + pt.as_tensor_variable(_L), axis=1)
        else:
            lc_dwarf = log_cmd[:, 0]
        rows = [
            logN['dwarf'] + log_S_dwarf + K_dwarf + lc_dwarf + lf[0],
            logN['mw'] + log_S_mw + K_mw + log_cmd[:, 1] + lf[1],
            logN['qso'] + log_S_qso + K_qso + log_cmd[:, 2] + lf[2],
        ]
        # --- known neighbours (other LVD systems in the cone): fixed LVD sky profile, own CMD
        # and flag densities, free mean PM/parallax with a fixed intrinsic dispersion ------
        N_nb = 0.0
        for nb in (neighbours or []):
            tag = nb['tag']
            mu_, sd_ = nb['logN_prior']
            lN = pm.Normal(f'logN_{tag}', mu=mu_, sigma=sd_, initval=mu_)
            pm.Deterministic(f'N_{tag}', pt.exp(lN))
            N_nb = N_nb + pt.exp(lN)
            _j = len(rows) - 3
            _pnb = (tp.get('nb') or [0.0] * (_j + 1))[_j] if tf < 1.0 else 1.0
            N_norm = N_norm + (tf + (1 - tf) * _pnb if tf < 1.0 else 1.0) * pt.exp(lN)
            mu_n = pm.Normal(f'mu_{tag}', mu=nb['mu_prior'], sigma=nb['mu_sd'], shape=3,
                             initval=np.asarray(nb['mu_prior'], float))
            K_n = _mvn3_logp(y_mem, mu_n, pt.as_tensor_variable(np.diag(np.asarray(nb['sig_int'])**2)) + S_tot)
            rows.append(lN + nb['log_S'] + K_n + nb['log_cmd'] + nb['log_flag'])
        terms = pt.stack(rows)
        pm.Potential('likelihood', pm.math.logsumexp(terms, axis=0).sum() - N_norm)

        # --- QSO training sample: constrains delta_pm_sys, k, k_1, floor -----
        if has_qso_train and gaia_v3 is None:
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
        if gaia_v3 is None:
            pm.Deterministic('sigma_floor', std_f)
            pm.Deterministic('rho_pm_floor', corr_f[0, 1])
    return model, terms


def joint_membership(model, terms, trace, n_samples=1000, seed=42, draw_sums=None):
    """
    Posterior-mean class probabilities (N, 3) from the model's own terms.

    The (3, N) term graph is compiled with each free random variable replaced
    by a placeholder, and evaluated at constrained posterior draws — so the
    membership calculation cannot drift from the likelihood that was sampled.

    draw_sums (src_v8_dev, synthdiag_1125 item 1): a dict to fill with, per evaluated draw j, S1[j] = Σ_i r_ij and
    S2[j] = Σ_i r_ij (1 − r_ij) of the dwarf class (column 0) over these rows, M[j] = one exact Bernoulli realisation
    Σ_i [U_ij < r_ij] (U from draw_sums['rng'], a numpy Generator the caller must supply), plus the draw indices 'idx'.  The
    realised member count M of the rows has, given draw j, mean S1[j] and variance S2[j] (Poisson-binomial), so its
    posterior is the mixture over draws.  None (default): nothing extra is computed or stored; the returned P is
    unchanged either way (same draws, same arithmetic).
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
    s1, s2, ms = [], [], []
    _rng = draw_sums.get('rng') if draw_sums is not None else None      # separate stream: never touches the draws / P
    for j in idx:
        args = [np.asarray(v[..., j], dtype=rv.type.dtype) for v, rv in zip(vals, rvs)]
        t = np.asarray(f(*args))
        r = np.exp(t - np.logaddexp.reduce(t, axis=0))
        acc = r if acc is None else acc + r
        if draw_sums is not None:
            s1.append(float(np.sum(r[0]))); s2.append(float(np.sum(r[0] * (1.0 - r[0]))))
            ms.append(float(np.sum(_rng.random(r.shape[1]) < r[0])))       # one exact Bernoulli realisation of the count
    if draw_sums is not None:
        draw_sums.update(S1=np.asarray(s1), S2=np.asarray(s2), M=np.asarray(ms), idx=np.asarray(idx))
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


def prune_mixture(ps, tol=1e-2, label='MW mixture'):
    """Keep each star's top-M components (by weight), M the smallest value for which no star
    drops more than `tol` of its total weight.  ps = (logc (N,K), mu (N,K,3), A (N,K,3,3))."""
    logc, mu, A = ps
    K = logc.shape[1]
    order = np.argsort(-logc, axis=1)
    lcs = np.take_along_axis(logc, order, axis=1)
    w = np.exp(lcs - lcs[:, :1]); cum = np.cumsum(w, axis=1) / w.sum(axis=1, keepdims=True)
    drop = 1.0 - cum
    M = next((m for m in range(1, K + 1) if drop[:, m - 1].max() < tol), K)
    sel = order[:, :M]
    print(f'    {label}: kept the top {M} of {K} components per star (max dropped weight {drop[:, M - 1].max():.1e})')
    return (np.take_along_axis(logc, sel, axis=1), np.take_along_axis(mu, sel[:, :, None], axis=1),
            np.take_along_axis(A, sel[:, :, None, None], axis=1))


def _mw_joint_logp(ps, y, S_tot):
    """Σ_k exp(logc_k) N(y; μ_k, A_k + S_tot) per star (PyTensor)."""
    logc, mu, A = ps
    parts = [logc[:, k] + _mvn3_logp(y, mu[:, k], pt.as_tensor_variable(A[:, k]) + S_tot)
             for k in range(logc.shape[1]) if np.any(np.isfinite(logc[:, k]))]
    return pm.math.logsumexp(pt.stack(parts), axis=0)
