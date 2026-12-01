"""
Photometric membership prior based on CMD colour profiles.

Two methods are available:
  compute_photometric_prior()     – magnitude-binned profile approach (original)
  compute_photometric_prior_kde() – error-weighted 2-D KDE in (G, colour) space
"""

import os
import numpy as np
import scipy.stats as stats
from scipy.special import logsumexp


def _norm_logpdf_fast(x, scale):
    """src_v8_dev (synthdiag_1125): scipy.stats.norm.logpdf(x, scale=scale) without the generic rv_continuous machinery
    (argcheck / support mask / argsreduce / place: ~60 % of the CMD-density setup time).  Same element-wise floating-point
    operations in the same order as scipy 1.17 (x = (x - 0) / scale; -x**2 / 2.0 - _norm_pdf_logC - log(scale)); verified
    bit-identical with np.array_equal (synthdiag_1125/tools/kde_bench.py).  Requires scale > 0 (true here: bandwidths include min_bw)."""
    from scipy.stats._continuous_distns import _norm_pdf_logC
    z = (x - 0) / scale
    return (-z**2 / 2.0 - _norm_pdf_logC) - np.log(scale)


def kde_workers():
    """src_v8_dev (synthdiag_1125): number of threads for the independent query chunks of the KDE / template density loops.
    BP3M_KDE_WORKERS if set, else the size of this process's CPU affinity set (taskset), never os.cpu_count()."""
    v = os.environ.get('BP3M_KDE_WORKERS')
    if v:
        return max(int(v), 1)
    try:
        return max(len(os.sched_getaffinity(0)), 1)
    except AttributeError:
        return 1


def kde_mem_budget():
    """src_v8_dev_mem: memory budget (bytes) for the concurrent chunk temporaries of all KDE worker threads together;
    BP3M_KDE_MEM_GB (default 8)."""
    return float(os.environ.get('BP3M_KDE_MEM_GB', '8')) * 1e9


def run_chunks(fn, starts, workers=None, mem_per_chunk=None):
    """Call fn(start) for every chunk start; each call writes its own disjoint output slice, so the result does not depend
    on the order or the thread that runs it (bit-identical to the serial loop).  workers <= 1 or one chunk: the serial loop.
    mem_per_chunk (src_v8_dev_mem): upper bound (bytes) of one chunk's live temporaries; the worker count is capped at
    kde_mem_budget() / mem_per_chunk (at least 1).  The worker count never changes the results."""
    starts = list(starts)
    w = kde_workers() if workers is None else int(workers)
    if mem_per_chunk:
        w = min(w, max(1, int(kde_mem_budget() // float(mem_per_chunk))))
    if w <= 1 or len(starts) <= 1:
        for s in starts:
            fn(s)
        return
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(w, len(starts))) as ex:
        for _ in ex.map(fn, starts):              # consume: re-raises the first worker exception
            pass


def _safe_comb_err(err_vals, min_err):
    """Combined inverse-variance error, floored at min_err."""
    s = np.sum(err_vals**-2) if len(err_vals) > 0 else 0.0
    if s <= 0:
        return min_err * 2
    return float(np.sqrt(1.0 / s + min_err**2))


def med_mags(gmags, colors, keep, nsigma=5, gmag_limit=-10000, magstep=0.1, min_err=0.05):
    """
    Compute magnitude-binned median colour profiles with iterative sigma-clipping.

    Parameters
    ----------
    gmags  : (N, 2)  – [mag, mag_err]
    colors : (N, 2)  – [color, color_err]
    keep   : (N,) bool mask
    nsigma : clipping threshold (use np.inf to skip clipping)
    gmag_limit : bright-end cutoff; bins brighter than this are skipped
    magstep : bin width in magnitudes
    min_err : minimum colour uncertainty floor

    Returns
    -------
    mag_bin_centers : (M,)
    red_branch  : (M, 2)  – [color, err]   (redder half of stars)
    all_branch  : (M, 2)  – [color, err]   (all stars)
    blue_branch : (M, 2)  – [color, err]   (bluer half of stars)
    """
    bright = max(gmag_limit, np.nanmin(gmags[keep, 0]))
    faint  = np.nanmax(gmags[keep, 0])
    mag_bins = np.sort(np.arange(faint + 1e-5, bright - magstep, -magstep))
    mag_bins[0] -= 0.001
    mag_bin_centers = 0.5 * (mag_bins[1:] + mag_bins[:-1])
    M = len(mag_bin_centers)

    c_all  = np.full((M, 3), np.nan)
    c_red  = np.full((M, 3), np.nan)
    c_blue = np.full((M, 3), np.nan)
    e_all  = np.full(M, np.nan)
    e_red  = np.full(M, np.nan)
    e_blue = np.full(M, np.nan)

    # First pass: raw percentiles
    for j in range(M):
        in_bin = keep & (gmags[:, 0] > mag_bins[j]) & (gmags[:, 0] <= mag_bins[j+1])
        if in_bin.sum() < 1:
            continue
        c_all[j]  = np.nanpercentile(colors[in_bin, 0], [16, 50, 84])
        in_red    = in_bin & (colors[:, 0] >= c_all[j, 1])
        in_blue   = in_bin & (colors[:, 0] <  c_all[j, 1])
        c_red[j]  = np.nanpercentile(colors[in_red,  0], [16, 50, 84])
        c_blue[j] = np.nanpercentile(colors[in_blue, 0], [16, 50, 84])

        e_all[j]  = _safe_comb_err(colors[in_bin,  1], min_err)
        e_red[j]  = _safe_comb_err(colors[in_red,  1], min_err)
        e_blue[j] = _safe_comb_err(colors[in_blue, 1], min_err)

    e_all  = np.where(np.isfinite(e_all),  e_all,  min_err * 2)
    e_red  = np.where(np.isfinite(e_red),  e_red,  min_err * 2)
    e_blue = np.where(np.isfinite(e_blue), e_blue, min_err * 2)

    # Second pass: sigma-clip
    for j in range(M):
        in_bin_orig = keep & (gmags[:, 0] > mag_bins[j]) & (gmags[:, 0] <= mag_bins[j+1])
        if in_bin_orig.sum() < 1:
            continue

        in_bin = in_bin_orig & (
            np.abs(colors[:, 0] - c_all[j, 1]) / (colors[:, 1] + e_all[j]) <= nsigma
        )
        if in_bin.sum() < 1:
            in_bin = in_bin_orig
        c_all[j] = np.nanpercentile(colors[in_bin, 0], [16, 50, 84])

        in_red  = in_bin_orig & (colors[:, 0] >= c_all[j, 1])
        in_red  = in_red & (
            np.abs(colors[:, 0] - c_red[j, 1]) / (colors[:, 1] + e_red[j]) <= nsigma
        )
        in_blue = in_bin_orig & (colors[:, 0] < c_all[j, 1])
        in_blue = in_blue & (
            np.abs(colors[:, 0] - c_blue[j, 1]) / (colors[:, 1] + e_blue[j]) <= nsigma
        )

        if in_red.sum()  > 0: c_red[j]  = np.nanpercentile(colors[in_red,  0], [16, 50, 84])
        if in_blue.sum() > 0: c_blue[j] = np.nanpercentile(colors[in_blue, 0], [16, 50, 84])

        if in_bin.sum()  > 0: e_all[j]  = _safe_comb_err(colors[in_bin,  1], min_err)
        if in_red.sum()  > 0: e_red[j]  = _safe_comb_err(colors[in_red,  1], min_err)
        if in_blue.sum() > 0: e_blue[j] = _safe_comb_err(colors[in_blue, 1], min_err)

    def _spread(c, e):
        spread = 0.5 * (c[:, 2] - c[:, 0])
        return np.sqrt(spread**2 + e**2)

    return (mag_bin_centers,
            np.column_stack([c_red[:, 1],  _spread(c_red,  e_red)]),
            np.column_stack([c_all[:, 1],  _spread(c_all,  e_all)]),
            np.column_stack([c_blue[:, 1], _spread(c_blue, e_blue)]))


def compute_photometric_prior(gmags, rpmags, bpmags, keep_member,
                               keep_background, gmag_limit):
    """
    Compute a per-star log-probability of galaxy membership from CMD colours.

    Uses RP (G-RP proxy) and BP colour profiles built from *keep_member* stars.
    Stars in *keep_background* define the MW background colour profile.

    Returns prior_log_probs (N,) and the colour profile arrays used.
    """
    # --- Member colour profiles ---
    x, r_rp, g_rp, b_rp = med_mags(gmags, rpmags, keep_member,
                                     nsigma=3, gmag_limit=gmag_limit)
    x, r_bp, g_bp, b_bp = med_mags(gmags, bpmags, keep_member,
                                     nsigma=3, gmag_limit=gmag_limit)

    def _interp(x_arr, profile_col, err_col, left_val):
        ok = np.isfinite(profile_col)
        if ok.sum() < 2:
            return np.full(len(gmags), left_val), np.full(len(gmags), 1.0)
        vals = np.interp(gmags[:, 0], x_arr[ok], profile_col[ok], left=left_val)
        errs = np.interp(gmags[:, 0], x_arr[ok], err_col[ok])
        return vals, errs

    gr_red,  gr_red_err  = _interp(x, r_rp[:, 0], r_rp[:, 1], -np.inf)
    gr_blue, gr_blue_err = _interp(x, b_rp[:, 0], b_rp[:, 1], 2.0)
    gb_red,  gb_red_err  = _interp(x, r_bp[:, 0], r_bp[:, 1], -np.inf)
    gb_blue, gb_blue_err = _interp(x, b_bp[:, 0], b_bp[:, 1], 2.0)

    # Initial background definition: stars far from centre & not on member CMD
    red_sigma  = np.sqrt(rpmags[:, 1]**2 + gr_red_err**2)
    blue_sigma = np.sqrt(rpmags[:, 1]**2 + gr_blue_err**2)
    red_dist   = np.minimum(np.abs((gr_red  - rpmags[:, 0]) / red_sigma),
                             np.abs((gr_blue - rpmags[:, 0]) / blue_sigma))
    bp_red_sigma  = np.sqrt(bpmags[:, 1]**2 + gb_red_err**2)
    bp_blue_sigma = np.sqrt(bpmags[:, 1]**2 + gb_blue_err**2)
    blue_dist  = np.minimum(np.abs((gb_red  - bpmags[:, 0]) / bp_red_sigma),
                             np.abs((gb_blue - bpmags[:, 0]) / bp_blue_sigma))

    red_logcdf  = stats.norm.logcdf(-red_dist)
    blue_logcdf = stats.norm.logcdf(-blue_dist)
    initial_prior = (red_logcdf + np.log(2)) + (blue_logcdf + np.log(2))

    # --- Background colour profiles ---
    # keep_background selects off-galaxy MW stars
    def _safe_interp(x_arr, profile_col, err_col):
        ok = np.isfinite(profile_col)
        if ok.sum() < 2:
            return np.full(len(gmags), np.nan), np.full(len(gmags), 1.0)
        vals = np.interp(gmags[:, 0], x_arr[ok], profile_col[ok])
        errs = np.interp(gmags[:, 0], x_arr[ok], err_col[ok])
        return vals, errs

    if keep_background.sum() > 5:
        x_bg, r_bg_rp, g_bg_rp, b_bg_rp = med_mags(gmags, rpmags, keep_background,
                                                      nsigma=np.inf)
        x_bg2, r_bg_bp, g_bg_bp, b_bg_bp = med_mags(gmags, bpmags, keep_background,
                                                      nsigma=np.inf)

        bg_gr_green, bg_gr_green_err = _safe_interp(x_bg,  g_bg_rp[:, 0], g_bg_rp[:, 1])
        bg_gb_green, bg_gb_green_err = _safe_interp(x_bg2, g_bg_bp[:, 0], g_bg_bp[:, 1])
    else:
        # No background stars available; use uninformative background
        bg_gr_green     = np.full(len(gmags), np.nan)
        bg_gr_green_err = np.full(len(gmags), 3.0)
        bg_gb_green     = np.full(len(gmags), np.nan)
        bg_gb_green_err = np.full(len(gmags), 3.0)

    # --- Member log-PDF (take better of red/blue branches) ---
    member_rp = np.maximum(
        stats.norm.logpdf(gr_red  - rpmags[:, 0],
                          scale=np.sqrt(rpmags[:, 1]**2 + gr_red_err**2)),
        stats.norm.logpdf(gr_blue - rpmags[:, 0],
                          scale=np.sqrt(rpmags[:, 1]**2 + gr_blue_err**2)),
    )
    member_bp = np.maximum(
        stats.norm.logpdf(gb_red  - bpmags[:, 0],
                          scale=np.sqrt(bpmags[:, 1]**2 + gb_red_err**2)),
        stats.norm.logpdf(gb_blue - bpmags[:, 0],
                          scale=np.sqrt(bpmags[:, 1]**2 + gb_blue_err**2)),
    )
    member_logpdfs = member_rp + member_bp

    # --- Background log-PDF ---
    bg_rp = stats.norm.logpdf(
        bg_gr_green - rpmags[:, 0],
        scale=np.sqrt(rpmags[:, 1]**2 + bg_gr_green_err**2),
    )
    bg_bp = stats.norm.logpdf(
        bg_gb_green - bpmags[:, 0],
        scale=np.sqrt(bpmags[:, 1]**2 + bg_gb_green_err**2),
    )
    background_logpdfs = bg_rp + bg_bp

    # --- Posterior membership probability in log-space ---
    prior_log_probs = member_logpdfs - np.logaddexp(member_logpdfs, background_logpdfs)
    prior_log_probs = np.clip(prior_log_probs, np.log(0.01), np.log(0.99))

    # Colour profiles for plotting (using all_branch = green)
    color_profiles = dict(
        x        = x,
        gr_red   = r_rp, gr_green = g_rp, gr_blue = b_rp,
        gb_red   = r_bp, gb_green = g_bp, gb_blue = b_bp,
    )

    return prior_log_probs, color_profiles


def build_log_prior_weights(prior_log_probs, keep, keep_inds, bad_rhalf,
                             test_keep, N_clusters):
    """
    Build the (N_obs, N_clusters) log-prior weight matrix fed into the GMM.

    In the normal case the photometric prior_log_probs drives component 0 (dwarf);
    in bad_rhalf we fall back to equal weights.
    """
    from utils import logdiffexp
    N = len(keep_inds)
    log_prior_ws = np.zeros((N, N_clusters))

    if bad_rhalf:
        log_prior_ws[:, 0] = np.log(0.5)
        log_prior_ws[test_keep[keep_inds], 0] = np.log(0.9)
    else:
        log_prior_ws[:, 0] = prior_log_probs[keep_inds]

    log_bg_priors = logdiffexp(np.zeros(N), log_prior_ws[:, 0]) - np.log(N_clusters-1)
    for j in range(1,N_clusters):
        log_prior_ws[:,j] = log_bg_priors
        
    return log_prior_ws


# ---------------------------------------------------------------------------
# 2-D error-weighted KDE prior (improved method)
# ---------------------------------------------------------------------------

def _kde_logpdf_3d(query_g, query_bp, query_rp,
                    query_g_err, query_bp_err, query_rp_err,
                    train_g, train_bp, train_rp,
                    train_g_err, train_bp_err, train_rp_err,
                    min_bw_g=0.15, min_bw_bp=0.05, min_bw_rp=0.05,
                    batch_size=500, train_w=None, normalise=True):
    """
    Variable-bandwidth 3-D KDE in (G, BP, RP) magnitude space.

    Each dimension is treated independently with bandwidth
    sqrt(σ_train² + σ_query² + min_bw²).  Using the three magnitudes directly
    avoids introducing artificial correlations that arise when working in
    colour-difference space (e.g. BP−G, RP−G would both share the G error).

    train_w   : optional (N_train,) non-negative kernel weights (default 1).
    normalise : if True return log[Σ w_j K_j / Σ w_j] (a density); otherwise
                the unnormalised log Σ w_j K_j (needed for leave-one-out and
                statistical background subtraction).

    Speed: training stars are sorted by G; each query batch sums only the
    training stars within 3 × max_bw in G magnitude.
    """
    if train_w is None:
        train_w = np.ones(len(train_g))
    train_w = np.asarray(train_w, dtype=float)
    pos = train_w > 0
    train_g, train_bp, train_rp = train_g[pos], train_bp[pos], train_rp[pos]
    train_g_err, train_bp_err, train_rp_err = train_g_err[pos], train_bp_err[pos], train_rp_err[pos]
    train_w = train_w[pos]
    N_q = len(query_g)
    if len(train_g) == 0:
        return np.full(N_q, -np.inf)
    sort_idx = np.argsort(train_g)
    s_g   = train_g[sort_idx];   s_ge  = train_g_err[sort_idx]
    s_bp  = train_bp[sort_idx];  s_bpe = train_bp_err[sort_idx]
    s_rp  = train_rp[sort_idx];  s_rpe = train_rp_err[sort_idx]
    s_lw  = np.log(train_w[sort_idx])
    max_train_bw_g = np.sqrt(np.max(s_ge)**2 + min_bw_g**2)

    log_norm = np.log(train_w.sum()) if normalise else 0.0
    log_dens = np.empty(N_q)

    def _batch(start):                            # src_v8_dev: one query batch (unchanged arithmetic), run by run_chunks
        sl    = slice(start, start + batch_size)
        qg_b  = query_g[sl];   qge_b  = query_g_err[sl]
        qbp_b = query_bp[sl];  qbpe_b = query_bp_err[sl]
        qrp_b = query_rp[sl];  qrpe_b = query_rp_err[sl]

        max_bw = np.sqrt(max_train_bw_g**2 + np.max(qge_b)**2)
        lo = np.searchsorted(s_g, qg_b.min() - 3 * max_bw)
        hi = np.searchsorted(s_g, qg_b.max() + 3 * max_bw, side='right')

        if hi - lo < 1:
            log_dens[sl] = -np.inf
            return

        t_g   = s_g[lo:hi];   t_ge  = s_ge[lo:hi]
        t_bp  = s_bp[lo:hi];  t_bpe = s_bpe[lo:hi]
        t_rp  = s_rp[lo:hi];  t_rpe = s_rpe[lo:hi]

        # src_v8_dev_mem: the same element-wise operations in the same order as
        #   log_k = s_lw + norm.logpdf(dg, bw_g) + norm.logpdf(dbp, bw_bp) + norm.logpdf(drp, bw_rp)
        # (left-to-right sums, each term -((d - 0) / bw)**2 / 2.0 - C - log(bw), bw = sqrt((e_t**2 + e_q**2) + min_bw**2)),
        # evaluated in place term by term so at most ~3 (n_local, batch) arrays are live per worker instead of ~10.
        def _term(t, q, te_, qe_, mbw):
            d = t[:, None] - q[None, :]                       # (n_local, batch)
            bw = te_[:, None]**2 + qe_[None, :]**2
            bw += mbw**2
            np.sqrt(bw, out=bw)
            np.subtract(d, 0, out=d)
            np.divide(d, bw, out=d)
            np.square(d, out=d)
            np.negative(d, out=d)
            np.divide(d, 2.0, out=d)
            np.subtract(d, _NORM_LOGC, out=d)
            np.log(bw, out=bw)
            np.subtract(d, bw, out=d)
            return d
        log_k = s_lw[lo:hi, None] + _term(t_g, qg_b, t_ge, qge_b, min_bw_g)
        log_k += _term(t_bp, qbp_b, t_bpe, qbpe_b, min_bw_bp)
        log_k += _term(t_rp, qrp_b, t_rpe, qrpe_b, min_bw_rp)
        log_dens[sl] = logsumexp(log_k, axis=0) - log_norm

    from scipy.stats._continuous_distns import _norm_pdf_logC as _NORM_LOGC
    # live temporaries per batch: log_k + one term (d, bw) + logsumexp's copies (~3) -> ~6 arrays of n_train x batch float64
    run_chunks(_batch, range(0, N_q, batch_size), mem_per_chunk=6 * 8 * len(train_g) * batch_size)
    return log_dens


def _self_kernel_log(g_err, bp_err, rp_err, min_bw_g, min_bw_bp, min_bw_rp):
    """log K(x_i, x_i): the kernel a training star contributes at its own position."""
    return (stats.norm.logpdf(0.0, scale=np.sqrt(2 * g_err**2  + min_bw_g**2)) +
            stats.norm.logpdf(0.0, scale=np.sqrt(2 * bp_err**2 + min_bw_bp**2)) +
            stats.norm.logpdf(0.0, scale=np.sqrt(2 * rp_err**2 + min_bw_rp**2)))


def _logsubexp(a, b):
    """log(exp(a) - exp(b)) for a >= b; -inf where the difference is <= 0."""
    with np.errstate(divide='ignore', invalid='ignore'):
        out = a + np.log1p(-np.exp(np.minimum(b - a, 0.0)))
    return np.where(b < a, out, -np.inf)


def _weighted_log_sum(query, train_idx, w, mags, kw, loo_mask=None):
    """
    Unnormalised log Σ_j w_j K(query, j) over training rows *train_idx*,
    with each query star's own kernel removed when it is itself a training
    star (leave-one-out).  *query* is an index array into the full catalogue.
    """
    (gm, bpm, rpm) = mags
    e = lambda a, i: np.clip(a[i, 1], 0.001, np.inf)
    ld = _kde_logpdf_3d(gm[query, 0], bpm[query, 0], rpm[query, 0],
                        e(gm, query), e(bpm, query), e(rpm, query),
                        gm[train_idx, 0], bpm[train_idx, 0], rpm[train_idx, 0],
                        e(gm, train_idx), e(bpm, train_idx), e(rpm, train_idx),
                        train_w=w, normalise=False, **kw)
    # leave-one-out: subtract w_i K_ii for query stars that are in the training set
    w_full = np.zeros(len(gm))
    w_full[train_idx] = w
    wq = w_full[query]
    self_in = wq > 0
    if self_in.any():
        q_in = query[self_in]
        lk = (np.log(wq[self_in]) +
              _self_kernel_log(e(gm, q_in), e(bpm, q_in), e(rpm, q_in),
                               kw['min_bw_g'], kw['min_bw_bp'], kw['min_bw_rp']))
        ld[self_in] = _logsubexp(ld[self_in], lk)
    return ld


def _ratio_to_prior(member_ld, bg_ld):
    """
    log P(member | CMD) = log[p_m / (p_m + p_b)], clipped to [0.01, 0.99].
    Stars with no kernel support in either density (both -inf, e.g. fainter
    than every training star) get the uninformative log(0.5) instead of NaN.
    """
    both_empty = ~np.isfinite(member_ld) & ~np.isfinite(bg_ld)
    with np.errstate(invalid='ignore'):
        lp = member_ld - np.logaddexp(member_ld, bg_ld)
    lp = np.where(both_empty, np.log(0.5), lp)
    return np.clip(lp, np.log(0.01), np.log(0.99))


def compute_photometric_prior_kde(gmags, rpmags, bpmags, keep_member,
                                   keep_background, gmag_limit,
                                   min_bw_g=0.15, min_bw_c=0.05,
                                   max_train=3000, member_mode='selected',
                                   area_ratio=None, member_weights=None,
                                   background_weights=None, folds=None,
                                   verbose=True):
    """
    Per-star log P(member | CMD) from 3-D error-weighted KDEs in (G, BP, RP).

    Each training star contributes a Gaussian kernel independently in G, BP
    and RP with bandwidth sqrt(σ_train² + σ_query² + min_bw²).  A training star
    never contributes its own kernel to its own score (leave-one-out), so
    membership in the training set is not self-confirming.

    member_mode
      'selected' : member density = KDE of the *keep_member* stars (original).
      'bgsub'    : statistical background subtraction.  member density ∝
                   [Σ_member K − area_ratio · Σ_background K]_+, i.e. the
                   inner selection minus the expected contaminants, estimated
                   from *keep_background* scaled by area_ratio = A_member /
                   A_background.  keep_background must use the same non-
                   spatial (PM, quality) selection as keep_member.
      'crossfit' : member / background densities are weighted by
                   member_weights r_j and background_weights (default 1 − r_j)
                   over the stars in keep_member / keep_background, where r_j
                   are CMD-free (spatial + kinematic) membership
                   probabilities.  Stars are split into *folds* (int array,
                   −1 = never used for training); a star in fold f is scored
                   using training stars from the other folds only.

    Returns
    -------
    prior_log_probs : (N,)  log P(member)
    """
    rng = np.random.default_rng(0)

    valid = np.isfinite(gmags[:, 0]) & np.isfinite(rpmags[:, 0]) & np.isfinite(bpmags[:, 0])
    if gmag_limit > -1000:
        bright_cut = gmags[:, 0] >= gmag_limit
    else:
        bright_cut = np.ones(len(gmags), dtype=bool)

    m_mask = keep_member     & valid & bright_cut
    b_mask = keep_background & valid & bright_cut
    q_idx  = np.where(valid)[0]
    prior_log_probs = np.full(len(gmags), np.log(0.5))

    if m_mask.sum() < 3:
        return prior_log_probs

    def _subsample(mask, n):
        idx = np.where(mask)[0]
        if len(idx) > n:
            idx = np.sort(rng.choice(idx, n, replace=False))
        return idx

    mags = (gmags, bpmags, rpmags)
    kw = dict(min_bw_g=min_bw_g, min_bw_bp=min_bw_c, min_bw_rp=min_bw_c)

    if member_mode == 'crossfit':
        if member_weights is None or folds is None:
            raise ValueError("member_mode='crossfit' needs member_weights and folds")
        r = np.clip(np.asarray(member_weights, dtype=float), 0.0, 1.0)
        wb_all = (1.0 - r) if background_weights is None else np.asarray(background_weights, float)
        folds = np.asarray(folds)
        member_ld = np.full(len(q_idx), -np.inf)
        bg_ld     = np.full(len(q_idx), -np.inf)
        fold_ids = np.unique(folds[folds >= 0])
        q_fold = folds[q_idx]
        for f in fold_ids:
            # stars outside all folds (-1) are scored with the first fold's complement
            qsel = (q_fold == f) | ((q_fold < 0) & (f == fold_ids[0]))
            if not qsel.any():
                continue
            m_idx = _subsample(m_mask & (folds != f) & (folds >= 0) & (r > 0), max_train)
            b_idx = _subsample(b_mask & (folds != f) & (folds >= 0) & (wb_all > 0), max_train)
            qi = q_idx[qsel]
            lm = _kde_logpdf_3d(*_q(mags, qi), *_t(mags, m_idx), train_w=r[m_idx], **kw)
            lb = _kde_logpdf_3d(*_q(mags, qi), *_t(mags, b_idx), train_w=wb_all[b_idx], **kw)
            member_ld[qsel], bg_ld[qsel] = lm, lb
        prior_log_probs[q_idx] = _ratio_to_prior(member_ld, bg_ld)
        return prior_log_probs

    m_idx = _subsample(m_mask, max_train)
    b_idx = _subsample(b_mask, max_train) if b_mask.sum() >= 3 else None
    # Subsampling rescales the kernel sums; carry the factor so that the
    # background subtraction below compares like with like.
    m_scale = m_mask.sum() / len(m_idx)
    lm_sum = _weighted_log_sum(q_idx, m_idx, np.ones(len(m_idx)), mags, kw) + np.log(m_scale)

    if b_idx is None:
        member_ld = lm_sum - np.log(m_mask.sum())
        bg_ld     = np.zeros(len(q_idx))
    else:
        b_scale = b_mask.sum() / len(b_idx)
        lb_sum = _weighted_log_sum(q_idx, b_idx, np.ones(len(b_idx)), mags, kw) + np.log(b_scale)
        bg_ld  = lb_sum - np.log(b_mask.sum())
        if member_mode == 'bgsub':
            if area_ratio is None:
                raise ValueError("member_mode='bgsub' needs area_ratio")
            n_cont = area_ratio * b_mask.sum()
            ls_b   = np.log(area_ratio) + lb_sum            # expected contaminant kernel sum
            sub    = _logsubexp(lm_sum, ls_b)               # [Σ_member K − s Σ_bg K]_+
            # Normalise by the integral of the positive part, not by the net
            # count N_sel − n_cont: noise in the subtraction is always positive
            # somewhere, and dividing it by a small net count inflates it.
            # Importance-sampled at the selected stars (leave-one-out sums):
            # ∫[f]_+ ≈ Σ_j clip(1 − s D_b(x_j) / D_m(x_j), 0, 1).
            pos_in_q = np.searchsorted(q_idx, np.where(m_mask)[0])
            frac = 1.0 - np.exp(np.clip(ls_b[pos_in_q] - lm_sum[pos_in_q], -50, 50))
            n_eff = max(float(np.sum(np.clip(frac, 0.0, 1.0))), 1.0)
            if verbose:
                print(f'    bgsub: {m_mask.sum():,} selected, {n_cont:.1f} expected '
                      f'contaminants; net CMD-weighted members {n_eff:.1f}')
            # Floor at 1% of the raw (unsubtracted) member density so the log
            # stays finite; such stars end at the 0.01 prior clip anyway.
            floor_ld  = lm_sum - np.log(m_mask.sum()) + np.log(0.01)
            member_ld = np.maximum(sub - np.log(n_eff), floor_ld)
        else:
            member_ld = lm_sum - np.log(m_mask.sum())

    prior_log_probs[q_idx] = _ratio_to_prior(member_ld, bg_ld)
    return prior_log_probs


def _q(mags, idx):
    """Query-side (values, errors) tuple for _kde_logpdf_3d."""
    g, bp, rp = mags
    e = lambda a: np.clip(a[idx, 1], 0.001, np.inf)
    return g[idx, 0], bp[idx, 0], rp[idx, 0], e(g), e(bp), e(rp)


def _t(mags, idx):
    """Training-side (values, errors) tuple for _kde_logpdf_3d."""
    return _q(mags, idx)


def compute_qso_photometric_prior(gmags, rpmags, bpmags,
                                   qso_gmags, qso_rpmags, qso_bpmags,
                                   qso_gmag_errs=None, qso_bpmag_errs=None,
                                   qso_rpmag_errs=None,
                                   min_bw_g=0.15, min_bw_c=0.05):
    """
    Log P(photometry | QSO) for all N sources using a 3-D KDE in (G, BP, RP)
    space built from the cleaned QSO training sample.  Returns a flat 0.0
    (uninformative) if fewer than 10 finite QSO training points are available.

    Parameters
    ----------
    gmags, rpmags, bpmags : (N, 2) arrays [value, error] for all sources
    qso_gmags, qso_rpmags, qso_bpmags : (M,) arrays of QSO training magnitudes
    qso_gmag_errs, qso_bpmag_errs, qso_rpmag_errs : (M,) arrays of QSO training
        magnitude errors.  If None or all-NaN, falls back to 0.02 mag (dominated
        by min_bw floor, but real errors are preferred for faint sources).

    Returns
    -------
    log_qso_photo : (N,)
    """
    finite_qso = (np.isfinite(qso_gmags) & np.isfinite(qso_rpmags)
                  & np.isfinite(qso_bpmags))
    if finite_qso.sum() < 10:
        return np.zeros(len(gmags))

    t_g   = qso_gmags[finite_qso]
    t_rp  = qso_rpmags[finite_qso]
    t_bp  = qso_bpmags[finite_qso]

    def _train_errs(errs_arr, fallback=0.02):
        if errs_arr is None:
            return np.full(finite_qso.sum(), fallback)
        e = errs_arr[finite_qso]
        bad = ~np.isfinite(e) | (e <= 0)
        e = np.where(bad, fallback, e)
        return e

    t_ge  = _train_errs(qso_gmag_errs)
    t_bpe = _train_errs(qso_bpmag_errs)
    t_rpe = _train_errs(qso_rpmag_errs)

    valid = (np.isfinite(gmags[:, 0]) & np.isfinite(rpmags[:, 0])
             & np.isfinite(bpmags[:, 0]))
    log_qso_photo = np.zeros(len(gmags))

    kw = dict(min_bw_g=min_bw_g, min_bw_bp=min_bw_c, min_bw_rp=min_bw_c)
    q_g   = gmags[valid, 0];  q_ge  = np.clip(gmags[valid, 1],  0.001, np.inf)
    q_rp  = rpmags[valid, 0]; q_rpe = np.clip(rpmags[valid, 1], 0.001, np.inf)
    q_bp  = bpmags[valid, 0]; q_bpe = np.clip(bpmags[valid, 1], 0.001, np.inf)

    log_qso_photo[valid] = _kde_logpdf_3d(
        q_g, q_bp, q_rp, q_ge, q_bpe, q_rpe,
        t_g, t_bp, t_rp, t_ge, t_bpe, t_rpe, **kw)
    return log_qso_photo


def cmd_free_responsibilities(pos, y, S, gmags, eligible, spatial, profile,
                              mu_dwarf, dwarf_int_sig, bg_model, survey_area,
                              n_iter=50, f_init=0.05):
    """
    P(dwarf | position, PM, parallax) for each star, with NO photometric term.

    Used as training weights for the cross-fitted CMD prior, so that no star's
    CMD score depends on its own colour or on the CMD of stars chosen by a
    CMD-based selection.  A two-component mixture (dwarf spatial profile ×
    dwarf kinematics vs uniform × MW background) with fixed shape parameters;
    only the field fraction f is fitted, by EM.

    pos           : (N,2) sky offsets (deg)
    y, S          : (N,3), (N,3,3) observations and Gaia covariances
    eligible      : (N,) bool — stars entering the mixture
    spatial       : dict with delta_ra/delta_dec (arcmin), pa_deg, ellipticity, a (arcmin)
    mu_dwarf      : (3,)
    dwarf_int_sig : (3,) intrinsic dispersion + prior uncertainty on the mean (added in quadrature)
    Returns r (N,), zero for ineligible stars.
    """
    from utils import compute_elliptical_r
    from config import GAIA_MEAN_INFLATE, PM_SYS_ERR, PARALLAX_SYS_ERR
    idx = np.where(eligible)[0]
    r_out = np.zeros(len(pos))
    if len(idx) == 0:
        return r_out
    sys_cov = np.diag(np.array([PM_SYS_ERR, PM_SYS_ERR, PARALLAX_SYS_ERR])**2)
    S_tot = GAIA_MEAN_INFLATE**2 * S[idx] + sys_cov[None]
    a_deg = spatial['a'] / 60.0
    q = 1.0 - spatial['ellipticity']
    r_deg = compute_elliptical_r(pos[idx], spatial['delta_ra'], spatial['delta_dec'],
                                 spatial['pa_deg'], spatial['ellipticity'], scale_deg=1.0)
    if profile == 'sersic':
        log_sp = -np.log(2 * np.pi) - 2 * np.log(a_deg) - np.log(q) - r_deg / a_deg
    else:
        log_sp = -np.log(np.pi * a_deg**2 * q) - 2 * np.log1p(r_deg**2 / a_deg**2)
    C_d = S_tot + np.diag(np.asarray(dwarf_int_sig)**2)[None]
    delta = y[idx] - np.asarray(mu_dwarf)[None]
    maha = np.einsum('ni,nij,nj->n', delta, np.linalg.inv(C_d), delta)
    ll_d = -0.5 * (3 * np.log(2 * np.pi) + np.linalg.slogdet(C_d)[1] + maha) + log_sp
    from data import bg_logpdf_numpy
    ll_b = bg_logpdf_numpy(bg_model, y[idx], gmags[idx], S_total=S_tot) - np.log(survey_area)
    f = f_init
    for _ in range(n_iter):
        a1 = np.log(f) + ll_d
        a0 = np.log1p(-f) + ll_b
        r = np.exp(a1 - np.logaddexp(a1, a0))
        f_new = float(np.clip(r.mean(), 1e-5, 1 - 1e-5))
        if abs(f_new - f) < 1e-7:
            f = f_new
            break
        f = f_new
    r_out[idx] = r
    return r_out
