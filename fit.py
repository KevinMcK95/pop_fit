#!/usr/bin/env python
"""
fit.py – Gaussian Mixture Model membership fitting for a Gaia field.

Usage
-----
    conda run -n pymc_new python fit.py Fornax_dSph
    conda run -n pymc_new python fit.py NGC_55 --draws 3000 --chains 4
    conda run -n pymc_new python fit.py Fornax_dSph --spatial-draws 500 --spatial-tune 200

The script writes all output (trace + PNG plots) to:
    ./gal_fitting_results/<field>/
"""

# XLA/JAX environment flags must be set before any JAX import.
# chain_method="vectorized" uses vmap (not pmap) so only 1 virtual device is needed.
# XLA CPU threading is controlled by OMP_NUM_THREADS in the caller's environment
# (set to ~4-8 on many-core servers to avoid thread-spawn overhead).
import os
_n_devices = os.environ.get("POP_FIT_N_DEVICES", "4")
# Single-threaded Eigen contractions inside XLA: the per-evaluation arrays are small
# (measured 0.18 ms vs 0.24 ms per logp+grad for Boötes I).  NOTE this does NOT cap
# CPU use — XLA's intra-op pool is sized to the process's CPU affinity mask (all 152
# cores here) and stays busy.  To limit a run, pin it: `taskset -c 64-71 python fit.py
# ...` (synthetic/run_grid.py does this per slot).  POP_FIT_XLA_MULTITHREAD=1 restores
# XLA's default flag.
_xla_mt = "" if os.environ.get("POP_FIT_XLA_MULTITHREAD") == "1" else " --xla_cpu_multi_thread_eigen=false"
os.environ.setdefault(
    "XLA_FLAGS",
    f"--xla_force_host_platform_device_count={_n_devices}{_xla_mt}",
)

# Ctrl+C fix: numpyro sampling runs an entire jax.lax.scan in C++ without returning
# to Python, so a Python signal handler is never invoked during sampling. A daemon
# watchdog thread runs in Python and sends SIGKILL (uncatchable) when interrupted.
import signal, threading
_interrupt_event = threading.Event()

def _sigint_handler(sig, frame):
    if _interrupt_event.is_set():
        return  # already handling
    _interrupt_event.set()
    print('\nInterrupted — force-killing process...', flush=True)
    def _kill():
        import time; time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGKILL)
    threading.Thread(target=_kill, daemon=True).start()

signal.signal(signal.SIGINT, _sigint_handler)

import argparse
import csv
import json
import sys
import numpy as np
import xarray as xr
from datetime import datetime, timezone

# ── local modules ──────────────────────────────────────────────────────────
from config import (N_CLUSTERS, GAIA_BG_SPATIAL_THRESHOLD, GAIA_BG_MIN_STARS, MILLIQUAS_PATH,
                    GAIA_BG_MIN_THRESHOLD, DEFAULT_BG_MODEL, DEFAULT_BG_MAG_BINS)
from data import (load_lvd_catalog, load_gaia_data, get_radec_center,
                  load_field_priors, compute_kinematics,
                  apply_field_spatial_cutoff, compute_background_stats,
                  fit_background_gmm, galactic_pm_rotation_matrices,
                  resolve_field_name,
                  query_gaia_qso_candidates, crossmatch_milliquas,
                  measure_pm_systematic, build_qso_obs_arrays,
                  compute_qso_surface_density,
                  load_bp3m_data, load_bp3m_latent_data,
                  fit_background_model, bg_model_from_legacy, bg_flat_for_plot)
from photometry import (med_mags, compute_photometric_prior,
                        compute_photometric_prior_kde,
                        build_log_prior_weights,
                        compute_qso_photometric_prior,
                        cmd_free_responsibilities)
from utils import compute_elliptical_r
from models import (build_spatial_model, run_spatial_model,
                    extract_spatial_posterior,
                    build_gmm_model, run_gmm_model, extract_gmm_posterior)
from membership import compute_membership_probs
from plots import (plot_initial_selection, plot_density_profile,
                   plot_pre_gmm, plot_all_diagnostics, plot_final_membership,
                   plot_cmd_prior_diagnostics, plot_background_gmm,
                   plot_spatial_diagnostics, plot_qso_cleaning,
                   plot_qso_membership_diagnostics,
                   plot_qso_cmd_prior_diagnostics)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('field', help='Field name (e.g. Fornax_dSph, NGC_55)')

    g = p.add_argument_group('MCMC — full GMM')
    g.add_argument('--draws',  type=int, default=2000, help='Posterior draws (default 2000)')
    g.add_argument('--tune',   type=int, default=2000, help='Tuning steps   (default 2000)')
    g.add_argument('--chains', type=int, default=4,    help='MCMC chains    (default 4)')
    g.add_argument('--sampler', default='numpyro', choices=['numpyro', 'nutpie'],
                   help='NUTS backend: numpyro (JAX, default) or nutpie (Rust/PyTensor, '
                        'better CPU parallelism on many-core servers). (default numpyro)')
    _default_threads = min(8, os.cpu_count() or 8)
    g.add_argument('--nutpie-backend', choices=['jax', 'numba'], default='jax',
                   help='Compile backend for --sampler nutpie (default jax: ~30x faster '
                        'logp+gradient than numba for this model; each chain runs on one core)')
    g.add_argument('--sampler-threads', type=int, default=_default_threads,
                   help=f'Threads per chain for nutpie (default min(8, cpu_count) = '
                        f'{_default_threads} on this machine; with --chains 4 this uses '
                        f'{4 * _default_threads} cores total). No effect with numpyro.')

    s = p.add_argument_group('MCMC — spatial model')
    s.add_argument('--spatial-draws', type=int, default=1000,
                   help='Spatial model posterior draws (default 1000)')
    s.add_argument('--spatial-tune',  type=int, default=100,
                   help='Spatial model tuning steps   (default 100)')

    p.add_argument('--seed',       type=int, default=42)
    p.add_argument('--n-member-samples', type=int, default=1000,
                   help='Posterior draws used to compute membership probs (default 1000)')
    p.add_argument('--membership-threshold', type=float, default=0.95,
                   help='P(dwarf) cut for "member" label in final plots (default 0.95)')
    p.add_argument('--n-stars-max', type=int, default=100000,
                   help='Max stars passed to the GMM (default 100000)')
    p.add_argument('--stop-after', type=int, default=9, metavar='N',
                   help='Stop pipeline after step N (1–9, default 9)')
    p.add_argument('--from-trace', action='store_true',
                   help='Load an existing trace and re-run steps 8–9 (diagnostic plots '
                        'and membership) without re-running MCMC. Steps 1–4 are re-run '
                        'quickly to reconstruct kinematic arrays; all model arrays are '
                        'loaded from constant_data in the saved trace file.')
    p.add_argument('--binned-prior', action='store_true',
                   help='Use binned colour profiles instead of 2-D error-weighted KDE')
    p.add_argument('--spatial-profile', choices=['plummer', 'sersic'],
                   default='sersic',
                   help='Spatial density profile for the dwarf component (default: sersic)')
    p.add_argument('--bg-components', type=int, default=5,
                   help='Mixture components for the pre-fit MW background (per G bin; default: 5)')
    p.add_argument('--bg-model', choices=['gmm', 'xd'], default=DEFAULT_BG_MODEL,
                   help='MW background kinematic model. gmm: sklearn GMM of the observed '
                        'distribution, fixed covariances (original). xd: extreme-deconvolution '
                        'GMM of the intrinsic distribution, convolved per star with the same '
                        'k(G)^2 S_i + S_floor as the dwarf, so the error model cannot widen '
                        f'the dwarf alone. (default: {DEFAULT_BG_MODEL})')
    p.add_argument('--bg-mag-bins', type=int, default=DEFAULT_BG_MAG_BINS, metavar='B',
                   help='Fit the MW background separately in B G-quantile bins '
                        f'(default: {DEFAULT_BG_MAG_BINS} = one mixture for all magnitudes)')
    p.add_argument('--cmd-member', choices=['selected', 'bgsub', 'crossfit', 'template'],
                   default='bgsub',
                   help='Member CMD density for the photometric prior (KDE only). '
                        'selected: KDE of the spatially+PM-selected stars (original). '
                        'bgsub: that KDE minus the area-scaled KDE of outer stars passing '
                        'the same PM cut (implies --cmd-background pm-matched). '
                        'crossfit: KDEs weighted by CMD-free spatial+kinematic membership '
                        'probabilities, each star scored only from other folds.')
    p.add_argument('--template-csv', default=None, metavar='PATH',
                   help='Empirical CMD template (templates.build_gc_template) for --cmd-member '
                        'template: shifted by the LVD distance, IRSA E(B-V) and weighted around the '
                        'LVD [Fe/H]. Joint likelihood only.')
    p.add_argument('--template-sig-feh', type=float, default=0.3,
                   help='Width of the [Fe/H] weighting of template stars (default 0.3 dex)')
    p.add_argument('--cmd-background', choices=['all', 'pm-matched'], default='all',
                   help='Background CMD training set: all outer stars (original), or only '
                        'outer stars passing the same PM cut as the member training set, '
                        'which is the population the prior actually has to separate from.')
    p.add_argument('--cmd-folds', type=int, default=5,
                   help='Number of folds for --cmd-member crossfit (default: 5)')
    p.add_argument('--kin-veto-sigma', type=float, default=5.0,
                   help='Stars with inflated PM+parallax Mahalanobis distance >= this from '
                        'the catalogue mean get zero prior dwarf weight (default: 5)')
    p.add_argument('--no-quality-cuts', action='store_true',
                   help='Skip the C*/astrometric-excess-noise/ipd_frac_multi_peak/galaxy-'
                        'probability cuts (RUWE < 1.4 is always applied)')
    p.add_argument('--likelihood', choices=['conditional', 'joint'], default='joint',
                   help='conditional: original GMM, per-star likelihood divided by its CMD '
                        'marginal, fitted inside 7 r_h (mixture fractions weakly identified). '
                        'joint: extended likelihood over the whole Gaia cone (annulus included) '
                        'with normalised sky, kinematic, CMD and catalogue-flag densities per '
                        'class and expected counts N_dwarf / N_mw / N_qso (see joint.py). '
                        'Joint mode needs --qso-correction for the QSO class; use --bg-model xd.')
    p.add_argument('--bg-joint-cmd', action=argparse.BooleanOptionalAction, default=True,
                   help='(default on; --no-bg-joint-cmd for p(PM|G) x p(CMD)) Joint likelihood: model the MW as ONE 6-D XD mixture in (pmra, pmdec, '
                        'parallax, G, BP, RP) fitted to the annulus, instead of p(PM|G) x p(CMD). '
                        'Needed when distant halo stars (a tight reflex-motion clump with a '
                        'dwarf-like CMD) would otherwise be absorbed by the dwarf.')
    p.add_argument('--flag-model', choices=['cmd', 'rate'], default='cmd',
                   help='Joint likelihood catalogue-flag model.  cmd (default): high-purity QSO '
                        'flag = MILLIQUAS ∪ Gaia-CRF3; dwarf and MW flag probabilities measured as '
                        'functions of CMD position (background-subtracted member / annulus kernel '
                        'counts); QSO flag rates free.  rate: the earlier per-class constant rates '
                        '(dwarf Gaia-only rate free, MW fixed), MILLIQUAS only.')
    p.add_argument('--bg-joint-components', type=int, nargs='+', default=[5, 10, 15, 20],
                   help='Components of the 6-D MW mixture; several values = choose by held-out '
                        'log-likelihood on a 20%% split of the annulus (default 5 10 15 20)')
    p.add_argument('--fix-spatial', choices=['free', 'prior', 'spatial-fit'], default='free',
                   help='Density profile in the GMM. free: centre, scale, ellipticity and PA '
                        'are fitted jointly with the astrometry (original). prior: fixed '
                        'exactly at the LVD catalogue values (step-5 spatial MCMC skipped). '
                        'spatial-fit: fixed at the step-5 spatial-model posterior medians '
                        '(iterated with --n-init-density-fit), never refitted with the '
                        'astrometry.')
    p.add_argument('--cmd-off', action='store_true',
                   help='Null test: flat photometric prior (P = 0.5 for every star; the '
                        'kinematic veto still applies). Compare with a default run to see '
                        'what the CMD term contributes.')
    p.add_argument('--inject-null', type=int, default=0, metavar='N',
                   help='Null test: move N random stars from the background region '
                        '(r_ell >= 7) to positions drawn from the catalogue dwarf profile '
                        '(r_ell <= 3), keeping their PMs and photometry. They are non-members '
                        'by construction; step 9 reports how many end up with P > 0.5 / 0.95 '
                        '(injection_null_test.csv). Use a separate output copy of the field.')
    p.add_argument('--gp-systematics', action='store_true',
                   help='Joint likelihood: model the spatially correlated Gaia DR3 PM/parallax '
                        'systematics as a GP with the Vasiliev & Baumgardt 2021 kernels, '
                        'conditioned on the QSOs (replaces the constant delta_pm_sys).')
    p.add_argument('--gp-rings', type=int, default=3,
                   help='Rings of GP inducing points around the centre (default 3: 37 points)')
    p.add_argument('--no-parallax-zp', action='store_true',
                   help='Do not subtract the Lindegren+2021b parallax zero point (default: '
                        'subtracted for field stars and QSOs when the columns are available)')
    p.add_argument('--no-qso-aberration', action='store_true',
                   help='Treat QSOs as having zero apparent PM.  Default: their expected PM is '
                        'the secular-aberration drift (5.05 uas/yr toward the Galactic centre, '
                        'Klioner+2021), as in bp3m, so delta_pm_sys is the Gaia systematic only '
                        'and mu_dwarf is in the Gaia frame with the drift included.')
    p.add_argument('--qso-gmax', type=float, default=21.0, metavar='G',
                   help='Faint limit of the QSO training sample (default: 21.0; the original '
                        'query stopped at 20.5, leaving k(G) unconstrained where many '
                        'candidate members are)')
    p.add_argument('--search-radius', type=float, default=None, metavar='DEG',
                   help='Gaia cone-search radius in degrees (default: auto, 8×rhalf clamped to 0.5–2 deg)')
    p.add_argument('--gaia-csv', default=None, metavar='PATH',
                   help='Use this catalogue (Gaia-cache column layout) instead of downloading; '
                        'RUWE and quality cuts are still applied. For synthetic tests.')
    p.add_argument('--priors-json', default=None, metavar='PATH',
                   help='Field parameters in LVD column names (ra, dec, rhalf, ellipticity, '
                        'position_angle, distance, pmra, pmdec, vlos_sigma, with _em/_ep errors) '
                        'for a field not in the LVD, e.g. a synthetic test field.')
    p.add_argument('--gaia-tap', choices=['heidelberg', 'esa'], default='heidelberg',
                   help='Gaia TAP mirror for downloads (default: heidelberg — same gaiadr3 '
                        'schema as ESA, faster and not affected by ESA archive outages)')
    p.add_argument('--redownload', action='store_true',
                   help='Force re-download of Gaia data even if a cache exists')
    p.add_argument('--n-init-density-fit', type=int, default=1, metavar='N',
                   help='Iterations of initial spatial density-profile fitting (default: 1). '
                        'For N>1 each iteration updates background GMM and re-centers '
                        'the spatial prior on the previous posterior median.')
    p.add_argument('--galactic-coords', action='store_true',
                   help='Fit in Galactic PM coordinates (pm_l_cosb, pm_b, parallax) '
                        'instead of ICRS (pmra*, pmdec, parallax). '
                        'Rotation is per-star and exact; Mahalanobis distances are preserved.')
    p.add_argument('--qso-correction', action='store_true',
                   help='Measure and subtract a field-level PM zero-point using '
                        'Gaia DR3 QSO candidates (in_qso_candidates flag) within '
                        '--qso-radius degrees of the field centre. Off by default.')
    p.add_argument('--qso-radius', type=float, default=5.0, metavar='DEG',
                   help='Search radius in degrees for the QSO candidate query (default: 5.0)')
    p.add_argument('--bp3m-dir', type=str, default=None, metavar='PATH',
                   help='Path to BP3M output directory containing stellar_astrometry.csv. '
                        'Enables HST PM incorporation: Group A stars (G < 20.7 in both '
                        'Gaia and BP3M) have their PMs replaced at step 7; Group B '
                        'stars (G > 20.7, BP3M-only) are added as a separate population '
                        'with a frozen spatial prior from step 5.')
    p.add_argument('--bp3m-latent', action='store_true',
                   help='Enable z-latent image-transformation model for BP3M stars (v2). '
                        'Requires K_matrices.npz and *_cond columns in stellar_astrometry.csv '
                        '(produced by current run_bp3m.py). Adds z~Normal(0,I) latent '
                        'variables for image alignment modes; uses conditional covariances '
                        'C_vT instead of marginal C_obs. Falls back to v1 if K_matrices.npz '
                        'is absent. Only meaningful with --bp3m-dir.')
    p.add_argument('--bp3m-latent-sigma-eff', type=float, default=0.015, metavar='MAS_YR',
                   help='Minimum per-mode RMS PM sensitivity threshold for z-latent mode '
                        'selection (mas/yr, default 0.015). Lower values keep more modes.')
    p.add_argument('--bp3m-a-chi2-threshold', type=float, default=16.0, metavar='CHI2',
                   help='Chi-squared threshold for Group A BP3M–Gaia PM consistency filter '
                        '(default 16). Stars where chi2 = (y_bp3m - y_gaia)^T C_gaia^{-1} '
                        '(y_bp3m - y_gaia) exceeds this value revert to Gaia-only '
                        'observations. Uses only Gaia-valid dimensions; stars with no '
                        'Gaia PM are never filtered. Set to inf to disable.')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _background_mask(r_ell, has_pms, good_mags,
                      threshold=None, min_stars=None):
    """
    Build a pure-spatial background mask (r_ell >= threshold).
    Progressively lowers the threshold if too few stars are found.
    Returns (mask, threshold_used).
    """
    if threshold is None:
        threshold = GAIA_BG_SPATIAL_THRESHOLD
    if min_stars is None:
        min_stars = GAIA_BG_MIN_STARS

    base = has_pms & good_mags & np.isfinite(r_ell)
    bad_rhalf = not base.any() or not np.any(np.isfinite(r_ell))
    if bad_rhalf:
        return has_pms & good_mags, None

    used = threshold
    mask = (r_ell >= used) & base
    for fallback in np.arange(GAIA_BG_SPATIAL_THRESHOLD, GAIA_BG_MIN_THRESHOLD - 1e-10,
                              -0.5).astype(float):
        if mask.sum() >= min_stars:
            break
        if fallback < used:
            used = fallback
            mask = (r_ell >= used) & base
            print(f'  WARNING: fewer than {min_stars} background stars at '
                  f'r_ell≥{threshold:.0f}; using r_ell≥{used:.0f}')
    if mask.sum() < min_stars:
        print(f'  WARNING: only {mask.sum()} background stars available.')
    return mask, used


def make_result_path(field):
    path = os.path.join('gal_fitting_results', field)
    os.makedirs(path, exist_ok=True)
    return path


def _region_areas(cone_offset, cone_radius, spatial, scale_deg, inner=(), outer=(),
                  n_grid=1200):
    """
    Sky areas (deg²) of elliptical-radius regions *clipped to the Gaia cone*.

    The analytic ellipse area overestimates the fitted region whenever the
    ellipse pokes out of the cone (e.g. Boötes I: 7 r_h semi-major axis >
    cone radius), which dilutes the background density 1/A.  Computed on a
    grid in the current offset frame.

    cone_offset : (2,) position of the cone centre in the current offset frame (deg)
    spatial     : dict(delta_ra, delta_dec [arcmin], pa_deg, ellipticity)
    inner/outer : r_ell thresholds (units of scale_deg); returns
                  {('in', t): area(r_ell <= t), ('out', t): area(r_ell >= t)}
    """
    R = float(cone_radius)
    g = np.linspace(-R, R, n_grid)
    xx, yy = np.meshgrid(g + cone_offset[0], g + cone_offset[1])
    in_cone = ((xx - cone_offset[0])**2 + (yy - cone_offset[1])**2) <= R**2
    pts = np.column_stack([xx[in_cone], yy[in_cone]])
    r = compute_elliptical_r(pts, spatial['delta_ra'], spatial['delta_dec'],
                             spatial['pa_deg'], spatial['ellipticity'], scale_deg=scale_deg)
    cell = (g[1] - g[0])**2
    out = {}
    for t in inner:
        out[('in', t)] = float(np.sum(r <= t) * cell)
    for t in outer:
        out[('out', t)] = float(np.sum(r >= t) * cell)
    return out


def _footprint_area(dx, dy, stars_per_cell=5.0):
    """
    Area (deg²) covered by a set of positions, e.g. the BP3M/HST footprint.

    Occupancy grid with cells sized so that ~stars_per_cell stars fall in a
    cell at the mean density inside the convex hull (P(empty) ≈ e^-5 for a
    uniformly covered cell).  The bounding box used previously counts the
    gaps between and around irregular HST pointings as survey area, which
    lowers the background density and pushes Group B stars toward membership.
    """
    from scipy.spatial import ConvexHull
    pts = np.column_stack([dx, dy])
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 10:
        return float(np.ptp(pts[:, 0]) * np.ptp(pts[:, 1])) if len(pts) > 1 else 0.0
    hull_area = ConvexHull(pts).volume
    cell = np.sqrt(hull_area * stars_per_cell / len(pts))
    ix = np.floor((pts[:, 0] - pts[:, 0].min()) / cell).astype(int)
    iy = np.floor((pts[:, 1] - pts[:, 1].min()) / cell).astype(int)
    n_occ = len(set(zip(ix.tolist(), iy.tolist())))
    area = n_occ * cell**2
    print(f'  HST footprint: occupancy {area:.4f} deg² (hull {hull_area:.4f}, '
          f'bbox {np.ptp(pts[:, 0]) * np.ptp(pts[:, 1]):.4f})')
    return float(min(area, hull_area))


def _cmd_prior(args, kin, priors, member_sel, bg_spatial, area_ratio=None,
               spatial=None, bg_model=None, is_qso_main=None, seed=0):
    """
    Photometric membership prior for the current pipeline stage.

    member_sel / bg_spatial are the member-region and background-region
    training masks (spatial + PM + quality, as before).  --cmd-member and
    --cmd-background choose how they are used (see parse_args); the kinematic
    veto (--kin-veto-sigma) is applied last.  Returns
    (prior_log_probs, color_profiles, member_mask_used, background_mask_used, train)
    — the masks are for the diagnostic plots; *train* holds the exact KDE
    training configuration so other query sets (BP3M Group B) can be scored
    with the same densities.
    """
    pm_ok = kin['pm_and_para_dists'] <= 2
    mode  = 'bgsub' if args.cmd_member == 'template' else args.cmd_member   # steps 3-6 only
    if args.binned_prior:
        if mode != 'selected' or args.cmd_background != 'all':
            print('  WARNING: --binned-prior ignores --cmd-member / --cmd-background')
        lp, prof = compute_photometric_prior(
            kin['gmags'], kin['rpmags'], kin['bpmags'],
            member_sel, bg_spatial, priors['gmag_limit'])
        m_used, b_used = member_sel, bg_spatial
        train = dict(binned=True, member=member_sel, background=bg_spatial)
    else:
        prof = {}
        if mode == 'bgsub' and (area_ratio is None or not np.isfinite(area_ratio)):
            print('  WARNING: bgsub needs a finite area ratio (bad_rhalf?); using selected')
            mode = 'selected'
        pm_matched = (args.cmd_background == 'pm-matched') or mode == 'bgsub'
        if mode == 'crossfit':
            base = (kin['has_pms'] & kin['good_mags']
                    & (kin['pm_and_para_dists'] < args.kin_veto_sigma))
            if is_qso_main is not None:
                base &= ~is_qso_main
            _sig_pm = np.sqrt(priors['vlos_implied_pm_sig']**2
                              + (2 * np.nanmax(priors['mean_pm_err']))**2)
            r = cmd_free_responsibilities(
                kin['radec_offsets'], kin['pm_and_paras'], kin['pm_and_para_covs'],
                kin['gmags'][:, 0], base, spatial, args.spatial_profile,
                priors['pm_and_para_mean'],
                [_sig_pm, _sig_pm, priors['mean_parallax_err']],
                bg_model, kin['survey_area'])
            pool  = base & pm_ok if pm_matched else base
            folds = np.random.default_rng(seed).integers(0, args.cmd_folds, len(r))
            print(f'  crossfit CMD prior: pool {pool.sum():,} stars, '
                  f'Σ r (CMD-free members) = {r[pool].sum():.1f}, {args.cmd_folds} folds')
            lp = compute_photometric_prior_kde(
                kin['gmags'], kin['rpmags'], kin['bpmags'],
                pool, pool, priors['gmag_limit'],
                member_mode='crossfit', member_weights=r, folds=folds)
            m_used, b_used = pool & (r > 0.5), pool
            train = dict(binned=False, member_mode='crossfit', member=pool,
                         background=pool, member_weights=r, folds=folds)
        else:
            b_used = bg_spatial & pm_ok if pm_matched else bg_spatial
            lp = compute_photometric_prior_kde(
                kin['gmags'], kin['rpmags'], kin['bpmags'],
                member_sel, b_used, priors['gmag_limit'],
                member_mode=mode, area_ratio=area_ratio)
            m_used = member_sel
            train = dict(binned=False, member_mode=mode, member=member_sel,
                         background=b_used, area_ratio=area_ratio)
        print(f'  CMD prior: member={mode}, background='
              f'{"pm-matched" if pm_matched else "all"} '
              f'({m_used.sum():,} member / {b_used.sum():,} background training stars)')
    if getattr(args, 'cmd_off', False):
        print('  NULL TEST (--cmd-off): photometric prior set to 0.5 for every star')
        lp = np.full(len(lp), np.log(0.5))
    # Stars far from the expected PM+parallax are treated as certain non-members.
    lp[kin['pm_and_para_dists'] >= args.kin_veto_sigma] = -1e10
    return lp, prof, m_used, b_used, train


def _cmd_prior_extra(train, kin, priors, g_extra, bp_extra, rp_extra):
    """
    Score extra query stars (not in the Gaia PM catalogue, e.g. BP3M Group B)
    with the same CMD densities as *train*.  Extra rows are query-only.
    """
    n = len(g_extra)
    gcat  = np.vstack([kin['gmags'],  g_extra])
    bpcat = np.vstack([kin['bpmags'], bp_extra])
    rpcat = np.vstack([kin['rpmags'], rp_extra])
    ext   = lambda m: np.concatenate([m, np.zeros(n, dtype=bool)])
    if train['binned']:
        lp, _ = compute_photometric_prior(gcat, rpcat, bpcat, ext(train['member']),
                                          ext(train['background']), priors['gmag_limit'])
    elif train['member_mode'] == 'crossfit':
        lp = compute_photometric_prior_kde(
            gcat, rpcat, bpcat, ext(train['member']), ext(train['background']),
            priors['gmag_limit'], member_mode='crossfit',
            member_weights=np.concatenate([train['member_weights'], np.zeros(n)]),
            folds=np.concatenate([train['folds'], -np.ones(n, dtype=int)]),
            verbose=False)
    else:
        lp = compute_photometric_prior_kde(
            gcat, rpcat, bpcat, ext(train['member']), ext(train['background']),
            priors['gmag_limit'], member_mode=train['member_mode'],
            area_ratio=train.get('area_ratio'), verbose=False)
    return lp[len(kin['gmags']):]


def _inject_null_stars(gaia_df, radec_offsets, priors, n_inject, profile, seed):
    """
    Move *n_inject* background-region stars (r_ell >= GAIA_BG_SPATIAL_THRESHOLD,
    catalogue morphology) to positions drawn from the catalogue dwarf profile,
    truncated at r_ell <= 3.  Their PMs, parallaxes and photometry are those of
    real non-members, so every one of them should end up with low P(member).
    Returns (modified gaia_df copy, set of injected source_ids).
    """
    rng = np.random.default_rng(seed + 12345)
    rh  = priors['rhalf_mean'] / 60.0
    q   = 1.0 - priors['ellipticity_mean']
    r_ell0 = compute_elliptical_r(radec_offsets, 0.0, 0.0, priors['pa_mean'],
                                  priors['ellipticity_mean'], scale_deg=rh)
    pool = np.where((r_ell0 >= GAIA_BG_SPATIAL_THRESHOLD)
                    & np.isfinite(gaia_df['pmra'].to_numpy(dtype=float))
                    & np.isfinite(gaia_df['bp_rp'].to_numpy(dtype=float)))[0]
    n_inject = min(n_inject, len(pool))
    pick = rng.choice(pool, n_inject, replace=False)
    # Elliptical radius (units of r_h) from the projected profile, truncated at 3.
    rad = np.empty(0)
    while len(rad) < n_inject:
        if profile == 'sersic':
            x = rng.gamma(2.0, 1.0 / 1.678, 4 * n_inject)      # R e^{-R/h}, h = r_h/1.678
        else:
            u = rng.random(4 * n_inject); x = np.sqrt(u / (1.0 - u))  # Plummer, a = r_h
        rad = np.concatenate([rad, x[x <= 3.0]])
    rad = rad[:n_inject] * rh
    phi = rng.uniform(0, 2 * np.pi, n_inject)
    X, Y = rad * np.cos(phi), q * rad * np.sin(phi)            # major / minor axis
    th = (priors['pa_mean'] + 90.0) * np.pi / 180.0
    dx = -X * np.cos(th) + Y * np.sin(th)                      # inverse of utils rotation
    dy =  X * np.sin(th) + Y * np.cos(th)
    rc = priors['radec_center']
    df = gaia_df.copy()
    df.loc[df.index[pick], 'ra']  = rc[0] + dx / np.cos(np.deg2rad(rc[1]))
    df.loc[df.index[pick], 'dec'] = rc[1] + dy
    ids = set(df['source_id'].to_numpy(dtype=np.int64)[pick].tolist())
    print(f'  NULL TEST: moved {n_inject} background-region stars into the dwarf '
          f'(r_ell <= 3); they are non-members by construction')
    return df, ids


def _run_joint(args, kin, priors, sp, bg_model, clean_sample, clean_background, area_ratio,
               r_ell_updated, bg_thresh, cone_offset, cone_radius, is_milliquas_main,
               is_gaia_only_main, qso, gaia_ra_dec=None, source_ids=None):
    """
    Step 7 for --likelihood joint: build inputs, sample, compute memberships.

    qso: dict with y, S, gmags, bp, rp, gerr, bperr, rperr, log_prior_train,
    surf_dens, delta_init (or None when --qso-correction is off).
    Returns a dict of everything steps 8–9 need.
    """
    from joint import (build_joint_model, joint_membership, cmd_log_densities, flag_log_probs,
                       flag_dirichlet_alphas, flag_conditional_logp, zero_motion_chi2)
    from config import JOINT_LOGN_QSO_SIGMA, JOINT_LOGN_DWARF_SIGMA, JOINT_LOGN_MW_SIGMA
    if qso is None:
        raise SystemExit('--likelihood joint needs --qso-correction (the QSO class and its '
                         'training sample)')
    if not bg_model['convolve']:
        print('  WARNING: joint likelihood with --bg-model gmm — the MW class will not respond '
              'to k/k_1/floor; --bg-model xd is recommended')
    sample = kin['has_pms'] & np.all(np.isfinite(kin['pm_and_paras']), axis=1)
    idx = np.where(sample)[0]
    pos, y, S = kin['radec_offsets'][idx], kin['pm_and_paras'][idx], kin['pm_and_para_covs'][idx]
    G = kin['gmags'][idx, 0]
    print(f'  Joint sample: {len(idx):,} sources in the {cone_radius:.3f}-deg cone '
          f'(annulus included)')
    pm_ok = kin['pm_and_para_dists'] <= 2
    # The conditional pipeline removes every Gaia QSO candidate from both CMD training
    # sets.  In resolved nearby galaxies ~25-30% of members are in in_qso_candidates
    # (NGC 55/300), so that removal carves the members' own colour region out of the
    # member CMD density and hands those members to the QSO class.  The joint model has
    # a QSO class and the bgsub subtraction removes QSO contamination statistically, so
    # here only MILLIQUAS-confirmed QSOs are left out of the training sets.
    # Flags: 2 = high-purity QSO, 1 = Gaia-only candidate, 0 = neither.  With
    # --flag-model cmd the high-purity set is MILLIQUAS ∪ Gaia-CRF3 (agn_cross_id).
    hp_main = is_milliquas_main.copy()
    if args.flag_model == 'cmd':
        from data import crf3_flags
        if source_ids is None:
            raise SystemExit('--flag-model cmd needs the source ids')
        hp_main = hp_main | crf3_flags(source_ids, *priors['radec_center'],
                                       cone_radius + float(np.hypot(*cone_offset)),
                                       tap_server=args.gaia_tap)
    go_main = is_gaia_only_main & ~hp_main
    base = kin['has_pms'] & kin['good_mags']
    member_train = clean_sample | (go_main & base & (r_ell_updated <= 2) & pm_ok)
    bg_train = (clean_background | (go_main & base & (r_ell_updated >= bg_thresh))) & ~hp_main
    if args.flag_model == 'cmd':
        member_train &= ~hp_main
    print(f'  Joint CMD training: +{(member_train & ~clean_sample).sum()} Gaia-only QSO candidates '
          f'restored to the member set, +{(bg_train & ~clean_background).sum()} to the annulus set')
    dwarf_override = None
    if args.cmd_member == 'template':
        if args.template_csv is None:
            raise SystemExit('--cmd-member template needs --template-csv')
        from templates import target_template_density
        dwarf_override = target_template_density(
            kin, priors, args.template_csv, sig_feh=args.template_sig_feh,
            ebv_cache=os.path.join(os.path.dirname(os.path.abspath(args.template_csv)),
                                   'ebv_cache.json'))
    log_cmd = cmd_log_densities(kin['gmags'], kin['bpmags'], kin['rpmags'],
                                member_train, bg_train, pm_ok, area_ratio,
                                qso['gmags'], qso['bp'], qso['rp'],
                                qso['gerr'], qso['bperr'], qso['rperr'],
                                dwarf_override=dwarf_override)[idx]
    A_cone = np.pi * cone_radius**2
    n_q_exp = qso['surf_dens'] * A_cone
    log_flag, flag_idx, flag_rates = flag_log_probs(hp_main[idx], go_main[idx], n_q_exp, len(idx))
    flag_alpha = flag_dirichlet_alphas(flag_rates)
    log_flag_cond = None
    if args.flag_model == 'cmd':
        flag_full = np.where(hp_main, 2, np.where(go_main, 1, 0))
        # MW training: Gaia-only candidates consistent with zero motion are likely
        # extragalactic and are left out of the MW flag rate (p > 1% for χ²₃)
        chi2_0 = np.zeros(len(flag_full))
        _fin = np.all(np.isfinite(kin['pm_and_paras']), axis=1) & \
            np.all(np.isfinite(kin['pm_and_para_covs']), axis=(1, 2))
        chi2_0[_fin] = zero_motion_chi2(kin['pm_and_paras'][_fin], kin['pm_and_para_covs'][_fin])
        w_go = (chi2_0 > 11.34).astype(float)
        log_flag_cond, _fr = flag_conditional_logp(kin['gmags'], kin['bpmags'], kin['rpmags'],
                                                   flag_full, member_train, bg_train, pm_ok,
                                                   area_ratio, w_go)
        log_flag_cond = log_flag_cond[idx]
    # Count priors: MW from the annulus surface density, dwarf from the excess.
    _ar = _region_areas(cone_offset, cone_radius, _spatial_dict_from_sp(sp),
                        priors['rhalf_mean'] / 60.0, inner=(7.0,), outer=(bg_thresh,))
    in_ann = sample & (r_ell_updated >= bg_thresh)
    dens_bg = in_ann.sum() / _ar[('out', bg_thresh)]
    n_in7 = (sample & (r_ell_updated <= 7.0)).sum()
    n_bg_in7 = dens_bg * _ar[('in', 7.0)]
    excess = n_in7 - n_bg_in7
    # Uncertainty of the excess: Poisson on both regions plus a 10% systematic on the
    # expected background (Gaia's faint-end completeness varies at that level across a
    # degree with the scanning law).  For UFDs the excess is not significant; then the
    # dwarf-count prior falls back to a very broad one.
    sig_excess = np.sqrt(n_in7 + (n_bg_in7**2 / max(in_ann.sum(), 1)) + (0.1 * n_bg_in7)**2)
    if excess > 3 * sig_excess:
        n_d_exp, sig_ln_d = excess, max(JOINT_LOGN_DWARF_SIGMA, sig_excess / excess)
    else:
        n_d_exp, sig_ln_d = max(excess, 20.0), 2.0
        print(f'  Excess over the annulus density not significant ({excess:.0f} ± {sig_excess:.0f}); '
              f'broad N_dwarf prior ln N ~ N(ln {n_d_exp:.0f}, 2)')
    n_mw_exp = max(len(idx) - max(excess, 0) - n_q_exp, 10.0)
    logN_prior = {'dwarf': (np.log(n_d_exp), sig_ln_d),
                  'mw': (np.log(n_mw_exp), JOINT_LOGN_MW_SIGMA),
                  'qso': (np.log(max(n_q_exp, 1.0)), JOINT_LOGN_QSO_SIGMA)}
    print(f'  Count priors (expected): N_dwarf ≈ {n_d_exp:.0f} (excess over annulus density '
          f'{dens_bg:.0f}/deg²), N_mw ≈ {n_mw_exp:.0f}, N_qso ≈ {n_q_exp:.0f}')
    mw_joint = None
    if args.bg_joint_cmd:
        from data import fit_background_joint
        from joint import mw_joint_per_star
        bgj = fit_background_joint(kin['pm_and_paras'], kin['pm_and_para_covs'], kin['gmags'],
                                   kin['bpmags'], kin['rpmags'], bg_train,
                                   n_components=args.bg_joint_components)
        mw_joint = mw_joint_per_star(bgj, kin['gmags'][idx], kin['bpmags'][idx], kin['rpmags'][idx])
    qso_drift = qso_drift_train = None
    if not args.no_qso_aberration:
        from utils import secular_aberration_pm
        if args.galactic_coords:
            raise SystemExit('secular-aberration QSO means are ICRS; use --no-qso-aberration '
                             'with --galactic-coords')
        qso_drift = np.column_stack(secular_aberration_pm(
            gaia_ra_dec[0][idx], gaia_ra_dec[1][idx]))
        qso_drift_train = np.column_stack(secular_aberration_pm(qso['ra'], qso['dec']))
        _dc = secular_aberration_pm(*priors['radec_center'])
        print(f'  QSO expected PM = secular aberration drift; at the centre '
              f'({_dc[0] * 1e3:+.2f}, {_dc[1] * 1e3:+.2f}) uas/yr')
    gp = None
    if args.gp_systematics:
        from gp_sys import build_gp_sys
        if qso_drift_train is None:
            qd = np.zeros((len(qso['y']), 2))
        else:
            qd = qso_drift_train
        q_resid = np.column_stack([qso['y'][:, 0] - qd[:, 0], qso['y'][:, 1] - qd[:, 1], qso['y'][:, 2]])
        q_var = 1.2**2 * np.stack([qso['S'][:, 0, 0], qso['S'][:, 1, 1], qso['S'][:, 2, 2]], axis=1)
        extent = float(np.clip(3.0 * priors['rhalf_mean'] / 60.0, 0.3, cone_radius))
        gp = build_gp_sys(priors['radec_center'], extent, gaia_ra_dec[0][idx], gaia_ra_dec[1][idx],
                          G, qso['ra'], qso['dec'], q_resid, q_var, q_g=qso['gmags'],
                          n_rings=args.gp_rings)
    model, terms = build_joint_model(
        pos, y, S, G, log_cmd, log_flag, cone_offset, cone_radius, priors, sp, bg_model,
        spatial_profile=args.spatial_profile,
        fixed_spatial=None if args.fix_spatial == 'free' else sp,
        logN_prior=logN_prior, delta_pm_sys_init=qso['delta_init'],
        flag_idx=flag_idx, flag_alpha=flag_alpha, mw_joint=mw_joint, log_flag_cond=log_flag_cond,
        qso_drift=qso_drift, qso_drift_train=qso_drift_train, gp_sys=gp,
        y_obs_qso=qso['y'], S_obs_qso=qso['S'], gmags_qso=qso['gmags'],
        log_prior_qso_train=qso['log_prior_train'])
    trace = run_gmm_model(model, draws=args.draws, tune=args.tune, chains=args.chains,
                          seed=args.seed, sampler=args.sampler,
                          sampler_threads=args.sampler_threads,
                          nutpie_backend=args.nutpie_backend)
    print('  Computing joint membership probabilities from the model terms...')
    P = joint_membership(model, terms, trace, n_samples=args.n_member_samples, seed=args.seed)
    # Prior membership before kinematics: P(dwarf | position, CMD, flag), at the
    # posterior medians.  This is the quantity the "prior" plots now show.
    _post = trace.posterior.ds if hasattr(trace.posterior, 'ds') else trace.posterior
    med = lambda v: float(np.median(np.asarray(_post[v])))
    lnN = np.array([np.log(med(f'N_{c}')) for c in ('dwarf', 'mw', 'qso')])
    from utils import compute_elliptical_r as _cer
    a_deg = med('a_plummer') / 60.0; q_ = 1 - med('ellipticity')
    r_deg = _cer(pos, med('delta_ra_center'), med('delta_dec_center'), med('pa_deg'),
                 med('ellipticity'), scale_deg=1.0)
    if args.spatial_profile == 'sersic':
        lS = -np.log(2 * np.pi) - 2 * np.log(a_deg) - np.log(q_) - r_deg / a_deg
    else:
        lS = -np.log(np.pi * a_deg**2 * q_) - 2 * np.log1p(r_deg**2 / a_deg**2)
    lS -= np.log(med('dwarf_frac_in_cone'))
    _cls = ('qso',) if log_flag_cond is not None else ('dwarf', 'mw', 'qso')
    th = {c: np.median(np.asarray(_post[f'flag_theta_{c}']).reshape(-1, 3), axis=0) for c in _cls}
    if log_flag_cond is not None:
        log_flag_post = np.column_stack([log_flag_cond, np.log(th['qso'])[flag_idx]])
    else:
        log_flag_post = np.column_stack([np.log(th[c])[flag_idx] for c in _cls])
    print('  Flag probabilities (neither / Gaia-only / high-purity) per class: '
          + '; '.join(f'{c} ' + '/'.join(f'{v:.3f}' for v in th[c]) for c in th)
          + ('  [dwarf, MW: CMD-conditional]' if log_flag_cond is not None else ''))
    log_cmd_pri = log_cmd.copy()
    if mw_joint is not None:        # the MW CMD density is the joint model's photometric marginal
        log_cmd_pri[:, 1] = np.logaddexp.reduce(mw_joint[0], axis=1)
    pri = np.stack([lnN[0] + lS, lnN[1] - np.log(A_cone) + 0 * lS,
                    lnN[2] - np.log(A_cone) + 0 * lS]) + (log_cmd_pri + log_flag_post).T
    lp_dw = pri[0] - np.logaddexp.reduce(pri, axis=0)
    log_prior_ws = np.column_stack([lp_dw, np.log1p(-np.exp(np.minimum(lp_dw, -1e-12)))])
    return dict(trace=trace, keep_inds=idx, pos_obs=pos, y_obs=y, S_obs=S, gmags_obs=G,
                P=P, log_prior_ws=log_prior_ws, survey_area=A_cone, sample=sample)


def _sanitize_trace_attrs(trace):
    """nutpie stores sampler settings as dict attrs, which NetCDF cannot serialise:
    convert every dict-valued attr (root, groups, datasets, variables) to JSON."""
    def _fix(obj):
        if obj is None or not hasattr(obj, 'attrs'):
            return
        for _k, _v in list(obj.attrs.items()):
            if isinstance(_v, dict):
                obj.attrs[_k] = json.dumps(_v, default=str)
        for _name in getattr(obj, 'data_vars', {}):
            _fix(obj[_name])
    _fix(trace)
    if hasattr(trace, 'groups'):                     # InferenceData
        _groups = trace.groups() if callable(trace.groups) else trace.groups
        for _g in _groups:
            _fix(getattr(trace, _g, None))
    if hasattr(trace, 'subtree'):                    # xarray DataTree
        for _node in trace.subtree:
            _fix(_node)
            _fix(getattr(_node, 'ds', None))


def _qso_ok_rows(qso_df):
    """Rows of the cleaned QSO table that build_qso_obs_arrays keeps (finite PM + parallax)."""
    return (np.isfinite(qso_df['pmra'].to_numpy(float)) & np.isfinite(qso_df['pmdec'].to_numpy(float))
            & np.isfinite(qso_df['parallax'].to_numpy(float)))


def _spatial_dict_from_priors(priors, profile):
    """Catalogue morphology as a spatial dict (scale = the profile's own parameter)."""
    a = priors['rhalf_mean'] / (1.678 if profile == 'sersic' else 1.0)
    return dict(delta_ra=0.0, delta_dec=0.0, pa_deg=priors['pa_mean'],
                ellipticity=priors['ellipticity_mean'], a=a)


def _spatial_dict_from_sp(sp):
    return dict(delta_ra=sp['new_delta_ra_center'], delta_dec=sp['new_delta_dec_center'],
                pa_deg=sp['new_pa_deg'], ellipticity=sp['new_ellipticity'],
                a=sp['new_a_plummer'])


def _bp3m_gaia_chi2(y_gaia, y_bp3m, C_gaia):
    """Chi-squared distance between BP3M and Gaia using Gaia covariance.

    Only uses dimensions where C_gaia diagonal is positive and finite.
    Returns np.nan if no valid dimensions exist or matrix inversion fails.
    This deliberately uses only C_gaia (not C_bp3m + C_gaia) because
    C_bp3m itself depends on C_gaia, making the combined denominator
    hard to interpret independently.
    """
    diag = np.diag(C_gaia)
    valid = np.isfinite(diag) & (diag > 0)
    if not valid.any():
        return np.nan
    sub_C = C_gaia[np.ix_(valid, valid)]
    diff  = (y_bp3m - y_gaia)[valid]
    try:
        C_inv = np.linalg.inv(sub_C)
    except np.linalg.LinAlgError:
        return np.nan
    return float(diff @ C_inv @ diff)


def initial_selection(kin, priors):
    """
    Build the initial keep mask: has valid PMs, within 3-sigma of the
    expected PM+parallax, and (if bad_rhalf) within a fraction of the field.
    Returns keep, r_ell (normalized to rhalf).
    """
    bad_rhalf    = priors['bad_rhalf']
    rhalf_mean   = priors['rhalf_mean']
    ellipticity_mean = priors['ellipticity_mean']
    pa_mean      = priors['pa_mean']

    pm_and_para_dists = kin['pm_and_para_dists']
    has_pms           = kin['has_pms']
    radec_offsets     = kin['radec_offsets']
    radec_dists       = kin['radec_dists']
    survey_mean_width = kin['survey_mean_width']

    keep = has_pms & (pm_and_para_dists < 2)

    if bad_rhalf:
        keep &= (radec_dists < 0.25 * survey_mean_width)
        r_ell = np.full(len(keep), np.nan)
    else:
        r_ell = compute_elliptical_r(
            radec_offsets, 0.0, 0.0,
            pa_mean, ellipticity_mean,
            scale_deg=rhalf_mean / 60.0,
        )
        keep &= (r_ell < 3)

    return keep, r_ell


def prepare_obs_arrays(kin, priors, prior_log_probs, _unused,
                        keep, bad_rhalf, r_ell, n_stars_max, seed, max_r_ell=np.inf):
    """
    Select the subset of stars passed to the GMM and build observation arrays.
    Returns keep_inds, pos_obs, y_obs, S_obs, log_prior_ws.

    Note: good_backgrounds is used only to label stars as "likely background"
    for the prior weights; the GMM receives ALL stars with valid PMs and
    photometry so that galaxy members are not accidentally excluded.
    """
    rng = np.random.default_rng(seed)
    pms = kin['pms']

    test_keep = (
        (r_ell < 2) & (kin['pm_and_para_dists'] <= 1)
        & np.isfinite(prior_log_probs)
    )

    # Include all stars that have valid PMs and photometry.
    # good_backgrounds is NOT used as an inclusion filter here — it only
    # informs the prior weights so background-region stars get low dwarf weight.
    good_to_keep = np.isfinite(pms[:, 0]) & np.isfinite(prior_log_probs)
    # Fallback for bad_rhalf where prior_log_probs may be all-NaN
    if not good_to_keep.any():
        good_to_keep = np.isfinite(pms[:, 0])

    if np.isfinite(max_r_ell):
        # Stars with NaN r_ell (bad_rhalf) are treated as within bounds.
        good_to_keep &= np.where(np.isfinite(r_ell), r_ell <= max_r_ell, True)
    if good_to_keep.sum() <= n_stars_max:
        keep_inds = np.where(good_to_keep)[0]
    else:
        keep_inds = rng.choice(np.where(good_to_keep)[0], n_stars_max, replace=False)

    pos_obs = kin['radec_offsets'][keep_inds]
    y_obs   = kin['pm_and_paras'][keep_inds]
    S_obs   = kin['pm_and_para_covs'][keep_inds]

    log_prior_ws = build_log_prior_weights(
        prior_log_probs, keep, keep_inds, bad_rhalf, test_keep, N_CLUSTERS
    )

    print(f'  Using N={len(keep_inds):,} stars for model fitting')
    return keep_inds, pos_obs, y_obs, S_obs, log_prior_ws, good_to_keep


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _arrays_to_dataset(d):
    """Convert a dict of numpy arrays to an xarray Dataset with named dims.

    ArviZ interprets plain numpy arrays passed via add_groups() as chain×draw
    samples and warns when the first axis is much larger than the second.
    Wrapping in an xarray Dataset with explicit per-key dimension names bypasses
    that inference entirely.
    """
    return xr.Dataset({
        k: xr.DataArray(np.asarray(v), dims=[f'{k}_dim{i}' for i in range(np.asarray(v).ndim)])
        for k, v in d.items()
    })


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _save_run_outputs(trace, priors, pm_labels, kin,
                      clean_sample, clean_background, result_path,
                      spatial_profile='sersic'):
    """Write posterior summary CSV and ancillary reference files.

    Files created
    -------------
    posterior_parameter_summaries.csv  – prior/posterior stats for all GMM params
    run_metadata.json                  – G_ref, center priors, labels, timestamp
    photometry_kde_training.npz        – G/BP/RP training photometry for KDE
                                         (skipped when clean_sample is None)
    """
    # Robustly extract posterior and prior as plain xr.Datasets regardless of
    # whether trace is an ArviZ InferenceData or newer xarray DataTree.
    _post_raw = trace.posterior
    post = _post_raw.ds if hasattr(_post_raw, 'ds') else _post_raw
    try:
        _prior_raw = trace.prior
        prior = _prior_raw.ds if hasattr(_prior_raw, 'ds') else _prior_raw
    except AttributeError:
        prior = None
    try:
        pri_avail = set(prior.data_vars) if prior is not None else set()
    except Exception:
        pri_avail = set()

    def _flat(group, var):
        arr = np.array(group[var])
        return arr.reshape(-1, *arr.shape[2:])

    def _stats(vals):
        qs = np.nanpercentile(vals, [2.5, 16, 50, 84, 97.5])
        return dict(zip(['q2.5', 'q16', 'median', 'q84', 'q97.5'], qs))

    rows = []
    avail = set(post.data_vars)

    def _add(name, post_arr, prior_arr, units, description):
        ps = _stats(post_arr)
        prs = _stats(prior_arr) if prior_arr is not None else {}
        rows.append({
            'parameter':       name,
            'description':     description,
            'units':           units,
            'posterior_median': ps['median'],
            'posterior_q16':   ps['q16'],
            'posterior_q84':   ps['q84'],
            'posterior_q2.5':  ps['q2.5'],
            'posterior_q97.5': ps['q97.5'],
            'prior_median':    prs.get('median', np.nan),
            'prior_q16':       prs.get('q16',    np.nan),
            'prior_q84':       prs.get('q84',    np.nan),
            'prior_q2.5':      prs.get('q2.5',   np.nan),
            'prior_q97.5':     prs.get('q97.5',  np.nan),
        })

    ra_c  = float(priors['radec_center'][0])
    dec_c = float(priors['radec_center'][1])
    cos_dec = np.cos(np.deg2rad(dec_c))

    # Center coordinates → convert from delta (arcmin, RA*-corrected) to absolute
    post_ra  = ra_c  + _flat(post,  'delta_ra_center')  / (60.0 * cos_dec)
    post_dec = dec_c + _flat(post,  'delta_dec_center') / 60.0
    pri_ra  = (ra_c  + _flat(prior, 'delta_ra_center')  / (60.0 * cos_dec)
               if 'delta_ra_center'  in pri_avail else None)
    pri_dec = (dec_c + _flat(prior, 'delta_dec_center') / 60.0
               if 'delta_dec_center' in pri_avail else None)
    _add('ra_center',  post_ra,  pri_ra,  'deg', 'Galaxy centre RA (J2000)')
    _add('dec_center', post_dec, pri_dec, 'deg', 'Galaxy centre Dec (J2000)')

    # Scalar spatial / structural parameters
    for var, unit, desc in [
        ('a_plummer',   'arcmin', 'Plummer/Sérsic scale radius'),
        ('ellipticity', '',       'Ellipticity (1 − b/a)'),
        ('pa_deg',      'deg',    'Position angle (N through E, 0–180°)'),
    ]:
        if var not in avail:
            continue
        _add(var, _flat(post, var),
             _flat(prior, var) if var in pri_avail else None,
             unit, desc)

    # Error-model parameters
    for var, unit, desc in [
        ('k',   '',      'Mean Gaia error inflation factor'),
        ('k_1', '1/mag', 'Log-slope of error inflation vs G magnitude'),
    ]:
        if var not in avail:
            continue
        _add(var, _flat(post, var),
             _flat(prior, var) if var in pri_avail else None,
             unit, desc)

    # Dwarf mean proper motion + parallax (vector [pmra*, pmdec, parallax])
    if 'mu_dwarf' in avail:
        post_v = _flat(post,  'mu_dwarf')
        pri_v  = _flat(prior, 'mu_dwarf') if 'mu_dwarf' in pri_avail else None
        dim_info = [
            (pm_labels[0], 'mas/yr', f'Dwarf mean proper motion {pm_labels[0]}'),
            (pm_labels[1], 'mas/yr', f'Dwarf mean proper motion {pm_labels[1]}'),
            ('parallax',   'mas',    'Dwarf mean parallax'),
        ]
        for i, (lbl, unit, desc) in enumerate(dim_info):
            _add(f'mu_dwarf[{i}]',
                 post_v[:, i], pri_v[:, i] if pri_v is not None else None,
                 unit, desc)

    # Intrinsic dispersion + floor vectors (pmra*, pmdec, parallax)
    for var, desc_base in [
        ('sigma_intrinsic_dwarf', 'Dwarf intrinsic dispersion'),
        ('sigma_floor',           'Systematic error floor dispersion'),
    ]:
        if var not in avail:
            continue
        post_v = _flat(post,  var)
        pri_v  = _flat(prior, var) if var in pri_avail else None
        dim_info = [
            (pm_labels[0], 'mas/yr'),
            (pm_labels[1], 'mas/yr'),
            ('parallax',   'mas'),
        ]
        for i, (lbl, unit) in enumerate(dim_info):
            _add(f'{var}[{i}]',
                 post_v[:, i], pri_v[:, i] if pri_v is not None else None,
                 unit, f'{desc_base} ({lbl})')

    # Correlation coefficients
    for var, desc in [
        ('rho_pm_intrinsic_dwarf',              f'Intrinsic PM corr (dwarf, {pm_labels[0]}–{pm_labels[1]})'),
        ('rho_pmra_parallax_intrinsic_dwarf',   f'Intrinsic corr (dwarf, {pm_labels[0]}–parallax)'),
        ('rho_pmdec_parallax_intrinsic_dwarf',  f'Intrinsic corr (dwarf, {pm_labels[1]}–parallax)'),
        ('rho_pm_floor',                        f'Systematic floor PM corr ({pm_labels[0]}–{pm_labels[1]})'),
        ('rho_pmra_parallax_floor',             f'Systematic floor corr ({pm_labels[0]}–parallax)'),
        ('rho_pmdec_parallax_floor',            f'Systematic floor corr ({pm_labels[1]}–parallax)'),
    ]:
        if var not in avail:
            continue
        _add(var, _flat(post, var),
             _flat(prior, var) if var in pri_avail else None,
             '', desc)

    # Mixture fractions
    for var, desc in [
        ('f_dwarf', 'P(dwarf | star)'),
        ('f_star',  'P(source is a star) [3-class model]'),
        ('N_dwarf', 'Expected number of dwarf members in the fitted sample [joint]'),
        ('N_mw',    'Expected number of MW stars in the fitted sample [joint]'),
        ('N_qso',   'Expected number of QSOs in the fitted sample [joint]'),
        ('pi_dwarf', 'Fraction of the fitted sample that are dwarf members [joint]'),
        ('pi_mw',   'Fraction of the fitted sample that are MW stars [joint]'),
        ('pi_qso',  'Fraction of the fitted sample that are QSOs [joint]'),
        ('dwarf_frac_in_cone', 'Fraction of the dwarf profile inside the Gaia cone [joint]'),
    ]:
        if var not in avail:
            continue
        _add(var, _flat(post, var),
             _flat(prior, var) if var in pri_avail else None,
             '', desc)

    # GP systematic field at the centre (--gp-systematics)
    if 'gp_sys_center' in avail:
        post_v = _flat(post, 'gp_sys_center')
        for i, (lbl, unit) in enumerate([(pm_labels[0], 'mas/yr'), (pm_labels[1], 'mas/yr'),
                                         ('parallax', 'mas (unit amplitude)')]):
            _add(f'gp_sys_center[{i}]', post_v[:, i], None, unit,
                 f'Correlated Gaia systematic at the centre ({lbl}), GP')

    # delta_pm_sys (vector) — 3-class only
    if 'delta_pm_sys' in avail:
        post_v = _flat(post,  'delta_pm_sys')
        pri_v  = _flat(prior, 'delta_pm_sys') if 'delta_pm_sys' in pri_avail else None
        for i, lbl in enumerate(pm_labels):
            _add(f'delta_pm_sys[{i}]',
                 post_v[:, i], pri_v[:, i] if pri_v is not None else None,
                 'mas/yr', f'Field PM zero-point offset ({lbl}) [3-class]')

    # HST error-model parameters (only when --bp3m-dir is used)
    if 'k_hst' in avail:
        _add('k_hst',
             _flat(post, 'k_hst'),
             _flat(prior, 'k_hst') if 'k_hst' in pri_avail else None,
             '', 'HST/BP3M mean error inflation factor')
    if 'delta_pm_sys_hst' in avail:
        post_v = _flat(post,  'delta_pm_sys_hst')
        pri_v  = _flat(prior, 'delta_pm_sys_hst') if 'delta_pm_sys_hst' in pri_avail else None
        for i, lbl in enumerate(pm_labels):
            _add(f'delta_pm_sys_hst[{i}]',
                 post_v[:, i], pri_v[:, i] if pri_v is not None else None,
                 'mas/yr', f'HST/BP3M PM zero-point offset ({lbl})')
    if 'sigma_floor_hst' in avail:
        post_v = _flat(post,  'sigma_floor_hst')
        pri_v  = _flat(prior, 'sigma_floor_hst') if 'sigma_floor_hst' in pri_avail else None
        for i, (lbl, unit) in enumerate([
            (pm_labels[0], 'mas/yr'),
            (pm_labels[1], 'mas/yr'),
            ('parallax',   'mas'),
        ]):
            _add(f'sigma_floor_hst[{i}]',
                 post_v[:, i], pri_v[:, i] if pri_v is not None else None,
                 unit, f'HST systematic floor dispersion ({lbl})')
    for var, desc in [
        ('rho_pm_floor_hst',             f'HST systematic floor PM corr ({pm_labels[0]}–{pm_labels[1]})'),
        ('rho_pmra_parallax_floor_hst',  f'HST systematic floor corr ({pm_labels[0]}–parallax)'),
        ('rho_pmdec_parallax_floor_hst', f'HST systematic floor corr ({pm_labels[1]}–parallax)'),
    ]:
        if var not in avail:
            continue
        _add(var, _flat(post, var),
             _flat(prior, var) if var in pri_avail else None,
             '', desc)

    # Write CSV
    csv_path = os.path.join(result_path, 'posterior_parameter_summaries.csv')
    fieldnames = [
        'parameter', 'description', 'units',
        'posterior_median', 'posterior_q16', 'posterior_q84',
        'posterior_q2.5',   'posterior_q97.5',
        'prior_median',     'prior_q16',     'prior_q84',
        'prior_q2.5',       'prior_q97.5',
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: (f'{v:.8g}' if isinstance(v, (float, np.floating)) else v)
                for k, v in row.items()
            })
    print(f'  Parameter summary → {csv_path}')

    # run_metadata.json — G_ref + other scalar context
    # trace.constant_data may be a DataTree node; use item access for safety.
    try:
        _cdata = trace['constant_data']
        _cdata = _cdata.ds if hasattr(_cdata, 'ds') else _cdata
        gmags_const = np.array(_cdata['gmags_obs'])
    except Exception:
        gmags_const = np.array([])
    G_ref = float(np.nanmedian(gmags_const))
    meta = {
        'G_ref':            G_ref,
        'pm_labels':        list(pm_labels),
        'spatial_profile':  spatial_profile,
        'ra_center_prior':  ra_c,
        'dec_center_prior': dec_c,
        'generated_utc':    datetime.now(timezone.utc).isoformat(),
    }
    meta_path = os.path.join(result_path, 'run_metadata.json')
    with open(meta_path, 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'  Run metadata → {meta_path}')

    # photometry_kde_training.npz — training magnitudes + errors for each KDE
    # Skipped in --from-trace mode (clean_sample is None).
    if clean_sample is not None and clean_background is not None:
        g  = kin['gmags']
        bp = kin['bpmags']
        rp = kin['rpmags']
        np.savez(
            os.path.join(result_path, 'photometry_kde_training.npz'),
            member_gmags=g[clean_sample, 0],   member_gmag_errs=g[clean_sample, 1],
            member_bpmags=bp[clean_sample, 0], member_bpmag_errs=bp[clean_sample, 1],
            member_rpmags=rp[clean_sample, 0], member_rpmag_errs=rp[clean_sample, 1],
            bg_gmags=g[clean_background, 0],   bg_gmag_errs=g[clean_background, 1],
            bg_bpmags=bp[clean_background, 0], bg_bpmag_errs=bp[clean_background, 1],
            bg_rpmags=rp[clean_background, 0], bg_rpmag_errs=rp[clean_background, 1],
        )
        print(f'  Photometry KDE training data → {os.path.join(result_path, "photometry_kde_training.npz")}')


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    args  = parse_args()
    import data as _data_mod
    _data_mod.APPLY_PARALLAX_ZP = not args.no_parallax_zp
    field = args.field

    # Resolve field name before creating the output directory so the path
    # always uses the canonical CLI key regardless of how the user typed it.
    if args.priors_json is not None:
        from data import register_custom_field
        with open(args.priors_json) as _fh:
            lvd_df = register_custom_field(field, json.load(_fh))
    else:
        lvd_df = load_lvd_catalog()
        field  = resolve_field_name(field, lvd_df)

    result_path = make_result_path(field)
    print(f'\n{"="*60}')
    print(f' Field : {field}')
    print(f' Output: {result_path}')
    print(f'{"="*60}')

    # ── 1. Load data ──────────────────────────────────────────────────────
    print('\n[1/9] Loading data...')
    gaia_df  = load_gaia_data(field, lvd_df,
                               search_radius_deg=args.search_radius,
                               redownload=args.redownload,
                               apply_quality=not args.no_quality_cuts,
                               tap_server=args.gaia_tap, csv_path=args.gaia_csv)
    priors   = load_field_priors(field, lvd_df)
    print(f'  Morphology prior: r_h = {priors["rhalf_mean"]:.2f} ± {priors["rhalf_err"]:.2f} arcmin, '
          f'e = {priors["ellipticity_mean"]:.2f}, PA = {priors["pa_mean"]:.0f} deg')
    # The Gaia cone is centred on the download centre, which can differ from the
    # LVD centre used for offsets; keep it so region areas can be clipped to it.
    from data import _get_field_center
    _cone_radec = np.array(_get_field_center(field, lvd_df), dtype=float)

    # Compute initial offsets for spatial cutoff (some fields only)
    radec_center   = priors['radec_center']
    radecs         = gaia_df[['ra', 'dec']].to_numpy()
    radec_offsets0 = radecs - radec_center
    radec_offsets0[:, 0] = (radec_offsets0[:, 0] + 180.0)%360.0 - 180.0
    radec_offsets0[:, 0] *= np.cos(np.deg2rad(radec_center[1]))
    radec_dists0   = np.sqrt(np.sum(radec_offsets0**2, axis=1))

    gaia_df, radec_offsets0, radec_dists0 = apply_field_spatial_cutoff(
        field, gaia_df, radec_offsets0, radec_dists0
    )

    injected_ids = None
    if args.inject_null > 0:
        gaia_df, injected_ids = _inject_null_stars(
            gaia_df, radec_offsets0, priors, args.inject_null, args.spatial_profile, args.seed)

    kin = compute_kinematics(gaia_df, priors)
    print(f'  {len(gaia_df):,} stars loaded')

    def _cone_offset():
        """Cone centre in the current offset frame (priors['radec_center'] may move)."""
        c = priors['radec_center']
        return np.array([((_cone_radec[0] - c[0] + 180.0) % 360.0 - 180.0)
                         * np.cos(np.deg2rad(c[1])), _cone_radec[1] - c[1]])
    _cone_R = float(np.nanmax(np.hypot(*(kin['radec_offsets'] - _cone_offset()).T)))

    # BP3M data (loaded here so it is available throughout the pipeline)
    bp3m_df    = None
    C_pm_bp3m  = None
    # Latent-mode data (v2: z ~ Normal(0,I) for image-transformation modes)
    S_pm_bp3m     = None   # (N_bp3m, 3, M_modes) sensitivity matrices
    C_vT_pm_bp3m  = None   # (N_bp3m, 3, 3) conditional covariances
    cond_means_bp3m = None # (N_bp3m, 3) conditional PM+plx means
    latent_gaia_ids = None # (N_bp3m,) Gaia source IDs matching above arrays
    if args.bp3m_dir is not None:
        bp3m_df, C_pm_bp3m = load_bp3m_data(args.bp3m_dir)
        if getattr(args, 'bp3m_latent', False):
            try:
                S_pm_bp3m, C_vT_pm_bp3m, cond_means_bp3m, latent_gaia_ids = \
                    load_bp3m_latent_data(
                        args.bp3m_dir,
                        sigma_eff_threshold=getattr(args, 'bp3m_latent_sigma_eff', 0.015),
                    )
            except FileNotFoundError as exc:
                print(f'  WARNING: --bp3m-latent ignored — {exc}')
                print('  Falling back to v1 (marginal covariance) mode.')
            except ValueError as exc:
                print(f'  WARNING: --bp3m-latent ignored — {exc}')
                print('  Falling back to v1 (marginal covariance) mode.')

    # Defaults — always defined so downstream code is unconditional.
    is_qso_main       = np.zeros(len(gaia_df), dtype=bool)
    is_milliquas_main = np.zeros(len(gaia_df), dtype=bool)
    is_gaia_only_main = np.zeros(len(gaia_df), dtype=bool)
    log_prior_qso_src = np.full(len(gaia_df), np.log(0.01))  # 1% base QSO prior
    qso_clean_df      = None
    y_obs_qso = S_obs_qso = gmags_qso = None
    bpmags_qso_clean = rpmags_qso_clean = None
    gmag_errs_qso = bpmag_errs_qso = rpmag_errs_qso = None
    log_prior_qso_train_arr = None   # per-source catalog prior for training set
    _pos_obs_qso_train      = None   # sky offsets of cleaned QSOs (for membership)
    n_gaia_raw        = 0
    delta_pm_sys_init = np.zeros(2)   # ICRS init; rotated to Galactic frame below if needed
    _qso_drift_main = _qso_drift_train = None   # secular-aberration QSO means (set in step 7)

    # Download wide-field QSO candidates, cross-match against MILLIQUAS for purity,
    # then run two-stage cleaning (parallax cut + iterative PM sigma-clip).
    # Cleaned QSOs constrain delta_pm_sys via wide-field Potential.
    # Per-source soft priors (log_prior_qso_src) replace hard GMM exclusion.
    if args.qso_correction:
        ra_c, dec_c = float(priors['radec_center'][0]), float(priors['radec_center'][1])
        _gtag = '' if abs(args.qso_gmax - 20.5) < 1e-6 else f'_G{args.qso_gmax:.1f}'
        qso_cache   = os.path.join(result_path,
                                    f'gaia_dr3_qso_{args.qso_radius:.1f}deg{_gtag}.csv.gz')
        qso_df_gaia = query_gaia_qso_candidates(
            ra_c, dec_c, args.qso_radius, qso_cache, redownload=args.redownload,
            gmag_max=args.qso_gmax, tap_server=args.gaia_tap,
        )
        n_gaia_raw = len(qso_df_gaia)

        # MILLIQUAS cross-match: higher-purity confirmed QSO list
        if os.path.exists(MILLIQUAS_PATH):
            mq_mask = crossmatch_milliquas(
                qso_df_gaia['ra'].to_numpy(), qso_df_gaia['dec'].to_numpy(),
            )
            qso_df = qso_df_gaia[mq_mask].reset_index(drop=True)
            print(f'  MILLIQUAS cross-match: {len(qso_df):,} / {n_gaia_raw:,} '
                  f'Gaia QSOs confirmed  (match radius 1.5 arcsec)')
        else:
            qso_df = qso_df_gaia.copy()
            print(f'  MILLIQUAS not found at {MILLIQUAS_PATH}; skipping cross-match')

        qso_res = measure_pm_systematic(qso_df)
        plot_qso_cleaning(qso_df, qso_res, result_path, n_gaia_raw=n_gaia_raw)

        if qso_res['delta_pmra'] is not None:
            delta_pm_sys_init = np.array([qso_res['delta_pmra'], qso_res['delta_pmdec']])
            print(f'  QSO PM systematic (delta_pm_sys initval): '
                  f'Δμ_α* = {qso_res["delta_pmra"]:+.4f} ± {qso_res["sigma_pmra"]:.4f}  '
                  f'Δμ_δ = {qso_res["delta_pmdec"]:+.4f} ± {qso_res["sigma_pmdec"]:.4f} mas/yr  '
                  f'({qso_res["n_kept"]:,} survived all cleaning, '
                  f'{n_gaia_raw:,} Gaia raw)')
        else:
            print(f'  WARNING: only {qso_res["n_kept"]:,} QSOs survived cleaning '
                  f'(from {n_gaia_raw:,} Gaia raw, {len(qso_df):,} MILLIQUAS-matched); '
                  f'fewer than 20 — delta_pm_sys may be poorly constrained.')

        # Cleaned QSOs used for wide-field PM systematic constraint
        qso_clean_df = qso_df[qso_res['mask_kept']].reset_index(drop=True)
        print(f'  {len(qso_clean_df):,} cleaned QSOs for wide-field PM systematic')

        # Build per-source catalog classification masks in the main Gaia catalog.
        # These drive the soft QSO prior: MILLIQUAS=99%, Gaia-only=50%, other=1%.
        if 'source_id' in gaia_df.columns:
            if 'source_id' in qso_df.columns:
                qso_ids_mq       = set(qso_df['source_id'].to_numpy().tolist())
                is_milliquas_main = gaia_df['source_id'].isin(qso_ids_mq).to_numpy(dtype=bool)
            if 'source_id' in qso_df_gaia.columns:
                qso_ids_gaia_all = set(qso_df_gaia['source_id'].to_numpy().tolist())
                is_gaia_only_main = (
                    gaia_df['source_id'].isin(qso_ids_gaia_all).to_numpy(dtype=bool)
                    & ~is_milliquas_main
                )
            print(f'  Main-catalog QSOs: {is_milliquas_main.sum():,} MILLIQUAS-confirmed, '
                  f'{is_gaia_only_main.sum():,} Gaia-only candidates')
        else:
            print('  source_id not available (old cache?) — use --redownload to refresh')

        is_qso_main = is_milliquas_main | is_gaia_only_main
        log_prior_qso_src[is_gaia_only_main] = np.log(0.50)
        log_prior_qso_src[is_milliquas_main] = np.log(0.99)

    # Optionally rotate all PM observables to Galactic coordinates.
    # The Mahalanobis distances (pm_and_para_dists) are invariant under this
    # orthogonal transform and do not need recomputing.
    if args.galactic_coords:
        ra_all  = gaia_df['ra'].to_numpy()
        dec_all = gaia_df['dec'].to_numpy()
        R_all   = galactic_pm_rotation_matrices(ra_all, dec_all)  # (N, 2, 2)

        # Rotate 3D kinematic arrays in-place
        kin['pm_and_paras'][:, :2] = np.einsum(
            'nij,nj->ni', R_all, kin['pm_and_paras'][:, :2])
        S3 = kin['pm_and_para_covs']
        pm_block  = S3[:, :2, :2].copy()
        cross     = S3[:, :2,  2].copy()
        S3[:, :2, :2] = np.einsum('nij,njk,nlk->nil', R_all, pm_block, R_all)
        S3[:, :2,  2] = np.einsum('nij,nj->ni',       R_all, cross)
        S3[:,  2, :2] = S3[:, :2, 2]

        # Rotate 2D PM arrays (used in plots)
        kin['pms'][:] = np.einsum('nij,nj->ni', R_all, kin['pms'])
        S2 = kin['pm_covs']
        S2[:] = np.einsum('nij,njk,nlk->nil', R_all, S2.copy(), R_all)

        # Rotate the LVD prior mean using the field-centre rotation
        ra_c, dec_c = float(priors['radec_center'][0]), float(priors['radec_center'][1])
        R_cen = galactic_pm_rotation_matrices(np.array([ra_c]), np.array([dec_c]))[0]
        priors['pm_and_para_mean'] = priors['pm_and_para_mean'].copy()
        priors['pm_and_para_mean'][:2] = R_cen @ priors['pm_and_para_mean'][:2]
        priors['mean_pm'] = R_cen @ priors['mean_pm']
        delta_pm_sys_init = R_cen @ delta_pm_sys_init

        pm_labels = (r'$\mu_l \cos b$', r'$\mu_b$')
        print('  Rotated to Galactic PM frame (pm_l_cosb, pm_b, parallax)')
    else:
        pm_labels = (r'$\mu_{\alpha*}$', r'$\mu_\delta$')

    # Build QSO observation arrays now that any Galactic rotation has been applied.
    if qso_clean_df is not None and len(qso_clean_df) > 0:
        (y_obs_qso, S_obs_qso, gmags_qso, bpmags_qso_clean, rpmags_qso_clean,
         gmag_errs_qso, bpmag_errs_qso, rpmag_errs_qso) = build_qso_obs_arrays(qso_clean_df)
        if args.galactic_coords:
            R_qso = galactic_pm_rotation_matrices(
                qso_clean_df['ra'].to_numpy(), qso_clean_df['dec'].to_numpy()
            )
            y_obs_qso[:, :2] = np.einsum('nij,nj->ni', R_qso, y_obs_qso[:, :2])
            _S2  = S_obs_qso[:, :2, :2].copy()
            _crx = S_obs_qso[:, :2, 2].copy()
            S_obs_qso[:, :2, :2] = np.einsum('nij,njk,nlk->nil', R_qso, _S2, R_qso)
            S_obs_qso[:, :2,  2] = np.einsum('nij,nj->ni', R_qso, _crx)
            S_obs_qso[:,  2, :2] = S_obs_qso[:, :2, 2]
        print(f'  QSO obs arrays: {len(y_obs_qso):,} sources '
              f'{"(Galactic frame)" if args.galactic_coords else "(ICRS frame)"}')

        # Per-source catalog prior for the training set: MILLIQUAS-confirmed
        # sources get log(0.99); Gaia-only candidates get log(0.50).
        # Used in both the GMM model (soft mixture likelihood) and membership step.
        _p_train = np.log(0.99) if os.path.exists(MILLIQUAS_PATH) else np.log(0.50)
        log_prior_qso_train_arr = np.full(len(y_obs_qso), _p_train)

        # Sky offsets for QSO training sources (used in membership step).
        # Computed here so the result can be saved in constant_data for --from-trace.
        _qso_ok = (np.isfinite(qso_clean_df['pmra'].to_numpy(dtype=float)) &
                   np.isfinite(qso_clean_df['pmdec'].to_numpy(dtype=float)) &
                   np.isfinite(qso_clean_df['parallax'].to_numpy(dtype=float)))
        _ra_c_q  = float(priors['radec_center'][0])
        _dec_c_q = float(priors['radec_center'][1])
        _qra = qso_clean_df.loc[_qso_ok, 'ra'].to_numpy(dtype=float)
        _qdc = qso_clean_df.loc[_qso_ok, 'dec'].to_numpy(dtype=float)
        _dx_q = ((_qra - _ra_c_q + 180) % 360 - 180) * np.cos(np.deg2rad(_dec_c_q))
        _pos_obs_qso_train = np.column_stack([_dx_q, _qdc - _dec_c_q])

    # ── 2. Initial selection ──────────────────────────────────────────────
    print('\n[2/9] Initial star selection...')
    keep, r_ell = initial_selection(kin, priors)
    keep &= ~is_qso_main   # confirmed QSOs are never treated as stellar members
    print(f'  {keep.sum():,} stars in initial keep mask')

    # ── 3. Initial photometric membership prior ───────────────────────────
    print('\n[3/9] Computing initial photometric membership prior...')
    bad_rhalf = priors['bad_rhalf']

    clean_background_init, bg_thresh_init = _background_mask(
        r_ell, kin['has_pms'], kin['good_mags'],
    )
    clean_background_init &= ~is_qso_main
    print(f'  Initial background: {clean_background_init.sum():,} stars '
          + (f'(r_ell ≥ {bg_thresh_init:.0f} × rhalf)'
             if bg_thresh_init is not None else '(bad_rhalf fallback)'))

    # The background model is needed by the crossfit CMD prior, so it is fitted
    # here (it depends only on the spatial selection) and reused in step 4.
    *_, good_backgrounds_init = compute_background_stats(
        kin['pm_and_paras'], r_ell, kin['has_pms'],
    )
    good_backgrounds_init &= ~is_qso_main
    print(f'  Fitting MW background model ({args.bg_model}, {args.bg_mag_bins} G bin(s))...')
    bg_model = fit_background_model(
        kin['pm_and_paras'], kin['pm_and_para_covs'], kin['gmags'][:, 0],
        good_backgrounds_init, n_components=args.bg_components,
        kind=args.bg_model, n_mag_bins=args.bg_mag_bins,
    )

    _area_ratio_init = None
    if not bad_rhalf and bg_thresh_init is not None:
        _sp0 = _spatial_dict_from_priors(priors, args.spatial_profile)
        _ar = _region_areas(_cone_offset(), _cone_R, _sp0, priors['rhalf_mean'] / 60.0,
                            inner=(3.0,), outer=(bg_thresh_init,))
        _area_ratio_init = _ar[('in', 3.0)] / max(_ar[('out', bg_thresh_init)], 1e-12)
    prior_log_probs_init, color_profiles_init, _m_plot, _b_plot, _ = _cmd_prior(
        args, kin, priors, keep, clean_background_init,
        area_ratio=_area_ratio_init,
        spatial=_spatial_dict_from_priors(priors, args.spatial_profile),
        bg_model=bg_model, is_qso_main=is_qso_main, seed=args.seed,
    )

    plot_cmd_prior_diagnostics(
        kin['gmags'], kin['rpmags'], kin['bpmags'],
        _m_plot, _b_plot,
        prior_log_probs_init, color_profiles_init,
        result_path, tag='initial',
    )
    plot_initial_selection(
        kin['radec_offsets'], kin['pms'],
        kin['colors'], kin['gmags'],
        keep, priors['mean_pm'], result_path,
        pm_labels=pm_labels,
    )

    if args.stop_after <= 3:
        print(f'Stopping after step 3.')
        return

    # ── 4. Initial background statistics (using LVD-prior morphology) ────────
    # Pure spatial cut: no PM-space filter so zero-PM sources are included.
    print('\n[4/9] Computing initial background (MW) statistics...')
    print(f'  Background sample: {good_backgrounds_init.sum():,} stars '
          f'(r_ell ≥ {GAIA_BG_SPATIAL_THRESHOLD:.0f} × rhalf, LVD morphology)')
    print(f'  Pre-fit MW background ({args.bg_model}): '
          f'{bg_model["weights"].shape[0]} bin(s) × K={bg_model["weights"].shape[1]}')
    plot_background_gmm(
        kin['pm_and_paras'], good_backgrounds_init,
        *bg_flat_for_plot(bg_model),
        kin['radec_offsets'], r_ell,
        result_path, tag='initial',
        gmags=kin['gmags'], colors=kin['colors'],
        pm_labels=pm_labels,
    )

    if args.stop_after <= 4:
        print(f'Stopping after step 4.')
        return

    # mcmc_path is used in steps 5 and 8; create it unconditionally here.
    mcmc_path = os.path.join(result_path, 'mcmc_summaries')
    os.makedirs(mcmc_path, exist_ok=True)

    # ── --from-trace: load saved trace and skip steps 5–7 ────────────────
    if args.from_trace:
        trace_path = os.path.join(result_path, f'{field}_trace.nc')
        if not os.path.exists(trace_path):
            raise FileNotFoundError(
                f'--from-trace: no trace found at {trace_path}. '
                f'Run the full pipeline first.')
        print(f'\n[--from-trace] Loading trace from {trace_path}...')
        import arviz as az
        gmm_trace = az.from_netcdf(trace_path)

        # Restore pm_labels and spatial_profile from saved metadata.
        _meta_path = os.path.join(result_path, 'run_metadata.json')
        if os.path.exists(_meta_path):
            with open(_meta_path) as _fh:
                _meta = json.load(_fh)
            pm_labels = tuple(_meta.get('pm_labels',
                                         [r'$\mu_{\alpha*}$', r'$\mu_\delta$']))
            _spatial_profile_saved = _meta.get('spatial_profile', args.spatial_profile)
        else:
            pm_labels = (r'$\mu_l \cos b$', r'$\mu_b$') if args.galactic_coords \
                        else (r'$\mu_{\alpha*}$', r'$\mu_\delta$')
            _spatial_profile_saved = args.spatial_profile
        # Use the saved spatial profile so membership is consistent with the trace.
        # Allow CLI to override only if the user explicitly passed the flag.
        spatial_profile_ft = _spatial_profile_saved
        args.spatial_profile = spatial_profile_ft  # propagate into membership call

        # Retrieve constant_data (may be DataTree node or plain Dataset).
        # sp / r_ell_updated / clean_sample / prior_log_probs are produced by
        # steps 5–6 which still run; only step 7 (GMM MCMC) is skipped.
        _cdt_raw = gmm_trace['constant_data']
        _cdt = _cdt_raw.ds if hasattr(_cdt_raw, 'ds') else _cdt_raw

        def _cd(name, default=None):
            try:
                return np.array(_cdt[name])
            except (KeyError, Exception):
                return default

        y_obs        = _cd('y_obs')
        pos_obs      = _cd('pos_obs')
        S_obs        = _cd('S_obs')
        log_prior_ws = _cd('log_prior_ws')
        gmags_obs    = _cd('gmags_obs')
        _bgm_means   = _cd('bg_means')
        _bgm_covs    = _cd('bg_covs')
        _bgm_weights = _cd('bg_weights')
        if _bgm_means is not None and _bgm_means.ndim == 2:
            # Traces written before binned/XD backgrounds: (K,3) arrays.
            bg_model = bg_model_from_legacy(_bgm_means, _bgm_covs, _bgm_weights)
        elif _bgm_means is not None:
            _conv = _cd('bg_convolve')
            bg_model = dict(
                kind='xd' if (_conv is not None and bool(_conv[0])) else 'gmm',
                convolve=bool(_conv[0]) if _conv is not None else False,
                edges=_cd('bg_edges'), means=_bgm_means, covs=_bgm_covs,
                weights=_bgm_weights,
                S_typical=_cd('bg_S_typical', np.zeros((_bgm_means.shape[0], 3, 3))),
            )
        _bg_model_trace = bg_model
        gmags_hst_b_gmm = _cd('gmags_hst_b')
        keep_inds    = _cd('keep_inds')
        # Backward compatibility: traces saved before this change lack keep_inds.
        # Reconstruct by nearest-neighbour matching of pos_obs against radec_offsets.
        if keep_inds is None and pos_obs is not None:
            print('  keep_inds not in trace (old format) — reconstructing via '
                  'nearest-neighbour match of pos_obs...')
            from scipy.spatial import cKDTree
            _kd = cKDTree(kin['radec_offsets'])
            _, keep_inds = _kd.query(pos_obs)
            keep_inds = np.asarray(keep_inds, dtype=int)
            print(f'  Reconstructed keep_inds: {len(keep_inds):,} stars')

        _sa          = _cd('gmm_survey_area')
        gmm_survey_area = float(_sa[0]) if _sa is not None else kin['survey_area']
        _iqm = _cd('is_qso_main')
        is_qso_main  = _iqm.astype(bool) if _iqm is not None \
                       else np.zeros(len(gaia_df), dtype=bool)
        _gtk = _cd('good_to_keep')
        good_to_keep = _gtk.astype(bool) if _gtk is not None \
                       else np.isfinite(kin['pms'][:, 0])

        # QSO arrays (only present when --qso-correction was active).
        log_prior_qso_gmm      = _cd('log_prior_qso_gmm')
        y_obs_qso              = _cd('y_obs_qso')
        S_obs_qso              = _cd('S_obs_qso')
        gmags_qso              = _cd('gmags_qso')
        bpmags_qso_clean       = _cd('bpmags_qso_clean')
        rpmags_qso_clean       = _cd('rpmags_qso_clean')
        _pos_obs_qso_train     = _cd('pos_obs_qso_train')
        log_prior_qso_train_arr = _cd('log_prior_qso_train')
        _imm = _cd('is_milliquas_main')
        is_milliquas_main = _imm.astype(bool) if _imm is not None \
                            else np.zeros(len(gaia_df), dtype=bool)
        _igom = _cd('is_gaia_only_main')
        is_gaia_only_main = _igom.astype(bool) if _igom is not None \
                            else np.zeros(len(gaia_df), dtype=bool)
        qso_clean_df = None   # not needed past this point

        # HST/BP3M arrays (only present when --bp3m-dir was active).
        _ihm = _cd('is_hst_main_gmm')
        is_hst_main_gmm = _ihm.astype(bool) if _ihm is not None else None
        y_obs_hst_b_gmm     = _cd('y_obs_hst_b')
        S_obs_hst_b_gmm     = _cd('S_obs_hst_b')
        log_spatial_b_gmm   = _cd('log_spatial_hst_b')
        _ha = _cd('hst_area')
        hst_area_gmm        = float(_ha[0]) if _ha is not None else None
        log_prior_ws_b_gmm  = _cd('log_prior_ws_hst_b')
        S_latent_hst_a_gmm  = _cd('S_latent_hst_a')
        S_latent_hst_b_gmm  = _cd('S_latent_hst_b')

        # Group B plot/CSV data saved as separate arrays.
        _hst_b_pos    = _cd('hst_b_pos')
        _hst_b_pms    = _cd('hst_b_pms')
        _hst_b_colors = _cd('hst_b_colors')
        _hst_b_gmags  = _cd('hst_b_gmags')
        _hst_b_probs  = _cd('hst_b_prior_probs')
        hst_b_pos_gmm         = _hst_b_pos
        hst_b_prior_probs_gmm = _hst_b_probs
        _hst_b_data = None
        if _hst_b_pos is not None:
            _hst_b_data = {
                'pos':    _hst_b_pos,    'pms':    _hst_b_pms,
                'colors': _hst_b_colors, 'gmags':  _hst_b_gmags,
                'probs':  _hst_b_probs,
            }

        # Reconstruct a minimal Group B dataframe for CSV output.
        bp3m_b_df_gmm = None
        _hst_b_gaia_id  = _cd('hst_b_gaia_id')
        _hst_b_ra       = _cd('hst_b_ra')
        _hst_b_dec      = _cd('hst_b_dec')
        _hst_b_pmra_bp3m  = _cd('hst_b_pmra_bp3m')
        _hst_b_pmdec_bp3m = _cd('hst_b_pmdec_bp3m')
        _hst_b_plx        = _cd('hst_b_parallax_bp3m')
        _hst_b_nhst       = _cd('hst_b_n_hst_used')
        if (_hst_b_gaia_id is not None and y_obs_hst_b_gmm is not None):
            import pandas as pd
            bp3m_b_df_gmm = pd.DataFrame({
                'Gaia_id':        _hst_b_gaia_id,
                'ra':             _hst_b_ra   if _hst_b_ra   is not None else np.zeros(len(_hst_b_gaia_id)),
                'dec':            _hst_b_dec  if _hst_b_dec  is not None else np.zeros(len(_hst_b_gaia_id)),
                'pmra_bp3m':      _hst_b_pmra_bp3m  if _hst_b_pmra_bp3m  is not None else y_obs_hst_b_gmm[:, 0],
                'pmdec_bp3m':     _hst_b_pmdec_bp3m if _hst_b_pmdec_bp3m is not None else y_obs_hst_b_gmm[:, 1],
                'parallax_bp3m':  _hst_b_plx        if _hst_b_plx        is not None else y_obs_hst_b_gmm[:, 2],
                'gmag':           _hst_b_gmags if _hst_b_gmags is not None else np.zeros(len(_hst_b_gaia_id)),
                'n_hst_used':     _hst_b_nhst  if _hst_b_nhst  is not None else np.zeros(len(_hst_b_gaia_id)),
            })

        n_gmm = len(y_obs) if y_obs is not None else 0
        print(f'  Restored: {n_gmm:,} GMM stars, '
              f'survey area = {gmm_survey_area:.5f} deg²')
        if keep_inds is not None:
            print(f'  keep_inds: {len(keep_inds):,}  '
                  f'is_qso_main: {is_qso_main.sum():,}  '
                  f'good_to_keep: {good_to_keep.sum():,}')
        if log_prior_qso_gmm is not None:
            print(f'  QSO correction active ({len(y_obs_qso):,} training QSOs)')
        if is_hst_main_gmm is not None:
            print(f'  HST/BP3M active ({is_hst_main_gmm.sum():,} Group A, '
                  f'{len(y_obs_hst_b_gmm) if y_obs_hst_b_gmm is not None else 0:,} Group B)')
        print('  Steps 5–6 will re-run to get the refined spatial model and photometric prior.')

    # ── 5–7. Spatial model, photometric prior, GMM (step 7 skipped with --from-trace) ──
    # Steps 5 and 6 are fast and refine the spatial model / photometric prior used
    # in membership; only step 7 (GMM MCMC) is expensive and skipped via --from-trace.
    class _SkipToStep8(Exception):
        pass
    try:

        # ── 5. Spatial model (optionally iterated) ────────────────────────

        n_iter = 0 if args.fix_spatial == 'prior' else max(1, args.n_init_density_fit)
        if args.fix_spatial == 'prior':
            print('\n[5/9] --fix-spatial prior: density profile fixed at the catalogue '
                  'values; spatial model skipped')
            _sd = _spatial_dict_from_priors(priors, args.spatial_profile)
            sp = {'new_a_plummer': _sd['a'], 'new_delta_ra_center': 0.0,
                  'new_delta_dec_center': 0.0, 'new_ellipticity': _sd['ellipticity'],
                  'new_pa_deg': float(_sd['pa_deg'])}
            sp.update({f'{k}_err': 0.0 for k in list(sp)})
            print(f'  Fixed profile: a = {sp["new_a_plummer"]:.2f} arcmin '
                  f'({args.spatial_profile} scale), e = {sp["new_ellipticity"]:.3f}, '
                  f'PA = {sp["new_pa_deg"]:.1f} deg, centre = LVD')
        else:
            print(f'\n[5/9] Running spatial (density-profile) model '
                  f'({n_iter} iteration{"s" if n_iter > 1 else ""})...')

        # Raw sky positions needed to re-center offsets between iterations
        radecs_all = gaia_df[['ra', 'dec']].to_numpy()

        # Anchor the hard upper bound for a_plummer to the ORIGINAL catalog value.
        # This prevents iterated updates from gradually ratcheting the prior to
        # unphysical scales (e.g. Draco finding 100-arcmin radii).
        catalog_rhalf    = float(priors['rhalf_mean'])
        max_a_plummer_sp = catalog_rhalf * 4.0

        # Snapshot catalog spatial priors so the red "Prior" ellipses in density-
        # profile plots always reflect the original catalog values, not the
        # iteratively-absorbed updates.
        original_spatial_priors = {k: priors[k]
                                    for k in ('pa_mean', 'ellipticity_mean', 'rhalf_mean')}
        # Also snapshot the original centre so we can place the Prior ellipse at
        # the original LVD position even after the frame has been shifted.
        original_radec_center = priors['radec_center'].copy()

        # r_ell and photometric prior used for spatial model; updated between iterations
        r_ell_spatial        = r_ell.copy()
        prior_log_probs_iter = prior_log_probs_init.copy()

        for iter_idx in range(n_iter):
            is_last = (iter_idx == n_iter - 1)
            if n_iter > 1:
                print(f'\n  -- Spatial iteration {iter_idx + 1}/{n_iter} --')

            (keep_inds_sp, pos_obs_sp, _, _, log_prior_ws_sp,
             _) = prepare_obs_arrays(
                kin, priors, prior_log_probs_iter, None,
                keep, bad_rhalf, r_ell_spatial, args.n_stars_max, args.seed,
            )

            # Only fit stars with kinematics consistent with the expected dwarf PM.
            # This removes most MW contamination that would otherwise inflate a_plummer
            # in dense / contaminated fields (e.g. Draco).
            keep_subset = kin['pm_and_para_dists'][keep_inds_sp] < 2
            keep_inds_sp    = keep_inds_sp[keep_subset]
            pos_obs_sp      = pos_obs_sp[keep_subset]
            log_prior_ws_sp = log_prior_ws_sp[keep_subset]

            # Estimate f_dwarf for the spatial model from the photometric prior:
            # sum of exp(log_prior_ws[:,0]) gives the expected number of dwarf
            # members in the PM-cut sample.  This is self-consistent with the
            # sample composition without needing to extrapolate background density.
            _N_eff_sp       = float(np.sum(np.exp(log_prior_ws_sp[:, 0])))
            f_dwarf_sp_prior = float(np.clip(_N_eff_sp / max(len(log_prior_ws_sp), 1),
                                              0.001, 0.999))
            print(f'  Spatial f_dwarf prior: {f_dwarf_sp_prior:.4f}  '
                  f'(~{_N_eff_sp:.0f} / {len(log_prior_ws_sp):,} stars PM-selected)')

            spatial_model = build_spatial_model(
                pos_obs_sp, log_prior_ws_sp, kin['survey_area'], priors, bad_rhalf,
                spatial_profile=args.spatial_profile,
                max_a_plummer=max_a_plummer_sp,
                f_dwarf_prior=f_dwarf_sp_prior,
            )
            spatial_trace = run_spatial_model(
                spatial_model,
                draws=args.spatial_draws, tune=args.spatial_tune,
                chains=args.chains, seed=args.seed,
                sampler=args.sampler, sampler_threads=args.sampler_threads,
                nutpie_backend=args.nutpie_backend,
            )
            sp = extract_spatial_posterior(spatial_trace)
            print(f'  Posterior a_plummer   = {sp["new_a_plummer"]:.2f} ± {sp["new_a_plummer_err"]:.2f} arcmin')
            print(f'  Posterior ellipticity = {sp["new_ellipticity"]:.3f} ± {sp["new_ellipticity_err"]:.3f}')
            print(f'  Posterior PA          = {sp["new_pa_deg"]:.1f} ± {sp["new_pa_deg_err"]:.1f} deg')

            iter_tag = f'iter_{iter_idx + 1}' if n_iter > 1 else ''
            plot_spatial_diagnostics(spatial_trace, field, mcmc_path, tag=iter_tag)

            # Density profile plot per iteration: always compare against the original
            # catalog priors (red ellipses) so the reference is stable across iterations.
            sp_plot_tag = f'update_{iter_tag}' if iter_tag else 'update'
            _r_ell_sp = (
                compute_elliptical_r(
                    kin['radec_offsets'],
                    sp['new_delta_ra_center'], sp['new_delta_dec_center'],
                    sp['new_pa_deg'], sp['new_ellipticity'],
                    scale_deg=original_spatial_priors['rhalf_mean'] / 60.0,
                ) if not bad_rhalf
                else np.full(len(kin['radec_offsets']), np.nan)
            )
            # Prior ellipse centre in the current offset frame (non-zero only
            # when iterated centre updates have shifted the frame origin).
            _cos_dec_sp = np.cos(np.deg2rad(priors['radec_center'][1]))
            _prior_cen_sp = (
                (((original_radec_center[0] - priors['radec_center'][0])+180.0)%360.0-180.0) * _cos_dec_sp,
                (original_radec_center[1] - priors['radec_center'][1]),
            )
            plot_density_profile(
                kin['radec_offsets'], _r_ell_sp,
                original_spatial_priors, sp, result_path, tag=sp_plot_tag,
                prior_center=_prior_cen_sp,
            )

            if not is_last:
                # Absorb centre offset into priors and recompute kin positions.
                # Prior WIDTHS (rhalf_err, ellipticity_err, pa_err) are kept fixed.
                cos_dec = np.cos(np.deg2rad(priors['radec_center'][1]))
                priors['radec_center'] = np.array([
                    priors['radec_center'][0]
                        + sp['new_delta_ra_center'] / 60.0 / cos_dec,
                    priors['radec_center'][1]
                        + sp['new_delta_dec_center'] / 60.0,
                ])
                # Cap the scale radius update: don't let iterative re-centering
                # ratchet rhalf_mean beyond 3× the original catalog value.
                priors['rhalf_mean']       = min(float(sp['new_a_plummer']),
                                                 3.0 * catalog_rhalf)
                priors['ellipticity_mean'] = sp['new_ellipticity']
                priors['pa_mean']          = sp['new_pa_deg']

                # Recompute offsets from the new centre
                new_offsets = radecs_all - priors['radec_center']
                new_offsets[:, 0] = (new_offsets[:, 0] + 180.0)%360.0 - 180.0
                new_offsets[:, 0] *= np.cos(np.deg2rad(priors['radec_center'][1]))
                kin['radec_offsets'] = new_offsets

                # Recompute r_ell for the next iteration (delta already absorbed)
                r_ell_spatial = (
                    compute_elliptical_r(
                        kin['radec_offsets'], 0.0, 0.0,
                        priors['pa_mean'], priors['ellipticity_mean'],
                        scale_deg=priors['rhalf_mean'] / 60.0,
                    ) if not bad_rhalf
                    else np.full(len(kin['radec_offsets']), np.nan)
                )

                # Refit background GMM with the updated elliptical radii
                print(f'  Refitting background model ({iter_tag})...')
                *_, good_bgs_iter = compute_background_stats(
                    kin['pm_and_paras'], r_ell_spatial, kin['has_pms'],
                )
                good_bgs_iter &= ~is_qso_main
                bg_model = fit_background_model(
                    kin['pm_and_paras'], kin['pm_and_para_covs'], kin['gmags'][:, 0],
                    good_bgs_iter, n_components=args.bg_components,
                    kind=args.bg_model, n_mag_bins=args.bg_mag_bins,
                )
                print(f'  Background model: {good_bgs_iter.sum():,} background stars')
                plot_background_gmm(
                    kin['pm_and_paras'], good_bgs_iter,
                    *bg_flat_for_plot(bg_model),
                    kin['radec_offsets'], r_ell_spatial,
                    result_path, tag=iter_tag,
                    gmags=kin['gmags'], colors=kin['colors'],
                    pm_labels=pm_labels,
                )

                # Recompute photometric prior with updated background definition
                clean_sample_iter = (
                    (r_ell_spatial <= 2) & kin['has_pms']
                    & (kin['pm_and_para_dists'] <= 2) & kin['good_mags']
                    & ~is_qso_main
                )
                clean_bg_iter, _bg_thr_iter = _background_mask(
                    r_ell_spatial, kin['has_pms'], kin['good_mags'],
                )
                clean_bg_iter &= ~is_qso_main
                print(f'  Recomputing photometric prior ({iter_tag})...')
                _area_ratio_iter = None
                if not bad_rhalf and _bg_thr_iter is not None:
                    _ar = _region_areas(_cone_offset(), _cone_R,
                                        dict(delta_ra=0.0, delta_dec=0.0,
                                             pa_deg=priors['pa_mean'],
                                             ellipticity=priors['ellipticity_mean']),
                                        priors['rhalf_mean'] / 60.0,
                                        inner=(2.0,), outer=(_bg_thr_iter,))
                    _area_ratio_iter = _ar[('in', 2.0)] / max(_ar[('out', _bg_thr_iter)], 1e-12)
                (prior_log_probs_iter, color_profiles_iter,
                 _m_plot, _b_plot, _) = _cmd_prior(
                    args, kin, priors, clean_sample_iter, clean_bg_iter,
                    area_ratio=_area_ratio_iter, spatial=_spatial_dict_from_sp(
                        dict(sp, new_delta_ra_center=0.0, new_delta_dec_center=0.0)),
                    bg_model=bg_model, is_qso_main=is_qso_main, seed=args.seed,
                )
                plot_cmd_prior_diagnostics(
                    kin['gmags'], kin['rpmags'], kin['bpmags'],
                    _m_plot, _b_plot,
                    prior_log_probs_iter, color_profiles_iter,
                    result_path, tag=iter_tag,
                )

        if args.stop_after <= 5:
            print(f'Stopping after step 5.')
            return

        # ── 6. Recompute morphology and photometric prior ─────────────────────
        print('\n[6/9] Recomputing morphology and photometric prior...')

        if bad_rhalf:
            # Estimate rhalf from the confident members found with initial prior
            confident = keep & (np.exp(prior_log_probs_init) > 0.5)
            r_ell_deg = compute_elliptical_r(
                kin['radec_offsets'], 0.0, 0.0,
                priors['pa_mean'], priors['ellipticity_mean'],
                scale_deg=1.0,  # unnormalised; result is in degrees
            )
            if confident.sum() > 5:
                priors['rhalf_mean'] = float(np.nanmedian(r_ell_deg[confident]) * 60)
                priors['rhalf_err']  = 0.5 * priors['rhalf_mean']
            print(f'  Estimated rhalf_mean = {priors["rhalf_mean"]:.2f} arcmin')

        # r_ell normalized by CATALOG rhalf (for clean_sample thresholds)
        r_ell_updated = compute_elliptical_r(
            kin['radec_offsets'],
            sp['new_delta_ra_center'], sp['new_delta_dec_center'],
            sp['new_pa_deg'], sp['new_ellipticity'],
            scale_deg=priors['rhalf_mean'] / 60.0,
        )

        clean_sample = ((r_ell_updated <= 2) & kin['has_pms']
                        & (kin['pm_and_para_dists'] <= 2) & kin['good_mags']
                        & ~is_qso_main)
        clean_background, bg_thresh = _background_mask(
            r_ell_updated, kin['has_pms'], kin['good_mags'],
        )
        clean_background &= ~is_qso_main
        print(f'  clean_sample={clean_sample.sum():,}  '
              f'clean_background={clean_background.sum():,} '
              + (f'(r_ell ≥ {bg_thresh:.0f} × rhalf)'
                 if bg_thresh is not None else '(bad_rhalf fallback)'))

        # Refit background GMM with updated morphology — the spatial model may
        # have substantially changed the centre/shape estimate (e.g. NGC_300 where
        # the LVD prior is poor), meaning the initial r_ell cut might have included
        # real galaxy members in the background training set.
        print('  Refitting background model with updated morphology...')
        *_, good_backgrounds = compute_background_stats(
            kin['pm_and_paras'], r_ell_updated, kin['has_pms'],
        )
        good_backgrounds &= ~is_qso_main
        print(f'  Refined background: {good_backgrounds.sum():,} stars '
              f'(r_ell ≥ {GAIA_BG_SPATIAL_THRESHOLD:.0f} × rhalf, spatial posterior)')
        _bg_model_fit = fit_background_model(
            kin['pm_and_paras'], kin['pm_and_para_covs'], kin['gmags'][:, 0],
            good_backgrounds, n_components=args.bg_components,
            kind=args.bg_model, n_mag_bins=args.bg_mag_bins,
        )
        if args.from_trace:
            # Membership must use the background the trace was sampled with
            # (previously the refit here silently replaced it).
            _bg_model_fit = _bg_model_trace
        bg_model = _bg_model_fit
        plot_background_gmm(
            kin['pm_and_paras'], good_backgrounds,
            *bg_flat_for_plot(bg_model),
            kin['radec_offsets'], r_ell_updated,
            result_path, tag='updated',
            gmags=kin['gmags'], colors=kin['colors'],
            pm_labels=pm_labels,
        )

        _area_ratio = None
        if not bad_rhalf and bg_thresh is not None:
            _ar = _region_areas(_cone_offset(), _cone_R, _spatial_dict_from_sp(sp),
                                priors['rhalf_mean'] / 60.0,
                                inner=(2.0,), outer=(bg_thresh,))
            _area_ratio = _ar[('in', 2.0)] / max(_ar[('out', bg_thresh)], 1e-12)
        prior_log_probs, color_profiles, _m_plot, _b_plot, _cmd_train = _cmd_prior(
            args, kin, priors, clean_sample, clean_background,
            area_ratio=_area_ratio, spatial=_spatial_dict_from_sp(sp),
            bg_model=bg_model, is_qso_main=is_qso_main, seed=args.seed,
        )

        plot_cmd_prior_diagnostics(
            kin['gmags'], kin['rpmags'], kin['bpmags'],
            _m_plot, _b_plot,
            prior_log_probs, color_profiles,
            result_path, tag='updated',
        )

        if args.stop_after <= 6:
            print(f'Stopping after step 6.')
            return

        # ── 7. Prepare GMM data and run ───────────────────────────────────────
        if args.from_trace:
            raise _SkipToStep8()
        print('\n[7/9] Running full GMM...')
        joint_P = None
        if args.likelihood == 'joint':
            if bad_rhalf or _area_ratio is None:
                raise SystemExit('--likelihood joint needs a catalogue half-light radius')
            if args.bp3m_dir is not None:
                raise SystemExit('--likelihood joint does not support --bp3m-dir yet')
            _qso = None
            if y_obs_qso is not None:
                _qso = dict(y=y_obs_qso, S=S_obs_qso, gmags=gmags_qso,
                            bp=bpmags_qso_clean, rp=rpmags_qso_clean,
                            gerr=gmag_errs_qso, bperr=bpmag_errs_qso, rperr=rpmag_errs_qso,
                            log_prior_train=log_prior_qso_train_arr,
                            surf_dens=compute_qso_surface_density(
                                len(qso_clean_df), n_gaia_raw, args.qso_radius),
                            delta_init=delta_pm_sys_init,
                            ra=qso_clean_df['ra'].to_numpy(float)[_qso_ok_rows(qso_clean_df)],
                            dec=qso_clean_df['dec'].to_numpy(float)[_qso_ok_rows(qso_clean_df)])
            J = _run_joint(args, kin, priors, sp, bg_model, clean_sample, clean_background,
                           _area_ratio, r_ell_updated, bg_thresh, _cone_offset(), _cone_R,
                           is_milliquas_main, is_gaia_only_main, _qso,
                           gaia_ra_dec=(gaia_df['ra'].to_numpy(float), gaia_df['dec'].to_numpy(float)),
                           source_ids=gaia_df['source_id'].to_numpy(np.int64))
            gmm_trace = J['trace']; keep_inds = J['keep_inds']
            pos_obs, y_obs, S_obs, gmags_obs = J['pos_obs'], J['y_obs'], J['S_obs'], J['gmags_obs']
            log_prior_ws = J['log_prior_ws']; gmm_survey_area = J['survey_area']
            good_to_keep = J['sample']; joint_P = J['P']
            log_prior_qso_gmm = None
            is_hst_main_gmm = y_obs_hst_b_gmm = S_obs_hst_b_gmm = log_spatial_b_gmm = None
            hst_area_gmm = log_prior_ws_b_gmm = S_latent_hst_a_gmm = S_latent_hst_b_gmm = None
            gmags_hst_b_gmm = bp3m_b_df_gmm = _hst_b_data = None
            trace_path = os.path.join(result_path, f'{field}_trace.nc')
            try:
                _sanitize_trace_attrs(gmm_trace)
                gmm_trace.to_netcdf(trace_path)
                print(f'  Trace saved → {trace_path}')
            except Exception as _e:
                print(f'  WARNING: trace save failed: {_e}')
            if args.stop_after <= 7:
                print('Stopping after step 7.')
                return
            raise _SkipToStep8()
        GMM_MAX_R_ELL = 7.0   # selection radius in units of rhalf
        (keep_inds, pos_obs, y_obs, S_obs,
         log_prior_ws, good_to_keep) = prepare_obs_arrays(
            kin, priors, prior_log_probs, None,
            keep, bad_rhalf, r_ell_updated, args.n_stars_max, args.seed,
            max_r_ell=GMM_MAX_R_ELL,
        )

        # --- BP3M injection at step 7 ---
        # Group A: Gaia stars also in BP3M → substitute y_obs/S_obs with BP3M values.
        # Group B: BP3M-only stars (G > 20.7, not in gaia_df) → separate dataset.
        # In latent mode (v2): use conditional means + C_vT; build S_latent padding.
        is_hst_main_gmm       = None
        y_obs_hst_b_gmm       = None
        S_obs_hst_b_gmm       = None
        log_spatial_b_gmm     = None
        log_prior_ws_b_gmm    = None
        hst_area_gmm          = None
        gmags_hst_b_gmm       = None
        hst_pm_sys_init       = None
        bp3m_b_df_gmm         = None
        hst_b_pos_gmm         = None   # sky offsets for Group B (for plots)
        hst_b_prior_probs_gmm = None   # P(member|CMD) for Group B (for plots)
        S_latent_hst_a_gmm    = None   # (N_gmm, 3, M) padded sensitivity (latent v2)
        S_latent_hst_b_gmm    = None   # (N_B, 3, M) Group B sensitivity (latent v2)

        _use_latent = S_pm_bp3m is not None  # True only when latent mode succeeded

        if bp3m_df is not None:
            # Build ID lookup: Gaia source_id → row index in gaia_df
            gaia_source_ids = gaia_df['source_id'].values if 'source_id' in gaia_df.columns else None
            bp3m_id_to_row  = {int(gid): i for i, gid in enumerate(bp3m_df['Gaia_id'].values)}
            if _use_latent:
                latent_id_to_row = {int(gid): i
                                    for i, gid in enumerate(latent_gaia_ids)}
            else:
                latent_id_to_row = {}

            if gaia_source_ids is not None:
                # Find which GMM stars are in BP3M (Group A mask over keep_inds)
                gmm_gaia_ids  = gaia_source_ids[keep_inds]
                hst_a_in_gmm  = np.array([int(gid) in bp3m_id_to_row
                                           for gid in gmm_gaia_ids], dtype=bool)
                is_hst_main_gmm = hst_a_in_gmm
                N_gmm = len(y_obs)

                # In latent mode, allocate padded sensitivity matrix for Group A
                if _use_latent:
                    _N_modes_a = S_pm_bp3m.shape[2]
                    S_latent_hst_a_gmm = np.zeros((N_gmm, 3, _N_modes_a))

                # Substitute y_obs / S_obs for Group A stars.
                # Latent (v2): use conditional means + C_vT_pm.
                # V1:          use marginal means + C_pm (C_obs).
                n_subst = 0
                n_chi2_rejected = 0
                _chi2_thr = args.bp3m_a_chi2_threshold
                # When galactic coords are active, y_obs is already Galactic-rotated;
                # precompute per-star rotation matrices to bring BP3M ICRS values into
                # the same frame before chi-squared comparison.
                if args.galactic_coords and _chi2_thr < np.inf:
                    _ra_gmm_chi2  = gaia_df['ra'].values[keep_inds]
                    _dec_gmm_chi2 = gaia_df['dec'].values[keep_inds]
                    _R_gmm_chi2   = galactic_pm_rotation_matrices(_ra_gmm_chi2, _dec_gmm_chi2)
                else:
                    _R_gmm_chi2 = None
                for i_gmm, gid in enumerate(gmm_gaia_ids):
                    bp3m_idx = bp3m_id_to_row.get(int(gid))
                    if bp3m_idx is None:
                        continue
                    row = bp3m_df.iloc[bp3m_idx]
                    # Chi-squared pre-filter: revert to Gaia-only if BP3M PM is
                    # inconsistent with Gaia PM within Gaia uncertainties.
                    # Uses C_gaia only (not C_bp3m) since C_bp3m depends on C_gaia.
                    # Stars with no valid Gaia PM (zero/non-finite C_gaia diagonal)
                    # always pass (nan chi2 → no rejection).
                    if _chi2_thr < np.inf:
                        _y_cmp = np.array([float(row['pmra_bp3m']),
                                           float(row['pmdec_bp3m']),
                                           float(row['parallax_bp3m'])])
                        if _R_gmm_chi2 is not None:
                            _y_cmp[:2] = _R_gmm_chi2[i_gmm] @ _y_cmp[:2]
                        chi2_i = _bp3m_gaia_chi2(y_obs[i_gmm], _y_cmp, S_obs[i_gmm])
                        if np.isfinite(chi2_i) and chi2_i > _chi2_thr:
                            is_hst_main_gmm[i_gmm] = False
                            n_chi2_rejected += 1
                            continue
                    if _use_latent:
                        lat_idx = latent_id_to_row.get(int(gid))
                        if lat_idx is not None:
                            y_obs[i_gmm] = cond_means_bp3m[lat_idx]
                            S_obs[i_gmm] = C_vT_pm_bp3m[lat_idx]
                            S_latent_hst_a_gmm[i_gmm] = S_pm_bp3m[lat_idx]
                        else:
                            # Fallback to v1 for this star if not in latent set
                            y_obs[i_gmm] = [float(row['pmra_bp3m']),
                                             float(row['pmdec_bp3m']),
                                             float(row['parallax_bp3m'])]
                            S_obs[i_gmm] = C_pm_bp3m[bp3m_idx]
                    else:
                        y_obs[i_gmm] = [float(row['pmra_bp3m']),
                                         float(row['pmdec_bp3m']),
                                         float(row['parallax_bp3m'])]
                        S_obs[i_gmm] = C_pm_bp3m[bp3m_idx]
                    n_subst += 1
                _mode_label = 'latent v2' if _use_latent else 'v1'
                _chi2_msg = (f'; {n_chi2_rejected:,} reverted to Gaia (chi2>{_chi2_thr})'
                             if n_chi2_rejected > 0 else '')
                print(f'  Group A: substituted BP3M obs for {n_subst:,} stars '
                      f'in GMM dataset ({_mode_label}){_chi2_msg}')

                # Rotate Group A BP3M values to Galactic frame if needed.
                if args.galactic_coords and np.any(is_hst_main_gmm):
                    _a_inds = np.where(is_hst_main_gmm)[0]
                    _ra_a   = gaia_df['ra'].values[keep_inds][_a_inds]
                    _dec_a  = gaia_df['dec'].values[keep_inds][_a_inds]
                    R_a     = galactic_pm_rotation_matrices(_ra_a, _dec_a)
                    y_obs[_a_inds, :2] = np.einsum('nij,nj->ni', R_a, y_obs[_a_inds, :2])
                    _S3  = S_obs[_a_inds].copy()
                    _pm  = _S3[:, :2, :2].copy()
                    _crx = _S3[:, :2,  2].copy()
                    _S3[:, :2, :2] = np.einsum('nij,njk,nlk->nil', R_a, _pm, R_a)
                    _S3[:, :2,  2] = np.einsum('nij,nj->ni',       R_a, _crx)
                    _S3[:,  2, :2] = _S3[:, :2, 2]
                    S_obs[_a_inds] = _S3
                    # Rotate latent sensitivity matrices for Group A (ICRS → Galactic)
                    if _use_latent and S_latent_hst_a_gmm is not None:
                        # R_a: (n_a, 2, 2); S[:, :2, :] rotated as R_a @ S[:, :2, :]
                        _Sa = S_latent_hst_a_gmm[_a_inds].copy()
                        _Sa[:, :2, :] = np.einsum('nij,njk->nik', R_a, _Sa[:, :2, :])
                        S_latent_hst_a_gmm[_a_inds] = _Sa

                # Group B: BP3M stars NOT in the Gaia PM catalog
                gaia_id_set = set(int(g) for g in gaia_source_ids)
            else:
                is_hst_main_gmm = None
                gaia_id_set     = set()
                print('  WARNING: source_id not in gaia_df; BP3M Group A substitution skipped '
                      '(use --redownload to refresh the Gaia cache)')

            # Build Group B from BP3M stars absent from gaia_df
            bp3m_in_gaia = np.array([int(gid) in gaia_id_set
                                      for gid in bp3m_df['Gaia_id'].values], dtype=bool)
            bp3m_b_df_gmm = bp3m_df[~bp3m_in_gaia].reset_index(drop=True)
            C_pm_b         = C_pm_bp3m[~bp3m_in_gaia]
            N_B = len(bp3m_b_df_gmm)

            if N_B > 0:
                b_ra  = bp3m_b_df_gmm['ra'].to_numpy(dtype=float)
                b_dec = bp3m_b_df_gmm['dec'].to_numpy(dtype=float)
                # Current centre: with --n-init-density-fit > 1 the Gaia offsets
                # (and sp) are relative to the re-centred priors['radec_center'].
                _rc   = priors['radec_center']
                _cos  = np.cos(np.deg2rad(_rc[1]))
                b_dx  = ((b_ra - _rc[0] + 180.0) % 360.0 - 180.0) * _cos
                b_dy  = b_dec - _rc[1]

                # Latent mode (v2): use conditional means + C_vT_pm for Group B.
                # Group B stars are a subset of bp3m_df (same filter as latent_data),
                # so nearly all will be in latent_id_to_row; fall back per-star if not.
                if _use_latent:
                    _N_modes_b = S_pm_bp3m.shape[2]
                    y_obs_hst_b_gmm = np.zeros((N_B, 3))
                    S_obs_hst_b_gmm = np.zeros((N_B, 3, 3))
                    S_latent_hst_b_gmm = np.zeros((N_B, 3, _N_modes_b))
                    for _ib, _gid in enumerate(bp3m_b_df_gmm['Gaia_id'].values):
                        _lr = latent_id_to_row.get(int(_gid), -1)
                        if _lr >= 0:
                            y_obs_hst_b_gmm[_ib] = cond_means_bp3m[_lr]
                            S_obs_hst_b_gmm[_ib] = C_vT_pm_bp3m[_lr]
                            S_latent_hst_b_gmm[_ib] = S_pm_bp3m[_lr]
                        else:
                            _brow = bp3m_id_to_row.get(int(_gid))
                            y_obs_hst_b_gmm[_ib] = [
                                float(bp3m_df.iloc[_brow]['pmra_bp3m']),
                                float(bp3m_df.iloc[_brow]['pmdec_bp3m']),
                                float(bp3m_df.iloc[_brow]['parallax_bp3m'])]
                            S_obs_hst_b_gmm[_ib] = C_pm_bp3m[_brow]
                else:
                    y_obs_hst_b_gmm = np.column_stack([
                        bp3m_b_df_gmm['pmra_bp3m'].to_numpy(dtype=float),
                        bp3m_b_df_gmm['pmdec_bp3m'].to_numpy(dtype=float),
                        bp3m_b_df_gmm['parallax_bp3m'].to_numpy(dtype=float),
                    ])
                    S_obs_hst_b_gmm = C_pm_b.copy()

                hst_b_pos_gmm   = np.column_stack([b_dx, b_dy])

                # Rotate Group B BP3M values to Galactic frame if needed.
                if args.galactic_coords:
                    R_b = galactic_pm_rotation_matrices(b_ra, b_dec)
                    y_obs_hst_b_gmm[:, :2] = np.einsum('nij,nj->ni', R_b, y_obs_hst_b_gmm[:, :2])
                    _pm  = S_obs_hst_b_gmm[:, :2, :2].copy()
                    _crx = S_obs_hst_b_gmm[:, :2,  2].copy()
                    S_obs_hst_b_gmm[:, :2, :2] = np.einsum('nij,njk,nlk->nil', R_b, _pm, R_b)
                    S_obs_hst_b_gmm[:, :2,  2] = np.einsum('nij,nj->ni',       R_b, _crx)
                    S_obs_hst_b_gmm[:,  2, :2] = S_obs_hst_b_gmm[:, :2, 2]
                    # Rotate latent sensitivity matrices for Group B
                    if _use_latent and S_latent_hst_b_gmm is not None:
                        S_latent_hst_b_gmm[:, :2, :] = np.einsum(
                            'nij,njk->nik', R_b, S_latent_hst_b_gmm[:, :2, :])

                # Fixed log spatial density from step-5 posterior medians
                b_offsets  = np.column_stack([b_dx, b_dy])
                a_deg_sp   = float(sp['new_a_plummer']) / 60.0
                q_sp       = 1.0 - float(sp['new_ellipticity'])
                r_ell_b    = compute_elliptical_r(
                    b_offsets,
                    sp['new_delta_ra_center'], sp['new_delta_dec_center'],
                    sp['new_pa_deg'], sp['new_ellipticity'],
                    scale_deg=priors['rhalf_mean'] / 60.0,
                )
                if args.spatial_profile == 'sersic':
                    log_spatial_b_gmm = (- np.log(2 * np.pi)
                                          - 2 * np.log(a_deg_sp)
                                          - np.log(q_sp)
                                          - r_ell_b / a_deg_sp)
                else:
                    log_spatial_b_gmm = (np.log(1.0 / (np.pi * a_deg_sp**2 * q_sp))
                                          - 2.0 * np.log(1.0 + r_ell_b**2 / a_deg_sp**2))

                # Photometric prior for Group B from the same KDE training set as
                # the Gaia stars (Group B rows are query-only).  Stars without BP/RP
                # photometry — most of Group B — get the uninformative 0.5.
                _b_gmags  = bp3m_b_df_gmm[['gmag',  'gmag_error' ]].to_numpy(dtype=float)
                _b_bpmags = bp3m_b_df_gmm[['bpmag', 'bpmag_error']].to_numpy(dtype=float)
                _b_rpmags = bp3m_b_df_gmm[['rpmag', 'rpmag_error']].to_numpy(dtype=float)
                gmags_hst_b_gmm = _b_gmags[:, 0]
                # Same training densities (mode, masks, weights) as the Gaia prior.
                _prior_log_probs_b = _cmd_prior_extra(
                    _cmd_train, kin, priors, _b_gmags, _b_bpmags, _b_rpmags)
                log_prior_ws_b_gmm = build_log_prior_weights(
                    _prior_log_probs_b, np.ones(N_B, dtype=bool), np.arange(N_B),
                    bad_rhalf, np.zeros(N_B, dtype=bool), N_CLUSTERS,
                )
                hst_b_prior_probs_gmm = np.exp(log_prior_ws_b_gmm[:, 0])
                print(f'  Group B photometric prior: median P(member|CMD) = '
                      f'{float(np.median(hst_b_prior_probs_gmm)):.3f}')

                # HST footprint area: occupancy of all BP3M star offsets
                all_dx = ((bp3m_df['ra'].to_numpy(dtype=float) - _rc[0] + 180.0)
                          % 360.0 - 180.0) * _cos
                all_dy = bp3m_df['dec'].to_numpy(dtype=float) - _rc[1]
                hst_area_gmm = _footprint_area(all_dx, all_dy)
                if hst_area_gmm <= 0:
                    hst_area_gmm = float(gmm_survey_area)  # fallback
                print(f'  Group B: {N_B:,} BP3M-only stars; '
                      f'HST footprint ≈ {hst_area_gmm:.4f} deg²')
            else:
                print('  Group B: no BP3M-only stars (all BP3M stars have Gaia PMs)')

        # Survey area for the GMM = area of the elliptical selection region.
        # r_ell_updated was normalised by priors['rhalf_mean']/60 deg, so the
        # selection ellipse has semi-major axis = GMM_MAX_R_ELL * rhalf_deg and
        # semi-minor axis = GMM_MAX_R_ELL * rhalf_deg * q.
        # For bad_rhalf the spatial cutoff was not applied, so use the full field.
        # Both areas are clipped to the Gaia cone: the selection ellipse can extend
        # beyond it (e.g. Boötes I), and the background annulus threshold may have
        # been lowered by the fallback in compute_background_stats.
        if bad_rhalf:
            gmm_survey_area = kin['survey_area']
            _annulus_area   = kin['survey_area']
        else:
            _bg_thr_used = float(np.floor(2 * np.nanmin(r_ell_updated[good_backgrounds])) / 2)
            _ar = _region_areas(_cone_offset(), _cone_R, _spatial_dict_from_sp(sp),
                                priors['rhalf_mean'] / 60.0,
                                inner=(GMM_MAX_R_ELL,), outer=(_bg_thr_used,))
            gmm_survey_area = _ar[('in', GMM_MAX_R_ELL)]
            _annulus_area   = max(_ar[('out', _bg_thr_used)], gmm_survey_area * 0.01)
            _q_gmm = 1.0 - sp['new_ellipticity']
            _analytic = np.pi * (GMM_MAX_R_ELL * priors['rhalf_mean'] / 60.0)**2 * _q_gmm
            print(f'  GMM survey area: {gmm_survey_area:.5f} deg² clipped to the cone '
                  f'(unclipped ellipse {_analytic:.5f}; full field {kin["survey_area"]:.4f})')
            print(f'  Background annulus (r_ell ≥ {_bg_thr_used:.1f}): {_annulus_area:.4f} deg²')

        # Estimate the field-level membership fraction from the background surface
        # density measured in the outer annulus.
        _bg_density     = good_backgrounds.sum() / _annulus_area          # stars / deg²
        _n_bg_expected  = _bg_density * gmm_survey_area
        f_dwarf_prior   = float(np.clip(
            1.0 - _n_bg_expected / max(len(y_obs), 1), 0.001, 0.999))
        print(f'  f_dwarf prior:   {f_dwarf_prior:.4f}  '
              f'(~{f_dwarf_prior * len(y_obs):.0f} / {len(y_obs):,} stars expected as members)')

        # Per-source QSO prior for the GMM stars (3-class model).
        log_prior_qso_gmm = None
        f_qso_prior_gmm   = None
        log_qso_photo_all = None
        if args.qso_correction and bpmags_qso_clean is not None:
            log_qso_photo_all = compute_qso_photometric_prior(
                kin['gmags'], kin['rpmags'], kin['bpmags'],
                gmags_qso, rpmags_qso_clean, bpmags_qso_clean,
                qso_gmag_errs=gmag_errs_qso,
                qso_bpmag_errs=bpmag_errs_qso,
                qso_rpmag_errs=rpmag_errs_qso,
            )
            log_prior_qso_gmm = (log_qso_photo_all + log_prior_qso_src)[keep_inds]

            qso_surf_dens   = compute_qso_surface_density(len(qso_clean_df),
                                                           n_gaia_raw, args.qso_radius)
            n_qso_expected  = qso_surf_dens * gmm_survey_area
            f_qso_prior_gmm = float(np.clip(n_qso_expected / max(len(y_obs), 1), 0.001, 0.5))
            print(f'  QSO surface density: {qso_surf_dens:.2f} /deg²  →  '
                  f'f_qso prior = {f_qso_prior_gmm:.4f}')

        # QSO candidates in main catalog and wide-field photometry for plot overlay.
        _qso_pos    = kin['radec_offsets'][is_qso_main] if is_qso_main.any() else None
        _qso_pms    = kin['pms'][is_qso_main]           if is_qso_main.any() else None
        _qso_priors = (np.exp(log_prior_qso_src[is_qso_main])
                       if is_qso_main.any() else None)
        _qso_cmd_c  = ((bpmags_qso_clean - rpmags_qso_clean)
                       if bpmags_qso_clean is not None and rpmags_qso_clean is not None
                       else None)

        # Build Group-B overlay dict for population summary figures.
        # y_obs_hst_b_gmm already contains BP3M PMs (Galactic-rotated if needed).
        _hst_b_data = None
        if hst_b_pos_gmm is not None and bp3m_b_df_gmm is not None:
            _hst_b_data = {
                'pos':    hst_b_pos_gmm,
                'pms':    y_obs_hst_b_gmm[:, :2],
                'colors': bp3m_b_df_gmm['bp_rp'].to_numpy(dtype=float),
                'gmags':  bp3m_b_df_gmm['gmag'].to_numpy(dtype=float),
                'probs':  hst_b_prior_probs_gmm,   # P(member|CMD) from KDE
            }

        plot_pre_gmm(
            pos_obs, y_obs,
            kin['colors'], kin['gmags'], keep_inds,
            log_prior_ws, priors['mean_pm'], result_path,
            pm_labels=pm_labels,
            qso_pos=_qso_pos, qso_pms=_qso_pms,
            qso_prior_probs=_qso_priors,
            qso_cmd_colors=_qso_cmd_c, qso_cmd_gmags=gmags_qso,
            hst_b_data=_hst_b_data,
        )

        if log_qso_photo_all is not None and gmags_qso is not None:
            plot_qso_cmd_prior_diagnostics(
                kin['gmags'], kin['rpmags'], kin['bpmags'],
                log_qso_photo_all, log_prior_qso_src,
                gmags_qso, rpmags_qso_clean, bpmags_qso_clean,
                result_path,
            )

        gmags_obs = kin['gmags'][keep_inds, 0]
        if args.qso_correction and not args.no_qso_aberration and not args.galactic_coords:
            from utils import secular_aberration_pm
            _qso_drift_main = np.column_stack(secular_aberration_pm(
                gaia_df['ra'].to_numpy(float)[keep_inds], gaia_df['dec'].to_numpy(float)[keep_inds]))
            if qso_clean_df is not None:
                _ok = _qso_ok_rows(qso_clean_df)
                _qso_drift_train = np.column_stack(secular_aberration_pm(
                    qso_clean_df['ra'].to_numpy(float)[_ok], qso_clean_df['dec'].to_numpy(float)[_ok]))
            print('  QSO expected PM = secular aberration drift (bp3m convention)')
        if y_obs_qso is not None:
            print(f'  Passing {len(y_obs_qso):,} wide-field QSOs to GMM (delta_pm_sys constraint)')
        if log_prior_qso_gmm is not None:
            print(f'  3-class GMM: per-source QSO prior enabled')
        if _use_latent:
            print(f'  Z-latent mode: {S_pm_bp3m.shape[2]} image-transformation modes')
        gmm_model = build_gmm_model(
            pos_obs, y_obs, S_obs, log_prior_ws, gmm_survey_area,
            priors, sp,
            bg_model=bg_model,
            gmags_obs=gmags_obs,
            spatial_profile=args.spatial_profile,
            f_dwarf_prior=f_dwarf_prior,
            y_obs_qso=y_obs_qso, S_obs_qso=S_obs_qso, gmags_qso=gmags_qso,
            delta_pm_sys_init=delta_pm_sys_init,
            log_prior_qso=log_prior_qso_gmm, f_qso_prior=f_qso_prior_gmm,
            log_prior_qso_train=log_prior_qso_train_arr,
            is_hst_main=is_hst_main_gmm,
            y_obs_hst_b=y_obs_hst_b_gmm,
            S_obs_hst_b=S_obs_hst_b_gmm,
            log_spatial_hst_b=log_spatial_b_gmm,
            hst_area=hst_area_gmm,
            log_prior_ws_hst_b=log_prior_ws_b_gmm,
            hst_pm_sys_init=hst_pm_sys_init,
            S_latent_hst_a=S_latent_hst_a_gmm,
            S_latent_hst_b=S_latent_hst_b_gmm,
            gmags_hst_b=gmags_hst_b_gmm,
            fixed_spatial=(None if args.fix_spatial == 'free' else sp),
            qso_drift=_qso_drift_main, qso_drift_train=_qso_drift_train,
        )
        if args.fix_spatial != 'free':
            print(f'  Density profile FIXED in the GMM ({args.fix_spatial}): '
                  f'a = {sp["new_a_plummer"]:.2f}, e = {sp["new_ellipticity"]:.3f}, '
                  f'PA = {sp["new_pa_deg"]:.1f}, Δcentre = ({sp["new_delta_ra_center"]:.2f}, '
                  f'{sp["new_delta_dec_center"]:.2f}) arcmin')
        gmm_trace = run_gmm_model(
            gmm_model,
            draws=args.draws, tune=args.tune,
            chains=args.chains, seed=args.seed,
            sampler=args.sampler, sampler_threads=args.sampler_threads,
                nutpie_backend=args.nutpie_backend,
        )

        # Compute good_to_keep for plots — needs ~is_qso_main so done here
        # after all QSO/membership masks are finalised.  Saved in constant_data
        # so --from-trace can reconstruct it without re-running steps 5–6.
        good_to_keep = (np.isfinite(kin['pms'][:, 0])
                        & np.isfinite(prior_log_probs)
                        & ~is_qso_main)

        # Store observed data and pre-fit background GMM for portability.
        # Extra arrays allow --from-trace to skip steps 5–7 entirely.
        _const = {
            'y_obs':        y_obs,
            'pos_obs':      pos_obs,
            'S_obs':        S_obs,
            'log_prior_ws': log_prior_ws,
            'gmags_obs':    gmags_obs,
            'bg_means':     bg_model['means'],
            'bg_covs':      bg_model['covs'],
            'bg_weights':   bg_model['weights'],
            'bg_edges':     np.nan_to_num(bg_model['edges'], posinf=99.0, neginf=-99.0),
            'bg_convolve':  np.array([int(bg_model['convolve'])]),
            'bg_S_typical': bg_model['S_typical'],
            # arrays needed by --from-trace to reconstruct steps 8–9 state
            'keep_inds':       keep_inds,
            'gmm_survey_area': np.array([gmm_survey_area]),
            'is_qso_main':     is_qso_main.astype(np.int8),
            'good_to_keep':    good_to_keep.astype(np.int8),
        }
        # QSO arrays (only when --qso-correction)
        if y_obs_qso is not None:
            _const['y_obs_qso']           = y_obs_qso
            _const['S_obs_qso']           = S_obs_qso
            _const['gmags_qso']           = gmags_qso
        if log_prior_qso_gmm is not None:
            _const['log_prior_qso_gmm']   = log_prior_qso_gmm
        if bpmags_qso_clean is not None:
            _const['bpmags_qso_clean']    = bpmags_qso_clean
            _const['rpmags_qso_clean']    = rpmags_qso_clean
        if _pos_obs_qso_train is not None:
            _const['pos_obs_qso_train']   = _pos_obs_qso_train
        if log_prior_qso_train_arr is not None:
            _const['log_prior_qso_train'] = log_prior_qso_train_arr
        if is_milliquas_main.any() or is_gaia_only_main.any():
            _const['is_milliquas_main']   = is_milliquas_main.astype(np.int8)
            _const['is_gaia_only_main']   = is_gaia_only_main.astype(np.int8)
        # HST/BP3M arrays (only when --bp3m-dir)
        if is_hst_main_gmm is not None:
            _const['is_hst_main_gmm']     = is_hst_main_gmm.astype(np.int8)
        if y_obs_hst_b_gmm is not None:
            _const['y_obs_hst_b']         = y_obs_hst_b_gmm
            if gmags_hst_b_gmm is not None:
                _const['gmags_hst_b']     = gmags_hst_b_gmm
            _const['S_obs_hst_b']         = S_obs_hst_b_gmm
            _const['log_spatial_hst_b']   = log_spatial_b_gmm
            _const['hst_area']            = np.array([hst_area_gmm if hst_area_gmm else 0.0])
            _const['log_prior_ws_hst_b']  = log_prior_ws_b_gmm
            # Group B plot arrays (sky offset, PMs, colours, photometry, prior)
            _const['hst_b_pos']           = hst_b_pos_gmm
            _const['hst_b_pms']           = y_obs_hst_b_gmm[:, :2]
            if bp3m_b_df_gmm is not None:
                _const['hst_b_colors']    = bp3m_b_df_gmm['bp_rp'].to_numpy(dtype=float)
                _const['hst_b_gmags']     = bp3m_b_df_gmm['gmag'].to_numpy(dtype=float)
            if hst_b_prior_probs_gmm is not None:
                _const['hst_b_prior_probs'] = hst_b_prior_probs_gmm
            # Group B CSV columns
            if bp3m_b_df_gmm is not None:
                _const['hst_b_gaia_id']       = bp3m_b_df_gmm['Gaia_id'].to_numpy()
                _const['hst_b_ra']            = bp3m_b_df_gmm['ra'].to_numpy(dtype=float)
                _const['hst_b_dec']           = bp3m_b_df_gmm['dec'].to_numpy(dtype=float)
                _const['hst_b_pmra_bp3m']     = bp3m_b_df_gmm['pmra_bp3m'].to_numpy(dtype=float)
                _const['hst_b_pmdec_bp3m']    = bp3m_b_df_gmm['pmdec_bp3m'].to_numpy(dtype=float)
                _const['hst_b_parallax_bp3m'] = bp3m_b_df_gmm['parallax_bp3m'].to_numpy(dtype=float)
                _const['hst_b_n_hst_used']    = bp3m_b_df_gmm['n_hst_used'].to_numpy(dtype=float)
        if S_latent_hst_a_gmm is not None:
            _const['S_latent_hst_a']      = S_latent_hst_a_gmm
        if S_latent_hst_b_gmm is not None:
            _const['S_latent_hst_b']      = S_latent_hst_b_gmm
        _const_ds = _arrays_to_dataset(_const)
        try:
            gmm_trace.add_groups({'constant_data': _const_ds})
        except AttributeError:
            # Newer ArviZ returns xarray.DataTree which uses item assignment
            gmm_trace['constant_data'] = _const_ds

        # nutpie stores sampler settings as dict attrs which NetCDF cannot serialise.
        # Convert any dict-valued attrs to JSON strings across all trace groups.
        import json as _json
        def _fix_attrs(obj):
            if hasattr(obj, 'attrs'):
                for _k, _v in list(obj.attrs.items()):
                    if isinstance(_v, dict):
                        obj.attrs[_k] = _json.dumps(_v)
        if hasattr(gmm_trace, 'groups'):          # InferenceData
            _fix_attrs(gmm_trace)
            for _g in gmm_trace.groups():
                _fix_attrs(getattr(gmm_trace, _g, None))
        elif hasattr(gmm_trace, 'subtree'):       # xarray DataTree
            for _node in gmm_trace.subtree:
                _fix_attrs(_node)
                if hasattr(_node, 'ds') and _node.ds is not None:
                    _fix_attrs(_node.ds)

        trace_path = os.path.join(result_path, f'{field}_trace.nc')
        _trace_saved = False
        _save_errors = []
        # Try engines in order of preference; DataTree needs netCDF4 or h5netcdf
        # for NETCDF4 format (required for multi-group files).
        for _engine in [None, 'h5netcdf', 'netcdf4']:
            try:
                _kw = {} if _engine is None else {'engine': _engine}
                gmm_trace.to_netcdf(trace_path, **_kw)
                _trace_saved = True
                break
            except Exception as _e:
                _save_errors.append(f'  engine={_engine!r}: {_e}')
        if not _trace_saved:
            # Last resort: save as zarr
            _zarr_path = trace_path.replace('.nc', '.zarr')
            try:
                gmm_trace.to_zarr(_zarr_path)
                print(f'  WARNING: NetCDF save failed. Trace saved as zarr → {_zarr_path}')
                trace_path = _zarr_path
                _trace_saved = True
            except Exception as _e:
                _save_errors.append(f'  zarr: {_e}')
                print(f'  ERROR: could not save trace. All engines failed:')
                for _msg in _save_errors:
                    print(_msg)
        if _trace_saved and trace_path.endswith('.nc'):
            print(f'  Trace saved → {trace_path}')

        if args.stop_after <= 7:
            print(f'Stopping after step 7.')
            return


    except _SkipToStep8:
        pass

    # ── 8. Posterior summary and diagnostic plots ─────────────────────────
    print('\n[8/9] Saving diagnostic plots...')
    gmm_sp = extract_gmm_posterior(gmm_trace)

    # Density profile: prior vs GMM posterior
    r_ell_gmm = compute_elliptical_r(
        kin['radec_offsets'],
        gmm_sp['new_delta_ra_center'], gmm_sp['new_delta_dec_center'],
        gmm_sp['new_pa_deg'], gmm_sp['new_ellipticity'],
        scale_deg=priors['rhalf_mean'] / 60.0,
    )
    _cos_dec_gmm = np.cos(np.deg2rad(priors['radec_center'][1]))
    _prior_cen_gmm = (
        (original_radec_center[0] - priors['radec_center'][0]) * _cos_dec_gmm,
        (original_radec_center[1] - priors['radec_center'][1]),
    )
    plot_density_profile(
        kin['radec_offsets'], r_ell_gmm,
        priors, gmm_sp, result_path, tag='posterior',
        prior_center=_prior_cen_gmm,
    )

    plot_all_diagnostics(gmm_trace, field, mcmc_path)

    if args.stop_after <= 8:
        print(f'Stopping after step 8.')
        return

    # Print posterior PM summary
    _post9 = gmm_trace.posterior
    if hasattr(_post9, 'ds'):
        _post9 = _post9.ds
    mu_d_post = np.nanmedian(
        np.array(_post9['mu_dwarf']).reshape(-1, 3), axis=0
    )
    mu_d_cov  = np.cov(
        np.array(_post9['mu_dwarf']).reshape(-1, 3), rowvar=False
    )
    mu_d_err  = np.sqrt(np.diag(mu_d_cov))
    lbl0, lbl1 = pm_labels
    print(f'  Posterior PM (dwarf): '
          f'{lbl0} = {mu_d_post[0]:.4f} ± {mu_d_err[0]:.4f}  '
          f'{lbl1} = {mu_d_post[1]:.4f} ± {mu_d_err[1]:.4f}  '
          f'ϖ = {mu_d_post[2]:.5f} ± {mu_d_err[2]:.5f}  mas(/yr)')

    # ── 9. Membership probabilities and final plots ───────────────────────
    print('\n[9/9] Computing per-star membership probabilities...')
    # _pos_obs_qso_train was computed early (step-1 QSO block) and saved to
    # constant_data.  In --from-trace mode it is restored from constant_data.
    # No recomputation needed here.

    if args.from_trace and args.likelihood == 'joint':
        raise SystemExit('--from-trace is not supported with --likelihood joint yet')
    if joint_P is not None:
        # Joint model: probabilities already computed from the model's own terms.
        mem_result = (joint_P[:, 0], None, joint_P[:, 1], joint_P[:, 2])
    else:
        mem_result = compute_membership_probs(
            gmm_trace, y_obs, pos_obs, S_obs, log_prior_ws,
            gmm_survey_area,
            bg_model=bg_model,
            gmags_obs=gmags_obs,
            log_prior_qso=log_prior_qso_gmm,
            spatial_profile=getattr(args, 'spatial_profile', 'sersic'),
            n_samples=args.n_member_samples,
            seed=args.seed,
            y_obs_qso_train=y_obs_qso,
            S_obs_qso_train=S_obs_qso,
            pos_obs_qso_train=_pos_obs_qso_train,
            log_prior_qso_train=log_prior_qso_train_arr,
            gmags_qso_train=gmags_qso,
            is_hst_main=is_hst_main_gmm,
            y_obs_hst_b=y_obs_hst_b_gmm,
            S_obs_hst_b=S_obs_hst_b_gmm,
            log_spatial_hst_b=log_spatial_b_gmm,
            hst_area=hst_area_gmm,
            log_prior_ws_hst_b=log_prior_ws_b_gmm,
            S_latent_hst_a=S_latent_hst_a_gmm,
            S_latent_hst_b=S_latent_hst_b_gmm,
            gmags_hst_b=gmags_hst_b_gmm,
            qso_drift=_qso_drift_main, qso_drift_train=_qso_drift_train,
        )
    # The last element is always p_dwarf_hst_b_final (or None) when --bp3m-dir is set.
    has_hst_b_mem = (y_obs_hst_b_gmm is not None and len(y_obs_hst_b_gmm) > 0)
    if has_hst_b_mem:
        p_dwarf_hst_b_final = mem_result[-1]
        mem_result = mem_result[:-1]
    else:
        p_dwarf_hst_b_final = None

    has_qso_mem       = len(mem_result) >= 4
    has_qso_train_mem = len(mem_result) == 5
    if has_qso_mem:
        final_probs, p_dwarf_samps, p_background_samps, p_qso_samps = mem_result[:4]
        final_qso_probs       = (joint_P[:, 2] if joint_P is not None
                                 else np.mean(p_qso_samps, axis=0))
        qso_train_final_probs = mem_result[4] if has_qso_train_mem else None
    else:
        final_probs, p_dwarf_samps, p_background_samps = mem_result
        final_qso_probs       = None
        p_qso_samps           = None
        qso_train_final_probs = None

    n_members = (final_probs > args.membership_threshold).sum()
    if injected_ids is not None:
        _ids_gmm = gaia_df['source_id'].to_numpy(dtype=np.int64)[keep_inds]
        _inj = np.array([int(i) in injected_ids for i in _ids_gmm])
        _r_inj = r_ell_updated[keep_inds][_inj]
        _p = final_probs[_inj]
        print(f'  NULL TEST: {_inj.sum()} injected non-members in the GMM sample: '
              f'mean P = {_p.mean():.3f}, ΣP = {_p.sum():.1f}, '
              f'P>0.5: {np.mean(_p > 0.5):.3f}, P>0.95: {np.mean(_p > 0.95):.3f}')
        import pandas as pd
        pd.DataFrame({'source_id': _ids_gmm[_inj], 'r_ell': _r_inj,
                      'gmag': gmags_obs[_inj], 'prior_P_cmd': np.exp(log_prior_ws[_inj, 0]),
                      'P_member': _p}).to_csv(
            os.path.join(result_path, 'injection_null_test.csv'), index=False)
    print(f'  {n_members:,} members at P > {args.membership_threshold}  '
          f'(Σ P = {final_probs.sum():.1f} expected members in the fitted sample)')
    # Per-star table (both likelihoods): posterior-mean class probabilities.
    import pandas as pd
    _mem = pd.DataFrame({
        'source_id': gaia_df['source_id'].to_numpy(dtype=np.int64)[keep_inds],
        'ra': gaia_df['ra'].to_numpy()[keep_inds], 'dec': gaia_df['dec'].to_numpy()[keep_inds],
        'gmag': kin['gmags'][keep_inds, 0], 'bp_rp': kin['colors'][keep_inds, 0],
        'r_ell': r_ell_updated[keep_inds],
        'P_prior_dwarf': np.exp(log_prior_ws[:, 0]),
        'P_dwarf': final_probs,
    })
    if final_qso_probs is not None:
        _mem['P_qso'] = final_qso_probs
    _mem.to_csv(os.path.join(result_path, 'membership.csv'), index=False)
    print(f'  Per-star probabilities → {os.path.join(result_path, "membership.csv")}; '
          f'P_prior_dwarf = ' + ('P(dwarf | position, CMD, flag) before kinematics'
                                 if joint_P is not None else
                                 'CMD-only equal-odds ratio m/(m+b)'))
    if final_qso_probs is not None:
        n_qso_members = (final_qso_probs > args.membership_threshold).sum()
        print(f'  {n_qso_members:,} sources classified as QSOs at P > {args.membership_threshold}')

    # good_to_keep was computed in step 7 (normal mode) or loaded from
    # constant_data (--from-trace).  Either way it is already set correctly.

    # For Group A stars: replace Gaia PMs with BP3M PMs in the VPD.
    pms_for_plot = kin['pms'].copy()
    if is_hst_main_gmm is not None and np.any(is_hst_main_gmm):
        _a_inds = np.where(is_hst_main_gmm)[0]
        pms_for_plot[keep_inds[_a_inds]] = y_obs[_a_inds, :2]

    # Attach posterior membership probabilities to the Group B overlay.
    _hst_b_final_data = None
    if _hst_b_data is not None and p_dwarf_hst_b_final is not None:
        _hst_b_final_data = dict(_hst_b_data, probs=p_dwarf_hst_b_final)

    plot_final_membership(
        kin['radec_offsets'], pms_for_plot,
        kin['colors'], kin['gmags'],
        keep_inds, good_to_keep,
        final_probs, mu_d_post,
        result_path,
        pm_labels=pm_labels,
        final_qso_probs=final_qso_probs,
        hst_b_data=_hst_b_final_data,
    )

    if has_qso_mem:
        plot_qso_membership_diagnostics(
            kin['radec_offsets'], kin['pms'],
            kin['colors'], kin['gmags'],
            keep_inds,
            final_qso_probs,
            is_milliquas_main, is_gaia_only_main,
            result_path,
            pm_labels=pm_labels,
            qso_train_radec=_pos_obs_qso_train,
            y_obs_qso=y_obs_qso,
            qso_train_gmags=gmags_qso,
            qso_train_bpmags=bpmags_qso_clean,
            qso_train_rpmags=rpmags_qso_clean,
            qso_train_probs=qso_train_final_probs,
        )

    # Save Group B membership to a separate CSV
    if p_dwarf_hst_b_final is not None and bp3m_b_df_gmm is not None:
        import pandas as pd
        n_b_members = (p_dwarf_hst_b_final > args.membership_threshold).sum()
        print(f'  Group B: {n_b_members:,} / {len(p_dwarf_hst_b_final):,} members '
              f'at P > {args.membership_threshold}')
        bp3m_b_out = bp3m_b_df_gmm[['Gaia_id', 'ra', 'dec',
                                      'pmra_bp3m', 'pmdec_bp3m', 'parallax_bp3m',
                                      'gmag', 'n_hst_used']].copy()
        bp3m_b_out['p_member'] = p_dwarf_hst_b_final
        bp3m_b_out['is_member'] = p_dwarf_hst_b_final > args.membership_threshold
        bp3m_b_path = os.path.join(result_path, 'bp3m_group_b_membership.csv')
        bp3m_b_out.to_csv(bp3m_b_path, index=False)
        print(f'  Group B membership → {bp3m_b_path}')

    _save_run_outputs(gmm_trace, priors, pm_labels, kin,
                      clean_sample, clean_background, result_path,
                      spatial_profile=getattr(args, 'spatial_profile', 'sersic'))

    print(f'\nDone.  All outputs in {result_path}/')


if __name__ == '__main__':
    main()
