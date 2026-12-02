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
from config import popfit_data_path as _popfit_data_path   # portable build: $POPFIT_DATA paths
from config import (JOINT_MAX_SOURCES_DEFAULT, N_CLUSTERS, GAIA_BG_SPATIAL_THRESHOLD, GAIA_BG_MIN_STARS, MILLIQUAS_PATH,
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

def _rel_tag():
    import release
    return release.tag()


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
    p.add_argument('--cmd-member', choices=['selected', 'bgsub', 'crossfit', 'template', 'mixture'],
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
    p.add_argument('--mix-components', default='kde,gc_rgb,gc_blue,smc_young,smc_loop,smc_agb,smc_red,broad',
                   help='--cmd-member mixture: member CMD components (kde = the bgsub KDE, broad = the MW CMD density, the rest '
                        'templates.MIX_SOURCES); their weights are free (Dirichlet, cmd_mix_w)')
    p.add_argument('--mix-alpha', default='2,2,0.3,0.3,0.3,0.3,0.3,0.3',
                   help='Dirichlet concentrations, one per --mix-components entry (default: KDE and the old RGB template 2, '
                        'the rest 0.3 -> prior mean 5 %% each, sparse)')
    # src_v7 (user-approved 11-24, test passed 11-25 03:22): default = our own GC template (no VB21 membership lists);
    # src_v6_dmerr default was templates/gc_template_metalpoor_comp.csv (VB21-built)
    p.add_argument('--mix-gc-csv', default=_popfit_data_path('templates/gc_own_wide_1124.csv', must_exist=False),
                   help='GC component template (default: own template gc_own_wide_1124.csv)')
    p.add_argument('--mix-smc-csv', default=_popfit_data_path('templates/smc_template.csv', must_exist=False),
                   help='SMC component template (build_component_templates.py)')
    p.add_argument('--cmd-background', choices=['all', 'pm-matched'], default='all',
                   help='Background CMD training set: all outer stars (original), or only '
                        'outer stars passing the same PM cut as the member training set, '
                        'which is the population the prior actually has to separate from.')
    p.add_argument('--cmd-folds', type=int, default=5,
                   help='Number of folds for --cmd-member crossfit (default: 5)')
    p.add_argument('--member-train-min', type=int, default=None,
                   help='Minimum member CMD training stars before the training radius grows beyond 2 r_h '
                        '(default config.MEMBER_TRAIN_MIN = 50; 0 = fixed 2 r_h, the pre-2026-10-15 behaviour)')
    p.add_argument('--member-train-faint-min', type=int, default=None,
                   help='dev_1123 W1: minimum annulus-subtracted member CMD training stars in the faintest 0.5 mag '
                        'below the cone\'s 95th-percentile G; the training radius grows until it is met (purity '
                        '>= 0.5).  Default config.MEMBER_TRAIN_FAINT_MIN; 0 = pre-W1 behaviour bit for bit')
    p.add_argument('--kin-veto-sigma', type=float, default=5.0,
                   help='Stars with inflated PM+parallax Mahalanobis distance >= this from '
                        'the catalogue mean get zero prior dwarf weight (default: 5)')
    p.add_argument('--no-quality-cuts', action='store_true',
                   help='Skip the C*/astrometric-excess-noise/ipd_frac_multi_peak/galaxy-'
                        'probability cuts (RUWE < --ruwe-max is always applied)')
    p.add_argument('--ruwe-max', type=float, default=None,
                   help='Field-star RUWE cut (default 1.4; 1.2 with --strict-quality).  QSO samples keep 1.4.')
    p.add_argument('--strict-quality', action='store_true',
                   help='Clean-data arm (2026-10-12): RUWE < 1.2, astrometric_excess_noise_sig <= 1, '
                        'ipd_gof_harmonic_amplitude < 0.1, visibility_periods_used >= 10, BP+RP blended-transit '
                        'fraction <= 0.1 (field stars only; QSO samples unchanged).  Needs fresh downloads.')
    p.add_argument('--cstar-as-missing-colour', action='store_true',
                   help='Keep field stars that fail only the photometric flags (C*, and the blend fraction under '
                        '--strict-quality) with BP/RP masked (G-only CMD/flag densities) and 6p astrometry '
                        'unconditioned, instead of dropping them (LAB_NOTEBOOK 2.26).')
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
    p.add_argument('--mw-model', choices=['xd6', 'mdn'], default='xd6',
                   help='Joint likelihood MW astrometry model (with --bg-joint-cmd).  xd6: the annulus 6-D XD '
                        '(default).  mdn: sky-wide mixture density network in the solar-reflex-removed frame '
                        '(mw_mdn.py) mixed with the annulus 6-D XD as a local correction, the local fraction '
                        'chosen by held-out likelihood')
    p.add_argument('--mw-mdn-path', default=None, help='MDN model file (default config.MW_MDN_PATH)')
    p.add_argument('--max-sources', type=int, default=0,
                   help='Hard uniform subsample of the downloaded cone to at most N sources before anything '
                        'else (0 = all).  Last resort for extreme fields; prefer --max-joint-sources, which '
                        'keeps the full density for every training set and for the memberships')
    p.add_argument('--qso-sys', choices=['off', 'fixed', 'prior'], default='fixed',
                   help='QSO-calibrated all-sky systematics (qso_sys.py): magnitude-dependent PM (relative to G = 20) and '
                        'residual parallax zero point subtracted from every source; prior = also a free amplitude '
                        'qso_sys_scale ~ N(1, 0.3) on the PM part (combine with --mag-trend --mag-trend-sigma and '
                        '--plx-pop-offset for the residual freedom)')
    p.add_argument('--qso-sys-path', default=None, help='calibration npz (default config.QSO_SYS_PATH)')
    p.add_argument('--mag-trend-sigma', type=float, default=0.02, help='prior sigma of mag_trend_gamma (mas/yr/mag)')
    p.add_argument('--mag-trend-prior', default=None, metavar='MU_RA,SD_RA,MU_DEC,SD_DEC',
                   help='Population prior of mag_trend_gamma per PM component (mas/yr/mag), replacing N(0, --mag-trend-sigma): '
                        'from the other dense targets (checks_1030/trend_population.py, leave-one-out for a dense target; '
                        'LAB_NOTEBOOK 2.45)')
    p.add_argument('--bg-gradient', nargs='?', const='on', default='auto', choices=['auto', 'on', 'off'],
                   help='Joint likelihood: free planar surface-density gradient for the MW and QSO classes '
                        '(bg_grad_mw / bg_grad_qso, fractional change from the centre to the cone edge).  auto '
                        '(default) = on for cones larger than 1.5 deg; a bare --bg-gradient means on')
    p.add_argument('--auto-fix-spatial', action=argparse.BooleanOptionalAction, default=True,
                   help='Joint likelihood with --fix-spatial free: fix the density profile at the catalogue (LVD) '
                        'morphology when the member excess over the annulus density is not significant (diffuse '
                        'systems, UFDs: Crater II absorbed a halo population with a free profile)')
    p.add_argument('--thin-keep', choices=['high-purity', 'candidates'], default='high-purity',
                   help='With --max-joint-sources: sources never thinned — only the high-purity QSOs (CRF3 ∪ '
                        'MILLIQUAS; default) or every QSO candidate.  In dense fields most Gaia-only candidates '
                        'are crowded member stars (Leo II: ~114 of 124), centrally concentrated, so keeping them '
                        'all over-weights the centre (a_plummer −0.4σ in the Leo II ensemble)')
    p.add_argument('--thin-pm-box', type=float, default=0.0, metavar='CHI2',
                   help='dev_1123 huge fields: with --max-joint-sources thinning, also never thin sources within chi2 < CHI2 (3-D, '
                        'S_tot + prior width) of the LVD PM / parallax prior; exact class normalisations (see patches/thinbox_patch.py). '
                        '0 = off (default)')
    p.add_argument('--spatial-exclude-core', type=float, default=0.0, metavar='R_ARCMIN',
                   help='src_v8_dev (synthdiag_1125; candidate, not production): leave the sources within R arcmin of the cone centre out of '
                        'the joint likelihood; the profile and the MW / QSO densities are normalised over the cone minus that disc (exact '
                        'truncated likelihood), N_c become the expected counts outside it (count priors rescaled), and the core sources get '
                        'memberships from the same model terms.  0 = off (default; identical to src_v7)')
    p.add_argument('--completeness', default=None, metavar='LAW_JSON',
                   help='src_v8_dev (synthdiag_1125; candidate): multiply the member sky profile by a crowding detection fraction c(x), '
                        'normalised over the likelihood region.  LAW_JSON = a Gaia-only calibration (synthdiag_1125/completeness_law_*.json: '
                        'c(G, n) = 1 / (1 + (n / n50(G))^beta), n = median all-source n10_all at that radius); c(x) = the law averaged over '
                        'the G distribution of the member training set at the radial n10_all profile of this cone.  Needs --gaia-model v3 '
                        'with all-source n10.  Default off (identical to src_v7)')
    p.add_argument('--kinematic-only', action='store_true',
                   help='src_v9_dev (synthdiag_1125; candidate): first-pass mode for --bg-train-weight kinematic: the joint fit with only the '
                        'PM / parallax / spatial terms - CMD densities, member-CMD mixture and the flag terms neutralised (equal for every '
                        'class), the MW 6-D XD marginalised over photometry.  Off by default')
    p.add_argument('--kinematic-only-keep', choices=['none', 'cmd', 'flags'], default='none',
                   help='src_v9_dev (synthdiag_1125 split test): with --kinematic-only, keep the CMD terms (member CMD / mixture and the '
                        'photometric 6-D MW XD) or the flag terms; none (default) = the plain --kinematic-only first pass')
    p.add_argument('--bg-decontam', choices=['none', 'control'], default='none',
                   help='src_v9_dev (synthdiag_1125; candidate): control = keep the annulus as the MW training set but down-weight its '
                        'member contamination, estimated against a distant member-free control cone (decontam.py: kNN density ratio '
                        'annulus / control relative to a smooth MW ratio fitted far from the target PM locus; w = min(1, r_s / R)); '
                        'needs --decontam-dir and --decontam-cone (the control files; hard error when missing).  Off by default')
    p.add_argument('--decontam-controls', default=None, metavar='SPEC',
                   help='--bg-decontam control: 1-3 control cones "KIND@RA,DEC,R@DIR;..." with KIND = b-mirror (l, -b) | l-mirror '
                        '(-l, b) | lb-mirror (-l, -b) | direct; DIR = a control prefetch directory (gaia_dr3_<R*60>arcmin.csv.gz + '
                        'gaia_dr3_qso_5.0deg_G21.0.csv.gz + DONE).  b- and l-mirror flip mu_b (galactic) into the target frame.  Cones failing '
                        'the site rule (decontam.site_check) or the consistency test are dropped and logged; missing files = hard error')
    p.add_argument('--member-cmd-components', choices=['all', 'old'], default='all',
                   help='src_v9_dev (synthdiag_1125; candidate): old = drop the young template components (smc_young, smc_loop) from '
                        '--mix-components (with their --mix-alpha entries) for satellites without a young population.  all (default)')
    p.add_argument('--member-cmd-weight', choices=['none', 'inv-completeness'], default='none',
                   help='src_v10_dev (synthdiag_1125; candidate): inv-completeness = weight every member-region CMD training star by '
                        '1 / c(G, n10) from the --completeness law (c at the star G and the radial median all-source n10_all profile '
                        'of this cone, as --completeness uses), capped at --member-cmd-weight-cap, so the member CMD / LF is the '
                        'intrinsic one instead of the crowding-thinned inner sample.  Needs --completeness.  none (default; identical to src_v9_dev)')
    p.add_argument('--mw-flag-rate', choices=['zero-motion-drop', 'all', 'residual'], default='zero-motion-drop',
                   help='src_v11f_dev (qsodiag_1126 faint-blue flag-rate fix; candidate): MW-class CMD-conditional P(Gaia-only | x) training in the '
                        'annulus.  zero-motion-drop (default; = src_v11_dev): Gaia-only candidates with chi2_0 <= 11.34 get weight 0.  all: every '
                        'annulus Gaia-only candidate counts (the non-dwarf rate the annulus shows).  residual: as all, then the QSO class\'s '
                        'expected share is removed so no source is counted twice: p_mw(x) = (g(x) - w_q(x) theta_go) / (1 - w_q(x)), w_q = QSO share '
                        'of the non-dwarf prior (count-prior centres x CMD), theta_go = the QSO flag-rate prior centre.  Needs --flag-model cmd.')
    p.add_argument('--qso-gaiaonly-budget', action='store_true',
                   help='src_v11_dev (synth_1125 qsodiag_1126; candidate): the QSO class owns the Gaia-only candidates that the MW flag-rate '
                        'training drops (zero motion, chi2_0 <= 11.34): N_qso prior centred on n_hp + the area-scaled count of zero-motion '
                        'Gaia-only (non CRF3/MILLIQUAS) candidates in the annulus; QSO photometric density = mixture of the high-purity '
                        'training KDE and a leave-one-out KDE of those annulus candidates, weighted by the two counts; theta_qso Dirichlet '
                        'centred on the in-field ratio; printed Gaia-only budget check.  Needs --flag-model cmd.  Off (default; identical to src_v10_dev)')
    p.add_argument('--member-cmd-weight-cap', type=float, default=20.0,
                   help='src_v10_dev: maximum 1 / c weight for --member-cmd-weight inv-completeness (default 20)')
    p.add_argument('--bg-annulus-tail', type=float, default=None, metavar='NMAX',
                   help='src_v13t_dev (synthdiag_1125; option 2, candidate): start the MW / annulus training region at the smallest '
                        'r_ell >= the default threshold (0.5 r_h steps) whose expected member tail inside the cone (spatial pre-fit '
                        'profile x N_d = f_dwarf x PM-selected spatial sample) is <= NMAX, keeping >= --bg-annulus-min-stars annulus '
                        'stars (else the largest threshold that keeps them).  None (default) = src_v9_dev')
    p.add_argument('--bg-annulus-threshold', type=float, default=None, metavar='T',
                   help='src_v13t2_dev: start the MW / annulus training region at r_ell >= T r_h (explicit; alternative to --bg-annulus-tail, '
                        'which needs a reliable pre-fit N_d).  None (default) = src_v9_dev')
    p.add_argument('--bg-annulus-min-stars', type=int, default=2000,
                   help='--bg-annulus-tail: minimum number of annulus training stars (has PM, good mags, not a QSO)')
    p.add_argument('--bg-train-weight', choices=['none', 'first-pass', 'kinematic', 'tail'], default='none',
                   help='src_v8_dev (synthdiag_1125; candidate, not production): first-pass = weight every annulus (MW) training star by '
                        '1 - P_dwarf from a first-pass fit of the same field (--first-pass-membership): MW 6-D XD, MW CMD KDE (also the '
                        "mixture's broad component), the dwarf KDE background subtraction and the MW flag rate.  Removes the bias from "
                        'member-profile tails inside the annulus (massive GCs).  kinematic (src_v9_dev) = weight by the MW-class '
                        'responsibility 1 - P_dwarf - P_qso - sum P_nb of a --kinematic-only first pass (--first-pass-membership).  '
                        'none (default) = src_v7.  tail (src_v13t_dev, option 1) = weight every annulus star by 1 - P_tail, '
                        'P_tail = N_d S_d(x) K_d(y) / (N_d S_d K_d + Sigma_ann p_bg(y)) from the SPATIAL PRE-FIT (profile, f_dwarf) and '
                        'the pre-fit kinematic models (dwarf: prior PM / parallax with the pm_and_para_dists covariance; MW: bg_model) - '
                        'no joint memberships (non-circular)')
    p.add_argument('--first-pass-membership', default=None, metavar='CSV',
                   help='with --bg-train-weight first-pass: membership.csv of the first-pass fit (source_id, P_dwarf); every annulus '
                        'training star of the fitted sample must be in it (hard error otherwise)')
    p.add_argument('--max-joint-sources', type=int, default=JOINT_MAX_SOURCES_DEFAULT,
                   help='Joint likelihood: evaluate it on a uniform random subset of at most N sources '
                        '(0 = all; default %(default)s).  CMD / flag / MW-background training and count '
                        'priors use the full cone, the normalisation is rescaled exactly, and the left-out '
                        'sources get memberships from the same model (membership.csv in_likelihood_fit)')
    p.add_argument('--pseudocolour-conditioning', choices=['mean-preserving', 'median-centred', 'full', 'off'], default='mean-preserving',
                   help='6p astrometry conditioned on the photometric colour (data.condition_6p_on_colour). '
                        'mean-preserving (default): removes the per-star pseudocolour coupling without moving the 6p '
                        'mean; full: also shifts the mean (depends on the colour reference); off')
    p.add_argument('--release', choices=['dr3', 'dr4'], default='dr3',
                   help='Gaia data release (dr4 branch).  dr3 (default): unchanged frozen behaviour.  dr4: local mirror, '
                        'main AGIS 6p rows, tentative_parallax_bias, 6p colour conditioning off, cuts from --dr4-cuts '
                        '(release.py; HANDOFF_CCA_DR4.md §4)')
    p.add_argument('--exclude-nss', action='store_true',
                   help='drop stars with a DR4 non-single-star solution (all_source_flags.non_single_star > 0); dr4 only')
    p.add_argument('--dr4-cuts', default=None, metavar='JSON',
                   help='--release dr4: user-approved DR4 quality thresholds and C* trend (release.DR4_CUT_KEYS); '
                        'any cut needed and missing is a hard error')
    p.add_argument('--pm6p-offset', type=float, default=0.02,
                   help='Prior sigma (mas/yr) of a population PM offset for 6p members (constrained by the 5p '
                        'members); 0 disables')
    p.add_argument('--plx-pop-offset', type=float, default=0.025,
                   help='Prior sigma (mas) of a population parallax offset for the dwarf class (Gaia parallax '
                        'systematic floor for these stars), used without --gp-systematics; 0 disables. Stops a tight '
                        'distance prior leaking parallax systematics into the PM via parallax-PM correlations')
    p.add_argument('--plx-pop-offset-gp', action='store_true',
                   help='Also use the population parallax offset with --gp-systematics')
    p.add_argument('--rotation', action='store_true',
                   help='Joint likelihood, NGC 55 / 300 / 3109: disk rotation model (rotation.py) — HI tilted rings, '
                        'two stellar populations (f_young, f_old = r f_young), depth averaging, global ΔPA / Δi')
    p.add_argument('--rotation-thin', action='store_true', help='Rotation model without the depth average')
    p.add_argument('--control-cone', default=None, metavar='RA,DEC,R',
                   help='src_v7, for targets with no annulus inside the cone (LMC, Sgr dSph): train the field (MW) model - CMD '
                        'density, flag rates, 6-D XD, count-prior density - on this Gaia-only CONTROL cone (deg) instead of the '
                        'r_ell annulus.  Needs --control-dir.  Default off')
    p.add_argument('--control-dir', default=None, metavar='DIR',
                   help='--control-cone: prefetch directory of the control cone (gaia_dr3_<R*60>arcmin.csv.gz + .n10all.csv.gz, '
                        'gaia_dr3_qso_5.0deg_G21.0.csv.gz [the --qso-gmax tag rule] + .ipdmp.csv.gz, DONE); a missing file is an error')
    p.add_argument('--control-bg-sys', type=float, default=0.3,
                   help='--control-cone: fractional systematic of the background density transferred from the control cone '
                        '(dwarf count prior; the in-cone annulus uses 0.1).  Default 0.3')
    p.add_argument('--rotation-params', default=None, metavar='JSON',
                   help='src_v7: with --rotation, read the tilted-ring and disk parameters of this field from JSON (keyed by the field '
                        'name; ra_cen, dec_cen, d_kpc, tilted_ring [[r_arcsec, V, PA, inc]], h_z_kpc, R_d_kpc, colour_split; all '
                        'required) instead of the built-in NGC 55 / 300 / 3109 / M31 / M33 table.  Default off = built-in table')
    p.add_argument('--mag-trend', action='store_true',
                   help='Joint likelihood: fit a linear dependence of the dwarf mean PM on G, '
                        'mu(G) = mu_dwarf + gamma (G - 20) (gamma ~ N(0, 0.02 mas/yr/mag)); mu_dwarf is then '
                        'the PM at G = 20 and gamma measures magnitude-dependent systematics')
    p.add_argument('--self-lvd-key', default=None, metavar='KEYS',
                   help='dev_1123 W4: comma list of LVD keys that ARE the target (custom --priors-json fields such as M31 = m_031, '
                        'M33 = m_033): excluded from the neighbour classes with their own clusters; hosted systems (M32, NGC 205) stay')
    p.add_argument('--halo-class', default=None, metavar='KEYS',
                   help='dev_1123 W4: comma list of LVD keys whose diffuse halo crosses the cone (NGC 185: m_031): each adds a class '
                        'with a UNIFORM sky density, the target\'s member CMD density and flags, the LVD PM of KEY (sd --halo-pm-sd), '
                        'parallax 1/d and sigma_int --halo-sigma-v / 4.74 d; ln N ~ N(ln 20, 2.5)')
    p.add_argument('--bg-host-shape', default=None, metavar='JSON',
                   help='src_v12h_dev (S10 host fix, arm G): JSON from synthdiag_1125/tools/host_inputs.py; the MW class sky density '
                        'becomes uniform(+gradient) x (1 + A s) with s the fixed M31 profile (cone mean 1) and A ~ HalfNormal(10)')
    p.add_argument('--host-class-file', default=None, metavar='JSON',
                   help='src_v12h_dev (S10 host fix, arm H): JSON from synthdiag_1125/tools/host_inputs.py; adds an M31 host class '
                        '(sky = fixed M31 profile, CMD = background-subtracted KDE of M31-consistent stars in a control region, '
                        'flags = dwarf CMD-conditional, PM / parallax / sigma_int / ln N priors from the JSON)')
    p.add_argument('--halo-pm-sd', type=float, default=0.05, help='--halo-class: prior sd of the halo-class mean PM (mas/yr)')
    p.add_argument('--halo-sigma-v', type=float, default=100.0, help='--halo-class: 1-D velocity dispersion (km/s)')
    p.add_argument('--no-neighbours', action='store_true',
                   help='Joint likelihood: do not add classes for other LVD systems (dwarfs, clusters) '
                        'that overlap the cone (default: each gets a class with its LVD sky profile)')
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
    p.add_argument('--gp-kernel', choices=['vb21', 'crf3', 'crf3g'], default='vb21',
                   help='Correlated-systematics kernel for --gp-systematics: vb21 (Vasiliev & Baumgardt 2021) or '
                        'crf3 (fitted to Gaia-CRF3 QSOs, PM amplitude scaling with G; gp_sys.kernel_set)')
    p.add_argument('--gp-kernel-path', default=None,
                   help='crf3g kernel JSON for --gp-kernel crf3g (default gp_sys.CRF3G_KERNEL_PATH = v1).  The v2 kernel '
                        '(pop_fit_data/gaia_dr3_sys_kernel_crf3g_v2.json) was measured on qso_sys-corrected QSOs: use it '
                        'with --qso-sys fixed (the recommended model, LAB_NOTEBOOK 2.22)')
    p.add_argument('--gp-keep-floor-prior', action='store_true',
                   help='With --gp-systematics keep the no-GP per-star floor prior (LogNormal about 26/26/11 uas) instead '
                        'of the tight 3/3/2 uas one (test of the M3 GP-latent runaway, 2026-10-06)')
    p.add_argument('--gp-no-qso-shift', action='store_true',
                   help='With --gp-systematics: the QSO class keeps the unshifted data (its mean stays at the drift) '
                        'instead of following the GP field (M3 runaway test, 2026-10-06)')
    p.add_argument('--gp-rings', type=int, default=3,
                   help='Rings of GP inducing points around the centre (default 3: 37 points)')
    p.add_argument('--gaia-model', choices=['v2', 'v3'], default='v2',
                   help='Gaia DR3 error / systematics model for --likelihood joint.  v2 (default, production r2): free k, k_1, '
                        'floor + the --gp-kernel GP.  v3 (gaia_v3.py, LAB_NOTEBOOK 2.38): the joint star + QSO calibration '
                        'as trained — fixed noise k(G, n10, 6p) + crowding noise + floors + the ~3" term as per-source '
                        'variance, the coregionalised (parallax, PM) field GP conditioned on the QSOs, and the stars\' '
                        'parallax offset zp(G) for the member classes.  Needs --gp-systematics; ignores --gp-kernel and '
                        '--pm6p-offset (not part of the calibration).')
    p.add_argument('--v3-member-nuisance', action='store_true',
                   help='With --gaia-model v3: keep the free member 6p PM offset (--pm6p-offset) so that member 6p-vs-5p '
                        'differences do not pin the field level through the a6 scaling (conservative; combine with '
                        '--mag-trend for the G-scaling lever).  2026-10-20: without it the members fix the field level in '
                        'rich systems (Sculptor field s.d. 14.7 -> 9.4 µas/yr from members alone).')
    p.add_argument('--colour-min', type=float, default=None,
                   help='Fit only sources with BP−RP ≥ this value (no-colour sources dropped); every class and training set '
                        'uses the restricted sample.  Red / evolved-population bulk PMs (NGC 300 young-star anomaly, '
                        'LAB_NOTEBOOK 2.39).')
    p.add_argument('--colour-trend', action='store_true',
                   help='Joint likelihood: free linear BP−RP trend of the member mean PM (colour_trend_eta, per PM component) '
                        'and a free offset for members without a usable colour (nocolour_offset); mu_dwarf = PM at the median '
                        'member colour (LAB_NOTEBOOK 2.39).')
    p.add_argument('--colour-trend-sigma', type=float, default=0.05, help='prior σ of colour_trend_eta (mas/yr per mag)')
    p.add_argument('--colour-trend-prior', default=None, metavar='MU_RA,SD_RA,MU_DEC,SD_DEC',
                   help='Population prior of colour_trend_eta per PM component (mas/yr per mag of BP−RP), replacing '
                        'N(0, --colour-trend-sigma) (LAB_NOTEBOOK 2.45)')
    p.add_argument('--member-tail', default=None,
                   help='ab_1119 (gaia-sys 11-18, S26): JSON of a per-star heavy-tail law for the MEMBER likelihood (PM Gaussian scale mixture, parallax '
                        'Student-t via a log-lambda scale quadrature, member_tail.py); off by default (identical code path)')
    p.add_argument('--mw-tail', type=float, default=0.0,
                   help='Joint likelihood: weight w of a broad MW tail component (MW CMD density x N(0, diag(sd_pm², sd_pm², '
                        'sd_plx²))) so rare nearby / high-PM stars cannot be absorbed by an inflated dwarf dispersion '
                        '(LAB_NOTEBOOK 2.41; 0 = off)')
    p.add_argument('--mw-tail-sd-pm', type=float, default=100.0, help='MW tail PM s.d. (mas/yr)')
    p.add_argument('--mw-tail-sd-plx', type=float, default=20.0, help='MW tail parallax s.d. (mas)')
    p.add_argument('--dump-gp-inputs', default=None, metavar='NPZ',
                   help='Diagnostic (calibration-error propagation, LAB_NOTEBOOK 2.41 test 2): with --gaia-model v3, save the '
                        'calibration-independent inputs of build_gp_v3 (centre, extent, fit-sample sources, conditioning QSOs) '
                        'to NPZ and exit before sampling.  Not for production runs.')
    p.add_argument('--colour-max', type=float, default=None,
                   help='Fit only sources with BP−RP < this value (no-colour sources dropped); blue / young-population '
                        'counterpart of --colour-min.')
    p.add_argument('--v3-free-amp', action='store_true',
                   help='With --gaia-model v3: the field amplitude λ is free (LogNormal(0, 1); calibrated shape kept) and '
                        'the QSOs enter the likelihood directly instead of the fixed-amplitude analytic conditioning.  '
                        'Test of whether a field needs a larger local systematic (NGC 300, 2026-10-20).')
    p.add_argument('--v3-short-free', default=None, metavar='MU,TAU',
                   help='With --gaia-model v3: the ~3" short-range amplitude of this target is free, B_short -> exp(2 s) '
                        'B_short with s ~ N(MU, TAU) (v3_short_logfac), in every class likelihood.  The prior must come from '
                        'the OTHER calibration systems (no double counting; short-scale test S1, LAB_NOTEBOOK 2.42).  The '
                        'MW XD training and the QSO conditioning of the field GP keep the calibrated term (factor 1); '
                        'left-out memberships are evaluated at the fit\'s draws of s.')
    p.add_argument('--disp-profile', default=None, metavar='MODE:K',
                   help='Joint likelihood: member internal kinematics in K equal-count projected-radius bins (edges from the '
                        'background-subtracted PM-consistent candidates over the cone, equal members per bin), MODE rt = radial and tangential PM dispersion per bin, iso = one per bin; '
                        'with the exact rigid-body perspective field (µ_dwarf = PM at the centre; needs LVD vlos_systemic and '
                        'distance) and a mean tangential PM (rotation) per bin.  Replaces the constant LKJ dispersion '
                        '(LAB_NOTEBOOK 2.43).  e.g. rt:3.  K = splineN (e.g. rt:spline8): smooth profiles instead - log σ_R(R), '
                        'log σ_T(R) and v_T(R) as N cubic B-splines in the background-subtracted member fraction u = F(R) with '
                        'P-spline (second-order random walk) priors, rotation zero at the centre (user 10-30)')
    p.add_argument('--perspective', action='store_true',
                   help='Joint likelihood: the member mean PM follows the exact rigid-body perspective field, µ_i = A_i µ_dwarf '
                        '+ c_i (disp_profile.perspective; frame term ~ µ0 ρ and contraction −v_los ρ / 4.74 d), µ_dwarf = the PM '
                        'at the catalogue centre; needs LVD vlos_systemic and distance (hard error if missing).  Dispersion '
                        'model unchanged (constant LKJ).  Implied by --disp-profile (user 11-04, r4p; LAB_NOTEBOOK 11-04)')
    p.add_argument('--perspective-vlos', type=float, default=None, metavar='KMS',
                   help='--perspective: explicit systemic v_los (km/s) for a target the LVD has none for (user choice, '
                        'logged; e.g. 0 = frame term only, Carina IV 11-04).  An error if the LVD has a v_los')
    p.add_argument('--disp-prior', default=None, metavar='MEDIAN,LNSD',
                   help='--disp-profile: LogNormal prior of every bin dispersion (MEDIAN in mas/yr).  Default: median '
                        'LVD vlos_sigma / (4.74 d) - an error if the LVD has no vlos_sigma - with ln-s.d. 1.0')
    p.add_argument('--disp-rot-sd', type=float, default=0.1,
                   help='--disp-profile: prior s.d. (mas/yr) of the mean tangential PM per bin; 0 = no rotation term')
    p.add_argument('--gaia-v3-calib', default=None,
                   help='kernel-v3 calibration JSON (default gaia_v3.DEFAULT_PATH, pop_fit_data/gaia_dr3_kernel_v3.json)')
    p.add_argument('--bright-frame-correction', choices=['none', 'cgb21', 'cgb21j2'], default='none',
                   help='cgb21: subtract the Cantat-Gaudin & Brandt (2021) bright-frame spin from the PMs of G < 13 field stars '
                        '(the HR24 open clusters measure it too; kernel-v3 real4 inputs carry it; user 11-04).  Default none = r4/r4p')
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
    a = p.parse_args()
    if a.rotation_params is not None and not a.rotation:
        p.error('--rotation-params needs --rotation')
    if (a.control_cone is None) != (a.control_dir is None):
        p.error('--control-cone and --control-dir go together')
    if a.control_cone is not None:
        try:
            _c = [float(v) for v in a.control_cone.split(',')]
            assert len(_c) == 3 and _c[2] > 0
        except Exception:
            p.error('--control-cone RA,DEC,R (deg)')
        a.control_cone = _c
        if a.n_init_density_fit > 1:
            p.error('--control-cone: --n-init-density-fit > 1 is not supported (re-centring recomputes the offsets)')
        if a.likelihood != 'joint':
            p.error('--control-cone needs --likelihood joint')
        if a.gaia_csv is not None or a.inject_null:
            p.error('--control-cone: not with --gaia-csv / --inject-null')
    return a


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# src_v7 --control-cone (giants_1125/tools/patch_v7_control.py has the design): None unless the option is given.
_CTRL = None          # (N,) bool: row comes from the control cone
_CTRL_AREA = None     # control cone area (deg^2, flat pi R^2 like the target areas)


def _member_train_radius(r_ell, sel, bg_thresh, cone_offset, cone_radius, spatial, scale_deg, n_min,
                         verbose=True, tag='', gmag=None, g_domain=None, n_faint_min=0):
    """
    Radius (units of r_h) of the member CMD training region (LAB_NOTEBOOK 2.29).

    sel: the training selection without the radius cut (PM-consistent, good mags, not QSO).  Starts at
    2 r_h; if fewer than n_min stars lie inside it, grows along config.MEMBER_TRAIN_R_GRID (< bg_thresh / 2)
    to the first radius with >= n_min stars and purity >= MEMBER_TRAIN_MIN_PURITY.  Purity is
    1 - (annulus density of sel x area) / N.  Otherwise it takes the radius with the most net members at
    that purity, else 2.  Returns (radius, inner area deg^2).
    """
    from config import MEMBER_TRAIN_R_GRID, MEMBER_TRAIN_MIN_PURITY
    grid = [2.0] + [r for r in MEMBER_TRAIN_R_GRID if r > 2.0 and (bg_thresh is None or r < 0.5 * bg_thresh)]
    if bg_thresh is None:
        return 2.0, None
    ar = _region_areas(cone_offset, cone_radius, spatial, scale_deg, inner=tuple(grid), outer=(bg_thresh,))
    n2 = int((sel & (r_ell <= 2.0)).sum())
    # dev_1123 W1 (GetGaia audit): faint-end coverage.  The training set must also reach the cone's faint limit:
    # >= n_faint_min annulus-subtracted stars with G in (G95 - 0.5, G95], G95 = 95th percentile G of the cone's
    # g_domain sources (has PMs, good mags).  The radius grows along the same grid (< bg_thresh / 2) to the first
    # radius meeting n_min, the faint rule and purity >= MEMBER_TRAIN_MIN_PURITY (2 r_h: no purity test, as before).
    # If no radius meets the faint rule, the pre-W1 choice below is kept unchanged.  n_faint_min 0 = pre-W1 bit for bit.
    if n_faint_min and gmag is not None and len(grid) > 1:
        gd = np.asarray(gmag, float)[np.asarray(g_domain if g_domain is not None else sel, bool)]
        gd = gd[np.isfinite(gd)]
        if gd.size:
            g95 = float(np.percentile(gd, 95.0))
            faint = np.isfinite(gmag) & (np.asarray(gmag, float) > g95 - 0.5) & (np.asarray(gmag, float) <= g95)
            a_out = max(ar[('out', bg_thresh)], 1e-12)
            dens = (sel & (r_ell >= bg_thresh)).sum() / a_out
            dens_f = (sel & faint & (r_ell >= bg_thresh)).sum() / a_out
            rows_f = []
            for r in grid:
                n = int((sel & (r_ell <= r)).sum()); nb = dens * ar[('in', r)]
                nf = int((sel & faint & (r_ell <= r)).sum()); nfb = dens_f * ar[('in', r)]
                rows_f.append((r, n, 1.0 - nb / n if n > 0 else 0.0, nf - nfb))
            ok_f = [x for x in rows_f if x[1] >= max(n_min or 0, 1) and x[3] >= n_faint_min
                    and (x[0] == 2.0 or x[2] >= MEMBER_TRAIN_MIN_PURITY)]
            if verbose:
                print(f'  Member CMD training{tag} faint rule (W1): G95 {g95:.2f}, need >= {n_faint_min} net stars at '
                      f'G {g95 - 0.5:.2f}-{g95:.2f}  ['
                      + ', '.join(f'{r:g}: N {n}, purity {p:.2f}, faint net {f:.1f}' for r, n, p, f in rows_f) + ']'
                      + (f' -> {ok_f[0][0]:g} r_h' if ok_f else ' -> no radius qualifies; pre-W1 rule'))
            if ok_f:
                return ok_f[0][0], ar[('in', ok_f[0][0])]
    if not n_min or n2 >= n_min or len(grid) == 1:
        return 2.0, ar[('in', 2.0)]
    dens = (sel & (r_ell >= bg_thresh)).sum() / max(ar[('out', bg_thresh)], 1e-12)
    rows = []
    for r in grid:
        n = int((sel & (r_ell <= r)).sum()); nb = dens * ar[('in', r)]
        rows.append((r, n, nb, 1.0 - nb / n if n > 0 else 0.0))
    ok = [x for x in rows if x[3] >= MEMBER_TRAIN_MIN_PURITY]
    pick = next((x for x in ok if x[1] >= n_min), None)
    if pick is None and ok:
        pick = max(ok, key=lambda x: x[1] - x[2])
    r_use = pick[0] if pick is not None else 2.0
    if verbose:
        print(f'  Member CMD training{tag}: {n2} stars within 2 r_h (< {n_min}); radius -> {r_use:g} r_h  ['
              + ', '.join(f'{r:g}: N {n}, purity {p:.2f}' for r, n, _, p in rows) + ']')
    return r_use, ar[('in', r_use)]


_TAIL_INFO = {}                                       # src_v13t_dev: spatial pre-fit member count (set only with the tail options)
_V14P_STATUS = {}                                     # v14p (user 11-30): bg_annulus_tail_status / qso_gaiaonly_budget_status -> run_metadata.json (set only with those flags)


def _tail_density(sp, scale_deg, spatial_profile):
    """src_v13t_dev: the spatial pre-fit dwarf surface density S_d(pos) [per deg^2, normalised over the plane] and r_ell(pos) [units of
    scale_deg], both functions of (N, 2) offsets in deg."""
    a = float(sp['new_a_plummer']) / 60.0; q = 1.0 - float(sp['new_ellipticity'])
    def r_deg(pos):
        return compute_elliptical_r(pos, sp['new_delta_ra_center'], sp['new_delta_dec_center'], sp['new_pa_deg'], sp['new_ellipticity'],
                                    scale_deg=1.0)
    if spatial_profile == 'sersic':
        S = lambda pos: np.exp(-np.log(2 * np.pi) - 2 * np.log(a) - np.log(q) - r_deg(pos) / a)
    else:
        S = lambda pos: np.exp(-np.log(np.pi * a**2 * q) - 2 * np.log1p(r_deg(pos)**2 / a**2))
    return S, (lambda pos: r_deg(pos) / scale_deg)


def _cone_grid(cone_offset, cone_radius, n_r=400, n_phi=400):
    rr = (np.arange(n_r) + 0.5) / n_r * cone_radius; ph = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    R, P = np.meshgrid(rr, ph, indexing='ij')
    g = np.column_stack([(R * np.cos(P)).ravel(), (R * np.sin(P)).ravel()]) + np.asarray(cone_offset)[None, :]
    return g, (R * (cone_radius / n_r) * (2 * np.pi / n_phi)).ravel()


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
    if _CTRL_AREA is not None:           # src_v7 --control-cone: the background region IS the control cone
        for t in outer:
            out[('out', t)] = float(_CTRL_AREA)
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
    mode  = 'bgsub' if args.cmd_member in ('template', 'mixture') else args.cmd_member   # steps 3-6 only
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


def _decontam_weights(args, kin, priors, bg_train, flag_full_pre, source_ids, r_ell, bg_thresh):
    """src_v9_dev --bg-decontam control (synthdiag_1125): weights of the annulus (MW training) stars from decontam.estimate against
    the control cone in --decontam-dir.  Features from the RAW catalogue rows of both cones with the same cuts (RUWE < 1.4,
    astrometric_excess_noise_sig <= 2, finite astrometry, G < 21); Gaia-only / high-purity flags from each cone's own QSO table.
    Writes bg_decontam_annulus.csv, bg_decontam_summary.json and bg_decontam.png next to the field cache.  Missing control
    files / columns = hard error (no fallback)."""
    import glob as _gl, json as _js
    import pandas as _pd
    import decontam
    if args.decontam_controls is None or source_ids is None:
        raise SystemExit('--bg-decontam control needs --decontam-controls and the source ids')
    specs = []
    for part in [p_ for p_ in args.decontam_controls.split(';') if p_.strip()]:
        kind, cone_, dir_ = part.strip().split('@')
        if kind not in decontam.FLIP_MUB:
            raise SystemExit(f'--decontam-controls: unknown kind {kind}')
        _cra, _cdec, _cR = [float(v) for v in cone_.split(',')]
        specs.append(dict(name=os.path.basename(dir_.rstrip('/')), kind=kind, ra=_cra, dec=_cdec, R=_cR, dir=dir_))
    if not 1 <= len(specs) <= 3:
        raise SystemExit('--decontam-controls: give 1-3 control cones')
    caches = [f for f in _gl.glob('gal_fitting_results/*/gaia_dr3_*arcmin*.csv*')
              if '_qso_' not in f and f.endswith(('.csv', '.csv.gz')) and '.n10all.' not in f]
    if len(caches) != 1:
        raise SystemExit(f'--bg-decontam control: need exactly one field download, found {caches}')
    cols = ['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'pmra_pmdec_corr', 'parallax', 'gmag', 'bp_rp', 'ruwe',
            'astrometric_excess_noise_sig']
    T = _pd.read_csv(caches[0], usecols=cols, dtype={'source_id': np.int64})
    cut = lambda D: (D.ruwe < 1.4) & (D.astrometric_excess_noise_sig <= 2) & np.isfinite(D.pmra) & np.isfinite(D.pmdec) \
        & np.isfinite(D.parallax) & (D.gmag < 21.0)
    sid = np.asarray(source_ids, np.int64)
    hp, go = flag_full_pre
    T = T.set_index('source_id')
    rows = np.where(bg_train)[0]
    miss = ~np.isin(sid[rows], T.index.to_numpy())
    if miss.any():
        raise SystemExit(f'--bg-decontam control: {int(miss.sum())} annulus training stars missing from the field download')
    A = T.loc[sid[rows]].reset_index()
    okA = cut(A).to_numpy()
    F = lambda D, fl: dict(ra=D.ra.to_numpy(float), dec=D.dec.to_numpy(float), pmra=D.pmra.to_numpy(float), pmdec=D.pmdec.to_numpy(float), pmra_error=D.pmra_error.to_numpy(float),
                           pmdec_error=D.pmdec_error.to_numpy(float), pmra_pmdec_corr=D.pmra_pmdec_corr.to_numpy(float),
                           plx=D.parallax.to_numpy(float), G=D.gmag.to_numpy(float), col=D.bp_rp.to_numpy(float), flag=fl)
    flA = (np.asarray(hp)[rows] | np.asarray(go)[rows]).astype(int)
    pm0 = np.asarray(priors['pm_and_para_mean'], float)[:2]
    ctrls, n_ctrl = [], {}
    for sp_ in specs:
        ok_site, why = decontam.site_check(sp_['ra'], sp_['dec'], sp_['R'], sp_['kind'])
        Fc = None
        if ok_site:                                  # files needed only for cones that pass the site rule
            cfile = os.path.join(sp_['dir'], f"gaia_dr3_{sp_['R'] * 60.0:.0f}arcmin.csv.gz")
            cq = os.path.join(sp_['dir'], 'gaia_dr3_qso_5.0deg_G21.0.csv.gz')
            for f_ in (cfile, cq, os.path.join(sp_['dir'], 'DONE')):
                if not os.path.exists(f_):
                    raise SystemExit(f'--bg-decontam control: missing control file {f_}')
            C = _pd.read_csv(cfile, usecols=cols, dtype={'source_id': np.int64}); C = C[cut(C).to_numpy()].reset_index(drop=True)
            Cq = _pd.read_csv(cq, usecols=['source_id'], dtype={'source_id': np.int64})
            Fc = F(C, np.isin(C.source_id.to_numpy(np.int64), Cq.source_id.to_numpy(np.int64)).astype(int)); n_ctrl[sp_['name']] = len(C)
        ctrls.append(dict(sp_, F=Fc))
    wA, diag = decontam.estimate_multi(F(A[okA], flA[okA]), ctrls, pm0, tuple(float(v) for v in priors['radec_center']))
    w_all = np.ones(len(sid)); w_rows = np.ones(len(rows)); w_rows[okA] = wA; w_all[rows] = w_rows
    out = os.path.dirname(caches[0])
    ra_ = np.asarray(r_ell, float)[rows]
    edges = np.array([bg_thresh, 1.5 * bg_thresh, 2 * bg_thresh, 3 * bg_thresh, 5 * bg_thresh, 1e9])
    kb = np.digitize(ra_, edges) - 1
    diag['by_r_ell'] = [dict(lo=float(edges[i]), hi=float(edges[i + 1]), n=int((kb == i).sum()), N_contam=float(np.sum(1 - w_rows[kb == i])))
                        for i in range(len(edges) - 1)]
    diag.update(pm0=pm0.tolist(), n_annulus_rows=int(len(rows)), n_annulus_cut=int(okA.sum()), n_control_cut=n_ctrl)
    _pd.DataFrame({'source_id': sid[rows], 'w': w_rows, 'r_ell': ra_, 'gmag': A.gmag.to_numpy(float), 'bp_rp': A.bp_rp.to_numpy(float),
                   'pmra': A.pmra.to_numpy(float), 'pmdec': A.pmdec.to_numpy(float), 'flag': flA}).to_csv(
        os.path.join(out, 'bg_decontam_annulus.csv'), index=False)
    _js.dump(diag, open(os.path.join(out, 'bg_decontam_summary.json'), 'w'), indent=1, default=float)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as _plt
        fig, ax = _plt.subplots(1, 3, figsize=(15, 4.5)); c = 1 - w_rows; k = c > 0.01
        ax[0].scatter(A.pmra[~k], A.pmdec[~k], s=1, c='0.8'); sc_ = ax[0].scatter(A.pmra[k], A.pmdec[k], s=4, c=c[k], cmap='viridis', vmin=0, vmax=1)
        ax[0].set_xlim(pm0[0] - 3, pm0[0] + 3); ax[0].set_ylim(pm0[1] - 3, pm0[1] + 3); ax[0].set_xlabel('pmra'); ax[0].set_ylabel('pmdec')
        ax[0].set_title(f"annulus contamination 1 - w (sum {diag['N_contam']:.1f}; per cone {diag['N_contam_per_cone']}; "
                        f"self-tests {diag['selftest_N_contam']})", fontsize=7)
        _plt.colorbar(sc_, ax=ax[0])
        ax[1].scatter(A.bp_rp[~k], A.gmag[~k], s=1, c='0.8'); ax[1].scatter(A.bp_rp[k], A.gmag[k], s=4, c=c[k], cmap='viridis', vmin=0, vmax=1)
        ax[1].invert_yaxis(); ax[1].set_xlabel('BP-RP'); ax[1].set_ylabel('G'); ax[1].set_title('CMD', fontsize=8)
        b_ = diag['by_r_ell']; ax[2].bar(range(len(b_)), [x['N_contam'] for x in b_]); ax[2].set_xticks(range(len(b_)))
        ax[2].set_xticklabels([f"{x['lo']:.1f}-{x['hi']:.0f}" if x['hi'] < 1e8 else f">{x['lo']:.1f}" for x in b_], fontsize=7)
        ax[2].set_xlabel('r_ell (fit units)'); ax[2].set_ylabel('sum (1 - w)'); ax[2].set_title('contamination vs radius', fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out, 'bg_decontam.png'), dpi=100); _plt.close(fig)
    except Exception as ex:                          # a diagnostic plot must not stop the fit; reported
        print(f'  bg_decontam figure failed: {ex}')
    print(f"  --bg-decontam control: {diag['n_annulus_cut']:,} annulus stars; controls " + '; '.join(
          f"{c_['name']} ({c_['kind']}): " + (f"N {c_['N_contam']:.1f}, self-test {c_['selftest_N_contam']:.1f}" + (f" DROPPED {c_['dropped']}" if 'dropped' in c_ else '')
                                              if c_['site_ok'] else f"DROPPED site: {c_['site']}") for c_ in diag['controls'])
          + f"; combined (median over {diag['n_kept']} kept) sum (1 - w) = {diag['N_contam']:.1f}, spread sd {diag['N_contam_spread_sd']:.1f}; by r_ell: "
          + ', '.join(f"{x['lo']:.1f}+: {x['N_contam']:.1f}" for x in diag['by_r_ell']))
    return w_all


def _qso_gaiaonly_budget(args, kin, idx, sample, hp_main, go_main, r_ell, bg_thresh, cone_offset, cone_radius, sp, priors,
                         log_cmd, n_q_exp, n_hp, flag_rates, flag_idx, log_flag, flag_dirichlet_alphas, zero_motion_chi2):
    """src_v11_dev --qso-gaiaonly-budget (synth_1125 qsodiag_1126).  The MW flag-rate training (flag_conditional_logp) gives weight 0 to
    Gaia-only candidates consistent with zero motion; with the default prior (n_hp / JOINT_HP_COMPLETENESS) and a QSO CMD trained on
    CRF3 u MILLIQUAS QSOs no class predicts them, and near a target whose members are Gaia-only flagged the dwarf takes them.  Here the
    QSO class owns that population:
      n_zm  = zero-motion (chi2_0 <= 11.34, same test as the MW training) Gaia-only non-high-purity sources of the fitted sample with
              r_ell >= bg_thresh and all three magnitudes; n_zm_cone = n_zm x A_cone / A_annulus;
      N_qso prior centred on n_hp + n_zm_cone (width max(JOINT_LOGN_QSO_SIGMA_HP, 1 / sqrt(n_hp + n_zm)));
      C_qso = (1 - f) C_hp + f C_zm, f = n_zm_cone / (n_hp + n_zm_cone); C_zm = leave-one-out 3-D KDE of the n_zm sources (G-only KDE
              for sources without BP/RP), same kernels as the MW column of cmd_log_densities;
      theta_qso Dirichlet centred on (0.01, 0.99 f, 0.99 (1 - f)) (the in-field ratio); the star / neighbour flag rates are unchanged.
    Gaia + annulus information only.  Returns the updated (log_cmd, n_q_exp, sig_ln_q, flag_rates, flag_alpha, log_flag, info)."""
    from photometry import _weighted_log_sum
    from joint import _kde1d_log_sum
    from config import JOINT_LOGN_QSO_SIGMA_HP, JOINT_CMD_LOG_FLOOR
    if args.flag_model != 'cmd':
        raise SystemExit('--qso-gaiaonly-budget needs --flag-model cmd')
    gm, bpm, rpm = kin['gmags'], kin['bpmags'], kin['rpmags']
    has3 = np.isfinite(gm[:, 0]) & np.isfinite(bpm[:, 0]) & np.isfinite(rpm[:, 0])
    hasg = np.isfinite(gm[:, 0])
    chi2_0 = np.full(len(gm), np.inf)
    _fin = np.all(np.isfinite(kin['pm_and_paras']), axis=1) & np.all(np.isfinite(kin['pm_and_para_covs']), axis=(1, 2))
    chi2_0[_fin] = zero_motion_chi2(kin['pm_and_paras'][_fin], kin['pm_and_para_covs'][_fin])
    zm = sample & go_main & ~hp_main & (chi2_0 <= 11.34) & (r_ell >= bg_thresh) & has3
    zm_idx = np.where(zm)[0]
    n_zm = len(zm_idx)
    if n_zm < 5:
        # v14p (user 11-30): fewer than 5 zero-motion Gaia-only annulus sources -> the budget term is INERT for this target (default QSO
        # count prior, QSO CMD and theta_qso kept; src_v11_dev stopped here).  --mw-flag-rate is not affected.
        print(f'  QSO-GAIAONLY-BUDGET INERT: n_zm={n_zm} < 5 zero-motion Gaia-only annulus sources (r_ell >= {bg_thresh:g}); '
              f'budget term OFF for this target, default QSO prior kept')
        _V14P_STATUS['qso_gaiaonly_budget_status'] = f'inert_lt5:{n_zm}'
        return None
    _V14P_STATUS['qso_gaiaonly_budget_status'] = f'applied:{n_zm}'   # v14p (user 11-30)
    _ar = _region_areas(cone_offset, cone_radius, _spatial_dict_from_sp(sp), priors['rhalf_mean'] / 60.0, inner=(), outer=(bg_thresh,))
    A_ann = float(_ar[('out', bg_thresh)]); A_cone = np.pi * cone_radius**2
    n_zm_cone = n_zm * A_cone / max(A_ann, 1e-12)
    n_q_new = n_hp + n_zm_cone
    f = n_zm_cone / n_q_new
    sig_new = max(JOINT_LOGN_QSO_SIGMA_HP, 1.0 / np.sqrt(n_hp + n_zm))
    # QSO photometric density: mixture of the high-purity KDE (existing column) and the annulus zero-motion Gaia-only KDE
    kw = dict(min_bw_g=0.15, min_bw_bp=0.05, min_bw_rp=0.05)
    q_rows = np.asarray(idx)
    l_zm = np.zeros(len(q_rows))
    q3 = has3[q_rows]
    with np.errstate(divide='ignore'):
        l_zm[q3] = _weighted_log_sum(q_rows[q3], zm_idx, np.ones(n_zm), (gm, bpm, rpm), kw) - np.log(n_zm)
    qg = hasg[q_rows] & ~q3
    if qg.any():
        e1 = lambda a: np.clip(np.nan_to_num(a, nan=0.01), 1e-3, None)
        l_zm[qg] = (_kde1d_log_sum(gm[q_rows[qg], 0], e1(gm[q_rows[qg], 1]), gm[zm_idx, 0], e1(gm[zm_idx, 1]), min_bw=0.15)
                    - np.log(n_zm))
    has_q = hasg[q_rows]
    log_cmd = log_cmd.copy(); _old2 = log_cmd[:, 2].copy()
    with np.errstate(divide='ignore'):
        mixed = np.logaddexp(np.log1p(-f) + log_cmd[:, 2], np.log(f) + l_zm)
    log_cmd[has_q, 2] = np.maximum(mixed[has_q], JOINT_CMD_LOG_FLOOR)
    # theta_qso centred on the in-field ratio; the star rates (MW / neighbour classes) keep the default-prior values
    q_def = np.asarray(flag_rates['qso'], float)
    Pq = np.array([0.01, 0.99 * f, 0.99 * (1.0 - f)])
    flag_rates = dict(flag_rates, qso=Pq)
    flag_alpha = flag_dirichlet_alphas(flag_rates)
    log_flag = log_flag.copy(); log_flag[:, 2] = np.log(Pq[flag_idx])
    n_go_s = int((go_main & ~hp_main)[idx].sum())
    print(f'  --qso-gaiaonly-budget: {n_zm} zero-motion Gaia-only annulus sources (r_ell >= {bg_thresh:g}, {A_ann:.3f} of {A_cone:.3f} deg^2) '
          f'-> {n_zm_cone:.0f} in the cone; N_qso prior {n_q_exp:.0f} -> {n_q_new:.0f} (n_hp {n_hp} + {n_zm_cone:.0f}), ln-sd {sig_new:.3f}; '
          f'QSO CMD = {1 - f:.3f} high-purity KDE + {f:.3f} zero-motion Gaia-only KDE (median log C_qso change at the {n_go_s} Gaia-only '
          f'sources {np.median((log_cmd[:, 2] - _old2)[(go_main & ~hp_main)[idx]]) if n_go_s else float("nan"):+.2f}); '
          f'theta_qso centre (neither / Gaia-only / high-purity) ' + '/'.join(f'{v:.3f}' for v in q_def) + ' -> '
          + '/'.join(f'{v:.3f}' for v in Pq) + ' (alpha ' + '/'.join(f'{v:.1f}' for v in flag_alpha['qso_alpha']) + ')')
    return log_cmd, n_q_new, sig_new, flag_rates, flag_alpha, log_flag, dict(n_zm=n_zm, n_zm_cone=n_zm_cone, f=f, n_q_exp_default=n_q_exp,
                                                                              qso_rates_default=q_def)


def _run_joint(args, kin, priors, sp, bg_model, clean_sample, clean_background, area_ratio,
               r_ell_updated, bg_thresh, cone_offset, cone_radius, is_milliquas_main,
               is_gaia_only_main, qso, gaia_ra_dec=None, source_ids=None, source_sol=None, qsosys_D=None,
               r_train=2.0, source_ruwe=None):
    """
    Step 7 for --likelihood joint: build inputs, sample, compute memberships.

    qso: dict with y, S, gmags, bp, rp, gerr, bperr, rperr, log_prior_train,
    surf_dens, delta_init (or None when --qso-correction is off).
    Returns a dict of everything steps 8–9 need.
    """
    from joint import (build_joint_model, joint_membership, cmd_log_densities, flag_log_probs,
                       flag_dirichlet_alphas, flag_conditional_logp, zero_motion_chi2)
    from config import JOINT_LOGN_QSO_SIGMA, JOINT_LOGN_DWARF_SIGMA, JOINT_LOGN_MW_SIGMA, JOINT_FLAG_P_STAR_MQ
    if qso is None:
        raise SystemExit('--likelihood joint needs --qso-correction (the QSO class and its '
                         'training sample)')
    if not bg_model['convolve']:
        print('  WARNING: joint likelihood with --bg-model gmm — the MW class will not respond '
              'to k/k_1/floor; --bg-model xd is recommended')
    v3cal = None
    if getattr(args, 'gaia_model', 'v2') == 'v3':
        # kernel v3 (LAB_NOTEBOOK 2.38): the calibrated noise model replaces the data covariance for EVERY use in the
        # joint step (MW background deconvolution and all class likelihoods), exactly as in the calibration
        import gaia_v3 as GV3
        import glob as _glob
        import pandas as pd
        if args.galactic_coords:
            raise SystemExit('--gaia-model v3 is calibrated in ICRS; it cannot be combined with --galactic-coords')
        if not args.gp_systematics:
            raise SystemExit('--gaia-model v3 needs --gp-systematics (the calibrated field GP is part of the model)')
        v3cal = GV3.load(args.gaia_v3_calib)
        _caches = [f for f in _glob.glob('gal_fitting_results/*/gaia_dr3_*arcmin*.csv*')
                   if '_qso_' not in f and f.endswith(('.csv', '.csv.gz'))       # not the download's .source sidecar
                   and '.n10all.' not in f]                                      # nor its all-source n10 cache
        if len(_caches) != 1:
            raise SystemExit(f'--gaia-model v3: need exactly one field download for n10, found {_caches}')
        _raw = pd.read_csv(_caches[0], usecols=['source_id', 'ra', 'dec'], dtype={'source_id': np.int64})
        _raw_c = None
        if _CTRL is not None:
            _cra, _cdec, _cR = args.control_cone
            _raw_c = pd.read_csv(os.path.join(args.control_dir, f'gaia_dr3_{_cR * 60.0:.0f}arcmin.csv.gz'),
                                 usecols=['source_id', 'ra', 'dec', 'ipd_frac_multi_peak'], dtype={'source_id': np.int64})
        if gaia_ra_dec is None or len(gaia_ra_dec[0]) != len(kin['pm_and_paras']):
            raise SystemExit('--gaia-model v3: source positions do not match the kinematic arrays')
        _sol_all = np.asarray(source_sol) if source_sol is not None else np.full(len(kin['pm_and_paras']), 31)
        if v3cal.get('n10_sources', '5p6p') == 'all':
            # all-source neighbour counts (LAB_NOTEBOOK 2.44): server-side TAP count, cached next to the download
            import n10_all as N10
            if source_ids is None:
                raise SystemExit('--gaia-model v3 with an all-source n10 calibration needs the source ids')
            _cnt = pd.Series(N10.cached(_caches[0], _raw['source_id'].to_numpy(np.int64), _raw['ra'].to_numpy(float),
                                        _raw['dec'].to_numpy(float)), index=_raw['source_id'].to_numpy(np.int64))
            if _raw_c is not None:
                _cf = os.path.join(args.control_dir, f'gaia_dr3_{args.control_cone[2] * 60.0:.0f}arcmin.csv.gz')
                _cnt = pd.concat([_cnt, pd.Series(N10.cached(_cf, _raw_c['source_id'].to_numpy(np.int64), _raw_c['ra'].to_numpy(float),
                                                             _raw_c['dec'].to_numpy(float)), index=_raw_c['source_id'].to_numpy(np.int64))])
            _sid = np.asarray(source_ids, np.int64)
            if not np.isin(_sid, _cnt.index).all():
                raise SystemExit('--gaia-model v3: sources missing from the all-source n10 counts')
            n10_all = _cnt.loc[_sid].to_numpy(float)
        else:                                            # real2p and earlier: 5p/6p neighbours in the download
            n10_all = GV3.count_n10(gaia_ra_dec[0], gaia_ra_dec[1], _raw['ra'].to_numpy(float), _raw['dec'].to_numpy(float),
                                    v3cal['n10_radius_arcsec'])
        S_raw_all = kin['pm_and_para_covs']
        _ruwe_all = None if source_ruwe is None else np.asarray(source_ruwe, float)    # real4 calibrations: RUWE noise term
        if _ruwe_all is not None and len(_ruwe_all) != len(kin['pm_and_paras']):
            raise SystemExit('--gaia-model v3: RUWE array does not match the kinematic arrays')
        _mp_all = None
        if v3cal.get('cand_pm') is not None or v3cal.get('cand_plx') is not None or args.member_tail:   # ab_1118/1119: multi-peak needed
            if source_ids is None:
                raise SystemExit('candidate noise law: needs the source ids')
            _ipd = pd.read_csv(_caches[0], usecols=['source_id', 'ipd_frac_multi_peak'], dtype={'source_id': np.int64})
            if _raw_c is not None:
                _ipd = pd.concat([_ipd, _raw_c[['source_id', 'ipd_frac_multi_peak']]], ignore_index=True)
            _ipd = _ipd.drop_duplicates('source_id').set_index('source_id').ipd_frac_multi_peak
            _sidm = np.asarray(source_ids, np.int64)
            if not np.isin(_sidm, _ipd.index).all():
                raise SystemExit('candidate noise law: sources missing from the download (ipd_frac_multi_peak)')
            _mp_all = _ipd.loc[_sidm].to_numpy(float)
            print(f"  candidate noise law {(v3cal.get('cand_pm') or v3cal.get('cand_plx') or {}).get('name')}: multi-peak > 0 for {np.mean(_mp_all > 0):.1%} of sources")
        # prod_v3j2cand11 (v3j2cand 1.1): the calibration's quasar rule (quality_terms) applies to the MILLIQUAS-confirmed QSOs of the cone
        # (is_milliquas_main: Gaia qso_candidates x MILLIQUAS, the same MILLIQUAS-vetted population as the GP-conditioning QSOs; main 11-20:
        # keep the A/B-validated anchor set (real4c / 1.0.0 / ab_1123), pending S32; the package's quasar_flag (CRF3 only) is for external
        # consumers).  CRF3 overlap is printed for the record.  1.0.0 calibrations: no effect.
        _qrows_all = None
        if v3cal.get('quality_terms') is not None:
            _qrows_all = np.asarray(is_milliquas_main, bool)
            if len(_qrows_all) != len(kin['pm_and_paras']):
                raise SystemExit('v3j2cand 1.1: quasar flags do not match the kinematic arrays')
            from config import CRF3_IDS_PATH as _CRF3P
            _crf3 = (np.isin(np.asarray(source_ids, np.int64), np.load(_CRF3P).astype(np.int64))
                     if (source_ids is not None and os.path.exists(_CRF3P)) else None)
            _ov = ('n/a' if _crf3 is None else f'{int((_qrows_all & _crf3).sum())} of them CRF3; {int((_crf3 & ~_qrows_all).sum())} CRF3 cone sources '
                   f'not MILLIQUAS-confirmed stay stars; CRF3 cone sources {int(_crf3.sum())}')
            print(f"  v3j2cand 1.1 quality terms {v3cal['quality_terms']}: quasar rule on {int(_qrows_all.sum())} MILLIQUAS-confirmed cone QSOs ({_ov}); "
                  f"c5G off_below_G {v3cal['cand_pm']['c5G'].get('off_below_G')}, cgG clamp_max_G {v3cal['cand_pm']['cgG'].get('clamp_max_G')}")
        kin = dict(kin, pm_and_para_covs=GV3.noise_cov(v3cal, S_raw_all, kin['gmags'][:, 0], n10_all, _sol_all, _ruwe_all, mp=_mp_all, qrows=_qrows_all))
        _n10_short = (n10_all if _qrows_all is None else GV3.quality_inputs(v3cal, n10_all, _ruwe_all, _mp_all, _qrows_all)[0])
        S_short_all = (GV3.short_cov(v3cal, kin['gmags'][:, 0], _n10_short, _sol_all) if args.v3_short_free else None)
        _infl = np.sqrt(kin['pm_and_para_covs'][:, 0, 0] / S_raw_all[:, 0, 0])
        print(f"  Gaia model v3 ({v3cal['path']}): n10 ({v3cal.get('n10_sources', '5p6p')} sources) for "
              f"{os.path.basename(_caches[0])} ({len(_raw):,} sources); "
              f"median n10 {np.median(n10_all):.0f} (90th pct {np.percentile(n10_all, 90):.0f}); µα* error inflation "
              f"median {np.nanmedian(_infl):.3f}, 90th pct {np.nanpercentile(_infl, 90):.3f}; sources with a neighbour "
              f"< 10\" {np.mean(n10_all > 0):.1%} (their ~3\" correlation is treated as per-source variance)")
    sample = kin['has_pms'] & np.all(np.isfinite(kin['pm_and_paras']), axis=1)
    sample_all = sample
    if _CTRL is not None:
        sample = sample & ~_CTRL          # src_v7 --control-cone: the likelihood, counts and outputs are the target cone only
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
    member_train = clean_sample | (go_main & base & (r_ell_updated <= r_train) & pm_ok)   # r_train: LAB_NOTEBOOK 2.29
    bg_train = (clean_background | (go_main & base & (r_ell_updated >= bg_thresh))) & ~hp_main
    if _CTRL is not None:
        bg_train &= _CTRL
    if args.flag_model == 'cmd':
        member_train &= ~hp_main
    # Known neighbours: other LVD systems overlapping the cone get their own class; their
    # stars (within 3 r_h) are kept out of every MW / annulus training set.
    from config import LVD_COMB_PATH
    from data import lvd_key_for
    from joint import find_neighbours, neighbour_r_ell, neighbour_log_sky
    nbs = []
    _tkey = lvd_key_for(args.field)
    if not args.no_neighbours and _tkey is not None:
        nbs = find_neighbours(_tkey, priors['radec_center'], cone_offset, cone_radius, LVD_COMB_PATH,
                              self_keys=tuple(k.strip() for k in (args.self_lvd_key or '').split(',') if k.strip()))
        # v5 (11-24): a neighbour whose 3 r_h covers (almost) the whole cone (Sagittarius over its clusters, the SMC over NGC 362) would leave fewer than
        # 1000 MW / annulus training stars and has no density contrast in the cone: it gets no class, its stars stay in the field training set (the field
        # XD model and CMD KDE describe the total field population) and the density gradient is switched on.
        _absorb = []
        for nb in list(nbs):
            nb['r_ell_all'] = neighbour_r_ell(kin['radec_offsets'], nb)
            near = nb['r_ell_all'] <= 3.0
            if int((near & bg_train).sum()) > 0.5 * max(int(bg_train.sum()), 1) and int((bg_train & ~near).sum()) < 1000:
                print(f"  Neighbour {nb['name']} ({nb['key']}): {int((near & bg_train).sum())} of {int(bg_train.sum())} field training stars lie within 3 r_h "
                      f"-> ABSORBED into the field (no class; density gradient on)")
                _absorb.append(nb['key'])
        nbs = [nb for nb in nbs if nb['key'] not in _absorb]
        args._nb_absorbed = bool(_absorb)
        for nb in nbs:
            near = nb['r_ell_all'] <= 3.0
            print(f"  Neighbour {nb['name']} ({nb['key']}): {nb['sep_deg']:.2f} deg from the cone centre, "
                  f"r_h = {nb['rhalf_deg'] * 60:.2f}', d = {nb['distance']:.0f} kpc; "
                  f"{int((near & bg_train).sum())} stars within 3 r_h removed from the MW training set")
            bg_train = bg_train & ~near
            member_train = member_train & ~(near & (r_ell_updated > r_train))
    print(f'  Joint CMD training: +{(member_train & ~clean_sample).sum()} Gaia-only QSO candidates '
          f'restored to the member set, +{(bg_train & ~clean_background).sum()} to the annulus set')
    # Cap the density training sets (config.TRAIN_MAX_SOURCES): uniform random subsets; the background-
    # subtraction weight area_ratio is rescaled by s_member / s_background so the subtracted counts keep
    # their full-sample ratio.  Densities are still evaluated for every source.
    from config import TRAIN_MAX_SOURCES
    _rng_cap = np.random.default_rng(args.seed + 202)

    def _cap(mask):
        ii = np.where(mask)[0]
        if not TRAIN_MAX_SOURCES or len(ii) <= TRAIN_MAX_SOURCES:
            return mask, 1.0
        m = np.zeros_like(mask); m[_rng_cap.choice(ii, TRAIN_MAX_SOURCES, replace=False)] = True
        return m, TRAIN_MAX_SOURCES / len(ii)
    bg_train, s_bg = _cap(bg_train)
    member_train, s_mem = _cap(member_train)
    if s_bg < 1 or s_mem < 1:
        area_ratio = area_ratio * s_mem / s_bg
        print(f'  Density training sets capped at {TRAIN_MAX_SOURCES:,}: background fraction {s_bg:.3f}, '
              f'member region {s_mem:.3f} (subtraction weight rescaled)')
    dwarf_override = None
    if args.cmd_member == 'template':
        if args.template_csv is None:
            raise SystemExit('--cmd-member template needs --template-csv')
        from templates import target_template_density
        dwarf_override = target_template_density(
            kin, priors, args.template_csv, sig_feh=args.template_sig_feh,
            ebv_cache=os.path.join(os.path.dirname(os.path.abspath(args.template_csv)),
                                   'ebv_cache.json'))
    bg_w = None                                       # src_v8_dev --bg-train-weight first-pass (synthdiag_1125)
    if args.bg_train_weight != 'none' and args.bg_decontam != 'none':
        raise SystemExit('--bg-train-weight and --bg-decontam are alternatives; use one')
    if args.bg_train_weight == 'kinematic':          # src_v9_dev: MW responsibility of a --kinematic-only first pass
        if args.first_pass_membership is None or source_ids is None:
            raise SystemExit('--bg-train-weight kinematic needs --first-pass-membership (a --kinematic-only run) and the source ids')
        if args.mw_model == 'mdn':
            raise SystemExit('--bg-train-weight kinematic is implemented for the xd6 MW model only')
        import pandas as _pdfp
        _fp = _pdfp.read_csv(args.first_pass_membership, dtype={'source_id': np.int64})
        _pc = ['P_dwarf', 'P_qso'] + [c for c in _fp.columns if c.startswith('P_nb_')]
        if not all(c in _fp.columns for c in ('P_dwarf', 'P_qso')):
            raise SystemExit('--first-pass-membership: needs P_dwarf and P_qso columns')
        _pmw = (1.0 - _fp[_pc].sum(axis=1)).clip(0.0, 1.0)
        _pmw.index = _fp.source_id.to_numpy(np.int64)
        _sid = np.asarray(source_ids, np.int64)
        _miss = bg_train & sample & ~np.isin(_sid, _pmw.index.to_numpy())
        if _miss.any():
            raise SystemExit(f'--first-pass-membership: {int(_miss.sum())} annulus training stars of the fitted sample are missing')
        bg_w = np.ones(len(_sid)); _has = np.isin(_sid, _pmw.index.to_numpy())
        bg_w[_has] = _pmw.reindex(_sid[_has]).to_numpy(float)
        print(f'  --bg-train-weight kinematic ({args.first_pass_membership}): annulus training {int(bg_train.sum()):,} stars, '
              f'sum P_MW {bg_w[bg_train].sum():,.1f} (removed {bg_train.sum() - bg_w[bg_train].sum():.1f}); '
              f'{int((bg_train & ~_has).sum())} training stars outside the fitted sample keep weight 1')
    if args.bg_train_weight == 'tail':                # src_v13t_dev option 1: pre-fit member-tail probability of every annulus star
        if 'N_d' not in _TAIL_INFO:
            raise SystemExit('--bg-train-weight tail needs the spatial pre-fit (not with --fix-spatial prior)')
        from data import bg_logpdf_numpy
        from config import GAIA_MEAN_INFLATE, PM_SYS_ERR, PARALLAX_SYS_ERR
        _Sd, _ = _tail_density(sp, priors['rhalf_mean'] / 60.0, args.spatial_profile)
        _sel = np.where(bg_train & np.all(np.isfinite(kin['pm_and_paras']), axis=1))[0]
        _g, _dA = _cone_grid(cone_offset, cone_radius)
        _A_ann = float(_dA[compute_elliptical_r(_g, sp['new_delta_ra_center'], sp['new_delta_dec_center'], sp['new_pa_deg'],
                                                sp['new_ellipticity'], scale_deg=priors['rhalf_mean'] / 60.0) >= bg_thresh].sum())
        _y, _Sk = kin['pm_and_paras'][_sel], kin['pm_and_para_covs'][_sel]
        _me = np.array([priors['mean_pm_err'][0], priors['mean_pm_err'][1], priors['mean_parallax_err']])
        _Cd = GAIA_MEAN_INFLATE**2 * _Sk + np.diag((2 * _me)**2) + np.diag(np.array([PM_SYS_ERR, PM_SYS_ERR, PARALLAX_SYS_ERR])**2)
        _dd = _y - np.asarray(priors['pm_and_para_mean'], float)[None, :]
        _, _ld = np.linalg.slogdet(_Cd)
        _lKd = -0.5 * (3 * np.log(2 * np.pi) + _ld + np.einsum('ni,nij,nj->n', _dd, np.linalg.inv(_Cd), _dd))
        _lpb = bg_logpdf_numpy(bg_model, _y, kin['gmags'][_sel, 0], S_total=GAIA_MEAN_INFLATE**2 * _Sk)   # v13t2: G column (v13t passed (N, 2))
        _ld_ = np.log(_TAIL_INFO['N_d']) + np.log(np.maximum(_Sd(kin['radec_offsets'][_sel]), 1e-300)) + _lKd
        _lb_ = np.log(len(_sel) / _A_ann) + _lpb
        _pt = np.exp(_ld_ - np.logaddexp(_ld_, _lb_))
        bg_w = np.ones(len(kin['pm_and_paras'])); bg_w[_sel] = 1.0 - _pt
        _exp_tail = _TAIL_INFO['N_d'] * float((_Sd(_g) * _dA)[compute_elliptical_r(_g, sp['new_delta_ra_center'], sp['new_delta_dec_center'],
                                              sp['new_pa_deg'], sp['new_ellipticity'], scale_deg=priors['rhalf_mean'] / 60.0) >= bg_thresh].sum())
        print(f"  --bg-train-weight tail: annulus training {len(_sel):,} stars (r_ell >= {bg_thresh:g} r_h, {_A_ann * 3600:.0f} arcmin^2), "
              f"sum P_tail {_pt.sum():.1f} removed (spatial expectation {_exp_tail:.1f}); {int((_pt > 0.5).sum())} stars at P_tail > 0.5, "
              f"max {_pt.max():.3f}")
    if args.bg_decontam == 'control':                # src_v9_dev: annulus decontamination against a control cone
        bg_w = _decontam_weights(args, kin, priors, bg_train, flag_full_pre=(hp_main, go_main), source_ids=source_ids,
                                 r_ell=r_ell_updated, bg_thresh=bg_thresh)
    if args.bg_train_weight == 'first-pass':
        if args.first_pass_membership is None or source_ids is None:
            raise SystemExit('--bg-train-weight first-pass needs --first-pass-membership and the source ids')
        if args.mw_model == 'mdn':
            raise SystemExit('--bg-train-weight first-pass is implemented for the xd6 MW model only')
        import pandas as _pdfp
        _fp = _pdfp.read_csv(args.first_pass_membership, usecols=['source_id', 'P_dwarf'], dtype={'source_id': np.int64})
        _fp = _fp.set_index('source_id').P_dwarf
        _sid = np.asarray(source_ids, np.int64)
        _need = bg_train & sample
        _miss = _need & ~np.isin(_sid, _fp.index.to_numpy())
        if _miss.any():
            raise SystemExit(f'--first-pass-membership: {int(_miss.sum())} annulus training stars of the fitted sample are missing')
        bg_w = np.ones(len(_sid))
        _has = np.isin(_sid, _fp.index.to_numpy())
        bg_w[_has] = np.clip(1.0 - _fp.reindex(_sid[_has]).to_numpy(float), 0.0, 1.0)
        print(f'  --bg-train-weight first-pass ({args.first_pass_membership}): annulus training {int(bg_train.sum()):,} stars, '
              f'sum (1 - P_dwarf) {bg_w[bg_train].sum():,.1f} (first-pass members removed {bg_train.sum() - bg_w[bg_train].sum():.1f}); '
              f'{int((bg_train & ~_has).sum())} training stars outside the fitted sample keep weight 1')
    mem_w = None                                      # src_v10_dev --member-cmd-weight inv-completeness (synthdiag_1125)
    if args.member_cmd_weight == 'inv-completeness':
        if not args.completeness:
            raise SystemExit('--member-cmd-weight inv-completeness needs --completeness LAW_JSON')
        if v3cal is None or v3cal.get('n10_sources', '5p6p') != 'all' or 'n10_all' not in locals():
            raise SystemExit('--member-cmd-weight inv-completeness needs --gaia-model v3 with all-source n10 counts (no fallback)')
        if not args.member_cmd_weight_cap >= 1.0:
            raise SystemExit('--member-cmd-weight-cap must be >= 1')
        # same law and the same radial n10_all profile as the --completeness block below (copied, not shared, so the default
        # path stays byte-for-byte the src_v9_dev code)
        _lw = json.load(open(args.completeness))
        _w0, _w1, _wbeta = float(_lw['s0']), float(_lw['s1']), float(_lw['beta'])
        _cw = lambda g_, n_: 1.0 / (1.0 + (np.maximum(n_, 1e-3) / np.exp(_w0 + _w1 * (np.clip(g_, 16.0, 21.0) - 20.0)))**_wbeta)
        _wn10 = np.asarray(n10_all, float)[idx]
        _wcx, _wcy = sp['new_delta_ra_center'] / 60.0, sp['new_delta_dec_center'] / 60.0
        _wrs = np.hypot(pos[:, 0] - _wcx, pos[:, 1] - _wcy)
        _wrmax = cone_radius + float(np.hypot(*cone_offset)) + np.hypot(_wcx, _wcy)
        _wed = np.geomspace(max(np.percentile(_wrs, 0.1), 1e-4), _wrmax + 1e-9, 31)
        _wk = np.digitize(_wrs, _wed) - 1
        _wmed = np.array([np.median(_wn10[_wk == i]) if np.sum(_wk == i) >= 20 else np.nan for i in range(len(_wed) - 1)])
        _wrc = np.sqrt(_wed[1:] * _wed[:-1]); _wok = np.isfinite(_wmed)
        if _wok.sum() < 3:
            raise SystemExit('--member-cmd-weight: too few radial bins with >= 20 sources for the n10_all profile')
        _wro = kin['radec_offsets']
        _wr_all = np.hypot(_wro[:, 0] - _wcx, _wro[:, 1] - _wcy)
        _wn_all = np.interp(np.log(np.clip(_wr_all, _wrc[_wok].min(), _wrc[_wok].max())), np.log(_wrc[_wok]), _wmed[_wok])
        _wG = kin['gmags'][:, 0]
        mem_w = np.ones(len(_wG))
        _wsel = member_train & np.isfinite(_wG)
        _winv = 1.0 / _cw(_wG[_wsel], _wn_all[_wsel])
        _ncap = int(np.sum(_winv > args.member_cmd_weight_cap))
        mem_w[_wsel] = np.minimum(_winv, args.member_cmd_weight_cap)
        _wv = mem_w[_wsel]
        _wf = _wsel & (_wG > 20.5)
        print(f'  --member-cmd-weight inv-completeness ({os.path.basename(args.completeness)}, cap {args.member_cmd_weight_cap:g}): '
              f'{int(_wsel.sum()):,} member-CMD training stars, sum w {_wv.sum():,.1f} (x{_wv.sum() / max(len(_wv), 1):.3f}), '
              f'median {np.median(_wv):.3f}, max {_wv.max():.2f}, {_ncap} capped; ESS {_wv.sum()**2 / np.sum(_wv**2):,.1f}; '
              f'G > 20.5: {int(_wf.sum())} stars, sum w {mem_w[_wf].sum():.1f}')
    log_cmd = cmd_log_densities(kin['gmags'], kin['bpmags'], kin['rpmags'],
                                member_train, bg_train, pm_ok, area_ratio,
                                qso['gmags'], qso['bp'], qso['rp'],
                                qso['gerr'], qso['bperr'], qso['rperr'],
                                dwarf_override=dwarf_override,
                                **({} if bg_w is None else dict(bg_weight=bg_w)),
                                **({} if mem_w is None else dict(member_weight=mem_w)))[idx]
    cmd_mix = None
    if args.cmd_member == 'mixture':
        # mixture member CMD (2026-11-09): kde = the bgsub KDE just computed (log_cmd[:, 0]); broad = the MW CMD density
        # (log_cmd[:, 1], annulus KDE: a CMD-agnostic member fraction); the rest = component templates (templates.MIX_SOURCES)
        from templates import target_component_densities, MIX_SOURCES
        from config import JOINT_CMD_LOG_FLOOR
        _names = [s.strip() for s in args.mix_components.split(',') if s.strip()]
        _alpha = [float(a) for a in args.mix_alpha.split(',')]
        if len(_alpha) != len(_names) or any(a <= 0 for a in _alpha):
            raise SystemExit(f'--mix-alpha needs {len(_names)} positive values (one per --mix-components entry)')
        _bad = [n for n in _names if n not in ('kde', 'broad') and n not in MIX_SOURCES]
        if _bad:
            raise SystemExit(f'unknown mixture components {_bad}; known: kde, broad, {", ".join(MIX_SOURCES)}')
        if args.member_cmd_components == 'old':      # src_v9_dev: no young population (M32-like satellites)
            _keep = [n not in ('smc_young', 'smc_loop') for n in _names]
            print('  --member-cmd-components old: dropping ' + ', '.join(n for n, k in zip(_names, _keep) if not k)
                  + ' from the member-CMD mixture')
            _alpha = [a for a, k in zip(_alpha, _keep) if k]; _names = [n for n, k in zip(_names, _keep) if k]
        _tn = [n for n in _names if n in MIX_SOURCES]
        _Lt, _kept = (target_component_densities(kin, priors, _tn, {'gc': args.mix_gc_csv, 'smc': args.mix_smc_csv},
                                                 sig_feh=args.template_sig_feh,
                                                 ebv_cache=os.path.join(os.path.dirname(os.path.abspath(args.mix_gc_csv)),
                                                                        'ebv_cache.json')) if _tn else (np.zeros((len(kin['gmags']), 0)), []))
        _Lt = _Lt[idx]
        _drop = [n for n in _tn if n not in _kept]
        _alpha = [a for n, a in zip(_names, _alpha) if n not in _drop]; _names = [n for n in _names if n not in _drop]; _tn = _kept
        _hasg = np.isfinite(kin['gmags'][idx, 0])
        _cols = []
        for n in _names:
            c_ = log_cmd[:, 0] if n == 'kde' else log_cmd[:, 1] if n == 'broad' else _Lt[:, _tn.index(n)]
            c_ = np.where(np.isfinite(c_), np.maximum(c_, JOINT_CMD_LOG_FLOOR), JOINT_CMD_LOG_FLOOR)
            _cols.append(np.where(_hasg, c_, 0.0))
        cmd_mix = dict(L=np.column_stack(_cols), alpha=np.asarray(_alpha), names=_names)
        print(f'  Mixture member CMD: ' + ', '.join(f'{n} (α {a:g})' for n, a in zip(_names, _alpha))
              + f'  [prior mean weights ' + '/'.join(f'{a / sum(_alpha):.3f}' for a in _alpha) + ']')
    A_cone = np.pi * cone_radius**2
    n_q_exp = qso['surf_dens'] * A_cone
    sig_ln_q = JOINT_LOGN_QSO_SIGMA
    n_hp = int(hp_main[idx].sum())
    if args.flag_model == 'cmd' and n_hp >= 10:
        # The QSO surface density comes from MILLIQUAS-confirmed QSOs in the wide field, and
        # MILLIQUAS coverage is very uneven (NGC 3109: 11 expected vs ~65 found).  CRF3 is
        # near-uniform: centre the prior on the high-purity count over its completeness.
        from config import JOINT_HP_COMPLETENESS, JOINT_LOGN_QSO_SIGMA_HP
        print(f'  N_qso prior: {n_hp} high-purity (CRF3 ∪ MILLIQUAS) sources / {JOINT_HP_COMPLETENESS:.2f} '
              f'= {n_hp / JOINT_HP_COMPLETENESS:.0f}  (surface-density estimate was {n_q_exp:.0f})')
        n_q_exp = n_hp / JOINT_HP_COMPLETENESS
        sig_ln_q = max(JOINT_LOGN_QSO_SIGMA_HP, 1.0 / np.sqrt(n_hp))
    log_flag, flag_idx, flag_rates = flag_log_probs(hp_main[idx], go_main[idx], n_q_exp, len(idx))
    flag_alpha = flag_dirichlet_alphas(flag_rates)
    if getattr(args, 'qso_gaiaonly_budget', False):    # src_v11_dev --qso-gaiaonly-budget (qsodiag_1126)
        _qres = _qso_gaiaonly_budget(
            args, kin, idx, sample, hp_main, go_main, r_ell_updated, bg_thresh, cone_offset, cone_radius, sp, priors,
            log_cmd, n_q_exp, n_hp, flag_rates, flag_idx, log_flag, flag_dirichlet_alphas, zero_motion_chi2)
        _qgb = None                                    # v14p (user 11-30): None = budget term inert (n_zm < 5)
        if _qres is not None:
            log_cmd, n_q_exp, sig_ln_q, flag_rates, flag_alpha, log_flag, _qgb = _qres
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
        if getattr(args, 'mw_flag_rate', 'zero-motion-drop') != 'zero-motion-drop':   # src_v11f_dev faint-blue flag-rate fix
            print(f'  --mw-flag-rate {args.mw_flag_rate}: all {int(np.sum(flag_full == 1))} Gaia-only candidates count in the MW flag-rate training '
                  f'({int(np.sum((flag_full == 1) & (chi2_0 <= 11.34)))} zero-motion ones would be dropped by the default)')
            w_go = np.ones_like(w_go)
        log_flag_cond, _fr = flag_conditional_logp(kin['gmags'], kin['bpmags'], kin['rpmags'],
                                                   flag_full, member_train, bg_train, pm_ok,
                                                   area_ratio, w_go, **({} if bg_w is None else dict(bg_weight=bg_w)))
        log_flag_cond = log_flag_cond[idx]
    # Count priors: MW from the annulus surface density, dwarf from the excess.
    r_cnt = max(7.0, bg_thresh)          # 7 r_h for galaxies; the tidal-radius threshold for clusters
    _ar = _region_areas(cone_offset, cone_radius, _spatial_dict_from_sp(sp),
                        priors['rhalf_mean'] / 60.0, inner=(r_cnt,), outer=(bg_thresh,))
    in_ann = sample & (r_ell_updated >= bg_thresh)
    _bg_sys = 0.1
    if _CTRL is not None:
        in_ann = sample_all & _CTRL & (r_ell_updated >= bg_thresh)
        _bg_sys = float(args.control_bg_sys)
        print(f'  Background density from the control cone: {int(in_ann.sum()):,} sources / {_ar[("out", bg_thresh)]:.2f} deg^2; '
              f'transfer systematic {100 * _bg_sys:.0f} %')
    dens_bg = in_ann.sum() / _ar[('out', bg_thresh)]
    n_in7 = (sample & (r_ell_updated <= r_cnt)).sum()
    n_bg_in7 = dens_bg * _ar[('in', r_cnt)]
    excess = n_in7 - n_bg_in7
    # Uncertainty of the excess: Poisson on both regions plus a 10% systematic on the
    # expected background (Gaia's faint-end completeness varies at that level across a
    # degree with the scanning law).  For UFDs the excess is not significant; then the
    # dwarf-count prior falls back to a very broad one.
    sig_excess = np.sqrt(n_in7 + (n_bg_in7**2 / max(in_ann.sum(), 1)) + (_bg_sys * n_bg_in7)**2)
    excess_significant = excess > 3 * sig_excess
    # v4 (11-24): in dense fields the 10% systematic on the TOTAL background hides any member population (M4: 36458 +- 40741), and the
    # profile was then fixed although the members stand out in PM.  Same test on the PM/parallax-consistent sources (pm_ok); used only to
    # decide whether the density profile is free (the count prior stays the raw-count one).
    _pk = sample & pm_ok
    _pkb = (sample_all & pm_ok) if _CTRL is not None else _pk
    _n_pk, _b_pk = (_pk & (r_ell_updated <= r_cnt)).sum(), (_pkb & in_ann).sum() / _ar[('out', bg_thresh)] * _ar[('in', r_cnt)]
    excess_pm = _n_pk - _b_pk
    sig_excess_pm = np.sqrt(_n_pk + _b_pk**2 / max((_pkb & in_ann).sum(), 1) + (_bg_sys * _b_pk)**2)
    excess_significant_kin = excess_pm > max(5 * sig_excess_pm, 100.0)
    print(f'  Excess of PM-consistent sources over the annulus: {excess_pm:.0f} +- {sig_excess_pm:.0f} '
          f'(raw {excess:.0f} +- {sig_excess:.0f}); density profile {"free" if excess_significant or excess_significant_kin else "fixed"}')
    if excess_significant:
        n_d_exp, sig_ln_d = excess, max(JOINT_LOGN_DWARF_SIGMA, sig_excess / excess)
    else:
        n_d_exp, sig_ln_d = max(excess, 20.0), 2.0
        print(f'  Excess over the annulus density not significant ({excess:.0f} ± {sig_excess:.0f}); '
              f'broad N_dwarf prior ln N ~ N(ln {n_d_exp:.0f}, 2)')
    n_mw_exp = max(len(idx) - max(excess, 0) - n_q_exp, 10.0)
    logN_prior = {'dwarf': (np.log(n_d_exp), sig_ln_d),
                  'mw': (np.log(n_mw_exp), JOINT_LOGN_MW_SIGMA),
                  'qso': (np.log(max(n_q_exp, 1.0)), sig_ln_q)}
    print(f'  Count priors (expected): N_dwarf ≈ {n_d_exp:.0f} (excess over annulus density '
          f'{dens_bg:.0f}/deg²), N_mw ≈ {n_mw_exp:.0f}, N_qso ≈ {n_q_exp:.0f}')
    if getattr(args, 'qso_gaiaonly_budget', False) and log_flag_cond is not None and _qgb is not None:   # src_v11_dev: Gaia-only budget at the prior centres (v14p: not when inert)
        _n_go_obs = int(go_main[idx].sum())
        _e_q = n_q_exp * float(flag_rates['qso'][1]); _e_m = n_mw_exp * float(_fr['mw_go']); _e_d = max(excess, 0) * float(_fr['dwarf_go'])
        _e_q0 = _qgb['n_q_exp_default'] * float(_qgb['qso_rates_default'][1])
        print(f'  Gaia-only budget (--qso-gaiaonly-budget, prior centres): observed {_n_go_obs} Gaia-only (non-high-purity) sources in the '
              f'sample; expected QSO {_e_q:.0f} + MW {_e_m:.0f} + dwarf {_e_d:.0f} = {_e_q + _e_m + _e_d:.0f} (obs/exp '
              f'{_n_go_obs / max(_e_q + _e_m + _e_d, 1e-9):.2f}); default QSO prior would give {_e_q0:.0f} '
              f'(obs/exp {_n_go_obs / max(_e_q0 + _e_m + _e_d, 1e-9):.2f})')
    # Uniform-density check: the MW and QSO classes are spatially uniform over the cone (more of an
    # assumption since the 4-deg cone cap).  First-order planar gradient of the background-region
    # stars against uniform points in the same region: rho ∝ 1 + g·(x − <x>)  =>  <x>_obs − <x> = Cov g.
    _u = np.random.default_rng(1).uniform(size=(200000, 2))
    _rp = np.column_stack([np.sqrt(_u[:, 0]) * cone_radius * np.cos(2 * np.pi * _u[:, 1]),
                           np.sqrt(_u[:, 0]) * cone_radius * np.sin(2 * np.pi * _u[:, 1])]) + np.asarray(cone_offset)
    _rr = compute_elliptical_r(_rp, sp['new_delta_ra_center'], sp['new_delta_dec_center'], sp['new_pa_deg'],
                               sp['new_ellipticity'], scale_deg=priors['rhalf_mean'] / 60.0)
    _reg = _rp[_rr >= bg_thresh]
    _obs = kin['radec_offsets'][in_ann]
    if _CTRL is not None:
        print('  Background density gradient check skipped (--control-cone: the background stars are not in the cone)')
    elif len(_obs) >= 100 and len(_reg) >= 1000:
        _Cr = np.cov(_reg.T)
        _g = np.linalg.solve(_Cr, _obs.mean(0) - _reg.mean(0))
        _ge = np.sqrt(np.diag(np.linalg.inv(_Cr)) / len(_obs))
        _frac = float(np.hypot(*_g) * cone_radius)
        _sig = float(np.hypot(*(_g / _ge)))
        print(f'  Background density gradient: g = ({_g[0]:+.3f} ± {_ge[0]:.3f}, {_g[1]:+.3f} ± {_ge[1]:.3f}) /deg '
              f'(RA, Dec) -> {100 * _frac:.0f}% from centre to cone edge ({_sig:.1f} sigma; '
              f'{len(_obs):,} stars at r_ell >= {bg_thresh:g})')
        if _frac > 0.10 and _sig > 3:
            print('  WARNING: the background density varies by more than 10% across the cone; the MW and QSO '
                  'classes assume a uniform density (consider a smaller --search-radius)')
    nb_inputs = []
    if nbs:
        rng_ = np.random.default_rng(0)
        _u = rng_.uniform(size=(200000, 2))
        _pts = np.column_stack([np.sqrt(_u[:, 0]) * cone_radius * np.cos(2 * np.pi * _u[:, 1]),
                                np.sqrt(_u[:, 0]) * cone_radius * np.sin(2 * np.pi * _u[:, 1])]) + np.asarray(cone_offset)
        A_out = _ar[('out', bg_thresh)]
        yk, Sk = kin['pm_and_paras'], kin['pm_and_para_covs']
        for j, nb in enumerate(nbs):
            tag = f'nb{len(nb_inputs)}'
            r_nb = nb['r_ell_all']
            A_nb = A_cone * float(np.mean(neighbour_r_ell(_pts, nb) <= 2.0))
            n_in_nb = int((sample & (r_nb <= 2.0)).sum())
            if A_nb <= 0 or n_in_nb < 10:
                # a neighbour whose 2 r_h region barely reaches the cone cannot be modelled (zero area
                # -> log 0 in its CMD density); its stars stay out of the MW training set
                print(f"    {nb['name']}: only {n_in_nb} sample stars within 2 r_h inside the cone "
                      f"(area {A_nb * 3600:.1f} arcmin^2) -> no neighbour class")
                continue
            plx0 = 1.0 / nb['distance']
            has_pm = np.isfinite(nb['pmra']) and np.isfinite(nb['pmdec'])
            # PM/parallax pre-selection for the neighbour's CMD training set
            ok_plx = np.abs(yk[:, 2] - plx0) <= 3 * 1.2 * np.sqrt(Sk[:, 2, 2])
            if has_pm:
                d = yk[:, :2] - np.array([nb['pmra'], nb['pmdec']])[None, :]
                C2 = 1.2**2 * Sk[:, :2, :2] + 0.1**2 * np.eye(2)[None]
                ok_pm = np.einsum('ni,nij,nj->n', d, np.linalg.inv(C2), d) <= 9.0
            else:
                ok_pm = np.ones(len(yk), bool)
            pm_ok_nb = np.nan_to_num(ok_plx & ok_pm, nan=False).astype(bool)
            sel_nb = base & (r_nb <= 2.0) & pm_ok_nb & ~hp_main
            ar_nb = A_nb / A_out / s_bg          # neighbour CMD set is uncapped; background capped
            lc_nb = cmd_log_densities(kin['gmags'], kin['bpmags'], kin['rpmags'], sel_nb, bg_train, pm_ok_nb,
                                      ar_nb, qso['gmags'], qso['bp'], qso['rp'], qso['gerr'], qso['bperr'],
                                      qso['rperr'], verbose=False)[idx, 0]
            if args.flag_model == 'cmd':
                _lfn, _frn = flag_conditional_logp(kin['gmags'], kin['bpmags'], kin['rpmags'], flag_full, sel_nb,
                                                   bg_train, pm_ok_nb, ar_nb, w_go, verbose=False)
                lf_nb = _lfn[idx, 0]
                p_flag_nb = 1.0 - (1.0 - _frn['dwarf_go']) * (1.0 - JOINT_FLAG_P_STAR_MQ)
                p_flag_nb_hp = JOINT_FLAG_P_STAR_MQ
            else:
                lf_nb = log_flag[:, 1]
                p_flag_nb = 1.0 - float(flag_rates['star'][0])
                p_flag_nb_hp = float(flag_rates['star'][2])
            lS_nb, fin = neighbour_log_sky(pos, nb, cone_offset, cone_radius)
            n_in = int((sample & (r_nb <= 2.0)).sum()); n_bg_nb = dens_bg * A_nb
            ex = n_in - n_bg_nb; sx = np.sqrt(n_in + (0.1 * n_bg_nb)**2)
            # Plummer: 80% of the light within 2 a; scale the excess to the in-cone total
            if ex > 3 * sx:
                lN_nb = (np.log(ex / 0.8), max(1.0, sx / ex))
            else:
                lN_nb = (np.log(max(ex, 5.0)), 2.0)
            sig_pm = nb['vlos_sigma'] / (4.74 * nb['distance'])
            nb_inputs.append(dict(tag=tag, key=nb['key'], name=nb['name'], log_S=lS_nb, log_cmd=np.maximum(lc_nb, -25.0),
                                  log_flag=lf_nb, logN_prior=lN_nb, p_flag=p_flag_nb, p_flag_hp=p_flag_nb_hp,
                                  mu_prior=[nb['pmra'] if has_pm else 0.0, nb['pmdec'] if has_pm else 0.0, plx0],
                                  mu_sd=[0.5 if has_pm else 2.0, 0.5 if has_pm else 2.0, max(0.1 * plx0, 0.003)],
                                  sig_int=[max(sig_pm, 1e-3), max(sig_pm, 1e-3), 1e-4]))
            print(f"    {nb['name']} class: {int(sel_nb.sum())} CMD-training stars within 2 r_h; "
                  f"{n_in} sample stars within 2 r_h vs {n_bg_nb:.0f} expected background -> "
                  f"ln N ~ N({lN_nb[0]:.2f}, {lN_nb[1]:.2f}); {fin:.2f} of its profile inside the cone; "
                  f"PM prior {'LVD' if has_pm else 'none (diffuse)'}")
    if getattr(args, 'halo_class', None):
        # dev_1123 W4: diffuse host-halo class (uniform over the cone; target-like CMD; host PM)
        import pandas as _pdh
        _lvdh = _pdh.read_csv(LVD_COMB_PATH)
        for _hk in [k.strip() for k in args.halo_class.split(',') if k.strip()]:
            _r = _lvdh[_lvdh.key == _hk]
            if len(_r) != 1 or not np.isfinite(_r.distance.iloc[0]) or not np.isfinite(_r.pmra.iloc[0]) or not np.isfinite(_r.pmdec.iloc[0]):
                raise SystemExit(f'--halo-class {_hk}: needs one LVD row with distance, pmra, pmdec')
            _r = _r.iloc[0]; _plx0 = 1.0 / float(_r.distance); _sv = args.halo_sigma_v / (4.74 * float(_r.distance))
            if log_flag_cond is not None:
                _lfh = log_flag_cond[:, 0]
                _pfh = 1.0 - (1.0 - _fr['dwarf_go']) * (1.0 - JOINT_FLAG_P_STAR_MQ)
            else:
                _lfh = log_flag[:, 0]; _pfh = 1.0 - float(flag_rates['star'][0])
            nb_inputs.append(dict(tag=f'nb{len(nb_inputs)}', key=_hk + '_halo', name=f"{_r['name']} halo",
                                  log_S=np.full(len(idx), -np.log(A_cone)), log_cmd=np.maximum(log_cmd[:, 0], -25.0),
                                  log_flag=_lfh, logN_prior=(np.log(20.0), 2.5), p_flag=_pfh, p_flag_hp=JOINT_FLAG_P_STAR_MQ,
                                  mu_prior=[float(_r.pmra), float(_r.pmdec), _plx0],
                                  mu_sd=[args.halo_pm_sd, args.halo_pm_sd, max(0.1 * _plx0, 0.003)],
                                  sig_int=[max(_sv, 1e-3), max(_sv, 1e-3), 1e-4]))
            print(f"  Halo class {_r['name']} ({_hk}): uniform over the cone, target member CMD, PM prior "
                  f"({float(_r.pmra):+.4f}, {float(_r.pmdec):+.4f}) ± {args.halo_pm_sd} mas/yr, plx {_plx0:.5f}, "
                  f"sigma_int {_sv:.4f} mas/yr ({args.halo_sigma_v:g} km/s), ln N ~ N(ln 20, 2.5)")
    host_sh = None
    if getattr(args, 'bg_host_shape', None) or getattr(args, 'host_class_file', None):
        import json as _jsh, pandas as _pdsh
        for _hf in [f for f in (args.bg_host_shape, args.host_class_file) if f]:
            _H = _jsh.load(open(_hf))
            if abs(float(_H['cone_radius_deg']) - float(cone_radius)) > 1e-6 or np.hypot(*np.asarray(cone_offset, float)) > 1e-9:
                raise SystemExit(f'{_hf}: built for cone radius {_H["cone_radius_deg"]} at offset 0, fit cone {cone_radius} at {cone_offset}')
            if args.spatial_exclude_core and args.spatial_exclude_core > 0:
                raise SystemExit(f'{_hf}: not implemented with --spatial-exclude-core')
            if source_ids is None:
                raise SystemExit(f'{_hf}: needs the source ids')
            _T = _pdsh.read_csv(_H['csv'], dtype={'source_id': np.int64})
            _sid = np.asarray(source_ids, np.int64)[idx]
            _m = _pdsh.Series(np.arange(len(_T)), index=_T.source_id.values)
            _miss = ~np.isin(_sid, _T.source_id.values)
            if _miss.any():
                raise SystemExit(f'{_hf}: {int(_miss.sum())} of {len(_sid)} sample sources have no host row')
            _r = _m.loc[_sid].values
            _s = _T.host_s.values[_r]
            if not (np.all(np.isfinite(_s)) and np.all(_s > 0)):
                raise SystemExit(f'{_hf}: host_s must be finite and > 0')
            if _hf == args.bg_host_shape:
                host_sh = dict(s=_s, sd=np.asarray(_H['s_d_mean'], float))
                print(f"  Host-shaped MW background (src_v12h_dev arm G, {_hf}): s range {_s.min():.3f}-{_s.max():.3f} (cone mean 1), "
                      f"<s d> = ({_H['s_d_mean'][0]:+.3f}, {_H['s_d_mean'][1]:+.3f}), A ~ HalfNormal(10)")
            else:
                _lc = _T.host_log_cmd.values[_r]
                if log_flag_cond is not None:
                    _lfh = log_flag_cond[:, 0]; _pfh = 1.0 - (1.0 - _fr['dwarf_go']) * (1.0 - JOINT_FLAG_P_STAR_MQ)
                else:
                    _lfh = log_flag[:, 0]; _pfh = 1.0 - float(flag_rates['star'][0])
                nb_inputs.append(dict(tag=f'nb{len(nb_inputs)}', key='host', name='M31 host', log_S=np.log(_s) - np.log(A_cone),
                                      log_cmd=np.maximum(np.nan_to_num(_lc, nan=-25.0), -25.0), log_flag=_lfh,
                                      logN_prior=tuple(_H['logN_prior']), p_flag=_pfh, p_flag_hp=JOINT_FLAG_P_STAR_MQ,
                                      mu_prior=list(_H['mu_prior']), mu_sd=list(_H['mu_sd']), sig_int=list(_H['sig_int'])))
                print(f"  M31 host class (src_v12h_dev arm H, {_hf}): control {_H.get('control', '?')}, PM prior {_H['mu_prior']} ± {_H['mu_sd']}, "
                      f"sigma_int {_H['sig_int']}, ln N ~ N({_H['logN_prior'][0]:.2f}, {_H['logN_prior'][1]:.2f}); "
                      f"{int(np.isfinite(_lc).sum())} rows with a host CMD density")
    mw_joint = None
    if args.bg_joint_cmd:
        from data import fit_background_joint
        from joint import mw_joint_per_star
        bgj = fit_background_joint(kin['pm_and_paras'], kin['pm_and_para_covs'], kin['gmags'],
                                   kin['bpmags'], kin['rpmags'], bg_train,
                                   n_components=args.bg_joint_components,
                                   **({} if bg_w is None else dict(weights=bg_w)))
        mw_joint = mw_joint_per_star(bgj, kin['gmags'][idx], kin['bpmags'][idx], kin['rpmags'][idx])
    mw_conditional = False
    if args.mw_model == 'mdn':
        # Sky-wide MW astrometry model (mw_mdn) as the prior, plus a local correction:
        #   p_MW(astrometry | photometry) = (1 − f) p_sky + f p_local,
        # p_local = this annulus' 6-D XD conditioned on photometry.  f is chosen by held-out
        # likelihood on a 20% split of the annulus training stars; the held-out difference
        # local − sky is the substructure diagnostic.  The MW CMD density stays the annulus KDE.
        import mw_mdn
        from scipy.special import logsumexp
        from config import GAIA_MEAN_INFLATE, PM_SYS_ERR, PARALLAX_SYS_ERR
        if mw_joint is None:
            raise SystemExit('--mw-model mdn needs --bg-joint-cmd (the local correction)')
        from config import MW_MDN_PATH
        args.mw_mdn_path = args.mw_mdn_path or MW_MDN_PATH
        _ra, _dec = gaia_ra_dec
        mdn = mw_mdn.load(args.mw_mdn_path)
        ps_sky = mw_mdn.mw_mdn_per_star(mdn, _ra[idx], _dec[idx], kin['gmags'][idx, 0],
                                        kin['bpmags'][idx, 0], kin['rpmags'][idx, 0])
        _cond = lambda ps: (ps[0] - logsumexp(ps[0], axis=1, keepdims=True), ps[1], ps[2])
        # held-out choice of f
        tr_rows = np.where(bg_train & sample_all)[0]
        te = np.zeros(len(bg_train), bool)
        te[tr_rows[np.random.default_rng(args.seed).uniform(size=len(tr_rows)) < 0.2]] = True
        tw = np.where(te)[0]
        S_te = (GAIA_MEAN_INFLATE**2 * kin['pm_and_para_covs'][tw]
                + np.diag([PM_SYS_ERR**2, PM_SYS_ERR**2, PARALLAX_SYS_ERR**2])[None])
        l_sky = mw_mdn.conditional_logp(mw_mdn.mw_mdn_per_star(mdn, _ra[tw], _dec[tw], kin['gmags'][tw, 0],
                                                               kin['bpmags'][tw, 0], kin['rpmags'][tw, 0]),
                                        kin['pm_and_paras'][tw], S_te)
        fs = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
        mix = lambda l_loc, f: np.mean(np.logaddexp(np.log1p(-f) + l_sky if f < 1 else -np.inf,
                                                    np.log(f) + l_loc if f > 0 else -np.inf))
        # the local correction's size is chosen for its role in the mixture (jointly with f),
        # plus the standalone-best K as the diagnostic reference
        K_full = len(bgj['weights'])
        best = (-np.inf, None, None); l_loc_full = None; K_full_used = 0
        for Kl in sorted({3, 5, 10, K_full}):
            if Kl * 30 > (bg_train & ~te).sum():
                continue
            b80 = fit_background_joint(kin['pm_and_paras'], kin['pm_and_para_covs'], kin['gmags'],
                                       kin['bpmags'], kin['rpmags'], bg_train & ~te, n_components=Kl)
            l_loc = mw_mdn.conditional_logp(_cond(mw_joint_per_star(b80, kin['gmags'][tw], kin['bpmags'][tw],
                                                                     kin['rpmags'][tw], prune_tol=0)),
                                            kin['pm_and_paras'][tw], S_te)
            if Kl == K_full or l_loc_full is None or Kl > K_full_used:
                l_loc_full, K_full_used = l_loc, Kl
            for f in fs:
                v = mix(l_loc, f)
                if v > best[0] + 1e-4 or (abs(v - best[0]) <= 1e-4 and best[1] is not None and Kl < best[1]):
                    best = (v, Kl, f)
        K_loc, f_loc = best[1], float(best[2])
        print(f'  MW model: sky MDN ({args.mw_mdn_path.split("/")[-1]}) + local 6-D XD correction; held-out '
              f'<log p> on {len(tw):,} annulus stars: sky {l_sky.mean():+.3f}, local (K={K_full_used}) '
              f'{l_loc_full.mean():+.3f} (local − sky = {l_loc_full.mean() - l_sky.mean():+.3f}/star); '
              f'best mixture {best[0]:+.3f} with local K={K_loc}, f = {f_loc:.2f}')
        l_loc = l_loc_full
        if l_loc.mean() - l_sky.mean() > 0.05:
            print('  NOTE: the local model beats the sky model on held-out annulus stars — unmodelled '
                  'structure (stream, neighbour, LMC/Sgr debris) or a field outside the training footprint')
        if f_loc > 0 and K_loc != K_full:
            bgj = fit_background_joint(kin['pm_and_paras'], kin['pm_and_para_covs'], kin['gmags'],
                                       kin['bpmags'], kin['rpmags'], bg_train, n_components=K_loc)
            mw_joint = mw_joint_per_star(bgj, kin['gmags'][idx], kin['bpmags'][idx], kin['rpmags'][idx], prune_tol=0)
        loc = _cond(mw_joint)
        parts = []
        if f_loc < 1:
            parts.append((ps_sky[0] + np.log1p(-f_loc), ps_sky[1], ps_sky[2]))
        if f_loc > 0:
            parts.append((loc[0] + np.log(f_loc), loc[1], loc[2]))
        from joint import prune_mixture
        mw_joint = prune_mixture(tuple(np.concatenate([p[i] for p in parts], axis=1) for i in range(3)),
                                 label='sky + local MW mixture')
        mw_conditional = True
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
        if v3cal is not None:
            # each QSO informs the field once: when the QSO class follows the field (no --gp-no-qso-shift), QSOs that
            # are also sources of the fit sample enter through the mixture likelihood, not the analytic conditioning
            # (2026-10-20: the first validation fits counted the in-cone MILLIQUAS QSOs twice)
            _qkeep = np.ones(len(qso['ra']), bool)
            if not args.gp_no_qso_shift:
                from scipy.spatial import cKDTree as _KD
                _u = lambda a, d: np.column_stack([np.cos(np.radians(d)) * np.cos(np.radians(a)),
                                                   np.cos(np.radians(d)) * np.sin(np.radians(a)), np.sin(np.radians(d))])
                _dd, _ = _KD(_u(gaia_ra_dec[0][idx], gaia_ra_dec[1][idx])).query(_u(qso['ra'], qso['dec']))
                _qkeep = _dd > np.radians(0.5 / 3600)
                print(f'  v3 GP: {int((~_qkeep).sum())} of {len(_qkeep)} conditioning QSOs are fit-sample sources '
                      f'(QSO class follows the field) -> left out of the analytic conditioning')
            gp = GV3.build_gp_v3(v3cal, priors['radec_center'], extent, gaia_ra_dec[0][idx], gaia_ra_dec[1][idx], G,
                                 np.asarray(_sol_all)[idx], np.asarray(qso['ra'])[_qkeep], np.asarray(qso['dec'])[_qkeep],
                                 q_resid[_qkeep], qso['S'][_qkeep], np.asarray(qso['gmags'])[_qkeep],
                                 np.asarray(qso['sol'])[_qkeep], n_rings=args.gp_rings,
                                 q_ruwe=(np.asarray(qso['ruwe'])[_qkeep] if qso.get('ruwe') is not None else None),
                                 q_mp=(np.asarray(qso['mp'])[_qkeep] if qso.get('mp') is not None else None))
            if args.dump_gp_inputs:
                np.savez(args.dump_gp_inputs, center=np.asarray(priors['radec_center'], float), extent=extent,
                         star_ra=gaia_ra_dec[0][idx], star_dec=gaia_ra_dec[1][idx], star_G=G, star_sol=np.asarray(_sol_all)[idx],
                         star_id=(np.asarray(source_ids)[idx] if source_ids is not None else np.zeros(0, np.int64)),
                         q_ra=np.asarray(qso['ra'])[_qkeep], q_dec=np.asarray(qso['dec'])[_qkeep], q_resid=q_resid[_qkeep],
                         q_S=qso['S'][_qkeep], q_G=np.asarray(qso['gmags'])[_qkeep], q_sol=np.asarray(qso['sol'])[_qkeep],
                         n_rings=args.gp_rings, post_mean_center=gp['post_mean_center'], post_sd_center=gp['post_sd_center'],
                         calib=v3cal['path'])
                print(f'  --dump-gp-inputs: wrote {args.dump_gp_inputs}; exiting before sampling')
                raise SystemExit(0)
            gp['free_amp'] = bool(args.v3_free_amp)
            if args.v3_free_amp:
                print(f"  v3 field GP: FREE amplitude λ ~ LogNormal(0, 1); {gp['n_qso']} QSOs in the likelihood")
            print(f"  v3 field GP: {gp['n_z']} inducing points, {gp['n_qso']} QSOs; field at the centre (G 19, 5p) "
                  f"prior s.d. ({', '.join(f'{1e3 * v:.1f}' for v in gp['prior_sd_center'])}) -> posterior "
                  f"({', '.join(f'{1e3 * m:+.1f} ± {1e3 * v:.1f}' for m, v in zip(gp['post_mean_center'], gp['post_sd_center']))}) "
                  f"µas(/yr) [pmra, pmdec, plx]")
        elif args.gp_kernel == 'crf3g':
            import gp_sys as _gps
            from gp_sys import build_gp_sys_g
            if args.gp_kernel_path:
                _gps.CRF3G_KERNEL_PATH = args.gp_kernel_path
            print(f'  crf3g kernel: {_gps.CRF3G_KERNEL_PATH}')
            gp = build_gp_sys_g(priors['radec_center'], extent, gaia_ra_dec[0][idx], gaia_ra_dec[1][idx], G,
                                np.asarray(source_sol)[idx], qso['ra'], qso['dec'], q_resid, q_var,
                                qso['gmags'], qso['sol'], n_rings=args.gp_rings)
        else:
            gp = build_gp_sys(priors['radec_center'], extent, gaia_ra_dec[0][idx], gaia_ra_dec[1][idx],
                              G, qso['ra'], qso['dec'], q_resid, q_var, q_g=qso['gmags'],
                              n_rings=args.gp_rings, kernel=args.gp_kernel)
    rot = None
    if args.rotation:
        from rotation import galaxy as _rot_galaxy, rotation_basis
        gpr = _rot_galaxy(args.field, params_path=args.rotation_params)   # src_v7: None = built-in table (unchanged)
        rot = rotation_basis(gaia_ra_dec[0][idx], gaia_ra_dec[1][idx], kin['colors'][idx, 0], gpr,
                             thin=args.rotation_thin)
        # near-side sign: compare member PM residuals against +/- rotation (initial members)
        mt = member_train[idx] & np.all(np.isfinite(y), axis=1)
        if mt.sum() > 10:
            w_ = 1.0 / (S[mt, 0, 0] + S[mt, 1, 1] + 0.02**2)
            res = y[mt, :2] - np.average(y[mt, :2], axis=0, weights=w_)
            c2 = {s: float(np.sum(w_[:, None] * (res - s * 0.8 * rot['u0'][mt])**2)) for s in (+1, -1)}
            rot['F_init'] = 0.5 if c2[1] <= c2[-1] else -0.5
            _depth = 'off' if args.rotation_thin else f"h_z = {gpr['h_z_kpc']} kpc, R_d = {gpr['R_d_kpc']} kpc"
            print(f"  Rotation model ({args.field}): tilted rings (bp3m), {int(rot['young'].sum())} blue / "
                  f"{int((1 - rot['young']).sum())} red sources (BP−RP split {gpr['colour_split']}), depth "
                  f"{_depth}; "
                  f"rotation PM rms {1e3 * np.sqrt(np.mean(rot['u0'][mt]**2)):.1f} µas/yr at the members; "
                  f"near-side check Δχ²(+ vs −) = {c2[1] - c2[-1]:+.2f} -> start F at {rot['F_init']:+.1f}")
    if args.kinematic_only:                           # src_v9_dev first pass: PM / parallax / spatial terms only
        if args.max_joint_sources and len(idx) > args.max_joint_sources:
            raise SystemExit('--kinematic-only: likelihood thinning is not supported (it keeps flagged sources)')
        _keep = args.kinematic_only_keep
        if _keep != 'cmd':
            log_cmd = np.zeros_like(log_cmd); cmd_mix = None
        if _keep != 'flags':
            if log_flag_cond is not None:
                log_flag_cond = np.zeros_like(log_flag_cond)
            log_flag = np.zeros_like(log_flag)
            if flag_idx is not None:
                flag_idx = np.zeros_like(flag_idx)   # QSO class: no flag information (flat Dirichlet below)
                flag_alpha = dict(flag_alpha, qso_alpha=np.ones_like(np.asarray(flag_alpha['qso_alpha'], float)))
        if mw_joint is not None and _keep != 'cmd':   # MW 6-D XD marginalised over photometry: astrometric block only
            if mw_conditional:
                raise SystemExit('--kinematic-only needs the xd6 MW model')
            _K = len(bgj['weights']); _N = len(idx)
            _lw = np.log(np.asarray(bgj['weights'], float) / np.sum(bgj['weights']))
            mw_joint = (np.tile(_lw, (_N, 1)), np.tile(np.asarray(bgj['means'], float)[None, :, :3], (_N, 1, 1)),
                        np.tile(np.asarray(bgj['covs'], float)[None, :, :3, :3], (_N, 1, 1, 1)))
        print('  --kinematic-only: CMD / member-mixture / flag terms neutralised, MW = photometry-marginal 6-D XD (first pass)'
              + ('' if _keep == 'none' else f'  [--kinematic-only-keep {_keep}: the {_keep} terms are KEPT]'))
    # --- likelihood subsample for crowded fields ----------------------------------------
    # Every training set above (CMD densities, flag model, MW background, neighbours, count
    # priors) used the full cone.  Only the likelihood is evaluated on a uniform random
    # subset; thin_frac rescales its normalisation, so N_c keep their full-density meaning,
    # and the sources left out get memberships from the same model terms afterwards.
    # QSO candidates (Gaia-only and high-purity flags) are never thinned: they anchor the
    # systematics and the QSO class.
    n_all = len(idx)
    fit_rows = np.arange(n_all)
    thin_frac = 1.0
    thin_p_flag = None
    if args.max_joint_sources and n_all > args.max_joint_sources:
        keep_flags = (1, 2) if args.thin_keep == 'candidates' else (2,)
        flagged = np.isin(flag_idx, keep_flags)
        flag_only = flagged.copy()
        inbox = None
        if args.thin_pm_box > 0:
            if nb_inputs:
                raise SystemExit('--thin-pm-box: neighbour classes are not supported (their kept fractions are not modelled)')
            if log_flag_cond is None:
                raise SystemExit('--thin-pm-box needs the CMD-conditional flag model (--flag-model cmd)')
            from config import PRIOR_MEAN_UNCERT as _PMU
            _mu0 = np.asarray(priors['pm_and_para_mean'], float)
            _Cp = np.diag([_PMU**2, _PMU**2, float(priors['mean_parallax_err'])**2])
            _d = y - _mu0[None, :]
            _C = S + _Cp[None]
            _ok = np.all(np.isfinite(_d), axis=1) & np.all(np.isfinite(_C), axis=(1, 2))
            _chi = np.full(len(y), np.inf)
            _chi[_ok] = np.einsum('ni,ni->n', _d[_ok], np.linalg.solve(_C[_ok], _d[_ok][..., None])[..., 0])
            inbox = _chi < args.thin_pm_box
            flagged = flagged | inbox
        unf = np.where(~flagged)[0]
        n_keep_unf = min(max(int(args.max_joint_sources) - int(flagged.sum()), 1000), len(unf))
        if n_keep_unf < len(unf):
            pick = np.random.default_rng(args.seed + 101).choice(unf, n_keep_unf, replace=False)
            fit_rows = np.sort(np.concatenate([np.where(flagged)[0], pick]))
            thin_frac = n_keep_unf / len(unf)
            # class-average probability of a kept flag (CMD-conditional model: Gaia-only rate
            # θ̄_go scaled by 1 − p_hp*, high-purity p_hp*)
            _pk = lambda go: (1.0 - (1.0 - go) * (1.0 - JOINT_FLAG_P_STAR_MQ) if 1 in keep_flags
                              else JOINT_FLAG_P_STAR_MQ)
            if log_flag_cond is not None:
                thin_p_flag = {'dwarf': _pk(_fr['dwarf_go']), 'mw': _pk(_fr['mw_go'])}
            else:
                thin_p_flag = {}
            thin_p_flag['keep_flags'] = keep_flags
            thin_p_flag['nb'] = [nb['p_flag'] if 1 in keep_flags else nb['p_flag_hp'] for nb in nb_inputs]
            if inbox is not None:
                from scipy.stats import chi2 as _chi2
                _bg = bg_train[idx]
                _hp = hp_main[idx]
                thin_p_flag['dwarf'] = float(1.0 - _chi2.sf(args.thin_pm_box, 3))
                thin_p_flag['mw'] = float(np.mean(flagged[_bg])) if _bg.any() else 0.0
                thin_p_flag['qso_box'] = float(np.mean(inbox[_hp])) if _hp.any() else 0.0
                print(f'  --thin-pm-box {args.thin_pm_box:g}: {int(inbox.sum()):,} sources in the PM/parallax box (+ {int((flag_only & ~inbox).sum()):,} '
                      f'flagged outside it) never thinned; P(kept stratum | class): dwarf {thin_p_flag["dwarf"]:.6f}, MW {thin_p_flag["mw"]:.4f} '
                      f'(annulus training, {int(_bg.sum()):,}), QSO box {thin_p_flag["qso_box"]:.3f} (+ free flag rate)')
            print(f'  Likelihood subsample: {len(fit_rows):,} of {n_all:,} sources — all {int(flagged.sum()):,} '
                  f'{"QSO candidates" if 1 in keep_flags else "high-purity QSOs"} + {n_keep_unf:,} of {len(unf):,} others (thin_frac = {thin_frac:.3f}, '
                  f'--max-joint-sources); training sets and count priors use all {n_all:,}')
    # --- src_v8_dev options (synthdiag_1125): truncated core / crowding completeness; both off by default ---------------------
    core_ex = None
    if args.spatial_exclude_core and args.spatial_exclude_core > 0:
        _Rd = float(args.spatial_exclude_core) / 60.0
        if np.hypot(*cone_offset) + _Rd >= cone_radius:
            raise SystemExit('--spatial-exclude-core: the core disc must lie inside the cone')
        _dc = np.hypot(pos[:, 0] - cone_offset[0], pos[:, 1] - cone_offset[1])
        _out = _dc >= _Rd
        n_core = int((~_out).sum())
        fit_rows = fit_rows[_out[fit_rows]]
        core_ex = dict(radius_deg=_Rd)
        # count priors refer to the region outside the disc: dwarf by the pre-fit profile's mass fraction there, MW / QSO by area
        _a0, _q0 = float(sp['new_a_plummer']) / 60.0, 1.0 - float(sp['new_ellipticity'])
        _th0 = np.radians(float(sp['new_pa_deg']) + 90.0)
        _u = np.random.default_rng(3).uniform(size=(400000, 2))
        _pp = np.column_stack([np.sqrt(_u[:, 0]) * cone_radius * np.cos(2 * np.pi * _u[:, 1]),
                               np.sqrt(_u[:, 0]) * cone_radius * np.sin(2 * np.pi * _u[:, 1])]) + np.asarray(cone_offset)
        _x = _pp[:, 0] - sp['new_delta_ra_center'] / 60.0; _y = _pp[:, 1] - sp['new_delta_dec_center'] / 60.0
        _re = np.hypot(-_x * np.cos(_th0) + _y * np.sin(_th0), (_x * np.sin(_th0) + _y * np.cos(_th0)) / _q0)
        _w = (np.exp(-_re / _a0) if args.spatial_profile == 'sersic' else 1.0 / (1.0 + (_re / _a0)**2)**2)
        _incore = np.hypot(_pp[:, 0] - cone_offset[0], _pp[:, 1] - cone_offset[1]) < _Rd
        f_out_d = float(_w[~_incore].sum() / _w.sum()); f_out_a = 1.0 - (_Rd / cone_radius)**2
        logN_prior = {'dwarf': (logN_prior['dwarf'][0] + np.log(max(f_out_d, 1e-6)), logN_prior['dwarf'][1]),
                      'mw': (logN_prior['mw'][0] + np.log(f_out_a), logN_prior['mw'][1]),
                      'qso': (logN_prior['qso'][0] + np.log(f_out_a), logN_prior['qso'][1])}
        print(f'  --spatial-exclude-core {args.spatial_exclude_core:g}\': {n_core:,} sources within {args.spatial_exclude_core:g}\' of the '
              f'cone centre left out of the likelihood (memberships from the same terms); pre-fit profile mass outside the disc '
              f'{f_out_d:.3f}, area fraction {f_out_a:.4f} -> count priors rescaled (N_c = expected counts outside the disc)')
    compl = None
    if args.completeness:
        if v3cal is None or v3cal.get('n10_sources', '5p6p') != 'all' or 'n10_all' not in locals():
            raise SystemExit('--completeness needs --gaia-model v3 with all-source n10 counts (no fallback)')
        _law = json.load(open(args.completeness))
        _s0, _s1, _beta = float(_law['s0']), float(_law['s1']), float(_law['beta'])
        _c = lambda g_, n_: 1.0 / (1.0 + (np.maximum(n_, 1e-3) / np.exp(_s0 + _s1 * (np.clip(g_, 16.0, 21.0) - 20.0)))**_beta)
        _n10i = np.asarray(n10_all, float)[idx]
        _cx, _cy = sp['new_delta_ra_center'] / 60.0, sp['new_delta_dec_center'] / 60.0
        _rs = np.hypot(pos[:, 0] - _cx, pos[:, 1] - _cy)                       # circular radius about the pre-fit centre, deg
        _rmax = cone_radius + float(np.hypot(*cone_offset)) + np.hypot(_cx, _cy)
        _edges = np.geomspace(max(np.percentile(_rs, 0.1), 1e-4), _rmax + 1e-9, 31)
        _k = np.digitize(_rs, _edges) - 1
        _med = np.array([np.median(_n10i[_k == i]) if np.sum(_k == i) >= 20 else np.nan for i in range(len(_edges) - 1)])
        _rc = np.sqrt(_edges[1:] * _edges[:-1]); _ok = np.isfinite(_med)
        if _ok.sum() < 3:
            raise SystemExit('--completeness: too few radial bins with >= 20 sources for the n10_all profile')
        _nprof = lambda r_: np.interp(np.log(np.clip(r_, _rc[_ok].min(), _rc[_ok].max())), np.log(_rc[_ok]), _med[_ok])
        _Gm = G[member_train[idx] & np.isfinite(G)]
        if len(_Gm) < 20:
            raise SystemExit('--completeness: fewer than 20 member-training stars with G for the luminosity-function weights')
        _cbar = lambda r_: np.mean(_c(_Gm[None, :], _nprof(np.atleast_1d(r_))[:, None]), axis=1)
        # grid where c < 1: polar about the pre-fit centre out to the radius where 1 - cbar < 1e-4 (capped at the cone)
        _rg = np.geomspace(1e-4, _rmax, 400); _cg = _cbar(_rg)
        _rlim = float(_rg[np.where(1 - _cg > 1e-4)[0].max()]) * 1.5 if np.any(1 - _cg > 1e-4) else 0.0
        _nr, _nph = 160, 128
        _re_ = np.linspace(0, max(_rlim, 1e-4), _nr + 1); _rm = 0.5 * (_re_[1:] + _re_[:-1]); _dr = np.diff(_re_)
        _ph = (np.arange(_nph) + 0.5) * 2 * np.pi / _nph
        _RR, _PH = np.meshgrid(_rm, _ph, indexing='ij')
        _gx = (_RR * np.cos(_PH)).ravel() + _cx; _gy = (_RR * np.sin(_PH)).ravel() + _cy
        _gdA = ((_rm * _dr)[:, None] * (2 * np.pi / _nph) * np.ones_like(_PH)).ravel()
        _keep = np.hypot(_gx - cone_offset[0], _gy - cone_offset[1]) < cone_radius
        if core_ex is not None:
            _keep &= np.hypot(_gx - cone_offset[0], _gy - cone_offset[1]) >= core_ex['radius_deg']
        _gr = np.hypot(_gx - _cx, _gy - _cy)
        compl = dict(log_c_all=np.log(_cbar(_rs)), grid=np.column_stack([_gx, _gy])[_keep], dA=_gdA[_keep],
                     log_c_grid=np.log(_cbar(_gr[_keep])))
        print(f"  --completeness {os.path.basename(args.completeness)} (Gaia-only law: n50(G=20) {np.exp(_s0):.1f}, slope {_s1:+.2f}/mag, "
              f"beta {_beta:.2f}): member-LF-averaged detection fraction c = {_cbar(np.array([0.0]))[0]:.3f} at the centre "
              f"(n10_all {_nprof(np.array([0.0]))[0]:.1f}), {_cbar(np.array([_rlim / 3]))[0]:.3f} at {60 * _rlim / 3:.2f}', 1 beyond "
              f"{60 * _rlim / 1.5:.2f}'; {len(_Gm):,} member-training G values, grid {int(_keep.sum()):,} cells")
    is6p_all = (np.asarray(source_sol)[idx] == 95) if source_sol is not None else None
    qsosys_D_idx = (np.asarray(qsosys_D)[idx, :2] if (qsosys_D is not None and args.qso_sys == 'prior') else None)
    pm6p_use = (args.pm6p_offset if is6p_all is not None and 0 < is6p_all.sum() < n_all else 0.0)
    if v3cal is not None and not args.v3_member_nuisance:
        pm6p_use = 0.0                                   # not part of the v3 calibration (a6 scales the 6p field)
    if v3cal is not None:
        zp_idx = GV3.zp_star(v3cal, G)
        print(f"  v3 stars' parallax offset zp(G) for the member classes: median {1e3 * np.median(zp_idx):+.1f} µas")
    tail_lw = tail_d = None
    if args.member_tail:                                 # ab_1119 (gaia-sys 11-18, S26): member heavy-tail mixture weights / scales
        import member_tail as MT
        if v3cal is None or _mp_all is None or _ruwe_all is None or source_sol is None:
            raise SystemExit('--member-tail needs --gaia-model v3 with RUWE, solution type and ipd_frac_multi_peak')
        tail_lw, tail_d = MT.states(args.member_tail, G, np.asarray(_ruwe_all)[idx], np.asarray(_mp_all)[idx], np.asarray(source_sol)[idx] == 95)
        print(f"  member heavy tail ({args.member_tail}): {tail_d.shape[0]} states; median P(PM broad) {np.median(MT.last['f_pm']):.4f}, "
              f"P(plx t) {np.median(MT.last['f_plx']):.4f}; > 0.1 for {np.mean(MT.last['f_pm'] > 0.1):.1%} / {np.mean(MT.last['f_plx'] > 0.1):.1%} of sources")
    short_idx = short_prior = None
    if args.v3_short_free:
        if v3cal is None:
            raise SystemExit('--v3-short-free needs --gaia-model v3')
        short_idx = S_short_all[idx]
        short_prior = tuple(float(v) for v in args.v3_short_free.split(','))
        print(f"  v3 short-range amplitude free: s ~ N({short_prior[0]:+.3f}, {short_prior[1]:.3f}); calibrated short-term "
              f"µα* s.d. median {1e3 * np.sqrt(np.median(short_idx[:, 0, 0])):.1f} µas/yr")
    disp_all = None
    if args.disp_profile:
        import disp_profile as DP
        import pandas as pd
        from config import LVD_CATALOG_PATH
        _mode, _, _k = args.disp_profile.partition(':')
        if _mode not in ('rt', 'iso'):
            raise SystemExit(f'--disp-profile: mode must be rt or iso, got {_mode!r}')
        _spline = _k.startswith('spline')
        n_bins = int((_k[6:] if _spline else _k) or (8 if _spline else 3))
        if gaia_ra_dec is None:
            raise SystemExit('--disp-profile needs the source positions')
        _lvd = pd.read_csv(LVD_CATALOG_PATH)
        _row = _lvd.loc[_lvd.key == _tkey]
        if _tkey is None or len(_row) != 1:
            raise SystemExit(f'--disp-profile: no LVD row for {args.field}')
        _row = _row.iloc[0]
        _vlos, _dist = float(_row['vlos_systemic']), float(_row['distance'])
        if not (np.isfinite(_vlos) and np.isfinite(_dist) and _dist > 0):
            raise SystemExit(f'--disp-profile: LVD vlos_systemic / distance missing for {_tkey} (no fallback)')
        if args.disp_prior:
            _dpm, _dps = (float(v) for v in args.disp_prior.split(','))
        else:
            if not np.isfinite(float(_row['vlos_sigma'])):
                raise SystemExit(f'--disp-profile: LVD has no vlos_sigma for {_tkey}; give --disp-prior (no fallback)')
            _dpm, _dps = float(_row['vlos_sigma']) / (DP.K_PM * _dist), 1.0
        _ra, _dec = gaia_ra_dec[0][idx], gaia_ra_dec[1][idx]
        _ra0, _dec0 = priors['radec_center']
        _A, _c = DP.perspective(_ra, _dec, _ra0, _dec0, _dist, _vlos)
        _eR, _eT, _R = DP.radial_tangential(_ra, _dec, _ra0, _dec0)
        # equal-member bins: PM-consistent candidates minus the annulus (r_ell >= bg_thresh) background density, the
        # background area from uniform points in the cone through the same elliptical radius
        from utils import compute_elliptical_r as _cer_d
        _cand = pm_ok[idx]
        _rng_d = np.random.default_rng(args.seed + 303)
        _u = np.sqrt(_rng_d.uniform(0, 1, 200000)) * cone_radius; _t = _rng_d.uniform(0, 2 * np.pi, 200000)
        _mc = np.asarray(cone_offset, float)[None, :] + np.column_stack([_u * np.cos(_t), _u * np.sin(_t)])
        _rell_mc = _cer_d(_mc, sp['new_delta_ra_center'], sp['new_delta_dec_center'], sp['new_pa_deg'],
                          sp['new_ellipticity'], scale_deg=priors['rhalf_mean'] / 60.0)
        _bgargs = (60 * _R[_cand], (r_ell_updated[idx] >= bg_thresh)[_cand], 60 * np.hypot(_mc[:, 0], _mc[:, 1]),
                   _rell_mc >= bg_thresh, np.pi * (60 * cone_radius)**2)
        _seed = _cand
        _pc = 1e3 * np.hypot(*(np.einsum('nij,j->ni', _A, priors['mean_pm']) + _c - priors['mean_pm']).T)
        _tail = (f'σ prior LogNormal(median {1e3 * _dpm:.1f} µas/yr, ln-s.d. {_dps:.2f}); '
                 f'rotation prior s.d. {1e3 * args.disp_rot_sd:.0f} µas/yr; perspective (v_los {_vlos:+.1f} km/s, d {_dist:.2f} '
                 f'kpc): |Δµ| vs the centre median {np.median(_pc[_seed]):.1f}, max {_pc.max():.1f} µas/yr')
        try:
            if _spline:
                _rr, _F, _tot, _sig_bg = DP.member_cdf_bgsub(*_bgargs)
                _u = np.interp(60 * _R, _rr, _F, left=0.0, right=1.0)
                _ug = np.linspace(0.02, 0.98, 25)
                _Rg = _rr[np.minimum(np.searchsorted(_F, _ug), len(_rr) - 1)]
                disp_all = dict(A=_A, c=_c, eR=_eR, eT=_eT, basis=DP.spline_basis(_u, n_bins), u=_u,
                                grid_basis=DP.spline_basis(_ug, n_bins), grid_R=_Rg, grid_u=_ug, edges=None, bin=None,
                                mode=_mode, sig_prior=(_dpm, _dps), rot_sd=float(args.disp_rot_sd))
                print(f'  Dispersion profile ({_mode}, smooth: {n_bins} cubic B-splines in the member fraction u = F(R) from '
                      f'{int(_cand.sum())} PM-consistent candidates minus background ({_sig_bg:.3f} per arcmin², annulus r_ell >= '
                      f'{bg_thresh:.1f}; ~{_tot:.0f} members); u = 0.25 / 0.5 / 0.75 at '
                      f'{", ".join(f"{_rr[np.searchsorted(_F, q_)]:.2f}" for q_ in (0.25, 0.5, 0.75))} arcmin; P-spline priors): ' + _tail)
            else:
                _edges, _per, _sig_bg = DP.bin_edges_bgsub(*_bgargs, n_bins)
                _bin = np.clip(np.searchsorted(_edges, 60 * _R, side='right') - 1, 0, n_bins - 1)
                disp_all = dict(A=_A, c=_c, eR=_eR, eT=_eT, bin=_bin, edges=_edges, mode=_mode, sig_prior=(_dpm, _dps),
                                rot_sd=float(args.disp_rot_sd))
                print(f'  Dispersion profile ({_mode}, {n_bins} bins, equal-member edges {", ".join(f"{e:.2f}" for e in _edges[1:-1])} arcmin '
                      f'from {int(_cand.sum())} PM-consistent candidates minus background ({_sig_bg:.3f} per arcmin², annulus r_ell >= '
                      f'{bg_thresh:.1f}; ~{", ".join(f"{v:.0f}" for v in _per)} members per bin): ' + _tail)
        except ValueError as _e:
            raise SystemExit(f'--disp-profile: {_e}')
    persp_all = None
    if args.perspective and not args.disp_profile:
        import disp_profile as DP
        import pandas as pd
        from config import LVD_CATALOG_PATH
        if gaia_ra_dec is None:
            raise SystemExit('--perspective needs the source positions')
        if args.priors_json is not None:
            # custom target: v_los and distance from its priors JSON (port of pop_fit_dev_lg, 11-23)
            with open(args.priors_json) as _fh:
                _pj = json.load(_fh)
            if 'vlos_systemic' not in _pj or 'distance' not in _pj:
                raise SystemExit(f'--perspective: {args.priors_json} needs vlos_systemic and distance (no fallback)')
            _row = pd.Series(dict(vlos_systemic=_pj['vlos_systemic'], distance=_pj['distance']))
            _tkey = args.field
        else:
            _lvd = pd.read_csv(LVD_CATALOG_PATH)
            _row = _lvd.loc[_lvd.key == _tkey] if _tkey is not None else _lvd.iloc[:0]
            if len(_row) != 1:
                raise SystemExit(f'--perspective: no unique LVD row for {args.field}')
            _row = _row.iloc[0]
        _vlos, _dist = float(_row['vlos_systemic']), float(_row['distance'])
        if args.perspective_vlos is not None:
            if np.isfinite(_vlos):
                raise SystemExit(f'--perspective-vlos given but the LVD has v_los {_vlos:+.1f} km/s for {_tkey}')
            _vlos = float(args.perspective_vlos)
            print(f'  Perspective: LVD has no v_los for {_tkey}; using the explicit --perspective-vlos {_vlos:+.1f} km/s')
        if not (np.isfinite(_vlos) and np.isfinite(_dist) and _dist > 0):
            raise SystemExit(f'--perspective: LVD vlos_systemic / distance missing for {_tkey} (no fallback)')
        _ra0, _dec0 = priors['radec_center']
        _A, _c = DP.perspective(gaia_ra_dec[0][idx], gaia_ra_dec[1][idx], _ra0, _dec0, _dist, _vlos)
        persp_all = dict(A=_A, c=_c)
        _d_ = np.einsum('nij,j->ni', _A, priors['mean_pm']) + _c - priors['mean_pm']
        _mem_ = member_train[idx]
        _pc = 1e3 * np.hypot(*_d_.T)
        print(f"  Perspective (--perspective): v_los {_vlos:+.1f} km/s, d {_dist:.2f} kpc, centre ({_ra0:.5f}, {_dec0:+.5f}); "
              f"|Δµ| vs the centre over the member training set median {np.median(_pc[_mem_]) if _mem_.any() else np.nan:.2f}, "
              f"max {(_pc[_mem_].max() if _mem_.any() else np.nan):.2f}; over the fitted sources max {_pc.max():.2f} µas/yr")
    G_ref_all = float(np.nanmedian(G))
    col_idx = kin['colors'][idx, 0]
    ct_ref = ct_from = None
    if args.colour_trend:
        _ct_train = col_idx[member_train[idx] & np.isfinite(col_idx)]
        if len(_ct_train):
            ct_ref, ct_from = float(np.median(_ct_train)), 'median of the member training set'
        else:                                            # no member training stars (e.g. And III): η only moves the
            ct_ref = float(np.nanmedian(col_idx))        # reference point; use the whole sample's median colour
            ct_from = 'NO member training stars -> median of the whole joint sample'
        print(f'  Colour trend of the member PM: reference BP−RP {ct_ref:.2f} ({ct_from}); '
              f'{int(np.isnan(col_idx).sum()):,} sources without a usable colour get the no-colour offset')

    def _prior4(s, what):
        v = [float(x) for x in s.split(',')]
        if len(v) != 4 or v[1] <= 0 or v[3] <= 0:
            raise SystemExit(f'{what}: need MU_RA,SD_RA,MU_DEC,SD_DEC with positive SDs, got {s!r}')
        return np.array([v[0], v[2]]), np.array([v[1], v[3]])
    _mt_prior = _prior4(args.mag_trend_prior, '--mag-trend-prior') if args.mag_trend_prior else args.mag_trend_sigma
    _ct_prior = (_prior4(args.colour_trend_prior, '--colour-trend-prior') if args.colour_trend_prior
                 else (0.0, args.colour_trend_sigma))
    if args.mag_trend and args.mag_trend_prior:
        print(f'  Magnitude-trend prior γ ~ N(({_mt_prior[0][0]:+.4f}, {_mt_prior[0][1]:+.4f}), ({_mt_prior[1][0]:.4f}, '
              f'{_mt_prior[1][1]:.4f})) mas/yr/mag (population prior)')
    if args.colour_trend and args.colour_trend_prior:
        print(f'  Colour-trend prior η ~ N(({_ct_prior[0][0]:+.4f}, {_ct_prior[0][1]:+.4f}), ({_ct_prior[1][0]:.4f}, '
              f'{_ct_prior[1][1]:.4f})) mas/yr per mag (population prior)')

    def _rows_nb(rows):
        return [dict(nb, log_S=nb['log_S'][rows], log_cmd=nb['log_cmd'][rows], log_flag=nb['log_flag'][rows])
                for nb in nb_inputs]

    def _rows_gp(rows):
        if gp is None:
            return None
        if gp.get('mode') == 'v3':
            return dict(gp, W3=gp['W3'][rows], fitc=gp['fitc'][rows])
        return dict(gp, W=[w[rows] for w in gp['W']])

    def _rows_rot(rows):
        if rot is None:
            return None
        return dict(rot, **{k_: rot[k_][rows] for k_ in ('u0', 'a_p', 'a_i', 'b_pp', 'b_ii', 'b_pi', 'V0', 'young')})

    def _rows_disp(rows):
        if disp_all is None:
            return None
        return dict(disp_all, **{k_: disp_all[k_][rows] for k_ in ('A', 'c', 'eR', 'eT', 'bin', 'basis', 'u')
                                 if disp_all.get(k_) is not None})

    def _rows_persp(rows):
        if persp_all is None:
            return None
        return {k_: v_[rows] for k_, v_ in persp_all.items()}

    use_grad = args.bg_gradient == 'on' or (args.bg_gradient == 'auto' and (cone_radius > 1.5 or getattr(args, '_nb_absorbed', False)))
    if args.bg_gradient == 'auto':
        print(f"  Background gradient: {'on' if use_grad else 'off'} (auto: cone radius {cone_radius:.2f} deg vs 1.5)")
    fixed_sp_joint = None if args.fix_spatial == 'free' else sp
    if args.fix_spatial == 'free' and args.auto_fix_spatial and not (excess_significant or excess_significant_kin):
        _sd = _spatial_dict_from_priors(priors, args.spatial_profile)
        fixed_sp_joint = {'new_a_plummer': _sd['a'], 'new_delta_ra_center': 0.0, 'new_delta_dec_center': 0.0,
                          'new_ellipticity': _sd['ellipticity'], 'new_pa_deg': float(_sd['pa_deg'])}
        print(f"  Member excess not significant -> density profile FIXED at the catalogue morphology in the joint "
              f"likelihood (--auto-fix-spatial): a = {_sd['a']:.2f}', e = {_sd['ellipticity']:.2f}, PA = {_sd['pa_deg']:.0f} deg")

    if getattr(args, 'mw_flag_rate', 'zero-motion-drop') == 'residual' and log_flag_cond is not None:   # src_v11f_dev
        from config import JOINT_FLAG_P_STAR_MQ as _php
        _lf1 = log_flag_cond[:, 1]; _fl = np.asarray(flag_idx)
        _p = np.where(_fl == 1, np.exp(_lf1) / (1 - _php), np.where(_fl == 0, 1 - np.exp(_lf1) / (1 - _php), np.nan))
        _cmw = (np.logaddexp.reduce(mw_joint[0], axis=1) if (mw_joint is not None and not mw_conditional) else log_cmd[:, 1])
        _lq = logN_prior['qso'][0] + log_cmd[:, 2]; _lm = logN_prior['mw'][0] + _cmw
        _wq = np.exp(_lq - np.logaddexp(_lq, _lm)); _thq = float(flag_rates['qso'][1])
        _pn = np.clip((_p - _wq * _thq) / np.maximum(1 - _wq, 1e-6), 1e-4, 1 - 1e-4)
        _new = np.where(_fl == 1, np.log(_pn * (1 - _php)), np.where(_fl == 0, np.log((1 - _pn) * (1 - _php)), _lf1))
        _ok = np.isfinite(_new)
        print(f'  --mw-flag-rate residual: QSO share of the non-dwarf prior median {np.median(_wq):.3f}, theta_go centre {_thq:.3f}; '
              f'MW P(Gaia-only|x) median at Gaia-only sources {np.median(_p[_fl == 1]) if np.any(_fl == 1) else np.nan:.3f} -> '
              f'{np.median(_pn[_fl == 1]) if np.any(_fl == 1) else np.nan:.3f}')
        log_flag_cond = log_flag_cond.copy(); log_flag_cond[_ok, 1] = _new[_ok]
    def _build(rows, tf):
        return build_joint_model(
            pos[rows], y[rows], S[rows], G[rows], log_cmd[rows], log_flag[rows], cone_offset, cone_radius,
            priors, sp, bg_model,
            spatial_profile=args.spatial_profile,
            fixed_spatial=fixed_sp_joint,
            logN_prior=logN_prior, delta_pm_sys_init=qso['delta_init'],
            flag_idx=flag_idx[rows] if flag_idx is not None else None, flag_alpha=flag_alpha,
            mw_joint=tuple(a_[rows] for a_ in mw_joint) if mw_joint is not None else None,
            log_flag_cond=log_flag_cond[rows] if log_flag_cond is not None else None,
            neighbours=_rows_nb(rows), mw_joint_conditional=mw_conditional,
            mag_trend=args.mag_trend, rotation=_rows_rot(rows),
            keep_floor_prior=args.gp_keep_floor_prior, gp_qso_shift=not args.gp_no_qso_shift,
            plx_pop_offset=(args.plx_pop_offset if (gp is None or args.plx_pop_offset_gp) else 0.0),
            pm6p_offset=pm6p_use, is6p=is6p_all[rows] if is6p_all is not None else None,
            qso_drift=qso_drift[rows] if qso_drift is not None else None,
            qso_drift_train=qso_drift_train, gp_sys=_rows_gp(rows),
            y_obs_qso=qso['y'], S_obs_qso=qso['S'], gmags_qso=qso['gmags'],
            log_prior_qso_train=qso['log_prior_train'], thin_frac=tf, thin_p_flag=thin_p_flag,
            g_ref=G_ref_all, bg_gradient=use_grad, mag_trend_sigma=_mt_prior,
            qsosys_D=(qsosys_D_idx[rows] if qsosys_D_idx is not None else None),
            gaia_v3=(dict(((dict(S_tot=S[rows] + gp['fitc'][rows], zp=zp_idx[rows]) if short_idx is None else
                      dict(S_tot=S[rows] + gp['fitc'][rows] - short_idx[rows], zp=zp_idx[rows], S_short=short_idx[rows],
                           short_prior=short_prior))), **({} if tail_lw is None else dict(tail_logw=tail_lw[rows], tail_d=tail_d)))
                     if v3cal is not None else None),
            colour_trend=(dict(c=col_idx[rows], c_ref=ct_ref, mu=_ct_prior[0], sigma=_ct_prior[1], sigma_nocol=0.05)
                          if args.colour_trend else None),
            mw_tail=(dict(w=args.mw_tail, sd_pm=args.mw_tail_sd_pm, sd_plx=args.mw_tail_sd_plx) if args.mw_tail > 0 else None),
            disp_profile=_rows_disp(rows), perspective=_rows_persp(rows),
            cmd_mix=(dict(cmd_mix, L=cmd_mix['L'][rows]) if cmd_mix is not None else None),
            **({} if core_ex is None else dict(core_exclude=core_ex)),
            **({} if host_sh is None else dict(host_shape=dict(host_sh, s=host_sh['s'][rows]))),
            **({} if compl is None else dict(completeness=dict(log_c=compl['log_c_all'][rows], grid=compl['grid'], dA=compl['dA'],
                                                              log_c_grid=compl['log_c_grid']))))

    model, terms = _build(fit_rows, thin_frac)
    trace = run_gmm_model(model, draws=args.draws, tune=args.tune, chains=args.chains,
                          seed=args.seed, sampler=args.sampler,
                          sampler_threads=args.sampler_threads,
                          nutpie_backend=args.nutpie_backend)
    print('  Computing joint membership probabilities from the model terms...')
    _ds = {'rng': np.random.default_rng(int(args.seed) + 777)}   # src_v8_dev item 1: per-draw Σ r, Σ r(1 − r), one Bernoulli count (P unchanged)
    P_fit = joint_membership(model, terms, trace, n_samples=args.n_member_samples, seed=args.seed, draw_sums=_ds)
    draw_sums = dict(S1=_ds['S1'].copy(), S2=_ds['S2'].copy(), M=_ds['M'].copy(), idx=_ds['idx'])
    in_fit = np.zeros(n_all, bool); in_fit[fit_rows] = True
    if len(fit_rows) < n_all:
        # the same model graph on the left-out sources (in chunks), evaluated at the same draws
        # (src_v8_dev: also the --spatial-exclude-core rows; with neither option this is the v7 thinning branch)
        P = np.zeros((n_all, P_fit.shape[1])); P[fit_rows] = P_fit
        rest = np.where(~in_fit)[0]
        for c0 in range(0, len(rest), 50000):
            rr = rest[c0:c0 + 50000]
            m2, t2 = _build(rr, thin_frac)
            _ds = {'rng': np.random.default_rng(int(args.seed) + 778 + c0)}
            P[rr] = joint_membership(m2, t2, trace, n_samples=args.n_member_samples, seed=args.seed, draw_sums=_ds)
            draw_sums['S1'] += _ds['S1']; draw_sums['S2'] += _ds['S2']; draw_sums['M'] += _ds['M']
    if thin_frac < 1.0:
        _unf_fit = in_fit & ~flagged
        print(f'  Memberships for the {len(rest):,} thinned-stratum sources outside the likelihood subsample: '
              f'Σ P_dwarf = {P[rest, 0].sum():.1f} vs {P[_unf_fit, 0].sum():.1f} for the fitted thinned-stratum '
              f'sources (expected ratio {(1 - thin_frac) / thin_frac:.2f})')
    if len(fit_rows) == n_all:
        P = P_fit
    _stk = (trace.posterior.ds if hasattr(trace.posterior, 'ds') else trace.posterior).stack(sample=('chain', 'draw'))
    draw_sums['N_dwarf'] = np.asarray(_stk['N_dwarf'].values)[draw_sums['idx']]
    if 'N_dwarf_intrinsic' in _stk:                  # --completeness: intrinsic (completeness-corrected) in-cone expectation
        draw_sums['N_dwarf_intrinsic'] = np.asarray(_stk['N_dwarf_intrinsic'].values)[draw_sums['idx']]
    P_nb = {nb['key']: P[:, 3 + j] for j, nb in enumerate(nb_inputs)}
    for j, nb in enumerate(nb_inputs):
        print(f"  {nb['name']}: Σ P = {P[:, 3 + j].sum():.1f}, {(P[:, 3 + j] > 0.5).sum()} sources at P > 0.5")
    P = P[:, :3]
    # Prior membership before kinematics: P(dwarf | position, CMD, flag), at the
    # posterior medians.  This is the quantity the "prior" plots now show.
    _post = trace.posterior.ds if hasattr(trace.posterior, 'ds') else trace.posterior
    if short_idx is not None:
        _s = np.asarray(_post['v3_short_logfac']).ravel()
        print(f'  v3 short-range log factor: {np.median(_s):+.3f} ± {_s.std():.3f} (prior N({short_prior[0]:+.3f}, '
              f'{short_prior[1]:.3f})); amplitude factor {np.exp(np.median(_s)):.2f}')
    if disp_all is not None and disp_all.get('basis') is not None:
        _q = lambda v: np.percentile(np.asarray(_post[v]).reshape(-1, len(disp_all['grid_R'])), [16, 50, 84], axis=0)
        print('  Dispersion profile, smooth (µas/yr; 16/50/84 percentiles at member fractions u; T/R ratio; mean tangential '
              'PM, + = counter-clockwise):')
        _sR, _sT, _rt = _q('disp_prof_sigma_R'), _q('disp_prof_sigma_T'), _q('disp_prof_sigma_T_over_R')
        _rot = _q('disp_prof_rot_T') if 'disp_prof_rot_T' in _post else None
        for g in range(0, len(disp_all['grid_R']), 3):
            print(f"    u {disp_all['grid_u'][g]:.2f}  R {disp_all['grid_R'][g]:6.2f}′: σ_R {1e3 * _sR[1, g]:.1f} [{1e3 * _sR[0, g]:.1f}, "
                  f"{1e3 * _sR[2, g]:.1f}]  σ_T {1e3 * _sT[1, g]:.1f} [{1e3 * _sT[0, g]:.1f}, {1e3 * _sT[2, g]:.1f}]  "
                  f"T/R {_rt[1, g]:.3f} [{_rt[0, g]:.3f}, {_rt[2, g]:.3f}]"
                  + (f"  v_T {1e3 * _rot[1, g]:+.1f} [{1e3 * _rot[0, g]:+.1f}, {1e3 * _rot[2, g]:+.1f}]" if _rot is not None else ''))
    elif disp_all is not None:
        _q = lambda v: np.percentile(np.asarray(_post[v]).reshape(-1, len(disp_all['edges']) - 1), [16, 50, 84], axis=0)
        _e = disp_all['edges']
        _nb = np.bincount(disp_all['bin'], weights=P[:, 0], minlength=len(_e) - 1)          # Σ P_member per bin
        print('  Dispersion profile (µas/yr; 16/50/84 percentiles; T/R ratio; mean tangential PM, + = counter-clockwise):')
        _sR, _sT, _rt = _q('disp_sigma_R'), _q('disp_sigma_T'), _q('disp_sigma_T_over_R')
        _rot = _q('disp_rot_T') if 'disp_rot_T' in _post else None
        for b in range(len(_e) - 1):
            print(f"    bin {b} [{_e[b]:.2f}, {_e[b + 1]:.2f}) arcmin: σ_R {1e3 * _sR[1, b]:.1f} [{1e3 * _sR[0, b]:.1f}, "
                  f"{1e3 * _sR[2, b]:.1f}]  σ_T {1e3 * _sT[1, b]:.1f} [{1e3 * _sT[0, b]:.1f}, {1e3 * _sT[2, b]:.1f}]  "
                  f"T/R {_rt[1, b]:.3f} [{_rt[0, b]:.3f}, {_rt[2, b]:.3f}]  (Σ P {_nb[b]:.0f})"
                  + (f"  v_T {1e3 * _rot[1, b]:+.1f} [{1e3 * _rot[0, b]:+.1f}, {1e3 * _rot[2, b]:+.1f}]" if _rot is not None else ''))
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
    if compl is not None:                             # src_v8_dev --completeness: S c / Z  (Z = frac_in x mean completeness)
        lS += compl['log_c_all'] - np.log(med('dwarf_completeness_mean'))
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
    if cmd_mix is not None:                           # mixture member CMD at the posterior-median weights
        _wm = np.median(np.asarray(_post['cmd_mix_w']).reshape(-1, len(cmd_mix['names'])), axis=0); _wm = _wm / _wm.sum()
        _ws = np.asarray(_post['cmd_mix_w']).reshape(-1, len(cmd_mix['names']))
        log_cmd_pri[:, 0] = np.logaddexp.reduce(np.log(_wm)[None, :] + cmd_mix['L'], axis=1)
        print('  Mixture member-CMD weights (median [16, 84]): ' + '; '.join(
            f"{n} {np.median(_ws[:, k]):.3f} [{np.percentile(_ws[:, k], 16):.3f}, {np.percentile(_ws[:, k], 84):.3f}]"
            for k, n in enumerate(cmd_mix['names'])))
    if mw_joint is not None and not mw_conditional:   # 6-D XD: its photometric marginal is the MW CMD density
        log_cmd_pri[:, 1] = np.logaddexp.reduce(mw_joint[0], axis=1)
    lS_mw = lS_q = 0 * lS
    if use_grad:
        _d = (pos - np.asarray(cone_offset)[None, :]) / cone_radius
        _um = np.median(np.asarray(_post['bg_grad_mw']).reshape(-1, 2), axis=0)
        _uq = np.median(np.asarray(_post['bg_grad_qso']).reshape(-1, 2), axis=0)
        lS_mw = np.log(np.clip(1 + _d @ _um, 1e-3, None)); lS_q = np.log(np.clip(1 + _d @ _uq, 1e-3, None))
        _sm = np.asarray(_post['bg_grad_mw']).reshape(-1, 2).std(0); _sq = np.asarray(_post['bg_grad_qso']).reshape(-1, 2).std(0)
        print(f'  Background gradients (fractional change centre -> cone edge, RA / Dec): '
              f'MW ({_um[0]:+.3f} ± {_sm[0]:.3f}, {_um[1]:+.3f} ± {_sm[1]:.3f}); '
              f'QSO ({_uq[0]:+.3f} ± {_sq[0]:.3f}, {_uq[1]:+.3f} ± {_sq[1]:.3f})')
    if host_sh is not None:                           # src_v12h_dev arm G: host factor at the posterior medians
        _Ah = np.asarray(_post['bg_host_A']).ravel(); _Am = float(np.median(_Ah))
        _Zh = 1.0 + _Am + (_Am * float(np.dot(host_sh['sd'], _um)) if use_grad else 0.0)
        lS_mw = lS_mw + np.log1p(_Am * host_sh['s']) - np.log(max(_Zh, 1e-6))
        print(f'  Host-shape amplitude A = {_Am:.3f} [{np.percentile(_Ah, 16):.3f}, {np.percentile(_Ah, 84):.3f}] (host / uniform MW at cone-mean s)')
    _A_lik = A_cone if core_ex is None else A_cone - np.pi * core_ex['radius_deg']**2     # src_v8_dev: likelihood-region area
    pri = np.stack([lnN[0] + lS, lnN[1] - np.log(_A_lik) + lS_mw,
                    lnN[2] - np.log(_A_lik) + lS_q]) + (log_cmd_pri + log_flag_post).T
    if nb_inputs:
        pri = np.vstack([pri] + [np.log(med(f"N_{nb['tag']}")) + nb['log_S'] + nb['log_cmd'] + nb['log_flag']
                                 for nb in nb_inputs])
    lp_dw = pri[0] - np.logaddexp.reduce(pri, axis=0)
    log_prior_ws = np.column_stack([lp_dw, np.log1p(-np.exp(np.minimum(lp_dw, -1e-12)))])
    # PM of a 5p member at reference magnitudes (user 10-30, LAB_NOTEBOOK 2.45): G_min (brightest 5p member; for literature
    # comparison), G_med (median G of the 5p members), G = 20 (headline value for dynamics); µ_dwarf (+ field) + γ (G − 20)
    # + η (c − c_ref) [no-colour offset for colour-masked members], the colour term averaged over the 20 5p members nearest in G (the 20 brightest at G_min), per draw.
    ref_pm = None
    _m5 = (P[:, 0] > 0.5) & np.isfinite(G) & (~np.asarray(is6p_all, bool) if is6p_all is not None else True)
    if 'mu_dwarf' in _post and _m5.sum() >= 20:
        _dr = lambda v, k: np.asarray(_post[v]).reshape(-1, k) if v in _post else None
        _b = _dr('mu_dwarf', 3)[:, :2] + (_dr('gp_sys_mean_all', 3)[:, :2] if 'gp_sys_mean_all' in _post else 0.0)
        _g = _dr('mag_trend_gamma', 2); _e = _dr('colour_trend_eta', 2); _n = _dr('nocolour_offset', 2)
        _G5, _c5 = G[_m5], col_idx[_m5]; _o = np.argsort(_G5)
        ref_pm = []
        for _lab, _gr in (('G_min', _G5.min()), ('G_med', float(np.median(_G5))), ('G=20', 20.0)):
            _nr = _o[:20] if _lab == 'G_min' else np.argsort(np.abs(_G5 - _gr))[:20]
            _has = np.isfinite(_c5[_nr])
            _dc = np.where(_has, np.clip(np.where(_has, _c5[_nr], 0.0), -0.5, 3.0) - (ct_ref if ct_ref is not None else 0.0), 0.0)
            _mu = (_b + (_g * (_gr - 20) if _g is not None else 0.0) + (_e * _dc.mean() if _e is not None else 0.0)
                   + (_n * (~_has).mean() if _n is not None else 0.0))
            ref_pm.append(dict(ref=_lab, G=float(_gr), bp_rp=float(np.nanmedian(_c5[_nr])) if _has.any() else np.nan,
                               n_5p_members=int(_m5.sum()), pmra=float(np.median(_mu[:, 0])), pmra_sd=float(_mu[:, 0].std()),
                               pmdec=float(np.median(_mu[:, 1])), pmdec_sd=float(_mu[:, 1].std())))
        print('  PM of a 5p member at reference magnitudes (members\' colours there; mas/yr): ' + '; '.join(
            f"{r['ref']} (G {r['G']:.2f}, BP−RP {r['bp_rp']:.2f}) {r['pmra']:+.4f} ± {r['pmra_sd']:.4f}, "
            f"{r['pmdec']:+.4f} ± {r['pmdec_sd']:.4f}" for r in ref_pm))
    return dict(trace=trace, keep_inds=idx, pos_obs=pos, y_obs=y, S_obs=S, gmags_obs=G,
                P=P, P_nb=P_nb, log_prior_ws=log_prior_ws, survey_area=A_cone, sample=sample,
                in_fit=in_fit, thin_frac=thin_frac, ref_pm=ref_pm, draw_sums=draw_sums,
                cmd_mix_names=(list(cmd_mix['names']) if cmd_mix is not None else None))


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
                      spatial_profile='sersic', cmd_mix_names=None):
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

    # Mixture member-CMD weights (--cmd-member mixture): one row per kept component, cmd_mix_w[<name>]
    if 'cmd_mix_w' in avail:
        post_v = _flat(post, 'cmd_mix_w')
        if cmd_mix_names is None or post_v.shape[1] != len(cmd_mix_names):
            raise SystemExit(f'cmd_mix_w has {post_v.shape[1]} components but {cmd_mix_names} names were passed')
        pri_v = _flat(prior, 'cmd_mix_w') if 'cmd_mix_w' in pri_avail else None
        for k, n in enumerate(cmd_mix_names):
            _add(f'cmd_mix_w[{n}]', post_v[:, k], pri_v[:, k] if pri_v is not None else None,
                 '', f'Mixture member-CMD weight of component {n} (Dirichlet)')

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
        'cmd_mix_components': list(cmd_mix_names) if cmd_mix_names is not None else None,
        'ra_center_prior':  ra_c,
        'dec_center_prior': dec_c,
        'generated_utc':    datetime.now(timezone.utc).isoformat(),
    }
    meta.update(_V14P_STATUS)                         # v14p (user 11-30): option status keys (only when those flags are used)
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
    if args.disp_profile and args.likelihood != 'joint':
        raise SystemExit('--disp-profile is implemented for --likelihood joint only')
    if args.perspective_vlos is not None and not args.perspective:
        raise SystemExit('--perspective-vlos needs --perspective')
    if args.perspective and args.likelihood != 'joint':
        raise SystemExit('--perspective is implemented for --likelihood joint only')
    import release as _rel
    _rel.RELEASE = args.release
    if args.release == 'dr4':
        if args.dr4_cuts:
            _rel.load_cuts(args.dr4_cuts)
        if args.pseudocolour_conditioning != 'mean-preserving' and args.pseudocolour_conditioning != 'off':
            raise SystemExit('--release dr4: 6p colour conditioning is OFF by decision (HANDOFF §4.3)')
        args.pseudocolour_conditioning = 'off'
        for _f in ('bg_decontam', 'gaia_csv', 'control_dir', 'bp3m_dir'):
            if getattr(args, _f, None) not in (None, False, 'off', 'none'):
                raise SystemExit(f'--release dr4: --{_f.replace("_", "-")} is not ported to DR4 yet')
        if args.qso_sys != 'off' or args.gp_systematics:
            raise SystemExit('--release dr4: pass 0 runs without any systematics model (--qso-sys off, no GP)')
        print('  --release dr4: local DR4 mirror, main AGIS 6p, tentative_parallax_bias, 6p colour conditioning OFF, '
              f'cuts from {args.dr4_cuts}')
    elif args.dr4_cuts:
        raise SystemExit('--dr4-cuts needs --release dr4')
    import data as _data_mod
    _data_mod.APPLY_PARALLAX_ZP = not args.no_parallax_zp
    _data_mod.BRIGHT_FRAME = None if args.bright_frame_correction == 'none' else args.bright_frame_correction
    _data_mod.CONDITION_6P = args.pseudocolour_conditioning != 'off'
    _data_mod.CONDITION_6P_MODE = args.pseudocolour_conditioning
    if args.strict_quality:
        _data_mod.RUWE_MAX = 1.2
        _data_mod.QUALITY_AEN_SIG_MAX = 1.0
        _data_mod.QUALITY_IPD_GOF_MAX = 0.1
        _data_mod.QUALITY_VIS_MIN = 10
        _data_mod.QUALITY_BLEND_MAX = 0.1
    if args.ruwe_max is not None:
        _data_mod.RUWE_MAX = args.ruwe_max
    _data_mod.QUALITY_CSTAR_AS_MISSING_COLOUR = bool(args.cstar_as_missing_colour)
    if args.exclude_nss and args.release != 'dr4':
        raise SystemExit('--exclude-nss is implemented for --release dr4 only (the DR3 cache lacks non_single_star)')
    _data_mod.EXCLUDE_NSS = bool(args.exclude_nss)
    if args.member_train_min is None:
        from config import MEMBER_TRAIN_MIN
        args.member_train_min = MEMBER_TRAIN_MIN
    if args.member_train_faint_min is None:
        from config import MEMBER_TRAIN_FAINT_MIN
        args.member_train_faint_min = MEMBER_TRAIN_FAINT_MIN
    if args.release == 'dr4':
        print(f'  Field-star quality (DR4): thresholds from {args.dr4_cuts} = {_rel.DR4_CUTS}')
    print(f'  Field-star quality: RUWE < {_data_mod.RUWE_MAX:g}, AEN_sig <= {_data_mod.QUALITY_AEN_SIG_MAX:g}, '
          f'ipd_gof <= {_data_mod.QUALITY_IPD_GOF_MAX}, vis_periods >= {_data_mod.QUALITY_VIS_MIN}, '
          f'blend <= {_data_mod.QUALITY_BLEND_MAX}'
          + (', photometric-flag failures kept with colour masked' if args.cstar_as_missing_colour else '') + (' (cuts other than RUWE off)' if args.no_quality_cuts else ''))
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
    _ctrl_file = None
    if args.control_cone is not None:
        global _CTRL, _CTRL_AREA
        _cra, _cdec, _cR = args.control_cone
        _ctrl_file = os.path.join(args.control_dir, f'gaia_dr3_{_cR * 60.0:.0f}arcmin.csv.gz')
        for _f in (_ctrl_file, _ctrl_file + '.n10all.csv.gz', os.path.join(args.control_dir, 'DONE')):
            if not os.path.exists(_f):
                raise SystemExit(f'--control-cone: {_f} missing (prefetch the control cone first; no fallback)')
        print(f'  Control cone (src_v7 --control-cone): centre ({_cra:.4f}, {_cdec:+.4f}), R = {_cR:g} deg <- {_ctrl_file}')
        _cdf = load_gaia_data(field, lvd_df, apply_quality=not args.no_quality_cuts, csv_path=_ctrl_file)
        from astropy.coordinates import SkyCoord as _SC
        import astropy.units as _u
        _sep = _SC(_cdf['ra'].to_numpy(float) * _u.deg, _cdf['dec'].to_numpy(float) * _u.deg).separation(
            _SC(_cra * _u.deg, _cdec * _u.deg)).deg
        if _sep.max() > _cR + 1e-6 or _sep.max() < 0.95 * _cR:
            raise SystemExit(f'--control-cone: {_ctrl_file} does not match the cone (max separation {_sep.max():.4f} deg vs R {_cR})')
        if np.isin(_cdf['source_id'].to_numpy(np.int64), gaia_df['source_id'].to_numpy(np.int64)).any():
            raise SystemExit('--control-cone: the control cone overlaps the target cone')
        import pandas as _pd
        gaia_df = _pd.concat([gaia_df.assign(_is_control=False), _cdf.assign(_is_control=True)], ignore_index=True)
        _CTRL_AREA = float(np.pi * _cR**2)
        print(f'  Control cone: {len(_cdf):,} sources after the same quality cuts (area {_CTRL_AREA:.2f} deg^2); appended to the '
              f'{int((~gaia_df._is_control).sum()):,} target sources as background-training rows only')
    if args.colour_max is not None:
        # blue-only counterpart of --colour-min (2026-10-21): only BP−RP < colour_max; no-colour sources dropped
        _n0 = len(gaia_df)
        _br = gaia_df['bp_rp'].to_numpy(float)
        gaia_df = gaia_df[np.isfinite(_br) & (_br < args.colour_max)].reset_index(drop=True)
        print(f'  Colour restriction (--colour-max {args.colour_max}): {len(gaia_df):,} of {_n0:,} sources kept '
              f'(BP−RP < {args.colour_max}; no-colour sources dropped)')
    if args.colour_min is not None:
        # colour-restricted fit (LAB_NOTEBOOK 2.39, 2026-10-21): only sources with a measured BP−RP ≥ colour_min enter the
        # fit (every class and every training set is built from the restricted sample, so the model stays
        # self-consistent); sources without a usable colour (incl. C*-masked) are dropped.  Use: bulk PMs of red /
        # evolved populations, immune to the young-star astrometric anomaly in NGC 300 (blue OB / HII-region stars).
        # The v3 crowding counts n10 still come from the full download.
        _n0 = len(gaia_df)
        _br = gaia_df['bp_rp'].to_numpy(float)
        gaia_df = gaia_df[np.isfinite(_br) & (_br >= args.colour_min)].reset_index(drop=True)
        print(f'  Colour restriction (--colour-min {args.colour_min}): {len(gaia_df):,} of {_n0:,} sources kept '
              f'(BP−RP ≥ {args.colour_min}; no-colour sources dropped)')
    if args.control_cone is not None and args.max_sources and int((~gaia_df._is_control).sum()) > args.max_sources:
        # src_v7 --control-cone: the SAME sampling fraction for the target and the control rows (density ratio preserved)
        _tm = ~gaia_df['_is_control'].to_numpy(bool)
        _frac = float(args.max_sources) / _tm.sum()
        _t = gaia_df[_tm].sample(n=int(args.max_sources), random_state=args.seed)
        _c = gaia_df[~_tm]
        _c = _c.sample(n=int(round(_frac * len(_c))), random_state=args.seed + 1)
        import pandas as _pd
        gaia_df = _pd.concat([_t, _c]).reset_index(drop=True)
        print(f'  Random subsample: {len(_t):,} target + {len(_c):,} control sources (fraction {_frac:.4f}, --max-sources)')
    elif args.max_sources and len(gaia_df) > args.max_sources:
        # uniform random subsample: every density ratio (dwarf / MW / QSO, member region / annulus)
        # is preserved and the count priors are built from the sample, so the fit is unbiased —
        # only less precise.  For star clusters with 10^4-10^5 Gaia sources in the cone.
        _n0 = len(gaia_df)
        gaia_df = gaia_df.sample(n=int(args.max_sources), random_state=args.seed).reset_index(drop=True)
        print(f'  Random subsample: {len(gaia_df):,} of {_n0:,} sources (--max-sources)')
    qsosys_D = None
    if args.qso_sys != 'off':
        # QSO-calibrated all-sky systematics (qso_sys.py): magnitude-dependent PM relative to G = 20 and the
        # residual parallax zero point, subtracted from every source; in 'prior' mode the PM part also gets a
        # free amplitude in the joint model (qso_sys_scale)
        import qso_sys
        from config import QSO_SYS_PATH
        args.qso_sys_path = args.qso_sys_path or QSO_SYS_PATH
        if not os.path.exists(args.qso_sys_path):
            raise SystemExit(f'--qso-sys {args.qso_sys}: calibration {args.qso_sys_path} not found '
                             f'(build it with pop_fit_review/kernel/qsosys_build.py, or pass --qso-sys off)')
        qsosys_D = qso_sys.correction(args.qso_sys_path, gaia_df['ra'], gaia_df['dec'], gaia_df['gmag'],
                                      gaia_df['astrometric_params_solved'], gaia_df['pseudocolour'])
        for j, c in enumerate(('pmra', 'pmdec', 'parallax')):
            gaia_df[c] = gaia_df[c].to_numpy(float) - qsosys_D[:, j]
        print(f'  QSO systematics model ({args.qso_sys}): median |ΔPM| {1e3 * np.median(np.hypot(qsosys_D[:, 0], qsosys_D[:, 1])):.1f} '
              f'µas/yr, median Δϖ {1e3 * np.median(qsosys_D[:, 2]):+.1f} µas over {len(gaia_df):,} sources')
    priors   = load_field_priors(field, lvd_df)
    # globular clusters: background region beyond the tidal radius (Baumgardt r_t)
    from data import cluster_background_r_ell
    _bgr, _bgc = cluster_background_r_ell(field, lvd_df)
    if _bgr > GAIA_BG_SPATIAL_THRESHOLD:
        import data as _D
        print(f'  Globular cluster {_bgc["name"]}: r_t = {_bgc["rt_arcmin"]:.1f}\' (Baumgardt) = '
              f'{_bgr / 1.1:.1f} r_h -> background region r_ell >= {_bgr:.1f} r_h (was {GAIA_BG_SPATIAL_THRESHOLD:g})')
        globals()['GAIA_BG_SPATIAL_THRESHOLD'] = _bgr
        globals()['GAIA_BG_MIN_THRESHOLD'] = 0.9 * _bgr
        _D.GAIA_BG_SPATIAL_THRESHOLD = _bgr
        _D.GAIA_BG_MIN_THRESHOLD = 0.9 * _bgr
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
    if args.control_cone is not None:
        _CTRL = gaia_df['_is_control'].to_numpy(bool)
        _cra, _cdec, _cR = args.control_cone
        _off = kin['radec_offsets']
        _tR = float(np.nanmax(np.hypot(*_off[~_CTRL].T)))
        _shift = _tR + _cR + 2.0 * max(GAIA_BG_SPATIAL_THRESHOLD, 7.0) * priors['rhalf_mean'] / 60.0
        _cx = ((gaia_df['ra'].to_numpy(float)[_CTRL] - _cra + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(_cdec))
        _cy = gaia_df['dec'].to_numpy(float)[_CTRL] - _cdec
        _off = _off.copy(); _off[_CTRL, 0] = _cx; _off[_CTRL, 1] = _cy + _shift
        kin['radec_offsets'] = _off
        kin['radec_dists'] = np.sqrt(np.sum(_off**2, axis=1))
        kin['survey_area'] = np.pi * _tR**2
        kin['survey_mean_width'] = float(np.mean(np.nanmax(_off[~_CTRL], axis=0) - np.nanmin(_off[~_CTRL], axis=0)))
        print(f'  Control rows placed {_shift:.2f} deg off the target centre (r_ell >= '
              f'{(_shift - _cR) / (priors["rhalf_mean"] / 60.0):.1f} r_h): background training only; target cone R {_tR:.3f} deg')

    def _cone_offset():
        """Cone centre in the current offset frame (priors['radec_center'] may move)."""
        c = priors['radec_center']
        return np.array([((_cone_radec[0] - c[0] + 180.0) % 360.0 - 180.0)
                         * np.cos(np.deg2rad(c[1])), _cone_radec[1] - c[1]])
    _cone_R = float(np.nanmax(np.hypot(*(kin['radec_offsets'] - _cone_offset()).T)) if _CTRL is None
                    else np.nanmax(np.hypot(*(kin['radec_offsets'][~_CTRL] - _cone_offset()).T)))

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
                                    f'{_rel_tag()}_qso_{args.qso_radius:.1f}deg{_gtag}.csv.gz')
        qso_df_gaia = query_gaia_qso_candidates(
            ra_c, dec_c, args.qso_radius, qso_cache, redownload=args.redownload,
            gmag_max=args.qso_gmax, tap_server=args.gaia_tap,
        )
        if args.qso_sys != 'off':
            import qso_sys
            _Dq = qso_sys.correction(args.qso_sys_path, qso_df_gaia['ra'], qso_df_gaia['dec'], qso_df_gaia['phot_g_mean_mag'],
                                     qso_df_gaia['astrometric_params_solved'], qso_df_gaia['pseudocolour'])
            for j, c in enumerate(('pmra', 'pmdec', 'parallax')):
                qso_df_gaia[c] = qso_df_gaia[c].to_numpy(float) - _Dq[:, j]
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

        if _CTRL is not None:
            # src_v7 --control-cone: the control rows get their flags from the control's OWN Gaia QSO-candidate file (same query,
            # same G limit) x MILLIQUAS, exactly as the target rows from the target's
            _cq = os.path.join(args.control_dir, os.path.basename(qso_cache))
            if not os.path.exists(_cq):
                raise SystemExit(f'--control-cone: {_cq} missing (no fallback)')
            _cra, _cdec, _cR = args.control_cone
            if args.qso_radius < _cR:
                raise SystemExit('--control-cone: the QSO-candidate radius is smaller than the control cone')
            _cqd = query_gaia_qso_candidates(_cra, _cdec, args.qso_radius, _cq, gmag_max=args.qso_gmax, tap_server=args.gaia_tap)
            _cmq = crossmatch_milliquas(_cqd['ra'].to_numpy(), _cqd['dec'].to_numpy()) if os.path.exists(MILLIQUAS_PATH) else np.ones(len(_cqd), bool)
            _sid_all = gaia_df['source_id'].to_numpy(np.int64)
            _c_mq = np.isin(_sid_all, _cqd['source_id'].to_numpy(np.int64)[_cmq]) & _CTRL
            _c_go = np.isin(_sid_all, _cqd['source_id'].to_numpy(np.int64)) & _CTRL & ~_c_mq
            is_milliquas_main = (is_milliquas_main & ~_CTRL) | _c_mq
            is_gaia_only_main = (is_gaia_only_main & ~_CTRL) | _c_go
            print(f'  Control-cone QSO flags: {int(_c_mq.sum()):,} MILLIQUAS-confirmed, {int(_c_go.sum()):,} Gaia-only candidates '
                  f'(of {len(_cqd):,} candidates within {args.qso_radius:g} deg of the control centre)')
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
    if _CTRL is not None:
        clean_background_init &= _CTRL
    print(f'  Initial background: {clean_background_init.sum():,} stars '
          + (f'(r_ell ≥ {bg_thresh_init:.0f} × rhalf)'
             if bg_thresh_init is not None else '(bad_rhalf fallback)'))

    # The background model is needed by the crossfit CMD prior, so it is fitted
    # here (it depends only on the spatial selection) and reused in step 4.
    *_, good_backgrounds_init = compute_background_stats(
        kin['pm_and_paras'], r_ell, kin['has_pms'],
    )
    good_backgrounds_init &= ~is_qso_main
    if _CTRL is not None:
        good_backgrounds_init &= _CTRL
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
    _cmd_mix_names = None                             # mixture member-CMD component names (--cmd-member mixture)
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
            _cmd_mix_names = _meta.get('cmd_mix_components')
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
            if getattr(args, 'bg_annulus_tail', None) is not None or args.bg_train_weight == 'tail':
                _fdp = np.asarray((spatial_trace.posterior.ds if hasattr(spatial_trace.posterior, 'ds') else spatial_trace.posterior)['f_dwarf']).ravel()
                _TAIL_INFO.update(N_d=float(np.median(_fdp)) * len(keep_inds_sp), f_dwarf=float(np.median(_fdp)), n_sp=int(len(keep_inds_sp)))
                print(f"  src_v13t_dev tail options: spatial pre-fit N_d = f_dwarf {_TAIL_INFO['f_dwarf']:.4f} x {len(keep_inds_sp):,} "
                      f"PM-selected = {_TAIL_INFO['N_d']:.0f}")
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
                _train_sel_iter = (kin['has_pms'] & (kin['pm_and_para_dists'] <= 2) & kin['good_mags']
                                   & ~is_qso_main)
                clean_bg_iter, _bg_thr_iter = _background_mask(
                    r_ell_spatial, kin['has_pms'], kin['good_mags'],
                )
                clean_bg_iter &= ~is_qso_main
                _sp_iter = dict(delta_ra=0.0, delta_dec=0.0, pa_deg=priors['pa_mean'],
                                ellipticity=priors['ellipticity_mean'])
                r_train_iter = 2.0
                if not bad_rhalf and _bg_thr_iter is not None:
                    r_train_iter, _ = _member_train_radius(r_ell_spatial, _train_sel_iter, _bg_thr_iter,
                                                           _cone_offset(), _cone_R, _sp_iter,
                                                           priors['rhalf_mean'] / 60.0, args.member_train_min,
                                                           tag=f' ({iter_tag})', gmag=kin['gmags'][:, 0],
                                                           g_domain=kin['has_pms'] & kin['good_mags'] & ~is_qso_main,
                                                           n_faint_min=args.member_train_faint_min)
                clean_sample_iter = (r_ell_spatial <= r_train_iter) & _train_sel_iter
                print(f'  Recomputing photometric prior ({iter_tag})...')
                _area_ratio_iter = None
                if not bad_rhalf and _bg_thr_iter is not None:
                    _ar = _region_areas(_cone_offset(), _cone_R, _sp_iter,
                                        priors['rhalf_mean'] / 60.0,
                                        inner=(r_train_iter,), outer=(_bg_thr_iter,))
                    _area_ratio_iter = _ar[('in', r_train_iter)] / max(_ar[('out', _bg_thr_iter)], 1e-12)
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

        _train_sel = (kin['has_pms'] & (kin['pm_and_para_dists'] <= 2) & kin['good_mags']
                      & ~is_qso_main)
        _thr_tail = None
        if getattr(args, 'bg_annulus_tail', None) is not None and bad_rhalf:
            # v14p (user 11-30): status record only (src_v13t2_dev skipped the option silently here)
            print('  BG-ANNULUS-TAIL INERT: bad_rhalf (no elliptical radii); default background region kept')
            _V14P_STATUS['bg_annulus_tail_status'] = 'inert_bad_rhalf'
        if getattr(args, 'bg_annulus_tail', None) is not None and not bad_rhalf:
            if 'N_d' not in _TAIL_INFO:
                raise SystemExit('--bg-annulus-tail needs the spatial pre-fit (not with --fix-spatial prior)')
            _Sd, _re = _tail_density(sp, priors['rhalf_mean'] / 60.0, args.spatial_profile)
            _g, _dA = _cone_grid(_cone_offset(), _cone_R)
            _mS, _rg = _Sd(_g) * _dA, _re(_g)
            _cnt_ok = kin['has_pms'] & kin['good_mags'] & ~is_qso_main & np.isfinite(r_ell_updated)
            _rows = []
            for _T in np.arange(GAIA_BG_SPATIAL_THRESHOLD, 200.0, 0.5):
                _n = int((_cnt_ok & (r_ell_updated >= _T)).sum())
                if _n < args.bg_annulus_min_stars:
                    break
                _rows.append((_T, _TAIL_INFO['N_d'] * float(_mS[_rg >= _T].sum()), _n))
            if not _rows:
                # v14p (user 11-30): small annulus -> option 2 INERT, default threshold kept (src_v13t2_dev: hard error)
                _n0 = int((_cnt_ok & (r_ell_updated >= GAIA_BG_SPATIAL_THRESHOLD)).sum())
                print(f'  BG-ANNULUS-TAIL INERT: n_ann={_n0} < {args.bg_annulus_min_stars}; default threshold kept '
                      f'({GAIA_BG_SPATIAL_THRESHOLD:g} r_h; pre-fit N_d {_TAIL_INFO["N_d"]:.0f})')
                _V14P_STATUS.update(bg_annulus_tail_status='inert_small_annulus', bg_annulus_tail_n_ann=_n0)
            else:
                _ok_rows = [r_ for r_ in _rows if r_[1] <= args.bg_annulus_tail]
                _thr_tail = (_ok_rows[0] if _ok_rows else _rows[-1])
                print(f"  --bg-annulus-tail {args.bg_annulus_tail:g}: expected member tail in the annulus (N_d {_TAIL_INFO['N_d']:.0f}) "
                      + ', '.join(f'r_ell >= {t:g}: {e:.1f} ({n:,} stars)' for t, e, n in _rows[:: max(1, len(_rows) // 12)])
                      + f" -> threshold {_thr_tail[0]:g} r_h (tail {_thr_tail[1]:.1f}, {_thr_tail[2]:,} annulus stars)"
                      + ('' if _ok_rows else ' [target NOT reached: largest threshold keeping the minimum star count]'))
                _TAIL_INFO.update(threshold=float(_thr_tail[0]), tail=float(_thr_tail[1]), n_ann=int(_thr_tail[2]))
                # v14p (user 11-30): record what happened; T = default -> INERT (default call, identical to no flag)
                if float(_thr_tail[0]) == float(GAIA_BG_SPATIAL_THRESHOLD):
                    _st = 'inert_small_tail' if _ok_rows else 'inert_small_annulus'
                    print(f'  BG-ANNULUS-TAIL INERT ({_st}): threshold = default {GAIA_BG_SPATIAL_THRESHOLD:g} r_h '
                          f'(tail {_thr_tail[1]:.1f}, n_ann={_thr_tail[2]}); default threshold kept')
                    _V14P_STATUS.update(bg_annulus_tail_status=_st, bg_annulus_tail_n_ann=int(_thr_tail[2]))
                    _thr_tail = None
                else:
                    print(f'  BG-ANNULUS-TAIL APPLIED: threshold {_thr_tail[0]:g} r_h (default {GAIA_BG_SPATIAL_THRESHOLD:g}), '
                          f'tail {_thr_tail[1]:.1f}, n_ann={_thr_tail[2]}')
                    _V14P_STATUS.update(bg_annulus_tail_status=f'applied:{_thr_tail[0]:g}', bg_annulus_tail_n_ann=int(_thr_tail[2]))
        if getattr(args, 'bg_annulus_threshold', None) is not None:
            if getattr(args, 'bg_annulus_tail', None) is not None:     # v14p: test the flags (an inert tail leaves _thr_tail None)
                raise SystemExit('--bg-annulus-threshold and --bg-annulus-tail are alternatives')
            _thr_tail = (float(args.bg_annulus_threshold), np.nan, -1)
            print(f'  --bg-annulus-threshold: annulus at r_ell >= {args.bg_annulus_threshold:g} r_h (default {GAIA_BG_SPATIAL_THRESHOLD:g})')
        clean_background, bg_thresh = _background_mask(
            r_ell_updated, kin['has_pms'], kin['good_mags'],
            **({} if _thr_tail is None else dict(threshold=float(_thr_tail[0]))),
        )
        clean_background &= ~is_qso_main
        if _CTRL is not None:
            clean_background &= _CTRL
        r_train = 2.0
        if not bad_rhalf and bg_thresh is not None:
            r_train, _ = _member_train_radius(r_ell_updated, _train_sel, bg_thresh, _cone_offset(), _cone_R,
                                              _spatial_dict_from_sp(sp), priors['rhalf_mean'] / 60.0,
                                              args.member_train_min, gmag=kin['gmags'][:, 0],
                                              g_domain=kin['has_pms'] & kin['good_mags'] & ~is_qso_main,
                                              n_faint_min=args.member_train_faint_min)
        clean_sample = (r_ell_updated <= r_train) & _train_sel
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
        if _CTRL is not None:
            good_backgrounds &= _CTRL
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
                                inner=(r_train,), outer=(bg_thresh,))
            _area_ratio = _ar[('in', r_train)] / max(_ar[('out', bg_thresh)], 1e-12)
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
        joint_P_nb = {}
        joint_in_fit = None; joint_thin_frac = 1.0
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
                            dec=qso_clean_df['dec'].to_numpy(float)[_qso_ok_rows(qso_clean_df)],
                            sol=(qso_clean_df['astrometric_params_solved'].to_numpy()[_qso_ok_rows(qso_clean_df)]
                                 if 'astrometric_params_solved' in qso_clean_df.columns
                                 else np.full(int(np.sum(_qso_ok_rows(qso_clean_df))), 31)),
                            ruwe=(qso_clean_df['ruwe'].to_numpy(float)[_qso_ok_rows(qso_clean_df)]
                                  if 'ruwe' in qso_clean_df.columns else None))
                # prod_v3j2cand11 (v3j2cand 1.1, quality_terms.multi_peak shared): the conditioning QSOs' REAL ipd_frac_multi_peak, from a
                # sidecar of the QSO cache (qso_mp.cached: TAP fetch once, hard error on any failure / missing value; no fallback)
                if getattr(args, 'gaia_model', 'v2') == 'v3':
                    import gaia_v3 as _GV3q
                    _qt = _GV3q.load(args.gaia_v3_calib).get('quality_terms')
                    if _qt is not None and _qt['multi_peak'] == 'shared':
                        import qso_mp as _QM
                        _qmp = _QM.cached(qso_cache, qso_df_gaia['source_id'].to_numpy(np.int64))
                        _qid = qso_clean_df['source_id'].to_numpy(np.int64)[_qso_ok_rows(qso_clean_df)]
                        _qso['mp'] = _qmp.loc[_qid].to_numpy(float)
                        from config import CRF3_IDS_PATH as _CRF3P
                        _nc = (int(np.isin(_qid, np.load(_CRF3P).astype(np.int64)).sum()) if os.path.exists(_CRF3P) else -1)
                        print(f"  v3j2cand 1.1: conditioning QSOs use their real multi-peak ({len(_qid)} MILLIQUAS-vetted QSOs, {_nc} of them Gaia-CRF3; "
                              f"mp > 0 for {np.mean(_qso['mp'] > 0):.1%})")
            J = _run_joint(args, kin, priors, sp, bg_model, clean_sample, clean_background,
                           _area_ratio, r_ell_updated, bg_thresh, _cone_offset(), _cone_R,
                           is_milliquas_main, is_gaia_only_main, _qso,
                           gaia_ra_dec=(gaia_df['ra'].to_numpy(float), gaia_df['dec'].to_numpy(float)),
                           source_ids=gaia_df['source_id'].to_numpy(np.int64),
                           source_sol=(gaia_df['astrometric_params_solved'].to_numpy()
                                       if 'astrometric_params_solved' in gaia_df.columns
                                       else np.full(len(gaia_df), 31)),
                           qsosys_D=qsosys_D, r_train=r_train,
                           source_ruwe=(gaia_df['ruwe'].to_numpy(float) if 'ruwe' in gaia_df.columns else None))
            gmm_trace = J['trace']; keep_inds = J['keep_inds']; _cmd_mix_names = J.get('cmd_mix_names')
            pos_obs, y_obs, S_obs, gmags_obs = J['pos_obs'], J['y_obs'], J['S_obs'], J['gmags_obs']
            log_prior_ws = J['log_prior_ws']; gmm_survey_area = J['survey_area']
            good_to_keep = J['sample']; joint_P = J['P']; joint_P_nb = J.get('P_nb') or {}
            joint_ref_pm = J.get('ref_pm')
            joint_in_fit = J.get('in_fit'); joint_thin_frac = J.get('thin_frac', 1.0)
            joint_draw_sums = J.get('draw_sums')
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
    for _k, _p in (joint_P_nb or {}).items():
        _mem[f'P_nb_{_k}'] = _p
    _jif = locals().get('joint_in_fit')          # unset on the --from-trace path
    if _jif is not None and len(_jif) == len(_mem):
        _mem['in_likelihood_fit'] = _jif
    _mem.to_csv(os.path.join(result_path, 'membership.csv'), index=False)
    _jds = locals().get('joint_draw_sums')
    if _jds is not None:
        # src_v8_dev item 1 (synthdiag_1125): realised member-count posterior of the fitted sample (the rows of membership.csv).
        # Per evaluated draw j: S1 = Σ_i r_ij, S2 = Σ_i r_ij (1 - r_ij) (dwarf class), M_sample = Σ_i [U_ij < r_ij] (one exact
        # Bernoulli realisation of the count given draw j, own RNG stream); N_dwarf (the Poisson EXPECTATION) at the same draw.
        # NEW files only (realised_count_posterior.csv / _summary.json); existing outputs unchanged.
        _rc = pd.DataFrame({'draw_index': _jds['idx'], 'S1_sum_r': _jds['S1'], 'S2_sum_r1mr': _jds['S2'], 'M_sample': _jds['M'],
                            'N_dwarf': _jds['N_dwarf']})
        if 'N_dwarf_intrinsic' in _jds:
            _rc['N_dwarf_intrinsic'] = _jds['N_dwarf_intrinsic']
        _rc.to_csv(os.path.join(result_path, 'realised_count_posterior.csv'), index=False)
        _m = _rc['S1_sum_r'].mean(); _v = _rc['S2_sum_r1mr'].mean() + _rc['S1_sum_r'].var(ddof=0)
        json.dump(dict(realised_count_mean=float(_m), realised_count_sd=float(np.sqrt(_v)),
                       realised_count_q16_50_84=[float(x) for x in np.percentile(_rc['M_sample'], [16, 50, 84])],
                       var_within_draw_mean=float(_rc['S2_sum_r1mr'].mean()), var_between_draws=float(_rc['S1_sum_r'].var(ddof=0)),
                       N_dwarf_median=float(np.median(_rc['N_dwarf'])), n_draws=int(len(_rc)),
                       note='realised count M of members among the membership.csv rows: mixture over draws of Poisson-binomial(r_.j); '
                            'mean = <S1>, var = <S2> + var(S1).  N_dwarf is the Poisson expectation (different quantity).'),
                  open(os.path.join(result_path, 'realised_count_summary.json'), 'w'), indent=1)
    _rpm = locals().get('joint_ref_pm')
    if _rpm:
        pd.DataFrame(_rpm).to_csv(os.path.join(result_path, 'reference_pm.csv'), index=False)
        print(f'  PM at reference magnitudes → {os.path.join(result_path, "reference_pm.csv")}')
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
                      spatial_profile=getattr(args, 'spatial_profile', 'sersic'),
                      cmd_mix_names=_cmd_mix_names)

    print(f'\nDone.  All outputs in {result_path}/')


if __name__ == '__main__':
    main()
