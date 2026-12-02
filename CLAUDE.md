# pop_fit – Gaia GMM membership fitting tool

Translates `orig_code/PM_pop_fit_with_density_test.ipynb` into a modular CLI
pipeline.  Run with the `pymc_new` conda environment.

**Required ArviZ version: `arviz=0.23.4`.**  The diagnostic plot functions `plot_posterior` and `plot_dist_comparison` were removed in arviz 1.x.  The code falls back to `arviz_plots` equivalents automatically on newer installs, but the 0.23.4 output looks significantly better.  Install with:
```bash
conda install -n pymc_new -c conda-forge arviz=0.23.4
```

**Sampler speed (2026-09-30).**  Each NUTS chain evaluates the log-density and gradient on one thread, so wall time is set by single-core cost; more cores only run more chains.  The GMM likelihood is written with a closed-form 3×3 Gaussian (`models._mvn3_logp`).  `pm.MvNormal` with per-star covariances compiled to a per-star Cholesky loop under numba: 22 ms per term for 8k stars, vs 0.14 ms under JAX.  On Boötes I (7.7k stars + 2.2k QSOs, 3-class) one logp+gradient now costs:

| background | numba | JAX |
|---|---|---|
| gmm | 4.3 ms | 0.14 ms |
| xd, 3 bins | 8.7 ms | 0.22 ms |

`--sampler nutpie` therefore compiles with `--nutpie-backend jax` by default; `--sampler numpyro` always uses JAX.  Neither sampler receives `pm.sample(initvals=...)`: both start from each variable's `initval=` with PyMC's default ±1 unconstrained jitter.
```bash
export OMP_NUM_THREADS=8   # MKL/BLAS threading for NumPy ops outside JAX
export MKL_NUM_THREADS=8
```
Do **not** set `XLA_FLAGS` or `POP_FIT_N_DEVICES` manually — the code sets these.

## Quick start

```bash
# Full run (default MCMC settings)
conda run -n pymc_new python fit.py NGC_55

# Stop after a specific step (useful for debugging)
conda run -n pymc_new python fit.py NGC_55 --stop-after 6

# Use the binned-profile photometric prior instead of the default 3-D KDE
conda run -n pymc_new python fit.py NGC_55 --binned-prior

# Minimal MCMC steps for a fast smoke-test of the whole pipeline
conda run -n pymc_new python fit.py NGC_55 \
    --draws 50 --tune 50 --chains 2 \
    --spatial-draws 100 --spatial-tune 50 \
    --n-member-samples 100

# Re-run plots and membership from a saved trace (skips step 7 GMM only;
# steps 5–6 still re-run to get the correct refined spatial model and prior)
conda run -n pymc_new python fit.py NGC_55 --from-trace
conda run -n pymc_new python fit.py Leo_I --bp3m-dir ./data/ --from-trace

# Run with BP3M HST astrometry (Group A substitution + Group B faint stars)
conda run -n pymc_new python fit.py Leo_I \
    --bp3m-dir ./bp3m_data/Leo_I/BP3M_results/

# Z-latent mode (v2): embed image-transformation uncertainty as shared MCMC variables
# Requires current run_bp3m.py outputs (K_matrices.npz + *_cond columns).
# Falls back to v1 automatically if K_matrices.npz is absent.
conda run -n pymc_new python fit.py Leo_I \
    --bp3m-dir ./bp3m_data/Leo_I/BP3M_results/ \
    --bp3m-latent
```

All outputs (plots + trace NetCDF) go to `./gal_fitting_results/<field>/`.

## Module layout

| File | Purpose |
|------|---------|
| `config.py` | Hardcoded paths, field metadata tables (`LVD_TRANSLATION`, `GMAG_LIMITS`, `PROP_DICT`, `FIELD_SPATIAL_CUTOFFS`) |
| `utils.py` | Pure math: `compute_elliptical_r`, `batch_log_pdf`, `logdiffexp`, Cholesky pack/unpack helpers |
| `data.py` | `load_lvd_catalog`, `load_gaia_data`, `load_field_priors`, `compute_kinematics`, `compute_background_stats`, `fit_background_gmm`, `build_qso_obs_arrays`, `compute_qso_surface_density`, `load_bp3m_data` |
| `photometry.py` | `med_mags` (sigma-clipped binned colour profiles), `compute_photometric_prior` (profile-based), `compute_photometric_prior_kde` (3-D error-weighted KDE in G, BP, RP space), `compute_qso_photometric_prior` (QSO photo prior, 3-D KDE), `build_log_prior_weights` |
| `models.py` | `build_spatial_model` / `run_spatial_model`, `build_gmm_model` / `run_gmm_model` (dwarf + K fixed background components; 3-class with QSOs when `log_prior_qso` is passed) |
| `membership.py` | `compute_membership_probs` – loops over posterior draws, returns per-star P(dwarf); 3-tuple (2-class) or 4-tuple (3-class) |
| `plots.py` | All saved PNGs; uses `matplotlib.use('Agg')` (non-interactive) |
| `fit.py` | CLI entry point; orchestrates the 9-step pipeline |

## Pipeline steps

| Step | Description | Key outputs |
|------|-------------|-------------|
| 1 | Load LVD catalog + Gaia CSV; load BP3M `stellar_astrometry.csv` if `--bp3m-dir` given | – |
| 2 | Initial star selection (`keep` mask, `r_ell`) | – |
| 3 | Initial photometric membership prior | `cmd_prior_diagnostics_initial.png` |
| 4 | MW background statistics + pre-fit sklearn GMM (K components) | – |
| 5 | Spatial PyMC model (centre, Plummer scale, ellipticity, PA) | `density_profile_update.png` |
| 6 | Recompute morphology + updated photometric prior | `cmd_prior_diagnostics_updated.png` |
| 7 | GMM (dwarf + K pre-fit background components; 3-class with QSOs if `--qso-correction`); BP3M Group A y_obs/S_obs substituted in-place; Group B faint stars added as separate population | `{field}_trace.nc` |
| 8 | ArviZ diagnostic plots | `mcmc_summaries/{field}_{corner,trace,posterior,prior_comp}_{component}.png` |
| 9 | Per-star membership probabilities + final plots | `initial_population_summary.png`, `final_population_summary.png`, `qso_membership_diagnostics.png` (3-class only), `posterior_parameter_summaries.csv`, `run_metadata.json`, `photometry_kde_training.npz` |

Use `--stop-after N` to halt after step N (1–9).

`--from-trace` skips only step 7 (GMM MCMC). Steps 1–6 always re-run so that membership probabilities in steps 8–9 use the same refined spatial model and photometric prior that were used in the original run, not the initial step-4 estimates.

## Key CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--draws` | 2000 | GMM posterior draws |
| `--tune` | 2000 | GMM tuning steps |
| `--chains` | 4 | MCMC chains |
| `--sampler` | `numpyro` | NUTS backend: `numpyro` (JAX) or `nutpie` (Rust sampler; model compiled with `--nutpie-backend`) |
| `--nutpie-backend` | jax | Compile backend for nutpie: `jax` (default, ~30× faster logp+grad here) or `numba` |
| `--sampler-threads` | `min(8, cpu_count)` | Threads per chain for `nutpie`. With `--chains 4` and 8 threads this uses 32 cores. No effect with `numpyro`. |
| `--spatial-draws` | 1000 | Spatial model draws |
| `--spatial-tune` | 100 | Spatial model tuning steps |
| `--stop-after` | 9 | Stop after step N |
| `--from-trace` | off | Skip step 7 (GMM MCMC) and load the saved `{field}_trace.nc` instead. Steps 1–6 still re-run. Restores `pm_labels` and `spatial_profile` from `run_metadata.json`. Backward compatible: traces saved before `keep_inds` was added to `constant_data` are handled via cKDTree nearest-neighbour reconstruction. |
| `--binned-prior` | off | Use binned colour profiles instead of 3-D KDE in (G, BP, RP) space (KDE is default) |
| `--spatial-profile` | sersic | `sersic` (Sérsic n=1) or `plummer` |
| `--seed` | 42 | Random seed |
| `--n-member-samples` | 1000 | Posterior draws for step-9 membership |
| `--membership-threshold` | 0.95 | P(dwarf) cut for "member" label |
| `--n-stars-max` | 100000 | Stars cap passed to GMM |
| `--bg-components` | 5 | Mixture components for the MW background pre-fit (per G bin) |
| `--likelihood` | conditional | `conditional`: original GMM (per-star likelihood divided by its CMD marginal, fitted inside 7 r_h). `joint`: extended likelihood over the whole Gaia cone — see **Joint likelihood** |
| `--fix-spatial` | free | Density profile in the GMM: `free` (fitted jointly with the astrometry), `prior` (fixed at the LVD values; spatial MCMC skipped), `spatial-fit` (fixed at the step-5 spatial-model medians) |
| `--cmd-off` | off | Null test: flat photometric prior |
| `--inject-null` | 0 | Null test: move N background-region stars into the dwarf; reports their final P (injection_null_test.csv) |
| `--gaia-csv` | None | Use a prepared catalogue (Gaia-cache layout) instead of downloading, e.g. a synthetic field |
| `--priors-json` | None | Field parameters in LVD column names for a field not in the LVD |
| `--gaia-tap` | heidelberg | Gaia TAP mirror (`heidelberg` or `esa`); Heidelberg jobs use MAXREC=1e7 and refuse results at a known row limit |
| `--bg-model` | gmm | `gmm`: sklearn GMM of the observed PM+parallax distribution, fixed covariances (original). `xd`: extreme-deconvolution mixture of the intrinsic distribution; each star's background covariance is V_k + k(G)²S_i + S_floor (see **MW background model**) |
| `--bg-mag-bins` | 1 | Fit the background separately in B G-quantile bins |
| `--cmd-member` | selected | Member CMD density: `selected` (KDE of the PM+spatially selected stars), `bgsub` (minus the area-scaled KDE of outer stars with the same PM cut), `crossfit` (weights = CMD-free spatial+kinematic responsibilities, scored out-of-fold). See **Photometric prior** |
| `--cmd-background` | all | Background CMD training set: `all` outer stars, or `pm-matched` (outer stars passing the member PM cut). `bgsub` forces `pm-matched` |
| `--cmd-folds` | 5 | Folds for `--cmd-member crossfit` |
| `--kin-veto-sigma` | 5 | Stars at inflated PM+parallax Mahalanobis distance ≥ this get zero prior dwarf weight |
| `--no-quality-cuts` | off | Skip the C* / astrometric-excess-noise / ipd_frac_multi_peak / DSC-galaxy cuts |
| `--qso-gmax` | 21.0 | Faint limit of the QSO training query (was fixed at 20.5; cache name gains `_G21.0`) |
| `--n-init-density-fit` | 1 | Iterations of initial spatial density-profile fit; N>1 re-centers priors and refits background GMM between iterations |
| `--search-radius` | auto | Gaia cone-search radius in degrees (default: 8×rhalf, clamped 0.5–2.0 deg) |
| `--redownload` | off | Force re-download of Gaia data ignoring cache |
| `--qso-correction` | off | Enable the 3-class GMM: dwarf stars, MW background stars, and QSOs/compact extragalactic objects. Adds `f_star ~ Beta` (P(source is a star)) as a free MCMC parameter alongside `f_dwarf`. Per-source soft priors: MILLIQUAS-confirmed → log(0.99), Gaia-only `in_qso_candidates` → log(0.50), other → log(0.01); combined with a 3-D photometric KDE prior in (G, BP, RP) space. QSO surface density is the geometric mean of MILLIQUAS lower bound and Gaia upper bound. Constrains `delta_pm_sys` via wide-field QSO likelihood. Requires `milliquas.fits`. |
| `--qso-radius` | 5.0 | Search radius in degrees for the QSO candidate query |
| `--galactic-coords` | off | Fit in Galactic PM frame (pm_l_cosb, pm_b, parallax) instead of ICRS (pmra*, pmdec, parallax). Rotation is per-star and exact; Mahalanobis selection distances are preserved. |
| `--bp3m-dir` | None | Path to BP3M output directory containing `stellar_astrometry.csv`. Enables HST astrometry integration (Group A substitution + Group B faint stars). |
| `--bp3m-latent` | off | Enable z-latent image-transformation model (v2). Requires `K_matrices.npz` and `*_cond` columns from current `run_bp3m.py`. Adds `z_latent ~ Normal(0,I,M)` shared MCMC variables; uses conditional covariances C_vT instead of marginal C_obs. Falls back to v1 silently if `K_matrices.npz` is absent. |
| `--bp3m-latent-sigma-eff` | 0.015 | Mode selection threshold for `--bp3m-latent` (mas/yr). Only latent modes with RMS PM sensitivity > threshold are kept. Lower values → more modes → closer to full marginalised covariance reconstruction. |
| `--bp3m-a-chi2-threshold` | 16.0 | Chi-squared threshold for Group A BP3M–Gaia PM consistency pre-filter. Stars where `χ²=(y_bp3m−y_gaia)ᵀ C_gaia⁻¹ (y_bp3m−y_gaia) > threshold` revert to Gaia-only observations. Uses only Gaia-valid dimensions (positive finite diagonal); stars with no Gaia PM are never filtered. Set to `inf` to disable. |

## Data paths

- **LVD catalog**: `/Users/kevinm/Downloads/dwarf_all.csv` (hardcoded in `config.py`)
- **Gaia cache**: `./gal_fitting_results/{field}/gaia_dr3_{N}arcmin.csv.gz` (auto-downloaded; falls back to legacy GaiaHub CSV in `GAIA_DATA_PATH/{field}/Gaia/` if download fails)
- **QSO cache**: `./gal_fitting_results/{field}/gaia_dr3_qso_{R}deg.csv.gz` (downloaded when `--qso-correction` is passed; respects `--redownload`)
- **BP3M output**: `{bp3m_dir}/stellar_astrometry.csv` (path given via `--bp3m-dir`; e.g. `./bp3m_data/Leo_I/BP3M_results/`)

## Adding a new field

1. Add a `LVD_TRANSLATION` entry mapping the CLI field name to the LVD catalog key.
2. Add a `GMAG_LIMITS` entry (`None` = no bright cut).
3. If the field centre is not resolvable from the LVD catalog's RA/Dec columns,
   add a `PROP_DICT` entry with `ra`, `dec`, `search_radius`.
4. If the field needs a hard spatial pre-cut (e.g. very extended), add to
   `FIELD_SPATIAL_CUTOFFS`.

## Spatial density profiles

| Profile | CLI flag | Formula | Scale parameter |
|---------|----------|---------|----------------|
| Plummer | `--spatial-profile plummer` | Σ ∝ (1 + r²/a²)⁻² | a = Plummer scale radius |
| Sérsic n=1 (default) | `--spatial-profile sersic` | Σ ∝ exp(−r/a) | a = exponential scale length h (half-light r_e = 1.678 × h) |

Both have the same number of free parameters.  Sérsic falls off more slowly at large radii.

**Note on Sérsic parameterization:** `a_plummer` is the scale length h (e-folding radius), not the half-light radius (r_e = 1.678 × h).  Both `build_spatial_model` and `build_gmm_model` correctly centre the `a_plummer` prior at `rhalf_mean / 1.678` when `--spatial-profile sersic` is used.  The formula in `membership.py` exactly mirrors `models.py`.

## Photometric prior

### 3-D KDE in (G, BP, RP) space (default)
`compute_photometric_prior_kde()` places a 3-D Gaussian kernel in (G, BP, RP)
space for each training star, with per-dimension bandwidth
`sqrt(σ_train² + σ_query² + min_bw²)`.  Using absolute magnitudes rather than
colours avoids double-counting G and spurious correlations between photometric
systems.  Training sets are capped at 3000 stars.  The prior is
P = p_m / (p_m + p_b), clipped to [0.01, 0.99]; stars with no kernel support in
either density get 0.5 (previously NaN, which silently dropped them).

**Leave-one-out (always on):** a training star's own kernel is removed from its
own score.  On Boötes I the self-kernel was a median 20% of a training star's
member density, which made selection self-confirming.

**Member density (`--cmd-member`):**
- `selected` — KDE of the member-region stars that pass the PM cut (original).
- `bgsub` — statistical background subtraction:
  [Σ_member K − (A_member/A_bg) Σ_bg K]₊, normalised by its integral (estimated at
  the selected stars as Σ_j clip(1 − s·D_b/D_m, 0, 1), not by N_sel − N_cont, which
  amplifies noise when the net count is small).  The background uses the same PM cut.
- `crossfit` — both densities are built from all quality stars (optionally
  PM-cut), weighted by CMD-free responsibilities r_j (member) and 1 − r_j
  (background).  `cmd_free_responsibilities()` fits a fixed-shape two-component
  mixture (dwarf spatial profile × dwarf PM Gaussian vs. uniform × MW background
  model), fitting only the fraction f by EM.  Stars are split into folds and a star
  in fold f is scored only from the other folds.

**Background density (`--cmd-background`):** `all` trains on every outer star; `pm-matched`
applies the member PM cut to it too.  The member set is PM-selected, so the MW
stars it has to reject are the PM-plausible, mostly faint and distant ones.
Their CMD differs from the full outer sample's, which is dominated by bright,
red, nearby disk stars.  On Boötes I, PM-plausible stars at r_ell ≥ 7 got a
median prior of 0.76 with `all`, vs 0.32 with `pm-matched`.

### Binned profiles (`--binned-prior`)
`compute_photometric_prior()` bins stars by G magnitude and fits median
G-RP and G-BP colour profiles with sigma-clipping.  Red, all, and blue branch
profiles are compared to each query star's colour via a Gaussian likelihood.
Ignores `--cmd-member` / `--cmd-background`.

## Joint likelihood (`--likelihood joint`, joint.py)

Every source in the Gaia cone (member region and annulus) contributes
λ(x) = Σ_c N_c S_c(pos) K_c(PM, ϖ) C_c(G, BP, RP) F_c(flag), c ∈ {dwarf, MW, QSO}, and
log L = Σ_i log λ(x_i) − Σ_c N_c (extended likelihood).

- **N_c** are expected counts in the fitted sample (Gaia 5p/6p after the quality cuts,
  inside the cone); `pi_c = N_c / ΣN` is the fraction of the sample in each class.  Priors:
  ln N_qso ~ N(ln[QSO surface density × cone area], 0.7), ln N_dwarf ~ N(ln[annulus-subtracted
  excess], 1.0), ln N_mw weak (the annulus measures it).
- **S_c** are normalised over the cone.  The dwarf profile's mass outside the cone is removed
  numerically on a polar grid (`dwarf_frac_in_cone`), so a larger radius must predict members
  in the annulus; with the annulus in the likelihood the profile can be left free.
- **K_c**: the dwarf, MW (XD, convolved) and QSO (zero PM) components share k(G), k₁ and the floor.
- **C_c** are normalised CMD densities: dwarf = `bgsub` KDE, MW = KDE of *all* annulus stars
  (the unconditional MW CMD), QSO = QSO KDE; G-only versions for sources without BP/RP.
- **F_c** = P(flag | class), flag ∈ {neither, Gaia-only `qso_candidates`, high-purity}.
  `--flag-model cmd` (default): high-purity = MILLIQUAS ∪ Gaia-CRF3 (`gaiadr3.agn_cross_id`;
  all-sky id list at `config.CRF3_IDS_PATH`, cone TAP query if missing).  Dwarf and MW flag
  probabilities are functions of CMD position (`joint.flag_conditional_logp`): kernel counts of
  flagged / unflagged training stars, background-subtracted for the dwarf, annulus stars for the
  MW (Gaia-only candidates consistent with zero motion dropped), with 2 pseudo-counts toward the
  class's global rate.  QSO flag rates are a free Dirichlet.  Why: in_qso_candidates flags 30–60%
  of Sculptor members at its HB magnitude but ≤1% of field stars; a single dwarf rate is wrong.
  `--flag-model rate` = the earlier constant rates (dwarf Gaia-only Beta(1,3), MW fixed).
- **6-D MW background** (`--bg-joint-cmd`, default on): one XD mixture in (µα*, µδ, ϖ, G, BP, RP)
  replaces p(PM | G) × p(CMD), so the MW can represent faint blue halo stars sharing a reflex PM.
  Without it Boötes I's dwarf absorbed ~290 such stars (a 25′, N_dwarf 480); with it a 16.9′,
  N_dwarf 307, μ = (−0.388, −1.059).  K is chosen by held-out log-likelihood on a 20% annulus split
  (Boötes I 15; ~1000-star annuli prefer ~10; K = 40 overfits); per star only the top components
  are kept so that no star drops > 1% of its photometric weight (`mw_joint_per_star`, Boötes 11 of
  15).  Cost ≈ 2× the factorised background (Boötes I 19 min of sampling on 32 cores).  Keep the
  per-component Python loop in `_mw_joint_logp`: broadcasting over components is 4× slower in JAX.
  A mixture density network (pop_fit_review/mdn) matches or beats XD with 2–4 components/star.
- Membership (`joint_membership`) evaluates the model's own compiled per-class terms at posterior
  draws, so it cannot drift from the sampled likelihood.  `P_prior_dwarf` in membership.csv and
  the prior plots is P(dwarf | position, CMD, flag) — the field-weighted prior before kinematics.
- Not yet supported: `--from-trace`, `--bp3m-dir`, `bad_rhalf` fields.

Boötes I (4 chains × 1000+1000): the conditional model with a free profile converges to a broad
"second MW" dwarf (σ_int ≈ 0.7 mas/yr, μ off by 20–35σ).  The joint model with a free profile gives
μ = (−0.386 ± 0.021, −1.057 ± 0.016), N_dwarf ≈ 200, σ_int ≈ 0.013 mas/yr.

## Empirical CMD template (`--cmd-member template`, templates.py)

For ultra-faint dwarfs the member CMD cannot be learned from the field (a handful of members;
`bgsub` then has ~2 net stars).  `templates.build_gc_template` builds a template from real
stars instead of isochrones:
- **Stars:** Vasiliev & Baumgardt 2021 members (P > 0.9, quality flag) of 9 metal-poor,
  low-reddening globular clusters: M92, M15, M30, M68, NGC 5053, NGC 5466, M53, NGC 2298, M55.
  NGC 6397 is excluded (field too crowded).  Crowded regions are cut with the catalogue source
  density (< 30 /arcmin²) plus the C* cut; BP/RP come from Gaia DR3.
- **Absolute magnitudes:** LVD distances, IRSA S&F11 E(B−V), A = (2.74, 3.37, 2.04) E(B−V) in (G, BP, RP).
- **Cluster weights:** each cluster gets equal weight in M_G ∈ [−1, 4].  Evolved stars all have
  ~0.8 M☉, so neither mass segregation nor the excluded cores bias the SGB/RGB/HB ratios.
- **For a target:** shift by the LVD distance modulus (its error marginalised with
  Gauss–Hermite nodes), IRSA E(B−V) at the centre, a Gaussian weight in [Fe/H] around the LVD
  metallicity (`--template-sig-feh`, 0.3), and the target field's empirical G completeness;
  truncate at G = 21.  G-only density for sources without BP/RP.  Joint likelihood only.
- **Check:** shifted to Boötes I, the template's BHB and RGB match the independently selected
  joint-model members.
- Built file: `~/data_bootes/bp3m/pop_fit_review/templates/gc_template_metalpoor.csv`.

## Synthetic tests (synthetic/)

- `make_field.py`: a PARSEC (ezpadova) isochrone + its Kroupa IMF, placed at a distance and
  injected into a real blank Gaia field.  Each member copies a real donor star of similar G:
  photometric and astrometric errors (full covariance), BP/RP availability, RUWE, AEN, ipd,
  DSC and C*.  G completeness is measured from the blank field.  Writes catalog.csv.gz,
  priors.json, truth.csv, meta.json.
- `run_grid.py`: fields over N_target × distance × seed, fit.py per named config
  (`--gaia-csv`, `--priors-json`), resumable.
- `analyze.py`: PM pulls (μ, σ), N_dwarf / truth, a / a_true, completeness and purity →
  grid_runs.csv, grid_summary.csv, grid_summary.png.
- Blank field used so far: l = 338°, b = +69.6° (RA 204.593, Dec +9.990), 1.331°, >5.6° from any
  LVD dwarf or GC.

## MW background model

`fit_background_model()` (data.py) returns a dict with (B, K, 3) means, (B, K, 3, 3)
covariances and (B, K) weights for B G-quantile bins; each star uses its own bin.

- `gmm` — sklearn GMM of the *observed* distribution.  Its covariances already
  include typical measurement noise, so they are used as-is and do **not** depend on
  k, k₁ or the floor.  Consequence: those error-model parameters only broaden the
  dwarf (and QSO) component, so inflating them costs nothing on the background
  side.  This lets the sampler widen the dwarf to absorb MW stars.
- `xd` — extreme deconvolution (`xd_fit`, Bovy+2011 EM) of the *intrinsic*
  distribution, fitted with GAIA_MEAN_INFLATE²S_i + diag(sys)² as the noise.  In the
  GMM likelihood and in membership, each component is convolved with that star's
  full k(G)²S_i + S_floor (HST error model for BP3M stars), re-evaluated for every
  posterior draw.
- `--bg-mag-bins B > 1` stops faint (large-error, distant, low-PM) and bright
  background stars from sharing one PM distribution.  This is a partial fix for the
  CMD–PM correlation within the MW, which the product "CMD prior × PM likelihood"
  otherwise ignores.

Diagnostic plots draw the binned mixture flattened across bins; XD components are
drawn with the bin's median measurement covariance added back, so they stay in
observed space.

## Quality cuts (main catalogue)

Applied after RUWE < 1.4 whenever the columns are present (`--redownload` fetches them
for old caches): |C*| < 3σ_C*(G) (Riello+2021), astrometric_excess_noise_sig ≤ 2,
ipd_frac_multi_peak ≤ 5, classprob_dsc_combmod_galaxy ≤ 0.5 (NaN passes).
Thresholds are in `config.py`.

## GMM model structure

### Free MCMC parameters

| Parameter | Prior | Purpose |
|-----------|-------|---------|
| `mu_dwarf` | Normal (LVD-anchored) | Dwarf galaxy mean (μ_α*, μ_δ, ϖ) |
| `chol_intrinsic_dwarf` | LKJCholeskyCov | Dwarf intrinsic dispersion |
| `k` | LogNormal(log 1.2, 0.5) | Mean error inflation factor |
| `k_1` | Normal(0, 0.2) | Log-slope of error inflation vs G: k(G) = k₀ · exp(k₁·(G−G_ref)) |
| `chol_floor` | LKJCholeskyCov | Systematic floor covariance |
| `f_star` | Beta(α, β) | P(source is a star vs QSO); present only with `--qso-correction`. α/β derived from `f_qso_prior` estimate with concentration 5. |
| `delta_pm_sys` | Normal(0, 0.1), shape=(2,) | Field-level PM zero-point (μ_α*, μ_δ); present only with `--qso-correction`. Constrained by the QSO likelihood; applied to dwarf observations only. Background likelihoods use raw `y_obs` to decouple from this parameter. |
| `k_hst` | LogNormal(log 1.0, 0.3) | Global covariance scaling for BP3M measurements; present only with `--bp3m-dir`. |
| `chol_floor_hst` | LKJCholeskyCov (3×3) | Full 3×3 systematic floor covariance for HST/BP3M observations; present only with `--bp3m-dir`. Analogous to `chol_floor` for Gaia. |
| `delta_pm_sys_hst` | Normal(0, 0.5), shape=(2,) | Field-level PM zero-point for BP3M observations (μ_α*, μ_δ); present only with `--bp3m-dir`. Separate from the Gaia `delta_pm_sys` (QSO) parameter. Wide prior (0.5 mas/yr) allows self-calibration of large HST systematic offsets. |
| `z_latent` | Normal(0, 1), shape=(M,) | Image-transformation latent modes; present only with `--bp3m-latent`. M ≈ 20–50 modes (controlled by `--bp3m-latent-sigma-eff`). Shared across all BP3M stars; each star's effective PM = cond_mean + S_i @ z. Enables self-calibration of alignment and eliminates inflated `sigma_floor_hst`. |
| `delta_ra_center`, `delta_dec_center` | Normal (spatial posterior) | Dwarf centre offset |
| `a_plummer` | TruncatedNormal | Plummer/Sérsic scale radius (prior centred on `rhalf_mean` for Plummer; `rhalf_mean/1.678` for Sérsic) |
| `ellipticity` | TruncatedNormal | Axis ratio (0–0.99) |
| `dpa_rad` | VonMises(μ=0, κ=1/(2σ_PA)²) | PA deviation in doubled-angle space; `pa_deg` = `pa_prior%180 + 0.5·dpa_rad·(180/π)` is a Deterministic. The double-angle trick handles 180° periodicity of PA. |

### Fixed background components (no MCMC cost)

K Gaussian components pre-fit by scikit-learn `GaussianMixture` to background stars
in step 4.  Their means, covariances, and mixing weights are numpy constants inside
the PyMC model — only the error-model parameters (`k`, `k_1`, `chol_floor`) couple
them to the posterior.  Stored in `constant_data` in the trace NetCDF.

This removes ~18 MCMC free parameters vs the old disk+halo model while allowing
a richer background description (K=5 by default, tunable with `--bg-components`).

PyMC sampler: `nuts_sampler="numpyro"`, `target_accept=0.95`.

**f_dwarf and f_star prior concentration:** Both spatial and GMM models use `_beta_ab(f0)`: α = f₀c, β = (1−f₀)c with c = max(5, 1/min(f₀, 1−f₀)), so the prior mean is exactly f₀ and both shapes are ≥ 1.  The earlier `max(1, f₀·5)` form silently moved the mean for small fractions (f₀ = 0.02 → Beta(1, 4.9), mean 0.17).

### 3-class model (--qso-correction)

When `--qso-correction` is active, the GMM uses a two-Beta parameterisation:
- `f_star = P(source is a star)` — free MCMC parameter
- `f_dwarf = P(dwarf | star)` — free MCMC parameter (same as 2-class)
- P(dwarf) = f_star · f_dwarf
- P(MW background) = f_star · (1 − f_dwarf)
- P(QSO) = 1 − f_star

The QSO kinematic component uses zero mean proper motion and zero intrinsic dispersion (measurement errors + floor covariance only), evaluated in the shifted frame (`y_obs_eff`). The per-source `log_prior_qso` is the sum of a photometric KDE term (`compute_qso_photometric_prior`) and a catalog classification prior (log 0.99 / 0.50 / 0.01 for MILLIQUAS / Gaia-only / neither).

The `log_norm_cmd` term in the likelihood sums all three components so that `f_star` and `f_dwarf` are identified by kinematic and spatial evidence alone, not driven by CMD selection.

## Output files

All outputs go to `./gal_fitting_results/{field}/`.

| File | Description |
|------|-------------|
| `{field}_trace.nc` | ArviZ NetCDF trace with posterior, prior, constant_data |
| `mcmc_summaries/` | ArviZ diagnostic plots (corner, trace, posterior, prior_comp); spatial diagnostic plots |
| `posterior_parameter_summaries.csv` | Prior and posterior median + 68%/95% CI for all GMM free parameters; `ra_center`/`dec_center` are absolute coordinates (not deltas) |
| `run_metadata.json` | `G_ref`, `pm_labels`, catalog centre RA/Dec, UTC timestamp |
| `photometry_kde_training.npz` | G/BP/RP training mags + errors for member and background KDE sets |
| `cmd_prior_diagnostics_{initial,updated}.png` | Photometric prior diagnostics |
| `density_profile_update.png` | Spatial model density profile |
| `initial_population_summary.png` | Summary using initial prior-based membership |
| `final_population_summary.png` | Summary using full GMM posterior membership |
| `qso_membership_diagnostics.png` | 3-class QSO membership diagnostics (3-class only) |
| `gaia_dr3_{N}arcmin.csv.gz` | Cached Gaia cone-search result |
| `gaia_dr3_qso_{R}deg.csv.gz` | Cached QSO candidate cone-search (3-class only) |
| `bp3m_group_b_membership.csv` | Per-star membership probabilities for Group B (G>20.7 BP3M-only stars); present only with `--bp3m-dir` |

## Performance notes

- **Membership loop (step 9)**: vectorised over batches of 50 draws at a time using numpy einsum — ~50× faster than the previous per-draw Python loop.
- **Background precomputation**: for `--bg-model gmm` the background uses raw `y_obs` with fixed covariances, so its log-PDF is constant across draws and is computed once.  For `xd` it depends on each draw's k, k₁ and floor, and is evaluated per draw batch (`_bg_batch_logpdf`).
- **Membership probabilities** are posterior *means* over draws (the marginal P(member)); they were medians before 2026-09-30.
- **KDE prior**: training stars are pre-sorted by G; each query batch only sums kernels from training stars within 3 bandwidths in magnitude, reducing O(N_train) to O(N_local).
- **JAX compilation cache**: enabled automatically at `~/.cache/pop_fit_jax`; second runs of the same model compile near-instantly.

## Gaia systematics (Vasiliev & Baumgardt 2021)

- Parallax systematic: 0.011 mas
- PM systematic: 0.026 mas/yr
- Mean error inflation factor: 1.20×

## Coordinate handling

- **RA wrapping** (`data.py:compute_kinematics`): RA offsets are wrapped to [−180°, +180°] before multiplying by cos(dec). This prevents spurious large distances for fields near RA = 0/360° (e.g. NGC_55 at RA ≈ 3.7°).
- **PA wrapping** (`models.py`): PA is 180°-periodic (0° and 180° are the same orientation). Both `build_spatial_model` and `build_gmm_model` parameterise PA using the double-angle trick: `dpa_rad ~ VonMises(0, κ)` in the doubled-angle space, then `pa_deg = pa_prior%180 + 0.5·dpa_rad·(180/π)`. This avoids bimodality at the 0/180° boundary.

## bad_rhalf fields

If the LVD catalog has no valid half-light radius for a field, `bad_rhalf=True`
and the pipeline:
- Uses a spatial fraction of the survey width instead of `r_ell` for the keep mask
- Estimates `rhalf_mean` from confident initial members
- Uses equal-weight prior weights (`log_prior_ws`) instead of morphology-based ones

## Statistical model verification

The following normalizations have been verified to integrate to 1 over the survey footprint:

- **Plummer**: `Σ = (1/(π·a²·q))·(1 + r²/a²)⁻²` — verified analytically ✓
- **Sérsic n=1**: `Σ = (1/(2π·a²·q))·exp(−r/a)` — verified analytically ✓
- **Uniform background**: `1/gmm_survey_area`, the area of the r_ell ≤ 7 selection ellipse clipped to the Gaia cone (grid estimate, `_region_areas`); the f_dwarf-prior annulus area is clipped the same way ✓
- **CMD normalization**: `log_norm_cmd` marginalises over the photometric selection so that `f_dwarf`/`f_star` are identified by kinematics and spatial position only, not CMD cuts ✓
- **3-class CMD norm**: sums all three components (dwarf + K background + QSO) ✓
- **KDE ratio**: `log_member_pdf − log_addexp(log_member_pdf, log_background_pdf)` = log P(member | CMD) ✓
- **Cholesky unpacking** (`_TRIL_R/C`): matches `np.tril_indices(3)` ordering from PyMC `LKJCholeskyCov` ✓
- **`models.py` ↔ `membership.py` consistency**: elliptical radius formula, k(G) error model, background decoupling from `delta_pm_sys`, and Plummer/Sérsic surface density all verified identical ✓

**k(G) clip**: both `models.py` and `membership.py` clip the exponent `k₁·(G−G_ref)` to `[−6, 6]` before applying `exp`, preventing overflow during NUTS warmup and posterior evaluation.

## Known limitations / future work

- **Outer annulus not in the likelihood**: the GMM only sees r_ell ≤ 7.  The background density measured outside enters only through the weak `f_dwarf` Beta prior, and the dwarf profile is not renormalised to the fitted region.  A misspecified mixture can therefore trade a larger `a_plummer` and `f_dwarf` for a uniform excess of MW stars.  Planned fix: fit the whole cone, with the profile normalised over it and a Poisson term.
- **Per-star floor**: `chol_floor` models the Vasiliev & Baumgardt systematic as independent per-star noise.  It is really a field-correlated offset, degenerate with `mu_dwarf`, and belongs in the bulk-PM uncertainty.
- **Half-light radius source**: `load_field_priors` prefers LVD `rhalf`, then `rad_sersic`, then `rcore`.  Before 2026-09-30 it used `rcore` first, i.e. a King core radius for ~40 objects (Boötes I 11.9′ vs r_h 9.97′; Draco 6.6′ vs 9.7′).

- **Survey area for non-circular fields**: `FIELD_SPATIAL_CUTOFFS` imposes a hard pre-cut on the catalogue, making the effective survey non-circular, but the background normalisation still uses `π·max_dist²`. This slightly overestimates the background fraction for fields with aggressive spatial cuts.
- **`delta_pm_sys` prior width**: currently fixed at `Normal(0, 0.1)` regardless of QSO count. A tighter prior is justified when many QSOs are available; width could be scaled as `0.1 / sqrt(N_qso / N_ref)`.
- **JAX-accelerated membership**: the step-9 membership loop runs in Python/NumPy. Porting to JAX (scan over posterior draws) would reduce wall time from minutes to seconds for large fields.

---

## HST + BP3M incorporation (v1, implemented)

### Overview

`--bp3m-dir` activates HST astrometry from BP3M (Bayesian Positions, Parallaxes, Proper
Motions; `~/Documents/Claude/Projects/bp3m_improved/`). For faint stars (G ≈ 20.7–21.5)
where Gaia measures only positions, the long HST–Gaia time baseline (typically 10–15 yr)
yields ~4.6× better PM precision than Gaia (measured for Leo_I).

**Science targets**: NGC_300, NGC_55, NGC_3109.
**Validation fields**: Draco_dSph, Sculptor_dSph, Leo_I (compare to literature PMs).

### Two star populations

**Group A** (G < 20.7, in both Gaia catalog and BP3M output):
- Matched by `gaia_df['source_id']` ↔ `bp3m_df['Gaia_id']`
- `y_obs[i]` and `S_obs[i]` are substituted in-place at step 7 with BP3M values
- Error model: `k_hst`, `chol_floor_hst`, `delta_pm_sys_hst`
- Spatial model: live GMM parameters (same as Gaia stars)

**Group B** (G > 20.7, BP3M-only — no Gaia PM solution):
- Added as a separate population at step 7 after Group A substitution
- Photometric prior: exactly the same KDE training configuration (mode, masks, weights) as the Gaia stars (`_cmd_prior_extra`), with Group B rows query-only. Stars without BP/RP photometry (most of Group B) get the uninformative 0.5.
- Spatial prior: frozen step-5 posterior medians (`sp` dict); not updated by GMM
- Background normalisation uses `hst_area`, the occupancy-grid area of the BP3M star positions (capped at the convex hull). The earlier bounding box counted gaps between pointings, which lowered the background density.
- Has its **own** membership fraction `f_dwarf_hst_b ~ Beta(1,1)`: faint, footprint-limited HST stars have a different member/contaminant ratio from the Gaia sample. Shares `mu_dwarf` and all HST error-model parameters with Group A. Offsets are computed from the current (possibly re-centred) field centre.
- Membership results saved to `bp3m_group_b_membership.csv`

**Star selection rule**: each star's data enters the likelihood exactly once — via either
raw Gaia PM or BP3M output, never both.

**`--galactic-coords` compatibility**: When both `--galactic-coords` and `--bp3m-dir` are
used, the BP3M ICRS PMs and covariances are rotated to (pm_l_cosb, pm_b) immediately after
the Group A substitution and Group B array construction in step 7, using the same per-star
rotation matrices as the Gaia rotation applied earlier.

### `load_bp3m_data(bp3m_dir)`

Reads `{bp3m_dir}/stellar_astrometry.csv`, filters to `n_hst_used > 0` and finite
`pmra_bp3m`, and reconstructs the 3×3 marginal covariance matrix from sigma+correlation
columns. Returns `(bp3m_df, C_pm)` where `C_pm` is shape `(N, 3, 3)`.

CSV columns used (marginal values, not `_cond` suffix):
- PM means: `pmra_bp3m`, `pmdec_bp3m`, `parallax_bp3m`
- Sigmas: `sigma_pmra_bp3m`, `sigma_pmdec_bp3m`, `sigma_parallax_bp3m`
- Correlations: `corr_pmra_pmdec`, `corr_pmra_plx`, `corr_pmdec_plx`

The marginal covariance `C_obs = C_vT + v_cov_marginalised` is encoded in these columns.

### Inter-star correlations

BP3M marginalising over image transformation parameters creates cross-star correlations.
**Quantified for Leo_I** (925 stars, 72 images): median 9.3% (p84: 28.8%) of each star's
variance comes from cross-image terms. Treating stars as independent (v1 approach) is
adequate for membership assignment.

### Error model

`S_eff_i = k_hst² · C_obs_i + chol_floor_hst @ chol_floor_hst^T`

where `C_obs_i` is the 3×3 marginal covariance from the CSV. Applied via PyTensor blending:
`S_total = (1−mask) * S_gaia + mask * S_hst` (avoids conditional control flow in the graph).
Similarly `y_obs_eff` blends per-star between `y_obs − pm_shift_gaia` and `y_obs − pm_shift_hst`.

### Bayesian consistency

BP3M compresses the joint (Gaia + HST) likelihood into a Gaussian posterior. Using that
posterior as input to pop_fit is equivalent to computing the full joint likelihood over
raw data — no double-counting as long as each star enters via exactly one path.

### Z-latent variable approach (v2, implemented)

Activated with `--bp3m-latent`. Requires `K_matrices.npz`, `star_indices.npz`,
`use_for_fit.npz` from current `run_bp3m.py` (plus `*_cond` columns in
`stellar_astrometry.csv`).

**How it works:**
1. `load_bp3m_latent_data` eigendecomposes `C_r` (clamping negative eigenvalues,
   matching `sample_posteriors` fallback in solver.py).
2. For each BP3M star, assembles the sensitivity `A_i[:, j*N_R:(j+1)*N_R] = C_vT_i @ K_ij`
   across all images where the star was used.
3. Computes `S_i = A_i @ V_kept * sqrt(λ_kept)` → `(5, M_pre)` factoring `v_cov_marginalised`.
4. Filters modes by RMS PM sensitivity `σ_eff_pm > σ_threshold`; returns `S_pm = S_i[2:5, :]`.
5. In the model: `z_latent ~ Normal(0, I, M)` shared across all BP3M stars; per-star
   effective PM = `y_obs_cond + S_pm @ z_latent`; covariance uses `C_vT` (conditional),
   not `C_obs` (marginal). The `S_pm @ z_latent` term replaces the inflated `sigma_floor_hst`.
6. Membership: z_latent draws from trace are used to compute per-draw `y_eff` for HST stars.

**Key files:**
- `data.py:load_bp3m_latent_data` — builds S_pm, C_vT_pm, cond_means from BP3M outputs
- `models.py:build_gmm_model` — `S_latent_hst_a` / `S_latent_hst_b` params add `z_latent`
- `membership.py:compute_membership_probs` — `S_latent_hst_a` / `S_latent_hst_b` params

**Image ordering**: Must use `image_transformations.csv` (not `K_matrices.npz.files` key order).
**C_r clamping**: Use `np.maximum(vals, 0)` in eigendecomposition (72 negative eigenvalues
for Leo_I from underdetermined image modes). This matches `sample_posteriors` fallback.
