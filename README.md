# pop_fit

A modular command-line pipeline for measuring proper motions and stellar membership probabilities in Local Group dwarf galaxies using Gaia DR3 astrometry. Stellar populations are separated using a Gaussian Mixture Model (GMM) fit in proper-motion + parallax space, combined with spatial and photometric priors. The model is implemented in [PyMC](https://www.pymc.io/) and sampled with [numpyro](https://num.pyro.ai/).

Optional extensions support incorporating HST astrometry from the [BP3M pipeline](https://github.com/KevinMcK95/bp3m_improved) and a QSO-based proper-motion zero-point correction.

---

## Features

- Automated Gaia DR3 cone-search download and caching
- Sérsic n=1 (default) and Plummer spatial density profiles
- 3-D photometric prior in (G, BP, RP) space via error-weighted KDE
- Flexible MW background model: K Gaussian components pre-fit by scikit-learn, or an
  extreme-deconvolution (XD) mixture convolved per star with the fitted error model;
  optionally split into G-magnitude bins
- Photometric (CMD) prior with leave-one-out scoring and non-circular member
  definitions (background-subtracted or cross-fitted)
- HST/BP3M astrometry integration for faint stars (G ≈ 20.7–21.5)
  - v1: marginal covariances
  - v2 (z-latent): image-transformation modes as shared MCMC variables
- QSO proper-motion zero-point self-calibration (`--qso-correction`)
- Galactic coordinate frame fitting (`--galactic-coords`)
- ArviZ diagnostic plots and posterior summary CSV

---

## Installation

The pipeline runs in a `conda` environment. Use `mamba` if available (faster solver); otherwise replace `mamba` with `conda` below.

```bash
mamba create -n pymc_new -c conda-forge \
    "python>=3.12" \
    "pymc>=5" "numpyro>=0.15" "arviz=0.23.4" nutpie \
    astropy astroquery scikit-learn "matplotlib>=3.9" \
    pandas scipy h5netcdf
conda activate pymc_new
```

Verify the install worked:

```bash
python -c "import pymc, numpyro, arviz, nutpie, h5netcdf; print('arviz:', arviz.__version__)"
# Should print: arviz: 0.23.4
```

**Key version requirements:**

| Package | Requirement | Why |
|---------|-------------|-----|
| `arviz=0.23.4` | exact pin | `plot_posterior` and `plot_dist_comparison` were removed in arviz 1.x; the 0.23.x figures are significantly better |
| `nutpie` | any | Rust-based NUTS backend; ~15× faster than `numpyro` on multi-core CPU servers via native Rayon threads. nutpie requires zarr ≥ 3 (installed automatically). |
| `h5netcdf` | required | ArviZ saves traces via zarr first; nutpie installs zarr ≥ 3 which ArviZ cannot use. `h5netcdf` must be present as the fallback — without it the trace is not written to disk and MCMC results are lost. |
| `python>=3.12` | recommended | Avoids incompatible package combinations seen with older Python versions |

### Shell environment (Linux/server)

Add to `~/.bashrc` on any Linux server and re-source it (`source ~/.bashrc`):

```bash
# Limit MKL/BLAS thread count for NumPy operations.
# Without this, MKL defaults to using all CPU cores per BLAS call,
# causing severe thread-spawn overhead for the small matrices in NUTS.
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
```

These apply to NumPy/SciPy operations outside JAX (background GMM, membership post-processing). For the MCMC sampler itself, use `--sampler nutpie` — its Rayon thread pool is set by `--sampler-threads` (default `min(8, cpu_count)`, giving 32 cores with 4 chains).

Do **not** set `XLA_FLAGS` or `POP_FIT_N_DEVICES` manually — the code manages these.

Then clone this repository:

```bash
git clone https://github.com/KevinMcK95/pop_fit.git
cd pop_fit
```

---

## Required data

### 1. Local Volume Database (LVD) catalog — **required**

The pipeline reads structural parameters (half-light radius, ellipticity, position angle, bulk proper motion) from the [Local Volume Database](https://github.com/apace7/local_volume_database).

Download the combined dwarf catalog:

```bash
# Option A: clone the LVD repo and use the combined CSV
git clone https://github.com/apace7/local_volume_database.git
# The file you need is: local_volume_database/data/dwarf_all.csv

# Option B: download the CSV directly from the LVD data releases page
```

Then update the path in `config.py`:

```python
LVD_CATALOG_PATH = '/path/to/dwarf_all.csv'
```

### 2. Gaia DR3 — **auto-downloaded**

Gaia data are fetched automatically via the [astroquery](https://astroquery.readthedocs.io/) TAP interface on first run and cached to `./gal_fitting_results/<field>/gaia_dr3_<N>arcmin.csv.gz`. No manual download is needed. Use `--redownload` to refresh the cache.

### 3. MILLIQUAS catalog — **required for `--qso-correction` only**

The QSO zero-point correction uses the [Milliquas](https://www.quasars.org/milliquas.htm) (Million Quasars) catalog to identify confirmed QSOs in the field.

1. Download `milliquas.fits` from https://www.quasars.org/milliquas.htm (the HDF5/FITS version)
2. Place it in the `pop_fit/` project directory (same folder as `fit.py`)

The expected path is configured in `config.py`:

```python
MILLIQUAS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'milliquas.fits')
```

### 4. BP3M HST astrometry — **required for `--bp3m-dir` only**

HST proper-motion outputs from the [BP3M pipeline](https://github.com/KevinMcK95/bp3m_improved). Pass the directory containing `stellar_astrometry.csv` via `--bp3m-dir`. For z-latent mode (v2), the directory must also contain `K_matrices.npz`, `star_indices.npz`, `use_for_fit.npz`, `C_r.npy`, `C_vT.npy`, and `image_transformations.csv`.

---

## Quick start

**Defaults (since 2026-09-30):** `--likelihood joint`, `--bg-model xd --bg-mag-bins 3`,
`--cmd-member bgsub`, `--flag-model cmd`, `--bg-joint-cmd` (6-D MW background, K chosen by
held-out likelihood from `--bg-joint-components 5 10 15 20`).  The joint likelihood needs
`--qso-correction`.  The previous behaviour is
`--likelihood conditional --bg-model gmm --bg-mag-bins 1 --cmd-member selected` (conditional mode
ignores the joint-only flags).  Pin runs to a core block with `taskset` (see CLAUDE.md).

```bash
# Recommended run (joint likelihood, all current defaults)
taskset -c 32-63 python fit.py Fornax_dSph --qso-correction

# Same, plus spatially correlated Gaia systematics (GP, VB21 kernels)
taskset -c 32-63 python fit.py Fornax_dSph --qso-correction --gp-systematics

# Original model
python fit.py Fornax_dSph --qso-correction --likelihood conditional --bg-model gmm \
    --bg-mag-bins 1 --cmd-member selected

# Fast smoke-test (minimal MCMC)
conda run -n pymc_new python fit.py Fornax_dSph \
    --draws 50 --tune 50 --chains 2 --n-member-samples 100

# Plummer profile instead of the default Sérsic n=1
conda run -n pymc_new python fit.py Leo_I --spatial-profile plummer

# Deconvolved (XD) MW background in 3 G bins + non-circular CMD prior
conda run -n pymc_new python fit.py Bootes1 --qso-correction \
    --bg-model xd --bg-mag-bins 3 --cmd-member crossfit --cmd-background pm-matched

# QSO proper-motion zero-point correction
conda run -n pymc_new python fit.py Sculptor_dSph --qso-correction

# Fit in Galactic proper-motion frame
conda run -n pymc_new python fit.py NGC_55 --galactic-coords

# With HST/BP3M astrometry (v1)
conda run -n pymc_new python fit.py Leo_I \
    --bp3m-dir ./bp3m_data/Leo_I/BP3M_results/

# With HST/BP3M astrometry (v2 z-latent)
conda run -n pymc_new python fit.py Leo_I \
    --bp3m-dir ./bp3m_data/Leo_I/BP3M_results/ --bp3m-latent

# Stop after a specific pipeline step (useful for debugging)
conda run -n pymc_new python fit.py NGC_55 --stop-after 5
```

All outputs (plots and trace NetCDF) are written to `./gal_fitting_results/<field>/`.

---

## Supported fields

The following fields are pre-configured in `config.py`:

| Field name | LVD key |
|------------|---------|
| `Fornax_dSph` | fornax_1 |
| `Sculptor_dSph` | sculptor_1 |
| `Draco_dSph` | draco_1 |
| `Leo_I` | leo_1 |
| `Leo_II` | leo_2 |
| `NGC_55` | ngc_0055 |
| `NGC_300` | ngc_0300 |
| `NGC_3109` | ngc_3109 |
| `NGC_6822` | ngc_6822 |
| `Sagittarius_dSph` | sagittarius_1 |
| `Sextans_A` | sextans_a |
| `WLM` | wlm |
| `IC1613` | ic_1613 |
| `Antlia_II` | antlia_2 |
| `Crater_II` | crater_2 |
| `Hydrus_I` | hydrus_1 |
| … and more | see `config.py` |

To add a new field, see the **Adding a new field** section in `CLAUDE.md`.

---

## Key output files

| File | Description |
|------|-------------|
| `{field}_trace.nc` | ArviZ NetCDF trace (posterior + prior samples) |
| `posterior_parameter_summaries.csv` | Median and 68%/95% CI for all free parameters |
| `final_population_summary.png` | VPD + CMD + spatial map coloured by P(member) |
| `run_metadata.json` | Field centre, coordinate frame, timestamp |
| `mcmc_summaries/` | Corner, trace, and posterior plots per parameter group |
| `bp3m_group_b_membership.csv` | Per-star membership for HST-only (G > 20.7) stars |

---

## Module overview

| File | Purpose |
|------|---------|
| `fit.py` | CLI entry point; orchestrates the 9-step pipeline |
| `config.py` | Paths, field metadata, Gaia systematic error budget |
| `data.py` | Gaia download, kinematic computation, BP3M data loading |
| `models.py` | PyMC model definitions (spatial + GMM) |
| `membership.py` | Per-star P(dwarf) from posterior samples |
| `photometry.py` | Photometric prior via KDE or binned colour profiles |
| `plots.py` | All diagnostic and summary figures |
| `utils.py` | Math utilities (elliptical radius, Cholesky helpers) |

For full documentation of the statistical model, pipeline steps, and all CLI flags, see [`CLAUDE.md`](CLAUDE.md).

---

## Citation

If you use this code, please cite the Gaia DR3 catalogue and Vasiliev & Baumgardt (2021) for the adopted systematic error floor:

> Vasiliev, E. & Baumgardt, H. (2021), MNRAS, 505, 5978 — Gaia EDR3 proper motions of Milky Way satellite galaxies
