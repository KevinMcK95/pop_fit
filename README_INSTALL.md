# README_INSTALL — pop_fit DR3 (tag `dr3-v14p-portable`) on a CCA BinderHub instance

Audience: a Claude agent on a BinderHub instance with 1 CPU and 64 GB RAM.  This is the frozen Gaia-only
population-fit code (production source `src_v14p_dev`, 2026-11-30) made portable.  Read `RUN_RECIPES.md` before
choosing flags: by the user's decision this distribution runs **without any systematics model**.

## 0. What you were given

| file | contents |
|---|---|
| `popfit_repo_dr3-v14p-portable.tar.gz` | this git repository **including `.git`** (history + tag `dr3-v14p-portable`) |
| `popfit_data_dr3.tar.gz` | the data bundle `popfit_data_dr3/` (~247 MB unpacked, 76 MB compressed; `DATA_MANIFEST.txt` inside) |
| `SHA256SUMS` | sha256 of both tarballs |

Repository history (`git log --oneline`), oldest first:
1. `Frozen production source src_v14p_dev (verbatim copy)` — sha256 of every file in `FROZEN_SHA256.txt` (all MATCH the frozen list);
2. `Portable paths` — the only change: hard-coded `/home/...` paths -> `$POPFIT_DATA` (see that commit message);
3. `Gaia download: Heidelberg queries via the TAP sync endpoint` — the Heidelberg async queue hung on 12-01;
4. `systematics/` — the S36 systematics engine and the model-package reference implementation, code only, for the record;
5. `Packaging` — `environment.yml`, `.gitignore`, `RUN_RECIPES.md`, `DATA_MANIFEST.txt`;
6. this README (tagged `dr3-v14p-portable`).

`git diff a9eb27b dr3-v14p-portable -- '*.py' ':!systematics'` shows every code change relative to the frozen source.

## 1. Install

```bash
sha256sum -c SHA256SUMS                       # both must say OK
mkdir -p ~/work && cd ~/work                  # any directory with ~1 GB free (+ ~5 GB for the conda env)
tar xzf /path/to/popfit_repo_dr3-v14p-portable.tar.gz      # -> popfit/   (git repository)
tar xzf /path/to/popfit_data_dr3.tar.gz                    # -> popfit_data_dr3/   (keep it OUTSIDE the repository)
cd popfit && git status && git describe --tags              # clean tree, dr3-v14p-portable
```

Conda environment (BinderHub builds `environment.yml` at the repository root automatically when it builds an
image from the repository; on an already running instance create it by hand):

```bash
mamba env create -f environment.yml -p ~/work/envs/popfit     # or: conda env create ... ; ~8 min on the build server
conda activate ~/work/envs/popfit
python -c "import pymc, numpyro, arviz, nutpie, h5netcdf, zero_point; print('arviz', arviz.__version__)"   # arviz 0.23.4
```

The pins reproduce the production environment exactly (python 3.14.5, pymc 5.28.5, pytensor 2.38.3, nutpie 0.16.10,
numpyro 0.21.0, jax/jaxlib 0.9.2, arviz 0.23.4 [required: newer arviz lacks plot_posterior / plot_dist_comparison],
h5netcdf 1.8.1 [required: without it the trace is not written], MKL BLAS).  If the solver cannot satisfy a pin on
BinderHub, relax only that pin and record it; never change arviz or drop h5netcdf.

Environment variables (put them in the shell that runs `fit.py`):

```bash
export POPFIT_DATA=~/work/popfit_data_dr3     # REQUIRED.  Unset or a missing file = hard error (no fallback)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1     # 1 CPU
# optional: POPFIT_TAP_ASYNC=1 restores the frozen async Gaia TAP jobs (default: Heidelberg sync endpoint)
# do NOT set XLA_FLAGS or POP_FIT_N_DEVICES (fit.py sets them)
```

Checks:

```bash
cd ~/work/popfit
python -B -c "import config; print(config.LVD_CATALOG_PATH); print(config.MILLIQUAS_PATH)"   # paths inside $POPFIT_DATA
python -B member_tail.py           # self-test of the Student-t quadrature: 9 lines, max |dlog p| (n 16) ~1e-4 to 6e-3
python -B fit.py --help > /dev/null && echo ok
```

`fit.py` writes its outputs and the Gaia cone caches to `./gal_fitting_results/<target>/` of the CURRENT
directory: run it from a separate run directory, never from inside the repository.  The JAX compilation cache goes to
`~/.cache/pop_fit_jax` (small).

## 2. Push to GitHub

Create the repository the user specifies (it must be **private**; the user decides its name and owner), with no
README / licence / .gitignore so that the history pushes cleanly.  Then:

```bash
cd ~/work/popfit
git remote add origin <URL the user gives>
git push -u origin main
git push origin dr3-v14p-portable
git ls-remote --tags origin            # the tag must be there
```

Authentication is the user's (e.g. `gh auth login`, or a credential helper they set up).  Never write a token into
the repository, a file under it, or a commit.  Never add the data bundle or any Gaia cache to git (no file in the
repository is larger than 50 MB; `.gitignore` excludes data and outputs).

## 3. Verification run (recipe A, Segue 1, fresh Gaia download)

```bash
mkdir -p ~/work/runs/verify_segue_1 && cd ~/work/runs/verify_segue_1
/usr/bin/time -v python -u ~/work/popfit/fit.py segue_1 \
  --qso-correction --sampler nutpie --draws 1000 --tune 1000 --chains 4 --spatial-draws 1000 --spatial-tune 500 \
  --n-member-samples 1000 --fix-spatial free --seed 42 \
  --qso-sys off --bright-frame-correction none \
  --cstar-as-missing-colour --mw-tail 1e-3 --perspective \
  --qso-gaiaonly-budget --mw-flag-rate residual --bg-annulus-tail 10  > run.log 2>&1
```

Then run the SAME command a second time in the same directory (it now reads the cones it downloaded) into a
second log, e.g. `run2.log`; move `gal_fitting_results/segue_1/` outputs of run 1 aside first if you want to keep
them (keep the two `gaia_dr3_*.csv.gz` caches in place).

Reference numbers (build server, 2026-12-01; conda env built from this `environment.yml`, tarballs unpacked in a
fresh directory, `taskset -c <one core>`, `OMP_NUM_THREADS=MKL_NUM_THREADS=1`):

| quantity | run 1 (fresh download) | run 2 (from the cache) = frozen-source result |
|---|---|---|
| Gaia cone `gaia_dr3_30arcmin.csv.gz` | 2,073 rows; `zcat \| sha256sum` = `6452626967e43e3d979b39fb9f18fb94211b59d2220f0e08e08f0382b5ace687` | (same file) |
| QSO cone `gaia_dr3_qso_5.0deg_G21.0.csv.gz` | 8,117 rows; `zcat \| sha256sum` = `04d2afa96c1a82fba494d4f7b2b8e1a952c11c2af8dc3b8de7d7fb706084f0f8` | (same file) |
| MILLIQUAS-confirmed QSOs in the 5 deg cone | 1,863 / 8,117 | 1,863 / 8,117 |
| stars in the fit (`membership.csv` rows) | 1,782 | 1,782 |
| `mu_dwarf[0]` (mas/yr), median [q16, q84] | -2.0966 | -2.08638 [-2.14802, -2.02483] |
| `mu_dwarf[1]` (mas/yr) | -3.4407 | -3.44724 [-3.49852, -3.39669] |
| `mu_dwarf[2]` (mas) | 0.043606 | 0.043581 [0.039708, 0.047465] |
| `k` | 1.0379 | 1.03264 [1.02205, 1.04303] |
| `N_dwarf` | 15.66 | 14.91 [10.87, 19.63] |
| `delta_pm_sys` (mas/yr) | (0.01100, 0.01034) | (0.01130, 0.01033) |
| members P_dwarf >= 0.95 / >= 0.5 / sum P | 5 / 16 / 15.99 | 5 / 14 / 15.24 |
| wall time / peak RSS (1 core) | 15 min 15 s (incl. ~35 s download) / 2.34 GB | 16 min 10 s / 2.24 GB |

Tolerances:
- The two downloaded cones must match the row counts and the uncompressed sha256 above EXACTLY (Gaia DR3 is static).
  A mismatch means a truncated or different download: stop and report it.
- Run 2 on the build server was bit-identical to the frozen production source (posterior, warmup, sample stats and
  `membership.csv` identical, with the frozen code, the portable code, 2 cores or 1 core, the production env or this
  env).  On BinderHub (different CPU) bit identity is not guaranteed: accept run 2 if every posterior median in
  `posterior_parameter_summaries.csv` is within 0.5 of its 68 % half-width (q84 - q16)/2 of the reference column,
  the 68 % widths agree to 10 %, and the member counts agree to +-2.
- Run 1 differs from run 2 by design of the frozen code: on the run that downloads, the in-memory catalogue keeps the
  TAP float32 columns, while later runs read the cached CSV as float64 (|dG| < 1e-6 mag), and the MCMC then follows a
  different path.  On the build server the largest shift was 0.50 sigma68 (k); all others <= 0.2 sigma68.  Use run 2
  (cached input) for all comparisons.
- The `prior_*` columns of `posterior_parameter_summaries.csv` and the trace's `prior` group change on every run:
  `pm.sample_prior_predictive` is not seeded in the frozen code.  Ignore them.
- `run_metadata.json` should report `bg_annulus_tail_status: inert_small_annulus` and
  `qso_gaiaonly_budget_status: inert_lt5:4` for Segue 1 (both v14p gate terms inert for this small target).

## 4. Resource notes for 1 CPU / 64 GB

- Production settings are `--sampler nutpie --chains 4 --draws 1000 --tune 1000` (nutpie compiles with JAX; each
  chain's log-density + gradient runs on one thread, so on one CPU the 4 chains share it).  Measured for Segue 1
  (2,073-source cone): 16 min on 1 core vs 11.7 min on 2 cores, peak RSS 2.3 GB; much of a small target's time is
  compilation and the step 1-6 density fits, not sampling.  Keep these settings for science runs: they are the frozen
  production configuration.  The default `--sampler-threads` is 8 regardless of the CPU count; that is harmless on 1 CPU.
- Memory is not the limit for small targets (peak RSS below).  Large cones (> 50,000 sources: classical dwarfs,
  dense GCs) are thinned to `--max-joint-sources 50000` with `--thin-pm-box 30`; on 1 CPU they take many hours
  (production: Fornax ~2.5 h on 32 cores), so start with small targets.
- Smoke tests only: `--draws 100 --tune 100 --chains 2 --spatial-draws 200 --spatial-tune 100 --n-member-samples 200`
  exercises the whole pipeline in a fraction of the time.  Never report science numbers from a smoke test.
- `--stop-after N` (1-9) stops after pipeline step N (step 7 = the joint MCMC).
- Gaia downloads: the code queries the Heidelberg mirror (sync endpoint) and fails over to ESA; a failed or
  truncated download is a hard error (no fallback data).  Heidelberg had a maintenance outage on 12-01 (HTTP 500
  "Proxy Error" for a few minutes): just rerun later.

## 5. What is deliberately NOT included, and why

- **Fitted systematics models** (user decision "we will run without any systematics model"): the v3j2cand 1.1
  calibration (`gaia_dr3_kernel_v3_j2cand_1.1.json`, frame JSON, manifest, test table), `qso_sys_model_dr3.npz`, the
  GP kernel JSONs, the MW MDN, the real4c / PROD-CAND starts and all S36 outputs.  The code looks for them in
  `$POPFIT_DATA/systematics_models/`; only the options that need them fail (hard error).  NOTE: `--qso-sys`
  defaults to `fixed`, so every run must pass `--qso-sys off`.
- **`systematics/`** holds the systematics engine code for the record only (see its README); it is not needed to run fits.
- **GetGaia catalogues** (not redistributable), **credentials** (CasJobs etc.), **cached Gaia cones** (fit.py
  downloads them), and the **HR24 open-cluster table** (only `--bg-decontam control` uses it; how to get it: `DATA_MANIFEST.txt`).
- `milliquas.fits` (165 MB) is in the data bundle, not in git (GitHub's 50 MB limit).
