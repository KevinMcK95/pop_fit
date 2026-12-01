# systematics/ — Gaia DR3 systematics engine (code only, for the record)

**DR3 provisional engine.  NOT needed for the no-systematics runs** (`RUN_RECIPES.md`, recipe A), and not used
by `fit.py` at all: `fit.py` reads a frozen *model package* (fitted parameters) through `gaia_v3.py` /
`gp_sys.py` / `qso_sys.py`, and no fitted parameters are distributed with this repository.

Everything here is a verbatim copy (sha256 in `SHA256SUMS` in this directory) of code on the original server
(2026-12-01).  The hard-coded `/home/jupyter-kmckinnon/...` paths inside these files were deliberately NOT
changed: they document where the inputs lived.  Nothing here has been made runnable on another machine; only
a Python syntax check (all files) and an import check of `v3j2cand.py` were done.

## Contents

| directory | what | origin |
|---|---|---|
| `engine_src_s36c6_ullog/` | The S36 systematics fitting engine: patch-wise GP REML fit of Gaia DR3's error inflation (noise law k(G, n10, 6p, RUWE, ...), floors, crowding term) and its (parallax, pmra, pmdec) systematic kernel from quasars and member stars together; sharded JAX value+gradient, preconditioned L-BFGS-B, checkpoints / resume. | `pop_fit_review/dev_1123/src_s36c6_ullog/` (all `.py`, no `__pycache__`) |
| `s36a_provisional_run/` | The driver scripts and config of the PROVISIONAL S36a shakedown fit (user-approved 11-28; explicitly NOT the M0 law): `run_s36a.py` (runs the unchanged `fit_s16.py` with two injected module inputs), `hess_s36a.py` (Laplace curvature), `make_c2fi_inputs.py` (input preparation), `compare_s36a.py` (analysis vs v1.1), `cfg_s36a_c2fi_sdisp.json` (engine options: knots, flags; no fitted values), `lane8*.sh` (the exact launch commands). | `pop_fit_review/dev_1123/synth_1125/sys/real/s36a_provisional/` |
| `model_package_reference/` | `v3j2cand.py`: standalone strict reference implementation of the frozen model-package contract (schema 1 / 2: manifest sha256 check, refusal of unknown keys / terms, self-test against the package test table).  `test_package.py`: its acceptance tests. | `pop_fit_review/freeze_v3j2cand_1.1/` |

Deliberately NOT included (fitted systematics models / derived parameters): `gaia_dr3_kernel_v3_j2cand_1.1.json`,
`j2cand_test_table_1.1.{csv,parquet}` (model outputs), the package `manifest.json`, `v3j2cand_frame.json`,
`qso_sys_model_dr3.npz`, every `gaia_dr3_kernel*.json` / `gaia_dr3_sys_kernel*.json`, the real4c start
(`real4c_theta.npy`, `real4c_hess_v2b.npy`, `real4c_result.json`), `prod_cand.json`, the S36a outputs
(`*_theta.npy`, `*_result.json`, `*_hess.npz`, `*_start.npz`), the field GMMs (`fgmm_by_fgid.json`) and the
input tables.  `test_package.py` therefore cannot run here (it needs a package directory), and by default it
writes copies to a temporary directory.

## Inputs of the S36a provisional fit (not shipped; listed for the record)

Run directory `RUN_DIR = pop_fit_review/dev_1123/synth_1125/sys/real/s36a_provisional/fit_all/` (`JOINT_OUT`):
- `stars_own.parquet` — member stars of 129 systems (263,621 rows; memberships from `agents_1124/sysprep/build/cur2`,
  P0 >= 0.5, P >= 1e-6) with the c2_fi columns (`make_c2fi_inputs.py` from `in_base/`);
- `stars_qso.parquet` — the full Gaia-CRF3 quasar set (1,596,027 rows; from `s16/in_all/stars_qso.parquet`);
- `fgmm_by_fgid.json` — per-system intrinsic field GMMs (from `sysprep synth/cand/fieldgmm_b.json`,
  `sys/cand/fieldgmm_extra.json`, `sys/cand/fieldgmm_s36a_rest.json`);
- `inputs_manifest.json` — sha256 of all of the above.

Read by the engine / drivers from fixed paths:
- `synth_1125/sys/real/sdisp_prior_v3.csv` (sha256 `ea27a0dd...`) — per-system sigma_int prior from published l.o.s. dispersions;
- `kernel_v3/joint_real4c/real4c_theta.npy`, `real4c_result.json`, `real4c_hess_v2b.npy` — the v1.1 start point and preconditioner;
- `ab_1119/prod_cand.json` — the PROD-CAND candidate terms (start values);
- `JOINT_S16 = cfg_s36a_c2fi_sdisp.json`.

## How it was run (from `lane8*.sh`)

Python environment `bp3m-test` (not the pop-fit `pymc_env`); JAX on CPU, `JOINT_NDEV=1`, main process on core 0,
15 sharded single-device workers on cores 1-7,72-79 (`JOINT_CPUS`):

```
JOINT_OUT=$RUN_DIR/ JOINT_S16=cfg_s36a_c2fi_sdisp.json JOINT_NDEV=1 JOINT_CPUS=1-7,72-79 PYTHONDONTWRITEBYTECODE=1 \
  taskset -c 0 python -I -u run_s36a.py s36a_provisional_all 300            # lane8.sh   11-28 16:15 -> 11-29 04:51, rc 0
  taskset -c 0 python -I -u run_s36a.py s36a_provisional_all 300 --resume   # lane8r.sh  11-30 14:16 -> 12-01 02:55, rc 0
  taskset -c 0 python -I -u hess_s36a.py s36a_provisional_all               # lane8h.sh  12-01 02:57 -> 12-01 09:01, rc 0
```

Logs (on the original server, under `pop_fit_review/dev_1123/synth_1125/sys/real/s36a_provisional/`):
`lane_8.log`, `lanes8.done`, `lanes8r.done`, `lanes8h.done`, `fit_all/s36a_provisional_all.log`,
`fit_all/s36a_provisional_all_iter300.log`, `fit_all/s36a_provisional_all_resume1.log`,
`fit_all/s36a_provisional_all_hess.log`, `fit_all/s36a_provisional_all_compare.log`, `fit_all/shard_*.log`, `mem_guard8*.log`.
