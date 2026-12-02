# RUN_RECIPES — which fit.py flags involve an external Gaia systematics model

Line numbers are those of `fit.py` / `joint.py` / `data.py` in this repository (tag `dr3-v14p-portable`; `fit.py`
has one extra import line at line 60 compared with the frozen source, so frozen `fit.py` numbers after line 60 are
one lower).  The user's instruction for this distribution: **run without any systematics model**.  This file
lists what each relevant flag does; it does not decide the open choices (section 3).

## 1. Flags and defaults

| flag (fit.py line) | default | what it does | external systematics model? |
|---|---|---|---|
| `--gaia-model` (434) | `v2` | `v2`: per-star covariance `S_tot = k(G)^2 S_i + S_floor`, with `k ~ LogNormal(ln 1.2, 0.5)`, `k_1 ~ N(0, 0.2)` (k(G) = k exp(k_1 (G - G_ref))) and a free 3x3 floor `chol_floor` (LKJ, sd prior LogNormal around 26/26/11 µas, ln-sd 0.3) — joint.py 501-503, 610-617.  All three are **fitted per field from that field's own data** (members, MW, QSOs).  `v3`: the frozen v3j2cand calibration (fixed noise law, crowding, floors, field GP) — needs `--gp-systematics` and the calibration JSON. | `v2`: no (field-internal; priors centred on the Vasiliev & Baumgardt 2021 budget).  `v3`: **yes** |
| — | — | **There is no flag for plain catalogue errors** (k = 1, k_1 = 0, no floor): under `v2` k, k_1 and the floor are always free (joint.py 610-617).  Fixing them would be a code change. | — |
| `--gp-systematics` (415), `--gp-kernel` / `--gp-kernel-path`, `--gp-no-qso-shift` (429), `--gaia-v3-calib` (505) | off | Spatially correlated PM / parallax systematic field as a GP conditioned on the QSOs, with a fitted kernel (vb21 / crf3 / crf3g JSON, or the v3 calibration). | **yes** |
| `--qso-sys` (229) / `--qso-sys-path` (234) | **`fixed`** | Subtracts the QSO-calibrated all-sky model (`qso_sys_model_dr3.npz`: magnitude-dependent PM frame term + parallax offset) from every source (fit.py 2978-2992, QSO sample 3108).  `prior` adds a free amplitude.  `off` = nothing subtracted.  **The default needs the npz, which is not shipped**: a no-systematics run must pass `--qso-sys off` (otherwise a hard error, fit.py 2985-2987). | **yes** (default ON) |
| `--bright-frame-correction` (507) | `none` | `cgb21`: subtracts the Cantat-Gaudin & Brandt (2021) bright-frame spin from G < 13 PMs (published table in data.py); `cgb21j2`: plus the OC-calibrated residual spins of our own calibration (fit.py 2872, data.py 893-958). | `cgb21`: published correction; `cgb21j2`: **yes** |
| `--no-parallax-zp` (510) | zp applied | By default the Lindegren+2021b parallax zero point (`gaiadr3-zeropoint` package) is subtracted from field stars and QSOs (fit.py 2871, data.py `apply_parallax_zeropoint`).  Typical -0.01 to -0.04 mas. | Published Gaia-team model (not one of ours).  Open choice |
| `--pseudocolour-conditioning` (335) | `mean-preserving` | 6p solutions: conditions (pmra, pmdec, parallax) on the photometric colour nu_eff(BP-RP) using the catalogue's own pseudocolour covariances (data.py `condition_6p_on_colour`, fit.py 2873-2874); `mean-preserving` removes the per-star coupling without moving the 6p mean; `off` disables. | No (uses only the source's own catalogue covariances and colour, as Lindegren+2021 recommend).  Open choice |
| `--qso-correction` (544) | off | Adds the QSO class (3-class joint likelihood): in-field QSO candidates (MILLIQUAS / Gaia-CRF3 / Gaia-only flags) constrain a free field PM zero point `delta_pm_sys ~ N(0, 0.1)` (joint.py 665-669) and the error model.  The joint likelihood needs it for its QSO class (help of `--likelihood`, 207). | No (field-internal self-calibration) |
| `--no-qso-aberration` (513) | aberration on | QSO expected PM = the Galactic secular-aberration drift (5.05 µas/yr towards the GC, Klioner+2021; fit.py 1776-1786). | No (physical effect).  Open choice |
| `--pm6p-offset` (339) | 0.02 | Free 6p-member PM offset `delta_pm_6p ~ N(0, 0.02)` constrained by the 5p members (joint.py 777-781); 0 disables. | No (field-internal nuisance) |
| `--plx-pop-offset` (342) | 0.025 | Free member parallax offset `delta_plx_pop ~ N(0, 0.025 mas)` (joint.py 771-776), used without `--gp-systematics` (fit.py 2240); 0 disables. | No (field-internal nuisance) |
| `--mag-trend` (366) / `--mag-trend-prior` (236) / `--mag-trend-sigma` (235) | off | Linear G trend of the member mean PM, gamma ~ N(0, 0.02) or the given population prior. | Flag: no.  **Production `--mag-trend-prior` values (from the other targets' fits) = external systematics information** |
| `--colour-trend` (450) / `--colour-trend-prior` (455) | off | Linear BP-RP trend of the member mean PM (+ a no-colour offset), eta ~ N(0, 0.05) or the given prior. | as `--mag-trend` |
| `--v3-member-nuisance` (441) | off | With `--gaia-model v3` only. | v3 only |
| `--completeness` (262) | off | Crowding completeness law (needs v3); OFF in production (user 11-30). | (v3 calibration) |
| `--mw-model` (219) | `xd6` | `xd6`: the annulus 6-D XD (field-internal).  `mdn`: sky-wide MW network `mw_mdn_sky_K8_H128.pkl` (not shipped). | `mdn` only |
| config constants `PARALLAX_SYS_ERR` 0.011 mas, `PM_SYS_ERR` 0.026 mas/yr, `GAIA_MEAN_INFLATE` 1.20 (config.py) | always | Vasiliev & Baumgardt (2021) budget: centre of the v2 floor prior (joint.py 502) and the measurement noise of the MW XD deconvolution (data.py 1956-1957 / 2069-2070; fit.py 1329-1341, 1711-1727). | Published constants; no flag (code change to remove) |

Modelling choices that are not systematics (kept from production): `--likelihood joint` (default), `--bg-model xd`
(default), `--fix-spatial free`, `--cstar-as-missing-colour` (203), `--mw-tail 1e-3` (461), `--perspective` (492;
needs the LVD v_los and distance), `--spatial-profile plummer` for GCs (138), and the v14p gate flags
`--qso-gaiaonly-budget` (299) `--mw-flag-rate residual` (293) `--bg-annulus-tail 10` (307), plus `--thin-pm-box 30`
(253) for thinned large fields (> `--max-joint-sources` 50,000 sources, 330).

## 2. Commands

### (A) DR3 no-systematics

```bash
python fit.py <TARGET> \
  --qso-correction --sampler nutpie --draws 1000 --tune 1000 --chains 4 --spatial-draws 1000 --spatial-tune 500 \
  --n-member-samples 1000 --fix-spatial free --seed 42 \
  --qso-sys off --bright-frame-correction none \
  --cstar-as-missing-colour --mw-tail 1e-3 --perspective \
  --qso-gaiaonly-budget --mw-flag-rate residual --bg-annulus-tail 10
# + --spatial-profile plummer for globular clusters; + --thin-pm-box 30 for fields with > 50,000 sources
```

What still applies in (A) — every term is either published-and-generic or fitted from the field's own data:
- Lindegren+2021b parallax zero point (default; `--no-parallax-zp` removes it);
- 6p pseudocolour conditioning, mean-preserving (default; `--pseudocolour-conditioning off` removes it);
- QSO expected PM = secular aberration (default; `--no-qso-aberration` removes it);
- v2 error model: free k, k_1 and 3x3 floor per field, priors centred on the VB21 budget (no flag removes it);
- free field PM zero point `delta_pm_sys` from the in-field QSOs (part of `--qso-correction`);
- free nuisances `delta_pm_6p` (sd 0.02 mas/yr) and `delta_plx_pop` (sd 0.025 mas) (`--pm6p-offset 0` / `--plx-pop-offset 0` remove them);
- VB21 constants in the MW XD deconvolution noise (no flag);
- catalogue quality cuts (RUWE < 1.4, C*, AEN, ipd, DSC galaxy; `--strict-quality` = the strict arm).

Not applied in (A): `--qso-sys` model, any GP / kernel, `--gaia-model v3`, the cgb21j2 frame, trend priors,
the MW MDN.  Data needed: only the data bundle (`DATA_MANIFEST.txt`) plus the Gaia downloads.

### (B) Production DR3 (prod_v3j2cand11 lane2.sh + the v14p gate flags), for the record — NOT runnable from this distribution

```bash
python fit.py <TARGET> --qso-correction --sampler nutpie --draws 1000 --tune 1000 --chains 4 \
  --spatial-draws 1000 --spatial-tune 500 --n-member-samples 1000 --fix-spatial free \
  --gp-systematics --gaia-model v3 --gaia-v3-calib <gaia_dr3_kernel_v3_j2cand_1.1.json> --gp-no-qso-shift \
  --cstar-as-missing-colour --v3-member-nuisance --mag-trend --colour-trend --mw-tail 1e-3 --perspective \
  --bright-frame-correction cgb21j2 \
  --qso-gaiaonly-budget --mw-flag-rate residual --bg-annulus-tail 10 \
  --mag-trend-prior=<MU_RA,SD_RA,MU_DEC,SD_DEC> --colour-trend-prior=<MU_RA,SD_RA,MU_DEC,SD_DEC>
# + --spatial-profile plummer (GCs), --strict-quality (strict arm), --thin-pm-box 30 (thinned large fields),
#   --perspective-vlos 0 (Carina IV); --qso-sys left at its default 'fixed'; --completeness off.
# e.g. Segue 1 trend priors (queue): --mag-trend-prior=-0.00033,0.00184,0.00161,0.00247
#                                     --colour-trend-prior=0.00148,0.00996,-0.00240,0.01867
```

(B) needs files that are deliberately not distributed: the frozen v3j2cand 1.1 calibration JSON,
`qso_sys_model_dr3.npz` (`$POPFIT_DATA/systematics_models/`), the OC-calibrated cgb21j2 frame (built into
data.py, but calibrated together with the model), per-target trend priors from the other targets' fits, and the
per-cone sidecars the v3 model fetches (`*.n10all.csv.gz` all-source counts and the conditioning-QSO
`*.ipdmp.csv.gz` multi-peak values, via pyvo TAP).

## 3. Open choices for a no-systematics run (not decided here)

1. Keep or drop the L21 parallax zero point (`--no-parallax-zp`).
2. Keep or drop the 6p pseudocolour conditioning (`--pseudocolour-conditioning off`).
3. Keep or drop the QSO secular-aberration mean (`--no-qso-aberration`).
4. Keep the free per-field v2 error model (no flag) or change code for plain catalogue errors.
5. Keep or zero the member nuisances (`--pm6p-offset 0`, `--plx-pop-offset 0`).
6. `--mag-trend` / `--colour-trend` with their default zero-centred priors (field-internal) or off (recipe A: off).
