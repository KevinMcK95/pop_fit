# Gaia DR4 quasar bundle (built at CCA, 2026-12-02)

Built from the Flatiron DR4 mirror. No quality cuts applied. Read `source_id_dr3` with pyarrow (nullable int64);
pandas turns it into float64 and corrupts the ids.

| File | Rows | What it is |
|---|---|---|
| `crf4q_dr4_local.parquet` | 2,827,696 | The DR4 calibrator quasars (Gaia-CRF4, `in_crf4 = true`; id list verified identical to `gaia_crf4.in_crf4`). DR4 main-pipeline astrometry (all astro_pipeline 3, 6p, quality_flag 0), G and BP-RP, QSO-candidate class columns (`qc_*`), and `source_id_dr3` (one probable DR3 match; null for 79,291). |
| `gaiadr4_crf4_in_crf4_source_ids.npy` | 2,827,696 | Sorted int64 ids of the same set. The pop fit reads it from `$POPFIT_DATA` under `--release dr4`. |
| `qso_candidates_flags.parquet` | 5,370,820 | Every DR4 QSO candidate: `gaia_crf_source` and the Gaia-internal purity columns. |
| `crf3track_dr4_local_lite2.parquet` | 1,601,010 | The DR3 CRF3 quasars followed into DR4 through `dr3_neighbourhood` (13,163 of 1,614,173 have no 1:1 probable match). No `in_crf4` column. |
| `crf3_dr3_local.parquet` | 1,614,173 | The DR3 CRF3 quasar table (DR3 astrometry and photometry, 57 columns) used for the DR3-vs-DR4 comparison. |
| `popfit_qso_caches/<target>__gaia_dr4_qso_5.0deg_G21.0.csv.gz` | | The pop fit's DR4 QSO-candidate caches (5 deg, G < 21, approved cuts) for Leo I, NGC 300 and Sculptor. Copied to `gal_fitting_results/<target>/gaia_dr4_qso_5.0deg_G21.0.csv.gz` in a run folder they let the fit skip the QSO query for that target. |

Column limits of the two DR4 tables ("lite" build): positions, PMs, parallax, their errors, `pmra_pmdec_corr` only (no
parallax-PM correlations), `tentative_parallax_bias`, gof_al, ruwe, excess noise, ipd columns, N_vpu, nu_eff, pseudocolour,
the selection flags, `phot_g_mean_mag`, `bp_rp`. No fluxes, no BP/RP magnitudes, no scan-direction columns, no ecl_lat.
A full-column rebuild takes about 3 hours on one CPU.

Agreed quasar cut (not applied here): `astrometric_gof_al < 3` (removes 395,261 of the CRF4 set). No galaxy-probability cut.
Parallax: subtract `tentative_parallax_bias`. Secular aberration for DR4: g = (-0.13, -4.94, -3.11) µas/yr (ICRS).
Scripts that built these are in the pop_fit repo, branch `dr4`, `dr4_tools/day0_cca_1202/`.
