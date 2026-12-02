# DR4 day-0 tools and decisions (CCA session, 2026-12-02): snapshot

Copies of the scripts used on DR4 release day outside this repo, so another server can reuse them.
They are snapshots: paths are the ones used at CCA (`~/home/pop_fit_work`, `~/home/systematics_work`,
`GAIA_DR4_ROOT=~/gaia/dr4`) and must be edited for another machine. No data, caches or credentials are here.

Start with `HANDOFF_BP3M_DR4_LOCAL_QUERIES.md`: which DR4 tables to transfer, the file layout, the row
selection (astro_pipeline 3, astrometric_params 95, quality_flag 0) and the mistakes to avoid.

| File | Purpose |
|---|---|
| `APPROVED_dr4_cuts_1202.json` | DR4 cuts approved by the user (no RUWE cut, gof_al < 3, ipd_frac_multi_peak <= 10, P_gal <= 0.5, QSO cuts, recalibrated C*). Pass to `fit.py --release dr4 --dr4-cuts`. |
| `dr4_pass0.sh` | Pass-0 command (recipe A + `--release dr4 --exclude-nss`). |
| `scan_qsocand_crf.py` | CRF4 id list from `QsoCandidates.gaia_crf_source` (identical to `gaia_crf4.in_crf4`, 2,827,696 ids). |
| `build_crf4q_dr4_local.py` | CRF4 quasar table: ids x all_source_astrometry x all_source_photometry + DR3 link. |
| `build_crf3track_dr4_local.py` | DR3 CRF3 quasars followed into DR4 through `Dr3Neighbourhood`. |
| `build_crf4_dr4_local.py` | Older builder that assumes a region-partitioned `gaia_crf4` (it is flat files: not usable as is; kept for its column lists and `read_region`). |
| `qso_dr3_dr4_maps.py` | DR3-vs-DR4 quasar sky maps by G (needs `qso_bins.py` from the systematics work, not in this repo). |
| `qso_local_field.py` | Quasar angular covariance and GP zooms around the targets (needs `gp_sys.py`, `qso_bins.py`). |
| `dr4_threshold_match.py`, `dr4_cstar_calibrate.py` | Quality-cut diagnostics and the DR4 C* recalibration. |
| `dr4_cone.py`, `build_local3.py`, `make_mock_dr4.py`, `DAY0_DR4_RUNBOOK.sh` | Cone tools, the synthetic test mirror builder, the day-0 runbook (written before the release; partly superseded). |

DR4 tables the pop fit reads: `All-source/AllSourceAstrometry`, `AllSourcePhotometry`, `AllSourceFlags`,
`Astrophysical_parameters/ApClass`, `GaiaSource` (provenance column only), `Extra-galactic/QsoCandidates`.
For the quasar comparisons also `Cross_match/Dr3Neighbourhood`.
