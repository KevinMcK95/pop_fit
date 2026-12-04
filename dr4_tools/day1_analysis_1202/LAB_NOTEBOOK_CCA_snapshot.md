# LAB NOTEBOOK — CCA BinderHub session (pop fit + systematics, DR4 eve)

Instance: CCA BinderHub, 1 CPU, 1.5 TB visible RAM (64 GB budget per handoff). Persistent root `~/home/`.
Code: `~/home/pop_fit_work/popfit` = tag `dr3-v14p-portable` (`db8145a`), clean tree, `main` untouched.

---

## 2026-12-01 evening — install, local DR3 data path, Segue 1 verification

### Install
- `cca_handoff_1201.tar` sha256 OK (b997008c…); `SHA256SUMS_UPLOAD` 4/4 OK.
- Unpacked into `~/home/pop_fit_work/`: `popfit/` (repo), `popfit_data_dr3/`, `dr4_prep/`, `DR4_PLAN.md`.
- Env `~/home/envs/popfit` from `environment.yml`: every pin solved as given (no relaxation). Versions checked:
  python 3.14.5, pymc 5.28.5, pytensor 2.38.3, nutpie 0.16.10, jax 0.9.2, arviz 0.23.4, numpy 2.4.6, pandas 3.0.3.
- README checks: config paths inside `$POPFIT_DATA` OK; `member_tail.py` n16 max 6.32e-3 (expected ≤ 6.3e-3) OK; `fit.py --help` OK.
- ADDED to the env (user asked for DuckDB local queries): `duckdb==2.0.1` via `pip --no-deps`. pip-freeze diff = that line
  only (`logs/env_freeze_{before,after}_duckdb.txt`). No pinned package changed.
- `/usr/bin/time` absent in the image: `local_dr3/timed.py` reports wall / user / sys / peak child RSS instead.

### Local Gaia DR3 (no TAP)
- DR3 mirror: `/mnt/ceph/users/gaia/dr3` bind-mounted at `~/gaia/dr3`; VOParquet `GaiaSource` 3,386 files (752 GB),
  sorted by source_id, HEALPix-8 ranges in file names. All 41 columns the pop-fit queries use are present.
- `local_dr3/local_gaia_dr3.py`: wraps the UNMODIFIED `fit.py`; replaces `data._run_gaia_tap` in-process with DuckDB SQL
  over `read_parquet` (pattern of `~/notebooks/duckdb-example/query.py`). Recognises only the two recipe-A queries (cone,
  QSO-candidate cone); anything else = hard error. HEALPix-8 file pruning with full-coverage check.
- Used as a prefetch (`--stop-after 3`) that writes the caches through fit.py's own code; fits then read the caches.

### Test: local cones vs the README reference (Segue 1)
- Row counts EXACT: main 2,073; QSO 8,117.
- Uncompressed sha256 DIFFERED from the README values.
- With user approval (one-off), fetched the same cones via the unmodified fit.py from Heidelberg (sync):
  sha256 == README reference for both (6452626…, 04d2afa…).
- Local vs Heidelberg: same source_id set, every value of every column identical (`DataFrame.equals` after sort);
  **Heidelberg rows sorted by int source_id are byte-identical to the local cone** for both files. Only row order differs.
- DuckDB executor output byte-identical to the first (pyarrow) implementation.

### Test: Segue 1 recipe A fits (production sampler settings, seed 42, 1 core)
Reference = README_INSTALL §3 run 2. Tolerance: |shift| ≤ 0.5 σ68, widths ±10 %, member counts ±2.

| run | input | wall / peak RSS | µα* | µδ | ϖ | k | N_dwarf | P≥.95 / P≥.5 / ΣP | verdict |
|---|---|---|---|---|---|---|---|---|---|
| `runs/verify_segue_1` | local cones (source_id order) | 19.5 min* / 2.34 GB | −0.03σ | −0.01σ | +0.03σ | **−0.91σ** | +0.21σ | 7 / **17** / 16.13 | FAIL (k, P≥.5) |
| `runs/verify_segue_1_refcache` | Heidelberg cones = README reference bytes | 17.9 min / 2.32 GB | −0.04σ | −0.01σ | −0.01σ | −0.11σ | +0.33σ | **9** / **17** / 16.58 | params PASS; counts FAIL |
| README run 2 (build server) | reference bytes | 16.2 min / 2.24 GB | | | | 1.0326 | 14.91 | 5 / 14 / 15.24 | |

\* shared the core with prefetch jobs for ~1 min. Widths within 5 % everywhere; run_metadata gate statuses as expected
(`inert_small_annulus`, `inert_lt5:4`); 1,782 stars in fit in every run.

Notes:
- Same input bytes on a different CPU → not bit-identical (README anticipated this); every posterior parameter within
  tolerance, but member counts exceed ±2. Per-star P_dwarf between the two local runs: max |ΔP| 0.16, 2 stars > 0.05;
  count differences are threshold straddlers (e.g. 0.945 vs 0.955). The ±2 count tolerance looks too tight for
  cross-machine comparison; report, not changed.
- k differs by ~0.8 σ68 between the two row orders. Determinism rerun (same local cones) running → decides whether
  this is order sensitivity of the frozen code or run-to-run nondeterminism on this machine.

### DR3 test-target cones (diagnostics only, not fit inputs)
- `local_dr3/gaia_cone.py` (DuckDB, 79 columns, all solution types): `cones_dr3/sculptor.parquet` 29,162 rows (r 1.489°;
  2p 5,957 / 5p 14,843 / 6p 8,362), `cones_dr3/ngc_0300.parquet` 6,801 rows (r 0.667°; 1,880 / 2,069 / 2,852). ~10 s each.
- Frozen DR3 members present: Sculptor 6,938 / 6,938; NGC 300 986 / 986.

### DR3 quality-cut rejection fractions (HANDOFF §4.4 baseline)
- `dr4_prep_cca/quality_cuts/rejection_fractions.py` → `dr3/rejection_fractions_dr3.{csv,md}`, `run_meta_dr3.json`.
  Frozen thresholds/C* imported from the repo (not copied). Domain 5p/6p; G bins le16 … 20.5-21, gt21; per 5p/6p/all.
- C from fluxes (I_BP+I_RP)/I_G vs catalogue `phot_bp_rp_excess_factor`: max rel. diff 5.9e-8 → the DR4 flux route
  reproduces DR3 C exactly.
- Frozen member lists reject 0 on every astrometric cut BY CONSTRUCTION (selected after cuts) → member samples cannot
  define a target fraction; the cone (5p/6p) is the matching sample, members are a keep-rate check. FOR THE USER.
- C* flag (colour-masked, not removed, under --cstar-as-missing-colour): NGC 300 members 23.8 %, Sculptor members 2.3 %;
  NGC 300 cone G>20: 23–34 %.
- Cone totals (5p/6p): Sculptor RUWE 3.2 %, AEN_sig 11.9 %, ipd_multi 1.3 %, P_gal 0.9 %, any-astro 12.1 %;
  NGC 300 6.2 / 19.7 / 2.1 / 3.0 / 20.2 %.

### Test: run-to-run determinism on this machine (Segue 1, local cones, same command)
- `runs/verify_segue_1_rerun` vs `runs/verify_segue_1` (`local_dr3/compare_runs.py --exact`): posterior, warmup_posterior,
  sample_stats VALUES identical (only the `created_at` attr differs); posterior summary columns identical; membership.csv
  identical. Wall 19.0 min, 2.30 GB.
- **Conclusion: this machine is deterministic; the k difference between the two input orders (1.0231 source_id order vs
  1.0315 TAP order, ~0.8 σ68) is a deterministic ROW-ORDER sensitivity of the frozen code.** Same stars, same values.
  Mean PM / parallax / N_dwarf move ≤ 0.1 σ68 between orders. Where in the pipeline order enters is NOT yet localised.
  FOR THE USER: DR4 cones from Parquet will be in source_id order; options include a canonical sort (documented), or
  quantifying the order scatter (a few shuffled orders) as a systematic. No code changed.
- Consequence for the dr4 branch: the DR3 regression test can be bit-exact on THIS machine, against a baseline run here
  with the same cache bytes (e.g. `runs/verify_segue_1` / `_refcache`).

### DR4 layout helper (prep; not run on DR4)
- `local_dr3/dr4_layout.py`: cone → `region=<cell>` partitions (prefix rule from the mirror's layout demo) → file list;
  hard errors on missing coverage. Self-test vs brute force on a synthetic adaptive tree (894 regions, depth 2-8;
  cones incl. pole and RA wrap): PASS (selection ⊇ needed in all 6 cones).

### Overnight
- CRF3 rebuild started (`systematics_work/crf3_local/`, 57 columns incl. quality-cut inputs), then `qso_bins.py --release dr3`.

### CRF3 rebuild from local Parquet + qso_bins DR3 (overnight, done 23:18)
- `systematics_work/crf3_local/build_crf3_dr3_local.py`: 3,386 files, 56.1 min (1.0 s/file), peak 1.15 GB.
  `crf3_dr3_local.parquet`: 1,614,173 rows x 57 cols; id set == `gaiadr3_agn_cross_id_source_ids.npy` exactly.
- `qso_bins.py --release dr3 --families sky,g,colour,vis,absb,absbeta` on it -> `systematics_work/qso_bins_dr3_local/`
  (122 s, 1.71 GB). Unmodified script.
- vs the bootes baseline `dr4_prep/baselines/qso/dr3_vis/tables` (built from CSV chunks): same shapes, same non-numeric
  columns, same NaN pattern in all 8 tables. Numeric differences at CSV text-rounding level only: max |d| 2e-5 mas
  (sky nside16 k_mad), means differ by <= 1e-6 mas; gbins <= 6e-7. Colour bins: 2 sources swap adjacent bins (n +-1)
  = CSV-rounded nu_eff/pseudocolour at a bin edge. => local route reproduces the DR3 quasar baseline.
- Quasar rejection fractions (frozen cuts, CRF3 set, no pre-cut): `dr4_prep_cca/quality_cuts/dr3_qso/`.
  C from fluxes vs catalogue: max rel diff 5.9e-8. Totals 5p: RUWE 0.1 %, AEN_sig 6.0 %, P_gal 0.02 %, C* 8.9 %,
  any-astro 6.0 %; 6p: 4.0 / 21.8 / 11.3 / 44.9 / 23.7 %. Strong G dependence (5p AEN_sig 3.8 % at 18-19 -> 11 % at
  20.5-21). Note: the frozen P_gal > 0.5 cut removes 11 % of 6p CRF3 quasars (17-23 % at G 17-19) -- FOR THE USER
  (it is a star-fit cut; relevant if the same cuts are applied to the quasar probes).

## 2026-12-01 ~21:00 ET — user decisions
- Row order: the other session showed order acts like a seed change (MW XD component-count flip on a row-position 20 %
  split, data.py:2044). USER AGREED: (a) canonical source_id sort for DR4 pass 0 and DR3 reruns; (b) 5 seeds (42-46)
  wherever k / k_1 / N_dwarf feed a DR3-vs-DR4 comparison; (c) code fix later, only with approval.
- P_gal > 0.5 NOT applied to quasars. Rejection-fraction matching sample = whole cone.
- Leo I (leo_1) added as an early target next to Sculptor and NGC 300.
- Build the DR4 tooling now from the online draft data model (DR4_SCHEMA_AUDIT_DRAFT.md); QSO DR3-vs-DR4 sky maps by G
  and small-scale GP zooms around the 3 targets are day-1 priorities in parallel with the target tests.

## 2026-12-01 21:00-22:00 ET — DR4 tooling built from the online draft data model (no DR4 data yet)

Data model: ESA DR4 page still links the 2026-06-26 draft zip (same draft as dr4_prep/datamodel_draft audit);
table / column names below are from that audit. Mirror layout from ~/gaia/scripts (README, dr4_parquet_layout_demo,
subsets/make_subset.py: "Every DR4 table is split into the same 1788 region= cells"; dirs <Category>/<CamelName>).

### Library: popfit/dr4_local/gaia_dr4_local.py (+ dr4_layout.py) [in repo, dr4 branch; local_dr4/ symlinks to them]
- table_dir(name): resolves archive names (gaia_source, all_source_astrometry, ..., gaia_crf4) to <...>/<CamelName>/data
  one or two levels below GAIA_DR4_ROOT (dir listings only); 0 or >1 matches = hard error.
- require_columns: every column checked against the live file schema before use; all missing names in one error.
- region_of_ids: source_id >> 35 -> the unique region partition (adaptive tree); holes / overlaps = hard error.
- cone_table, fetch_ids, cone_joined (all_source_astrometry cone + LEFT JOINs to all_source_photometry,
  all_source_flags, ap_class, gaia_source provenance over the same region files; logs astrometric_params counts,
  join gaps, gaia_source astrometry_origin counts). ORDER BY source_id.

### Mock DR4 mirror (TEST ONLY): local_dr4/make_mock_dr4.py -> ~/home/scratch_mock/dr4_mock
- 1.65 M rows = CRF3 quasars + Sculptor / NGC 300 / Leo I DR3 cones, DR4 names, id = DR3 id + 2, 5p/6p -> 95, 2p -> 3,
  tentative_parallax_bias = -0.017 const, 1 % fake SEAPipe provenance, 2 % fake rejected CRF4 candidates;
  258 adaptive regions (level 2-5), 7 tables in <Category>/<Table>/data/region=*/sector_001/.
- cone_joined on the mock: Sculptor 29,162 / NGC 300 6,801 / Leo I 5,012 rows = the DR3 cones exactly (id sets and
  pmra, pmdec, parallax, G, P_gal values); no join gaps; provenance counted. Hard errors verified (missing id,
  missing column).

### Quasars
- systematics_work/crf4_local/build_crf4_dr4_local.py: gaia_crf4 (all rows + in_crf4, source_category, in_crf3,
  source_id_dr3) x all_source_astrometry x all_source_photometry x ap_class; resumable per region; --combine checks
  id set == gaia_crf4 exactly. Mock: 1,614,973 rows (in_crf4 1,614,173) in 1.8 min.
- systematics_work/qso_maps/qso_dr3_dr4_maps.py: same G bins as B3; SA dipole off PM (same kappa both), parallax minus
  L21 (DR3) / tentative_parallax_bias (DR4); sample 'common' (same quasars via source_id_dr3, binned by DR3 G) or 'own';
  per-pixel weighted means nside 4/8/16/32; excess rms (pixel scatter beyond noise), chi2; DR3 | DR4 | DR4-DR3 maps
  per G bin; DR3-class split. NO P_gal / quality cut (user). Mock: PM difference maps exactly 0 (all bins), parallax
  difference = L21 - constant (ecliptic pattern) as expected. 13 min on the shared core.
- systematics_work/qso_local_field/qso_local_field.py: per target (Sculptor, NGC 300, Leo I) and release: V(theta)
  pair covariance (patch 10 deg, jackknife 16 sectors x 2 rings; all-sky theta <= 2 deg on 25 %), VB21-shape
  amplitudes (A, B) fitted per release, quasar-conditioned GP zoom (+-3 deg; vb21 and fitted kernels) with the
  centre value s +- sd. Mock test running.

### Leo I (leo_1) added
- DR3 cone `cones_dr3/leo_1.parquet` 5,012 rows (r 0.5 deg auto; 2p 1,402 / 5p 1,344 / 6p 2,266).
- DR3 recipe-A baseline runs/dr3_leo_1 (seed 42, source_id-ordered local cones): done, 32 min (shared core).
  Seeds 43-46 queued (runs/dr3_leo_1_s4x) per the 5-seed policy.

## 2026-12-01 ~23:00 ET — dr4 branch: --release switch committed (DR3 regression PASS)
- `dr4_tools/regress_dr3.py --baseline runs/verify_segue_1 --workdir runs/regress_dr4_switch`: trace posterior /
  warmup_posterior / sample_stats, posterior summary, membership.csv all **bit-identical** to the tag run
  (wall 5449 s, 1 CPU). The DR3 path is unchanged by the switch.
- Committed on `dr4` (not main): release.py, data.py / fit.py guarded dr4 paths, dr4_local/ (local mirror library),
  dr4_tools/build_crf4_ids.py, dr4_tools/dr4_schema_check.py. Only tested on the synthetic mock mirror
  (~/home/scratch_mock, MOCK_NOT_DR4.txt); no real DR4 yet. DR4 cuts come only from a user-approved --dr4-cuts JSON.

## 2026-12-01 ~23:30 ET — mock DR4 Leo I full fit (pipeline test only; mock = DR3 values relabelled)
- `~/home/scratch_mock/run_dr4_leo_1`, `--release dr4`, TEST cuts JSON (DR3 numbers), seed 42; exit 0, wall 8222 s (shared CPU).
- Path checks: dr4 banner and dr4 quality line printed; bias −17 µas subtracted (stars + QSOs); 6p conditioning OFF;
  `delta_pm_6p` absent from the sampled variables (all rows 6p → pm6p_use = 0); 3,320 stars in the fit.
- Result: µ = (−0.041 [−0.056, −0.026], −0.132 [−0.144, −0.121]), ϖ 0.00387; k 1.0877, k_1 0.0108; N_dwarf 1411;
  P≥0.95 1384, P≥0.5 1417. DR3 seed 42: µ = (−0.019, −0.125), k 1.0862, k_1 0.0090, N_dwarf 1367.
  The differences come from the mock's changed inputs (2p dropped, 6p unconditioned, cut set changed), not from DR4.
  This run is not a science comparison.

## 2026-12-01 ~23:50 ET — qso_local_field.py: amplitude-fit bug fixed, GP 3x faster
- Bug: `C.where == ...` compared the pandas *method* DataFrame.where, so it was always False → empty input to the
  kernel-amplitude NNLS (A, B ≈ 1e-310), the fitted-kernel GP zoom used a zero kernel, and cov_theta.png was empty.
  V(θ) tables and the VB21-kernel GP outputs were unaffected. Fixed to `C['where']`; fit_amp now hard-errors with < 3 usable bins.
  Backup of the old version: qso_local_field.py.bak_wherebug; old outputs moved to mock_test_wherebug/.
- Refit on the saved mock V(θ): PM A ≈ 250–315 ± 120–135 (Sculptor, NGC 300; VB21 400), B ≈ 0 ± 20–30 (VB21 300; a
  12° term is weakly constrained by 10° patches about the all-sky mean); parallax A ≈ 35–49 ± 40 (VB21 50).
- GP zoom: np.linalg.solve on the Cholesky factor → scipy solve_triangular: 128 s → 40 s per kernel, max |Δ| 5e-13.
- Mock test rerun with both fixes.

## 2026-12-02 ~00:10 ET — Leo I DR3 recipe A, seeds 42–46 (row-order/seed policy baseline)
| seed | µα* | µδ | k | k_1 | N_dwarf | P≥0.95 | P≥0.5 |
|---|---|---|---|---|---|---|---|
| 42 | −0.0194 | −0.1249 | 1.0862 | 0.0090 | 1366 | 1341 | 1373 |
| 43 | −0.0191 | −0.1239 | 1.0861 | 0.0092 | 1369 | 1341 | 1373 |
| 44 | −0.0191 | −0.1248 | 1.0864 | 0.0089 | 1368 | 1341 | 1373 |
| 45 | −0.0199 | −0.1240 | 1.0860 | 0.0093 | 1370 | 1341 | 1373 |
| 46 | −0.0191 | −0.1238 | 1.0863 | 0.0088 | 1367 | 1341 | 1373 |
Seed spread: k ±0.0002, k_1 0.0088–0.0093, N_dwarf 1366–1370, µ ≤ 0.001 mas/yr (posterior σ ≈ 0.02). Member counts identical.
Runs: runs/dr3_leo_1, runs/dr3_leo_1_s43..46.

## 2026-12-02 ~00:35 ET — qso_local_field mock rerun (after the fixes above)
- Mock rerun done, 1953 s (was 8253 s). Amplitudes match the refit above. Fitted-kernel GP centre values (G = 20) at the targets,
  dr3: Sculptor PM (14, −11) ± 16 µas/yr, ϖ 1 ± 10 µas; NGC 300 (10, 5) ± 15, ϖ 2 ± 11; Leo I (−6, 19) ± 9–13, ϖ −11 ± 5.
  The GP posterior sd is close to the prior sd (G ~ 20 quasars barely constrain the field at a point).
  DR3 V(θ) for PM at 0.2–2° sits well below the VB21 curve all-sky and at Sculptor/NGC 300; Leo I is consistent with VB21.
  GP zoom suptitle wrapped (it was clipped). Outputs: systematics_work/qso_local_field/mock_test/.

## 2026-12-02 06:15–06:45 ET — DR4 day 0: mirror mounted; permissions block several tables
- ~/gaia/dr4 mounted after the server restart (06:15). Runbook step 1 (schema): AllSourceAstrometry / Photometry /
  Flags, QsoCandidates, Dr3Neighbourhood readable, 1788 regions each, no missing columns vs our maps.
  UNREADABLE for uid jovyan (not in group 1956; lftp left dirs drwxr-xr-- or worse): GaiaSource/data, ApClass,
  GaiaCrf4, FrameRotatorSource, all of Astrophysical_parameters, Auxiliary, Bright_stars, ... Needs `chmod -R o+rX`
  by the mirror maintainers (Flatiron Gaia group). Not worked around.
- Stopgap for the same-quasar DR3-vs-DR4 maps: new crf4_local/build_crf3track_dr4_local.py = DR3 CRF3 ids →
  Dr3Neighbourhood (probable_match, 1:1 both ways, drops counted) → AllSourceAstrometry (hard error if missing) +
  AllSourcePhotometry. NO in_crf4 column (it is not the DR4 calibrator set). `--lite` (22 astrometry + 2 photometry cols):
  1.6 s/region on 1 CPU ≈ 48 min all-sky; full-column parts (24 regions) kept in parts_crf3track/.
  qso_dr3_dr4_maps.py: new `--dr4-set crf3track` (explicit; refuses a table with in_crf4, and the default refuses one
  without). Backup qso_dr3_dr4_maps.py.bak_day0. First 3 regions: 98–100 % of CRF3 ids have a probable 1:1 match.
- Queued: at 300 random regions, partial combine + maps → qso_maps/day1_crf3track_dr4_local_lite_partial300of1788/.

## 2026-12-02 ~06:50 ET — DR4 papers summary read (~/home/DR4_ASTROMETRY_PAPERS.md); row selection fixed
- ASA region 0311 crosstab: astrometric_params = 95 occurs only with astro_pipeline = 3, but 7,147 / 978,936 such rows
  have quality_flag = 8 (duplicate loser). "params = 95" alone therefore double-counts. Adopted the CRF4 / Lindegren+26
  selection astro_pipeline = 3 & params = 95 & quality_flag = 0 (no-double-counting rule; D5 "main AGIS"):
  * popfit data.py: new _dr4_main_mask (DR4-only path; logs astro_pipeline counts and dropped 6p quality_flag classes),
    used by _load_gaia_dr4_local and _query_qso_dr4. Uncommitted; needs a mock rerun (mock lacks qf/pipeline variety).
  * qso_dr3_dr4_maps.py, dr4_threshold_match.py: same mask; hard error if the columns are missing.
  * build_crf4_dr4_local.py: quality_flag added to ASA_COLS.
  * crf3track lite build restarted as `_lite2` with astro_pipeline, quality_flag, unreliable_astrometry, blended,
    sea_env_flag, raw_g_mean_mag, duplicated_source (old `_lite` parts, 897 regions, kept but superseded).
    The 06:35 partial maps (day1_..._lite_partial309of1788) did NOT apply quality_flag = 0: superseded.
- All id % 128 == 0 in ASA region 0311 for every astro_pipeline value.
- Paper-driven proposals awaiting the user are listed at the top of DR4_ASTROMETRY_PAPERS.md (not adopted).

## 2026-12-02 ~07:10 ET — user decisions on the paper proposals; implemented on the dr4 branch
User: (1) no 5p/6p split in DR4; (2) DR4 secular aberration for dr4; (3) Eq. 44 baseline, no unreliable_astrometry cut;
(4) QSO gof_al < 3 in both releases; (5) NSS stars out of pass 0, counts logged; (6) pursue the residual-parallax nuisance,
k(G) knots 13/16, N_vpu and k-vs-RUWE tests (each with a synthetic test, same in DR3).
- utils.py: secular_aberration_pm uses GLIDE_DR4_EQ = (-0.13, -4.94, -3.11) µas/yr under --release dr4 (new
  glide_pm_vector; equals the apex formula to 2e-18 for the DR3 vector; |g| 5.84 toward (268.49, -32.18); max
  difference from the DR3 term 0.86 µas/yr). DR3 path unchanged. qso_dr3_dr4_maps.py: each release's own glide.
- data.py (DR4-only functions): _dr4_main_mask; Eq. 44 acceptance in _apply_quality_cuts_dr4; unreliable_astrometry
  logged by G; --exclude-nss (fit.py; DR3 = hard error until the DR3 cache carries non_single_star); QSO candidates
  astrometric_gof_al < cuts['qso_gof_al_max']; empty cone = hard error.
- Mock: make_mock_dr4.py had astro_pipeline = 1 (draft guess; real = 3) and sigma5d NaN: fixed, + 1 % fake
  quality_flag 8 rows -> ~/home/scratch_mock/dr4_mock_v3. Smoke test (Leo I, stop-after 3, --exclude-nss): pass;
  3,610 6p -> 3,570 kept (40 fake duplicate losers), Eq. 44 removed 2.
- PENDING for "same in DR3": gof_al < 3 on DR3 QSOs and NSS exclusion in DR3 need the DR3 caches to carry
  astrometric_gof_al / non_single_star, as opt-in flags (frozen DR3 run stays bit-identical), then new DR3 baselines.
- Item (1): nothing to change in code: DR4 rows are all 6p, delta_pm_6p inert, conditioning off.

## 2026-12-02 ~07:35 ET — real DR4 target cones; Heidelberg spot check; first threshold matching
- Local cones (ASA + ASP + flags; ap_class / GaiaSource still unreadable): cones_dr4/<t>_local3.parquet.
  rows / main 6p qf0 / 6p duplicate losers (qf 8): Sculptor 94,596 / 27,321 / 102; NGC 300 24,635 / 6,319 / 34;
  Leo I 14,033 / 4,955 / 11.
- Heidelberg ARI TAP (user suggestion): gaiadr4.gaia_source cones -> cones_dr4/heidelberg/<t>.csv (29,622 / 7,063 /
  5,516 rows). ARI has no ap_class / gaia_crf4; gaia_source carries classprob_dsc_combmod_* and astrometry_origin.
  Spot check vs the local mirror, AGIS-origin rows: ra, dec, parallax, pmra, pmdec, tentative_parallax_bias identical
  to <= 3e-14 (26,638 / 6,117 / 4,856 rows); errors to 5e-7 (float32 in csv). phot_g differs for 561 (Scl) / 11 (Leo)
  rows (> 0.01 mag for 356 / 9): gaia_source G != all_source_photometry G for those (not investigated).
  gaia_source replaced the AGIS astrometry of our main rows with SEAPipe (357 / 116 / 54) or NSS (312 / 82 / 42)
  solutions -> confirms reading ASA.
- non_single_star bits (Sculptor crosstab vs astrometry_origin): bit 1 = astrometric orbit / acceleration; bit 8 =
  new, AGIS astrometry kept (inferred: resolved-pair / nss_multiplicity list). --exclude-nss now drops bits 1|2|4
  only; bit 8 is logged (neighbour indicator; "test before adopting").
- cones_dr4/<t>.parquet = local3 + Heidelberg P_gal + gaia_source origin (provenance json beside each; to be replaced
  by local ap_class when readable).
- dr4_threshold_match.py now applies Eq. 44 first (removes 6.9 % Scl, 10.1 % NGC 300, 10.8 % Leo I of main rows, almost
  all at G > 20; after it the per-G-bin counts match DR3 to within ~1 % up to G 20, e.g. Scl 18-19: 3322 vs 3322).
  Global quantile-matched DR4 thresholds (Scl / NGC 300 / Leo I): RUWE 1.70 / 1.52 / 1.53 (DR3 1.4);
  gof_al replacing AEN_sig <= 2: 1.81 / 1.79 / 1.85; ipd_frac_multi_peak 32 / 20 / 17 (DR3 5); P_gal 0.995 / 0.84 /
  0.44 (DR3 0.5); C* sigma scale x1.2-1.5 with a draft DR4 trend. NOT APPROVED: dr4_prep_cca/quality_cuts/dr4_day1/.

## 2026-12-02 ~07:50 ET — review after the user's steer (no RUWE cuts; DR4-specific selection allowed)
- ~/home/DR4_ASTROMETRY_PAPERS_handoff_1202.md is byte-identical to DR4_ASTROMETRY_PAPERS.md (md5 97118d41...).
- On the three DR4 cones (main 6p qf0 + Eq. 44): EVERY ruwe > 1.4 star also has astrometric_gof_al > 3 (0 exceptions
  in 25,427 / 5,679 / 4,419 rows). gof_al < 3 therefore contains the old RUWE cut.
  Rejected by gof_al > 3: Scl 7.8 %, NGC 300 13.7 %, Leo I 6.9 % (DR3 AEN_sig > 2: 11.8 / 19.7 / 10.9 %).
  ipd_frac_multi_peak > 10: 2.2 / 2.8 / 2.2 % (> 5: 2.5 / 3.6 / 2.7 %). P_gal > 0.5: 1.35 / 3.8 / 0.5 %.
  NSS bits 1|2|4: 1.4 / 1.6 / 1.0 % (9-12 % at G < 17, 0 at G > 19). unreliable_astrometry: 10-19 % (96 % at G > 21).
  Union of the proposed cuts: 9.1 / 16.1 / 8.7 %.
- Code: "ruwe_max": null / "qso_ruwe_max": null in --dr4-cuts = no RUWE cut (explicit, not a default); blended and
  sea_env_flag fetched in the cone and logged. Proposal file (NOT APPROVED):
  dr4_prep_cca/quality_cuts/dr4_day1/PROPOSED_dr4_cuts_dr4specific_1202.json. C* trend still to calibrate.
- The quantile-matched thresholds of 07:35 are superseded as a selection rule (kept as a diagnostic).

## 2026-12-02 ~08:05 ET — cuts approved; CRF4 calibrator list found locally
- User approved the DR4-specific selection table ("let's use the values in your last table"):
  dr4_prep_cca/quality_cuts/dr4_day1/APPROVED_dr4_cuts_1202_noCstar.json (C* keys still to add after recalibration).
  Null-RUWE mock smoke test (dr4_mock_v4, Leo I, stop-after 3): pass. popfit commit 44499a5.
- CRF4 without gaia_crf4: local Extra-galactic/QsoCandidates has gaia_crf_source. All-sky scan (3 min):
  5,370,820 candidates, gaia_crf_source true 2,827,696 = the published Gaia-CRF4 size exactly.
  -> systematics_work/crf4_local/dr4/qso_candidates_flags.parquet (+ DSC / variability / host-galaxy purity columns);
  -> popfit_data_dr3/gaiadr4_crf4_in_crf4_source_ids.npy (+ .source.txt) for the pop fit's high-purity QSO flag.
  Heidelberg has no gaia_crf4 either (58 gaiadr4 tables), so nothing was downloaded.
- build_crf4q_dr4_local.py started (CRF4 ids x ASA lite2 x ASP + source_id_dr3 from dr3_neighbourhood; random
  region order; parts_crf4q/). First regions: ~1.5-2 % of CRF4 quasars have no probable DR3 match (new in DR4).

## 2026-12-02 ~08:45 ET — all-sky DR3-vs-DR4 quasar maps (DR3 CRF3 list followed into DR4)
- crf4_local/dr4/crf3track_dr4_local_lite2.parquet: 1,601,010 of 1,614,173 CRF3 quasars have a probable 1:1 DR4 match
  (13,163 without); all astro_pipeline 3, quality_flag 0; 69 are 2p in DR4. gof_al < 3 removes 68,039 (DR4) and 95,642
  (DR3). Common sample 1,492,266. Maps: qso_maps/day1_crf3track_allsky/ (each release's own glide and parallax recipe).
- Excess rms DR3 -> DR4, all G: nside 8 (~7°) pmra 14.6 -> 2.5, pmdec 11.0 -> 4.3 µas/yr, parallax 14.5 -> 4.8 µas;
  nside 32 (~1.8°) 19.5 -> 7.7, 17.4 -> 6.7, 13.8 -> 10.1. Median errors: PM 518 -> 177, 479 -> 159 µas/yr; parallax 500 -> 331 µas.
  G 20.5-21: no large-scale gain (nside 8: 50 -> 60, 66 -> 67 µas/yr) and DR4 mean offsets -7.8 / -12.7 µas/yr.
- Bugs fixed today in my code: (a) build_crf4q combine and qso_dr3_dr4_maps read source_id_dr3 through float64
  (19-digit ids corrupted when the column has nulls) -> exact nullable int64; (b) a wait loop whose pgrep matched itself.
- CRF4 partial (356 regions, true DR4 calibrator set): common 256,594; nside 32 all-G 21.5 -> 7.8, 15.4 -> 5.5 µas/yr.

## 2026-12-02 ~09:45 ET — CRF4 all-sky maps; permissions fixed; gaia_crf4 verified; C* recalibrated (proposed)
- crf4_local/dr4/crf4q_dr4_local.parquet: 2,827,696 CRF4 quasars (all astro_pipeline 3, 6p, quality_flag 0);
  2,748,405 with one probable DR3 match, 79,291 without. gof_al >= 3 removes 395,261 (14.0 %) -> 2,432,435 used.
- qso_maps/day1_crf4_allsky_common (1,487,998 quasars in CRF3 and CRF4, gof_al < 3 in both) and _own.
  Excess rms DR3 -> DR4, common, all G: nside 8 pmra 15.3 -> 2.2, pmdec 10.0 -> 3.8 µas/yr, parallax 15.1 -> 4.9 µas;
  nside 32: 19.0 -> 5.6, 17.1 -> 5.1, 13.8 -> 10.1. G 20.5-21 (nside 8): 28 -> 13, 37 -> 10.5 µas/yr, offsets within 1 µas/yr
  (the -8 / -13 µas/yr faint offsets of the crf3track maps came from CRF3 quasars that are not in CRF4).
  Own sample (2.43 M DR4 vs 1.52 M DR3), nside 32 all G: 19.9 -> 5.7, 17.5 -> 5.5 µas/yr, 13.9 -> 10.5 µas.
- Mirror permissions: GaiaSource, ApClass readable (schema check: no missing columns). GaiaCrf4 / FrameRotatorSource
  are NOT region-partitioned (flat files under data/): gaia_crf4 has 4,196,349 rows, in_crf4 2,827,696, id set
  IDENTICAL to the qso_candidates.gaia_crf_source list (popfit_data_dr3/gaiadr4_crf4_in_crf4_source_ids.npy verified).
  TODO: table_dir/regions support for flat tables in gaia_dr4_local.py; schema check reports them as errors.
- C* (dr4_cstar_calibrate.py; 1,857,170 clean main sources, 30 random regions, seed 1202): DR4 C = (I_BP+I_RP)/I_G is
  offset from the DR3 Riello trend by +0.07 to +0.2 (DR3 trend would flag 99 % of G < 17 stars). DR4 trend (Riello form,
  continuous): mid [1.23565, 0.01944, 0.06745, -0.008847], blue [1.22631, 0.03927, 0.06075], red [1.25455, 0.14299];
  sigma(G) = 0.003867 + 8.214e-26 G^18.564 (core 2-3x narrower than DR3 at G < 19, wider beyond).
  3-sigma flag in the cones: Scl 7.3 %, NGC 300 15.2 %, Leo I 8.7 % (DR3: 7.8 / 17.7 / 10.6 %); same behaviour at G < 13.
  Proposal: dr4_day1/PROPOSED_dr4_cuts_1202_withCstar.json; figure dr4_day1/cstar/cstar_dr4_calibration.png. Awaiting user.
- qso_local_field on the CRF4 table started (day1_crf4).

## 2026-12-02 ~10:00 ET — C* approved; DR4 pass 0 started (order: Leo I, NGC 300, Sculptor)
- User approved the C* recalibration -> dr4_prep_cca/quality_cuts/dr4_day1/APPROVED_dr4_cuts_1202.json (complete).
- Real-data dry run (runs/dr4_leo_1_dry, stop-after 3, popfit 44499a5): 14,033 cone rows -> 4,955 main 6p qf0 (11 6p
  duplicate losers dropped) -> 4,952 with G -> quality cuts remove 919 (Eq. 44 533; gof_al > 3 475; ipd_multi > 10
  120; P_gal > 0.5 28; NSS bits 1|2|4 46; C* 619 flagged, 193 kept with colour masked). Not cut: unreliable_astrometry
  1,357 (1,324 at G >= 20), blended 9, sea_env 2|3 91, NSS bit 8 67. tentative_parallax_bias median -58.2 µas.
  QSO candidates 6,482 (5°, G < 21); delta_pm_sys initval (+0.0037 ± 0.0027, -0.0014 ± 0.0022) mas/yr
  (DR3: (-0.0010, +0.0171)). Local ap_class P_gal > 0.5 count (28) equals the Heidelberg gaia_source value.
- runs/dr4_pass0.sh <target> <seed> (recipe A flags + --release dr4 --dr4-cuts APPROVED --exclude-nss).
  Leo I seed 42 running: runs/dr4_leo_1_s42. qso_local_field day1_crf4 also running (shared CPU).
- Known cosmetic: fit.py still prints the frozen "Field-star quality: RUWE < 1.4, AEN_sig <= 2" line under dr4.

## 2026-12-02 ~10:20 ET — code pushed to GitHub
- User: push to his pop_fit repository; nothing needs to be private. https://github.com/KevinMcK95/pop_fit (public).
  Its existing `main` (34 commits, last push 2026-05-28) has NO common ancestor with the local repo (rebuilt from the
  handoff tarball): left untouched. Pushed as new refs: branch `dr4` (241aee5) and tag `dr3-v14p-portable`.
  Pre-push check: 72 tracked files, no data files, no credentials, no personal addresses.
- dr4_tools/day0_cca_1202/: snapshot of the day-0 tools, APPROVED_dr4_cuts_1202.json, bp3m handoff, README.
- Also ~/home/popfit_dr4_branch_1202.bundle (git bundle of main + dr4).

## 2026-12-02 ~10:50 ET — DR4 pass 0, Leo I seed 42 (runs/dr4_leo_1_s42; 2655 s)
| | DR3 seed 42 | DR4 seed 42 |
|---|---|---|
| µα* | -0.0194 [-0.0404, +0.0022] | -0.0484 [-0.0541, -0.0429] |
| µδ | -0.1249 [-0.1428, -0.1066] | -0.1704 [-0.1751, -0.1656] |
| ϖ | 0.0039 | 0.0039 |
| k / k_1 | 1.0862 / 0.0090 | 1.0678 / 0.0403 [0.031, 0.050] |
| delta_pm_sys | (-0.0010, +0.0171) | (-0.0003 ± 0.0028, +0.0005 ± 0.0023) |
| N_dwarf; rows; P≥0.95; P≥0.5 | 1366; 3192; 1341; 1373 | 1906; 4033; 1889; 1911 |
- Same-star check (1,324 stars with P ≥ 0.95 in both fits, DR3 link via dr3_neighbourhood), weighted means:
  pmra DR4 -0.0452 ± 0.0050, DR3 -0.0425 ± 0.0132; pmdec DR4 -0.1693 ± 0.0041, DR3 -0.1145 ± 0.0094;
  wmean(DR4 - DR3) = (-0.004 ± 0.014, -0.055 ± 0.010) mas/yr. The µδ shift is in the catalogue, not the fit.
  DR4 µδ is stable with G (-0.165, -0.173, -0.175, -0.155 for G < 19, 19-20, 20-20.5, > 20.5); DR3 is not
  (-0.140, -0.111, -0.132, -0.030). After each release's QSO term the fits differ by -0.045 in µδ (DR3 σ 0.018).
- 539 DR4 members are not in the DR3 fit (median G 20.79).

## 2026-12-02 ~11:25 ET — DR4 pass 0, NGC 300 seed 42 (runs/dr4_ngc_0300_s42; 3832 s) + PM plane test
- µ = (+0.0155 [+0.0097, +0.0215], -0.0283 [-0.0337, -0.0230]) mas/yr; k 1.160, k_1 0.063; delta_pm_sys
  (-0.0021 ± 0.0027, +0.0042 ± 0.0023); N_dwarf 1310; 4,766 rows; P≥0.95 1287, P≥0.5 1316. No DR3 fit on this server.
  Cone 6,319 main 6p -> cuts remove 1,549 of 6,315 (Eq. 44 636; gof_al > 3 1,109; ipd_multi > 10 188; NSS 93).
  (Solar reflex at 2.09 Mpc is ~0.024 mas/yr, so a PM of this size is expected.)
- User question: is the DR3 "PM plane" across NGC 300 (~1200 km/s side to side in both components) still in DR4?
  dr4_day1_analysis/pm_plane.py: mu = mu0 + gx x + gy y, WLS with 4-sigma clipping about the model, errors scaled by
  sqrt(chi2_nu); same stars in DR3 via dr3_neighbourhood; CRF4 quasars r < 2° as control. Members P ≥ 0.95 (1,287;
  1,014 in DR3 too; most within ±0.18°). Gradients [µas/yr/deg]:
  DR3 pmra gx +399 ± 161, gy -49 ± 222 (S/N 2.5); pmdec gx -5 ± 195, gy -612 ± 271 (S/N 2.3)
  DR4 pmra gx -129 ± 84, gy +99 ± 116 (S/N 1.8); pmdec gx -103 ± 77, gy -57 ± 106 (S/N 1.4)
  DR4-DR3 pmra gradient 575 (S/N 3.3). chi2_nu 1.6-1.7 in DR4 (errors underestimated in the disc; k = 1.16 in the fit).
  Quasars: |gradient| ≤ 12 µas/yr/deg in both releases, no plane. Leo I null test: nothing above 2.3 sigma.
  Preliminary box selection (planes/prelim_box) gave the same picture. Figure planes/plane_ngc_0300.png.
- Sculptor seed 42 started (runs/dr4_sculptor_s42).

## 2026-12-02 ~12:00 ET — fig12b (NGC 300 gradient vs HI rotation) recreated for DR4
- dr4_day1_analysis/fig12b_ngc300_gradient.py (layout of the user's DR3 figure fig12b_ngc300_gradient_kms_vs_rotation.png;
  rotation model = popfit/rotation.py, Westmeier+2011 rings; d = 2089 kpc; kernel 3', arrows cells >= 30 stars).
  New files only: pop_fit_work/fig12b_ngc300_gradient_kms_vs_rotation_DR4.png and ..._DR3_same_stars_check.png.
- DR4, 1,287 members (P >= 0.95, pass 0 seed 42): dv_a/dx = -40 ± 20, dv_d/dy = -2 ± 27 km/s/kpc; shear+ = -19 ± 17
  (1.1 sigma). Side to side (central 95 % of members): -418 km/s in v_alpha, -15 km/s in v_delta.
- DR3 astrometry of the same stars (1,020): +112 ± 41, -166 ± 70; shear+ = +139 ± 40 (3.4 sigma); side to side +1154 /
  -1383 km/s. The user's DR3 figure: +94 ± 37, -153 ± 60, shear+ +123 ± 36 (3.4 sigma): reproduced.
- Rotation-model gradient at the member positions comes out ∓1.4 km/s/kpc here vs ±3.6 / ∓4.2 in the DR3 figure
  (different member set / fit range; not investigated).

## 2026-12-02 ~12:20 ET — NGC 300 DR4: are the edge structures / residual slope driven by a few stars?
dr4_day1_analysis/ngc300_outlier_check.py (1,287 members, all G > 18.2; per-star errors 400-2000 km/s).
- Weights: top 10 % of stars carry 50 %; effective N ≈ 300 (v_alpha) / 293 (v_delta). 8 equal-count bins: N_eff 32-52 each,
  heaviest star 5-12 % of a bin; weighted means and unweighted medians often differ in sign.
- v_alpha slope -40 ± 20 km/s/kpc: dropping the 5 / 10 / 20 / 50 most influential stars gives -38 / -38 / -40 / -47;
  3-sigma clip -33 ± 20, 2.5-sigma clip -30 ± 19 (chi2_nu 1.15), error floor 0.1 mas/yr -29 ± 25, unweighted pairwise median -18.
  Not an outlier artefact, but only 1.2-1.6 sigma under robust treatment. v_delta slope stays within ± 18 of zero in all variants.
- Tails: 5.5 % (v_alpha) and 6.0 % (v_delta) of members lie beyond 2.5 sigma of the mean (Gaussian 1.2 %); 7 and 9 beyond 4 sigma.
  E.g. 5001375032623483776 (G 19.03, P 1.000): +5.2 sigma in pmra, +3.2 in pmdec.
- Map blobs (3' radius): v_alpha NW (+297 ± 158, n 117, N_eff 32) -> +112 without its 3 heaviest stars, median -319: outlier-driven.
  v_delta SE (+589 ± 193, N_eff 9) -> +245 without 4 stars beyond 2.5 sigma: outlier-driven. v_delta W (+718 ± 215, N_eff 10),
  v_alpha SE (-458 ± 178, N_eff 18), v_delta E (-535 ± 264, N_eff 14): stable to those removals, but N_eff 10-18 and 2-3 sigma
  before the sqrt(chi2_nu) ≈ 1.27 error scaling.

## 2026-12-02 ~12:45 ET — NGC 300 DR4 robust figure
- dr4_day1_analysis/fig12b_ngc300_gradient_robust.py -> pop_fit_work/fig12b_ngc300_gradient_kms_vs_rotation_DR4_robust.png
  (top: weighted means after an iterated 2.5-sigma clip in either component; bottom: weighted local medians, all
  members, cells >= 60 stars within 3'; right: binned weighted mean all / clipped / weighted median with bootstrap errors).
- Clip removes 147 of 1,287 (11.4 %): 21 % at r < 2', 14 % at 2-4', 9 % at 4-9', 8 % beyond: outliers concentrate
  toward the crowded centre. chi2_nu of the clipped fits 1.12 / 1.17 (was 1.57 / 1.62).
- Clipped gradients: dv_a/dx = -36 ± 19, dv_d/dy = +7 ± 24 km/s/kpc; shear+ = -22 ± 15 (1.4 sigma). Unclipped (no clip at
  all): -36 ± 21, -9 ± 28. First attempt used unweighted medians: noise-dominated with errors of 400-2000 km/s per star,
  replaced by weighted medians.

## 2026-12-02 ~13:00 ET — NGC 300 DR4 bulk PM vs solar reflex
- Members P >= 0.95 (1,287), catalogue PMs, weighted means [µas/yr], errors x sqrt(chi2_nu):
  no clip (+10.3 ± 6.1, -22.4 ± 5.7); 2.5-sigma clip in either component (1,140): (-8.0 ± 5.5, -22.1 ± 5.2);
  weighted median (-1.3 ± 10.4, -23.8 ± 13.1). Per-component clip of µα*: 4σ +6.3, 3σ +6.2, 2.5σ -5.7, 2σ -13.9 (the mean
  drifts with the clip level; tails are symmetric in counts, 36 vs 35 beyond 2.5σ); µδ stays -20 to -27.
  Pass-0 fit: (+15.5 ± 5.9, -28.3 ± 5.4) (includes the QSO zero-point term (-2.1, +4.2)).
- Solar reflex at 2089 kpc (astropy Galactocentric defaults, v_sun (12.9, 245.6, 7.78) km/s): (+14.7, -19.5) µas/yr;
  ±10 km/s in v_sun,y -> ±0.6 / ±0.8; d 1.9-2.2 Mpc -> +16.2..+14.0, -21.4..-18.5. DR4 glide at NGC 300: (-4.8, -3.3).
  Expected for a galaxy at rest in the Galactocentric frame: (+9.9, -22.8). 9.90 km/s per µas/yr.
- Measured - glide - reflex: no clip (+0.4 ± 6.1, +0.3 ± 5.7) µas/yr = (+4 ± 60, +3 ± 57) km/s; 2.5σ clip (-17.9 ± 5.5,
  +0.7 ± 5.2) = (-177 ± 55, +7 ± 51) km/s; fit (+5.6 ± 5.9, -5.6 ± 5.4) = (+55 ± 58, -55 ± 53) km/s.

## 2026-12-02 13:57 ET — NGC 300 analysis scripts pushed to GitHub
Added dr4_tools/day1_analysis_1202/ to branch dr4: pm_plane.py, fig12b_ngc300_gradient.py,
fig12b_ngc300_gradient_robust.py, ngc300_outlier_check.py, QSO bundle README, and a snapshot of this notebook.
No change to fit code. Sculptor seed 42 still running (started 11:17 ET).

## 2026-12-02 14:29 ET — Leo I: member PM vs G and BP-RP
dr4_day1_analysis/member_mag_colour_trend.py -> magcol/magcol_leo_1.{csv,png}. 1,889 members P >= 0.95 (seed 42).
DR4 G-only slope: pmra +1.4 +- 8.0, pmdec -4.3 +- 6.4 uas/yr/mag. Joint G + colour: slope_C pmra -48 +- 19 (2.5 sigma),
pmdec +28 +- 15 (1.9 sigma) uas/yr/mag; G and colour are correlated on the RGB; colour bins not monotonic.
DR3 same 1,424 stars: all slopes < 2.2 sigma, errors ~3x larger. Not in the repo yet.

## 2026-12-02 18:01 ET — Sculptor pass 0 seed 42 done; seeds 43-46 started
Sculptor (runs/dr4_sculptor_s42, wall 24,234 s = 6.7 h, peak 5.07 GB): mu = (+0.1031 [+0.1008, +0.1053],
-0.1599 [-0.1621, -0.1578]) mas/yr; k 1.062; k_1 0.026; N_dwarf 7490; 7,380 at P > 0.95. DPAC DR4 value for
comparison only: (+0.1063, -0.1556).
Member PM vs G / colour (magcol/magcol_sculptor.*): mu_delta G-only slope +3.5 +- 0.7 uas/yr/mag (4.8 sigma);
brightest sixth (median G 18.4) -157.8 +- 1.1, the five fainter bins -145 to -151. DR3 same stars: +8.9 +- 1.7.
mu_alpha* G-only slope -0.5 +- 0.9. Colour slope (joint) pmra +14 +- 6, pmdec +3 +- 4: opposite sign to the Leo I
hint (-48 +- 19), so no consistent colour term. Cause of the mu_delta magnitude trend NOT established.
Seeds 43-46 chain started: Leo I, NGC 300, Sculptor.

## 2026-12-03 22:30 ET — pass 0 seeds 42-46 complete (all three targets); Sculptor mu_delta-vs-G checks
Five-seed means (uas/yr; seed-to-seed sd in brackets; posterior sd per run after the semicolon):
- Leo I: mu = (-48.5 [0.15], -170.5 [0.02]); 5.7, 4.7. k 1.068, k_1 0.040, N_dwarf 1906, P>=0.95 1889 (all seeds).
- NGC 300: mu = (+15.5 [0.12], -28.3 [0.11]); 6.0, 5.5. k 1.161 [0.001], k_1 0.060 [0.003], N_dwarf 1311, P>=0.95 1287-1289.
- Sculptor: mu = (+103.2 [0.08], -160.0 [0.09]); 2.4, 2.1. k 1.063 [0.003], k_1 0.024 [0.003], N_dwarf 7490, P>=0.95 7370-7380.
Wall: Leo I ~40 min, NGC 300 ~40-56 min, Sculptor 5.2-6.0 h per seed.
Sculptor mu_delta, faint (G >= 19) minus bright (G < 19) members (dr4_day1_analysis/sculptor_mudec_mag_checks.py):
P>=0.95 +8.8 +- 2.1; P>=0.99 +8.1 +- 2.1; P>=0.999 +6.7 +- 2.1; four radial bins +5.4, +14.1, +5.5, +9.5 (all positive);
RGB only (BP-RP > 0.9) +7.0 +- 2.4. Median radius bright / faint 0.165 / 0.157 deg.
CRF4 quasars within 5 deg (6,794, gof_al < 3): mu_delta +5.9 +- 2.0 (G < 19), +5.9 +- 2.5 (19-20), +4.5 +- 4.4 (20-20.5),
-6.5 +- 7.6 (> 20.5): no G trend; overall offset ~ +6 matches the fit's delta_pm_sys[1].
(The 'perspective removed' row of the script uses an unverified sign convention; effect < 0.1, ignore that row.)
DR3 regression of branch dr4 @ d6ed1b2 started (runs/regress_dr4_d6ed1b2).
