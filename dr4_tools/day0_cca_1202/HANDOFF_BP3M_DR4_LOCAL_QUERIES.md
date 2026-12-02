# Handoff to bp3m: querying Gaia DR4 from local files

Written 2026-12-02 (DR4 day 0) from the CCA / Flatiron session. Everything here was checked on real DR4 data
today unless marked **(not checked)**. It replaces TAP queries (ESA / Heidelberg) with reads of the local
Parquet copy.

## 1. What is being transferred, and what else bp3m needs

The Globus transfer is `All-source/AllSourceAstrometry` (ASA): 605 GB, 2,817 files, 1,788 region folders,
96 columns, about 2.79 billion rows.

ASA alone gives positions, parallaxes, PMs, errors, correlations, all astrometric quality columns,
`tentative_parallax_bias`, `nu_eff_used_in_astrometry`, `raw_g_mean_mag`, `l`, `b`, `ecl_lat`.

ASA does **not** contain these, and our code uses them. Ask for the extra transfers if bp3m needs the feature:

| Need | Table (path on the Flatiron mirror) | Size |
|---|---|---|
| G, BP, RP magnitudes and fluxes, `bp_rp`, `unreliable_g` | `All-source/AllSourcePhotometry` | 749 GB |
| `non_single_star`, `in_qso_candidates`, `in_galaxy_candidates` | `All-source/AllSourceFlags` | 44 GB |
| CRF4 quasar list (`gaia_crf_source`), quasar/galaxy class probabilities for candidates | `Extra-galactic/QsoCandidates` | 0.6 GB |
| DR3 source id of each DR4 source | `Cross_match/Dr3Neighbourhood` | 28 GB |
| Galaxy probability for stars (`classprob_dsc_combmod_galaxy`) | `Astrophysical_parameters/ApClass` | 104 GB |

Notes:
- `raw_g_mean_mag` in ASA was non-null for every row of the one region checked, so a rough G exists without
  the photometry table. It is not the calibrated `phot_g_mean_mag`.
- `QsoCandidates` is tiny and gives the DR4 calibrator quasars; transfer it with ASA.
- If `ApClass` is not transferred, the galaxy probability can be fetched per cone from Heidelberg
  (`gaiadr4.gaia_source.classprob_dsc_combmod_galaxy`), which we did today as a stopgap.
- After a Globus or lftp copy, check folder permissions. On the Flatiron mirror several tables arrived with
  folders that other users could not enter (`drwxr-xr--`); fix with `chmod -R o+rX` (or `u+X` for the owner).
- Verify the copy with the `_MD5SUM.txt` in each table folder (`md5sum -c _MD5SUM.txt` from the table folder).

## 2. File layout

```
<ROOT>/All-source/AllSourceAstrometry/_MD5SUM.txt
<ROOT>/All-source/AllSourceAstrometry/data/region=<cell>/sector_001/AllSourceAstrometry_<cell>_001_<n>.parquet
```

- `<cell>` is a nested HEALPix cell with an adaptive depth (levels 2 to 6). The first character `0`-`B` is
  the base pixel (base 12), then one digit `0`-`3` per level. Example: `region=0311` is level 3.
- Every big DR4 table uses the **same 1,788 region names**, so a region of one table joins to the same
  region of another table. Sorted region names are in `source_id` order.
- Inside a table, rows are sorted by `source_id`, and each file covers its own `source_id` range.
- `source_id >> 35` is the level-12 nested HEALPix index. The level-L cell of a source is
  `source_id >> (35 + 2*(12 - L))`. So the region of any source id, and the regions touching any cone, can
  be computed without opening a file.
- A region holds about 2 million ASA rows in 1 to 3 files, 3 row groups per file.

Do **not** let a reader infer the partition type: region names like `000` and `0010` are parsed as integers
by default. Either read explicit file lists (what we do), or declare `region` as a string partition.

## 3. Code to copy

Two files do all of this and have no dependency on the rest of the pop-fit code. They are in the private
pop-fit repo, branch `dr4`, folder `dr4_local/` (commit `44499a5`):

- `dr4_layout.py`: region names, cells for a cone, files for a cone.
- `gaia_dr4_local.py`: the query library. Set the root with the environment variable `GAIA_DR4_ROOT`
  (default `~/gaia/dr4`).

Needs: `pyarrow`, `duckdb`, `numpy`, `healpy`.

Functions bp3m will want:

| Function | What it does |
|---|---|
| `table_dir(name)` | Finds a table folder by name, one or two levels under the root. Hard error on 0 or > 1 matches. |
| `require_columns(name, cols)` | Hard error listing every missing column. Call it before any long job. |
| `regions(name)`, `files_in_regions(name, regs)` | Region list and the files of given regions. |
| `region_of_ids(ids, regs)` | Region name of each source id. Hard error if an id falls in no region. |
| `cone_table(name, cols, ra, dec, r, where=())` | Cone search on one table (DuckDB over only the files that touch the cone). |
| `fetch_ids(name, ids, cols)` | Rows for a list of source ids, reading only the regions that contain them. |
| `cone_joined(ra, dec, r, spec=...)` | ASA cone with LEFT JOINs to other tables over the same region files, sorted by `source_id`. With only ASA on disk use `spec=('all_source_astrometry',)`. |

Measured on one CPU with warm files: Leo I (0.5°, 14,033 rows) 6 s; Sculptor (1.49°, 94,596 rows) 10 s, ASA only.

Minimal version without our library, if bp3m prefers its own code:

```python
import duckdb
files = [...]   # the parquet files of the regions that touch the cone
con = duckdb.connect(); con.execute("SET threads TO 1")
df = con.execute("""
  SELECT source_id, ra, dec, parallax, pmra, pmdec, ...
  FROM read_parquet(?, union_by_name=true, hive_partitioning=false)
  WHERE dec BETWEEN ? AND ? AND <exact angular-distance cut>
  ORDER BY source_id
""", [files, dec0 - r, dec0 + r]).df()
```

## 4. Bulk jobs (all-sky tables)

- Loop over regions, write one output part per region with an atomic rename, and skip parts that exist.
  That makes the job resumable.
- Process regions in a seeded random order. Any partial result is then an unbiased all-sky sample.
- Read only the columns you need. On one CPU, 22 ASA columns plus 3 photometry columns for all 1,788 regions
  took about 85 minutes (2 to 3 s per region); the full column set is roughly 3 times slower.
- Sparse id lists (quasars) hit every row group, so row-group statistics do not help; column pruning does.

## 5. Row selection: required to avoid wrong or double-counted rows

ASA is not one homogeneous pipeline. In one region (2,033,659 rows) we found:

| `astro_pipeline` | Meaning seen | `astrometric_params` |
|---|---|---|
| 3 | main DR4 solution (AGIS) | 95 (full 6p) or 3 (position only) |
| 0, 1, 2, 5, 6, 7, 8, 10 | other pipelines / carried-over solutions | 0 |

Rules we adopted (the same selection DPAC uses for Gaia-CRF4 and for the parallax-bias fit):

```
astro_pipeline = 3  AND  astrometric_params = 95  AND  quality_flag = 0
```

- `astrometric_params = 95` alone is **not** enough: about 0.7 % of such rows have `quality_flag = 8`, which
  we read as the duplicate-loser bit. Keeping them double-counts sources.
- DR4 has no 5-parameter solutions. Every full solution is 6p with a colour prior. The column is
  `astrometric_params` (DR3: `astrometric_params_solved`).
- `ref_epoch` is 2017.5 for main-pipeline rows. Other pipelines carry other epochs (we saw 2017.233 and
  2014.769), which is one more reason to filter on `astro_pipeline = 3` before using positions or PMs.
- Do not read `GaiaSource` for astrometry. It replaces the main solution with other pipelines' values for
  some sources (in our cones 1 to 2 % of rows: SEAPipe and binary solutions). ASA values for main-pipeline
  rows matched Heidelberg's `gaia_source` to about 1e-14 wherever `astrometry_origin = all_source_astrometry`.
- All ASA source ids were multiples of 128 in the region checked.

## 6. DR4 changes that affect bp3m code

- **Parallax zero point:** subtract `tentative_parallax_bias` (a column in ASA). Do not apply the DR3
  Lindegren+21 recipe to DR4. The DR4 median bias is about −46 µas.
- **Secular aberration:** DR4 glide vector g = (−0.13, −4.94, −3.11) µas/yr in ICRS (5.83 µas/yr toward
  RA 268.5°, Dec −32.2°). DR3 code used 5.05 µas/yr toward the Galactic centre; the two differ by up to
  0.86 µas/yr. `pmra = -sin(ra) g_x + cos(ra) g_y`, `pmdec = -sin(dec) cos(ra) g_x - sin(dec) sin(ra) g_y + cos(dec) g_z`.
- **Columns that no longer exist:** `astrometric_excess_noise_sig`, `phot_bp_rp_excess_factor`,
  `astrometric_params_solved`. RUWE and excess noise are rescaled, so DR3 thresholds do not carry over.
- **Quality cuts approved for the DR4 pop fit (2026-12-02):** no RUWE cut; `astrometric_gof_al < 3`;
  `ipd_frac_multi_peak <= 10`; galaxy probability `<= 0.5`; drop `non_single_star` bits 1, 2, 4;
  and the DR3-equivalent acceptance `visibility_periods_used >= 9` and
  `astrometric_sigma5d_max < 1.2 * min(10**(0.2*max(6-G, 0, G-18)), 10)`.
  In three target cones every star with RUWE > 1.4 also had gof_al > 3.
- **Do not cut on `unreliable_astrometry`:** it flags about 96 % of sources at G > 21 and 17 to 35 % at G 20-21.
- **Do not select or split on `pseudocolour`:** in DR4 it is always an astrometric estimate. Use
  `nu_eff_used_in_astrometry` for colour.
- **6p colour conditioning:** off for DR4 (the catalogue already applies a colour prior of 0.085 µm⁻¹).

## 7. Quasars

- The DR4 calibrator set (Gaia-CRF4) is `QsoCandidates` with `gaia_crf_source = true`: 2,827,696 of 5,370,820
  candidates, exactly the published CRF4 size. (The `gaia_crf4` table itself was unreadable today, so its
  `in_crf4` column was **not checked** against this.)
- Agreed quasar cut: `astrometric_gof_al < 3` (quasars above it are parallax-biased and half are galaxies).
  About 13 % of CRF4 fails it in the regions built so far.
- No galaxy-probability cut on quasars.
- DR3 → DR4 matching: `Dr3Neighbourhood` with `probable_match = true`. 1,601,010 of the 1,614,173 DR3 CRF3
  quasars have a one-to-one DR4 match. DR4 and DR3 source ids are often different numbers, so always go
  through this table.

## 8. Mistakes made today that bp3m should avoid

1. **Nullable int64 ids through pandas.** A source-id column with nulls (for example `source_id_dr3`) is
   read by pandas as float64, which corrupts 19-digit ids silently. Read it with pyarrow and map to pandas
   `Int64`, or keep it in Arrow.
2. **`astrometric_params = 95` as the only filter.** See section 5.
3. **`df.where` in pandas** is a method, not a column named `where`. Use `df['where']`.
4. **Reading all columns** in a bulk job. Prune columns first.
5. **Assuming a draft data-model value.** The draft suggested `astro_pipeline = 1` for the main pipeline; the
   released value is 3. Check values on real rows before filtering.

## 9. Check after the transfer

```python
import gaia_dr4_local as G           # with GAIA_DR4_ROOT set
print(len(G.regions('all_source_astrometry')))          # expect 1788
G.require_columns('all_source_astrometry', ['source_id', 'astro_pipeline', 'quality_flag',
                  'astrometric_params', 'tentative_parallax_bias', 'astrometric_gof_al'])
t, log = G.cone_joined(152.1146, 12.3059, 0.5, spec=('all_source_astrometry',))   # Leo I
print(t.num_rows)                                       # expect 14,033 rows
```

Of those 14,033 rows, 4,955 pass the section-5 selection and 11 are 6p rows with `quality_flag = 8`.
For Sculptor (15.0183, −33.7186, r = 1.4893°) expect 94,596 rows, 27,321 selected.
