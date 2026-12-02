"""Local Gaia DR4 access (Flatiron VOParquet mirror) with DuckDB / pyarrow -- no TAP.

Written 2026-12-01 (DR4 eve) from the ESA draft data model (gaia-dr4-prerelease-draft-data-model_2026-06-26, the
same draft audited in dr4_prep/datamodel_draft/DR4_SCHEMA_AUDIT_DRAFT.md) and the mirror's layout notes
(~/gaia/scripts/README.md, demos/dr4_parquet_layout_demo.py, subsets/make_subset.py):

  <ROOT>/<Category>/<TableName>/data/region=<cell>/sector_*/<...>.parquet    (or <ROOT>/<TableName>/data/...)
  * <cell> = adaptive nested HEALPix cell ('0'-'B' base pixel, one digit 0-3 per level);
  * "Every DR4 table is split into the same 1788 region= cells" (make_subset.py) -> joins run region by region;
  * rows sorted by source_id; source_id >> 35 = level-12 HEALPix (unchanged from DR3, audit §A.1).

NOTHING HERE HAS RUN ON REAL DR4 YET.  Every table / column name is checked against the live files before use
(`require_columns`), and every mismatch is a hard error listing all missing names at once -- fix the maps in
COLS / TABLE_HINTS, never add fallbacks.  Tested on a synthetic mirror (make_mock_dr4.py).

ROOT = $GAIA_DR4_ROOT or ~/gaia/dr4.

Library:
    table_dir(name)                   -> Path of <...>/<TableName>/data   (name = archive name, e.g. 'gaia_crf4')
    require_columns(name, cols)       -> hard error if any column is missing
    regions(name)                     -> sorted region names; same_regions(names) checks they agree
    region_of_ids(ids, regs)          -> region name per source_id
    cone_table(name, cols, ra, dec, r, where=())        -> pyarrow Table (ORDER BY source_id)
    fetch_ids(name, ids, cols, require_all=True)         -> pyarrow Table for those ids
    cone_joined(ra, dec, r, spec=DEFAULT_CONE_SPEC)      -> astrometry cone + left joins (photometry, flags, class,
                                                            gaia_source provenance), one row per all_source_astrometry row
"""
import glob
import os
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import dr4_layout

BASE = '0123456789AB'


def root():
    return Path(os.environ.get('GAIA_DR4_ROOT', os.path.expanduser('~/gaia/dr4')))


# ------------------------------------------------------------------------------------------------ table resolution
# Archive table name -> preferred directory names (CamelCase, as the mirror names GaiaSource, EpochAstrometry,
# ApXp, NssTwoBodyOrbit ...).  The resolver matches case- and underscore-insensitively one or two levels below ROOT
# (directory listings only, no crawl) and refuses ambiguity.
TABLE_HINTS = {
    'gaia_source': ['GaiaSource'],
    'all_source_astrometry': ['AllSourceAstrometry'],
    'all_source_photometry': ['AllSourcePhotometry'],
    'all_source_flags': ['AllSourceFlags'],
    'ap_class': ['ApClass'],
    'gaia_crf4': ['GaiaCrf4'],
    'frame_rotator_source': ['FrameRotatorSource'],
    'qso_candidates': ['QsoCandidates'],
    'dr3_neighbourhood': ['Dr3Neighbourhood'],
}
_dir_cache = {}


def _norm(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())


def table_dir(name):
    """<...>/<Table>/data for archive table `name`; hard error if absent or ambiguous."""
    if name in _dir_cache:
        return _dir_cache[name]
    r = root()
    if not r.is_dir():
        raise RuntimeError(f'DR4 root {r} not visible (not mounted yet? the container bind-mounts each release)')
    want = {_norm(h) for h in TABLE_HINTS.get(name, [])} | {_norm(name)}
    hits = []
    for d in sorted(p for p in r.iterdir() if p.is_dir()):
        if _norm(d.name) in want:
            hits.append(d)
        elif os.access(d, os.X_OK) and not (d / 'data').exists():
            hits += [s for s in sorted(p for p in d.iterdir() if p.is_dir()) if _norm(s.name) in want]
    if len(hits) != 1:
        raise RuntimeError(f'DR4 table {name!r}: {len(hits)} directories match {sorted(want)} under {r}: '
                           f'{[str(h) for h in hits]}' + ('' if hits else ' -- add the real name to TABLE_HINTS'))
    d = hits[0] / 'data'
    if not os.access(hits[0], os.X_OK) or not d.is_dir():
        raise RuntimeError(f'{hits[0]}: no readable data/ directory (lftp read-only perms? see ~/gaia/scripts/README)')
    _dir_cache[name] = d
    return d


_schema_cache = {}


def schema(name):
    if name not in _schema_cache:
        regs = regions(name)
        f = files_in_regions(name, regs[:1])[0]
        _schema_cache[name] = pq.read_schema(f)
    return _schema_cache[name]


def require_columns(name, cols):
    have = set(schema(name).names)
    miss = [c for c in cols if c not in have]
    if miss:
        raise RuntimeError(f'DR4 {name}: {len(miss)} requested columns not in the files: {miss}')


# ------------------------------------------------------------------------------------------------ regions
_reg_cache = {}


def regions(name):
    if name not in _reg_cache:
        _reg_cache[name] = sorted(dr4_layout.list_regions(str(table_dir(name))))
    return _reg_cache[name]


def same_regions(names):
    ref = regions(names[0])
    for n in names[1:]:
        if regions(n) != ref:
            raise RuntimeError(f'region partitions differ between {names[0]} ({len(ref)}) and {n} '
                               f'({len(regions(n))}): region-wise joins would be wrong')
    return ref


def files_in_regions(name, regs):
    d = table_dir(name)
    out = []
    for r in regs:
        f = sorted(glob.glob(str(d / f'region={r}' / '*' / '*.parquet')))
        if not f:
            raise RuntimeError(f'{name}: region={r} has no parquet files')
        out += f
    return out


def _parse(region):
    """'0' -> (0, 0); '0012' -> (3, 0*64 + 0*16 + 1*4 + 2)."""
    lev = len(region) - 1
    pix = BASE.index(region[0])
    for ch in region[1:]:
        pix = pix * 4 + int(ch)
    return lev, pix


def region_of_ids(ids, regs):
    """Region name for each source_id (via its level-12 HEALPix); hard error if a source has 0 or > 1 regions."""
    ids = np.asarray(ids, dtype=np.int64)
    hp12 = ids >> 35
    out = np.full(len(ids), -1, dtype=np.int64)
    parsed = [_parse(r) for r in regs]
    for lev in sorted({p[0] for p in parsed}):
        pl = np.array([p[1] for p in parsed if p[0] == lev], dtype=np.int64)
        idx = np.array([i for i, p in enumerate(parsed) if p[0] == lev], dtype=np.int64)
        order = np.argsort(pl); pl, idx = pl[order], idx[order]
        q = hp12 >> (2 * (12 - lev))
        k = np.searchsorted(pl, q)
        k[k >= len(pl)] = 0
        hit = pl[k] == q
        if np.any(out[hit] >= 0):
            raise RuntimeError('overlapping region partitions (a source falls in two regions)')
        out[hit] = idx[k[hit]]
    if np.any(out < 0):
        raise RuntimeError(f'{int((out < 0).sum())} source_ids fall in no region partition (hole in the mirror?)')
    return np.array(regs, dtype=object)[out]


# ------------------------------------------------------------------------------------------------ queries
def _con():
    import duckdb
    con = duckdb.connect()
    con.execute('SET threads = 1')
    return con


def _view(con, alias, files):
    flist = ', '.join("'" + f.replace("'", "''") + "'" for f in files)
    # hive_partitioning off: region names ('000', 'B332') are not one type, and source_id already locates rows
    con.execute(f'CREATE OR REPLACE VIEW {alias} AS SELECT * FROM read_parquet([{flist}], '
                f'union_by_name = true, hive_partitioning = false)')


def _hav(ra, dec, a=''):
    p = f'{a}.' if a else ''
    return (f"2 * degrees(asin(sqrt(pow(sin(radians({p}dec - {dec!r}) / 2), 2) + "
            f"cos(radians({dec!r})) * cos(radians({p}dec)) * pow(sin(radians({p}ra - {ra!r}) / 2), 2))))")


def check_ids(sid, what):
    sid = np.asarray(sid)
    if sid.dtype != np.int64:
        raise RuntimeError(f'{what}: source_id dtype {sid.dtype}, expected int64')
    if len(np.unique(sid)) != len(sid):
        raise RuntimeError(f'{what}: duplicate source_id ({len(sid) - len(np.unique(sid))})')


def cone_table(name, cols, ra, dec, r, where=()):
    require_columns(name, cols)
    files, regs = dr4_layout.files_for_cone(str(table_dir(name)), ra, dec, r)
    con = _con(); _view(con, 't', files)
    w = [f'dec BETWEEN {dec - r - 1e-6!r} AND {dec + r + 1e-6!r}', f'{_hav(ra, dec)} <= {r!r}', *where]
    t = con.sql(f"SELECT {', '.join(cols)} FROM t WHERE " + ' AND '.join(w) + ' ORDER BY source_id').to_arrow_table()
    check_ids(t['source_id'].to_numpy(), f'{name} cone')
    return t


def fetch_ids(name, ids, cols, require_all=True, regs=None):
    """Rows of `name` for the given source_ids, read region by region (pyarrow isin)."""
    require_columns(name, cols)
    ids = np.unique(np.asarray(ids, dtype=np.int64))
    regs = regs or regions(name)
    rid = region_of_ids(ids, regs)
    parts = []
    for r in np.unique(rid):
        sub = ids[rid == r]
        for f in files_in_regions(name, [r]):
            t = pq.read_table(f, columns=cols, filters=[('source_id', 'in', sub.tolist())]) if len(sub) < 5000 \
                else pq.read_table(f, columns=cols)
            parts.append(t.filter(pc.is_in(t['source_id'], value_set=pa.array(sub))))
    t = pa.concat_tables(parts).sort_by('source_id') if parts else pa.table({c: [] for c in cols})
    check_ids(t['source_id'].to_numpy(), f'{name} fetch')
    if require_all and t.num_rows != len(ids):
        raise RuntimeError(f'{name}: found {t.num_rows:,} of {len(ids):,} requested source_ids (hard error)')
    return t


# ------------------------------------------------------------------------------------------------ joined cone
# HANDOFF_CCA_DR4.md §4.5: main AGIS solutions from all_source_astrometry (so faint members outside gaia_source are
# kept); photometry from all_source_photometry; flags from all_source_flags; DSC from ap_class; gaia_source only for
# provenance (astrometry_origin: rows whose gaia_source astrometry comes from SEAPipe / CF / NSS are LOGGED).
COLS = {
    'all_source_astrometry': [
        'source_id', 'ra', 'dec', 'l', 'b', 'ecl_lat', 'ref_epoch',
        'parallax', 'parallax_error', 'pmra', 'pmra_error', 'pmdec', 'pmdec_error',
        'ra_dec_corr', 'ra_parallax_corr', 'ra_pmra_corr', 'ra_pmdec_corr', 'dec_parallax_corr', 'dec_pmra_corr',
        'dec_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr', 'pmra_pmdec_corr',
        'pseudocolour', 'pseudocolour_error', 'ra_pseudocolour_corr', 'dec_pseudocolour_corr',
        'parallax_pseudocolour_corr', 'pmra_pseudocolour_corr', 'pmdec_pseudocolour_corr',
        'astrometric_params', 'astro_pipeline', 'tentative_parallax_bias', 'nu_eff_used_in_astrometry',
        'ruwe', 'astrometric_excess_noise', 'astrometric_gof_al', 'astrometric_chi2_al',
        'astrometric_n_obs_al', 'astrometric_n_good_obs_al', 'visibility_periods_used', 'astrometric_sigma5d_max',
        'astrometric_matched_transits', 'mean_parallax_factor_al',
        'ipd_gof_harmonic_amplitude', 'ipd_gof_harmonic_phase', 'ipd_frac_multi_peak', 'ipd_frac_odd_win',
        'ipd_frac_high_gof', 'matched_transits', 'blended_transits', 'duplicated_source',
        'scan_direction_strength_k1', 'scan_direction_strength_k2', 'scan_direction_strength_k3',
        'scan_direction_strength_k4', 'scan_direction_mean_k1', 'scan_direction_mean_k2', 'scan_direction_mean_k3',
        'scan_direction_mean_k4', 'in_gaia_source', 'unreliable_astrometry', 'quality_flag', 'spurious_class',
        'blended', 'sea_env_flag', 'raw_g_mean_mag'],
    'all_source_photometry': [
        'source_id', 'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag', 'bp_rp',
        'phot_g_mean_flux', 'phot_bp_mean_flux', 'phot_rp_mean_flux',
        'phot_g_mean_flux_error', 'phot_bp_mean_flux_error', 'phot_rp_mean_flux_error',
        'phot_g_n_obs', 'phot_bp_n_obs', 'phot_rp_n_obs', 'phot_bp_n_blended_transits', 'phot_rp_n_blended_transits',
        'phot_bp_n_contaminated_transits', 'phot_rp_n_contaminated_transits', 'nu_eff', 'nu_eff_error',
        'unreliable_g', 'unreliable_bp', 'unreliable_rp'],
    'all_source_flags': ['source_id', 'in_qso_candidates', 'in_galaxy_candidates', 'non_single_star',
                         'phot_variable_flag'],
    'ap_class': ['source_id', 'classprob_dsc_combmod_galaxy', 'classprob_dsc_combmod_quasar',
                 'classprob_dsc_combmod_star'],
    'gaia_source': ['source_id', 'astrometry_origin', 'winning_source_id_astro', 'g_photometry_origin',
                    'colour_origin'],
}
DEFAULT_CONE_SPEC = ['all_source_astrometry', 'all_source_photometry', 'all_source_flags', 'ap_class', 'gaia_source']


def cone_joined(ra, dec, r, spec=DEFAULT_CONE_SPEC, cols=None):
    """all_source_astrometry cone + LEFT JOINs on source_id over the SAME region files.  Returns (table, log)."""
    cols = cols or COLS
    base = spec[0]
    for n in spec:
        require_columns(n, cols[n])
    same_regions(spec)
    files, regs = dr4_layout.files_for_cone(str(table_dir(base)), ra, dec, r)
    con = _con()
    seen = set(cols[base])
    sel = [f't0.{c}' for c in cols[base]]
    joins = []
    for i, n in enumerate(spec):
        _view(con, f't{i}', files_in_regions(n, regs))
        if i:
            extra = [c for c in cols[n] if c not in seen]
            seen |= set(extra)
            sel += [f't{i}.{c}' for c in extra] + [f'(t{i}.source_id IS NOT NULL) AS has_{n}']
            joins.append(f'LEFT JOIN t{i} ON t{i}.source_id = t0.source_id')
    w = f'WHERE t0.dec BETWEEN {dec - r - 1e-6!r} AND {dec + r + 1e-6!r} AND {_hav(ra, dec, "t0")} <= {r!r}'
    t = con.sql(f"SELECT {', '.join(sel)} FROM t0 {' '.join(joins)} {w} ORDER BY t0.source_id").to_arrow_table()
    check_ids(t['source_id'].to_numpy(), 'cone_joined')
    log = dict(ra=ra, dec=dec, r_deg=r, n_regions=len(regs), regions=regs, n_rows=t.num_rows,
               missing_join={n: int(t.num_rows - pc.sum(t[f'has_{n}']).as_py()) for n in spec[1:]})
    ap_ = t['astrometric_params'].to_numpy(zero_copy_only=False)
    log['astrometric_params_counts'] = {str(k): int(v) for k, v in zip(*np.unique(ap_[~np.isnan(ap_.astype(float))]
                                                                                   .astype(int), return_counts=True))}
    log['astrometric_params_null'] = int(np.isnan(ap_.astype(float)).sum())
    if 'astrometry_origin' in t.column_names:
        o = t['astrometry_origin'].to_pylist()
        u, c = np.unique([str(x) for x in o], return_counts=True)
        log['gaia_source_astrometry_origin_counts'] = dict(zip(u.tolist(), c.tolist()))
    return t, log
