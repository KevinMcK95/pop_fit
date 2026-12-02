"""
Data loading and kinematic preprocessing.
"""

import os
import warnings
import numpy as np
import pandas as pd

import release as _rel
from config import (
    LVD_CATALOG_PATH, GAIA_DATA_PATH, MILLIQUAS_PATH,
    LVD_TRANSLATION, GMAG_LIMITS, FIELD_SPATIAL_CUTOFFS, PROP_DICT,
    SAGITTARIUS_RADEC_CENTER,
    PARALLAX_SYS_ERR, PM_SYS_ERR, GAIA_MEAN_INFLATE,
    PM_TO_VEL_FACT, PRIOR_MEAN_UNCERT,
    GAIA_BG_RADIUS_FACTOR, GAIA_MIN_RADIUS_DEG, GAIA_MAX_RADIUS_DEG,
    GAIA_BG_SPATIAL_THRESHOLD, GAIA_BG_MIN_STARS, GAIA_BG_MIN_THRESHOLD,
    QUALITY_CSTAR_NSIGMA, QUALITY_AEN_SIG_MAX, QUALITY_IPD_MULTI_MAX,
    QUALITY_GALAXY_PROB_MAX,
)


# Columns that must be present in a valid main-catalog cache file.
# The cache is written after _standardise_gaia_df(), so column names are
# the standardised forms (gmag, bpmag, etc.), not the raw TAP names.
_GAIA_REQUIRED_COLS = frozenset({
    'source_id', 'ra', 'dec',
    'pmra', 'pmra_error', 'pmdec', 'pmdec_error', 'pmra_pmdec_corr',
    'parallax', 'parallax_error', 'parallax_pmra_corr', 'parallax_pmdec_corr',
    'gmag', 'gmag_error', 'bpmag', 'bpmag_error', 'rpmag', 'rpmag_error',
    'bp_rp', 'bp_rp_error', 'ruwe',
})

# Quality columns: queried for every download and used by apply_quality_cuts().  For load_gaia_data they are
# part of _GAIA_EXPECTED_COLS (older caches are re-downloaded); only explicit --gaia-csv inputs may lack them.
_GAIA_QUALITY_COLS = ('phot_bp_rp_excess_factor', 'astrometric_excess_noise_sig',
                      'ipd_frac_multi_peak', 'classprob_dsc_combmod_galaxy')

# Strict ("clean-data") cuts, all off by default; fit.py --strict-quality / --ruwe-max set them.
# Field stars only: the QSO samples (and the qso_sys / GP kernel calibrated on them) keep RUWE < 1.4.
RUWE_MAX = 1.4
QUALITY_IPD_GOF_MAX = None      # ipd_gof_harmonic_amplitude
QUALITY_VIS_MIN = None          # visibility_periods_used
QUALITY_BLEND_MAX = None        # BP+RP blended-transit fraction (Riello+2021 beta)
# Photometric flags (C*, and the blend fraction when strict cuts are on) flag contaminated BP/RP photometry, not bad
# astrometry: with this on, sources failing ONLY those flags are kept with their colour masked (bpmag, rpmag, bp_rp and
# errors -> NaN; the G-only CMD / flag densities are used) and their 6p astrometry restored to the unconditioned values
# (condition_6p_on_colour used the contaminated colour).  Set by fit.py --cstar-as-missing-colour (LAB_NOTEBOOK 2.26).
QUALITY_CSTAR_AS_MISSING_COLOUR = False
# fit.py --exclude-nss (user 12-02, DR4 papers item 5): drop stars with a DR4 non-single-star solution (AGIS single-star
# errors underestimated x3 to >x5 for them).  DR4 only so far; the DR3 cache lacks non_single_star (hard error there).
EXCLUDE_NSS = False
_COLOUR_COLS = ('bpmag', 'bpmag_error', 'rpmag', 'rpmag_error', 'bp_rp', 'bp_rp_error',
                'phot_bp_mean_mag', 'phot_rp_mean_mag', 'phot_bp_mean_mag_error', 'phot_rp_mean_mag_error')
_COND_6P_COLS = ('pmra', 'pmdec', 'parallax', 'pmra_error', 'pmdec_error', 'parallax_error',
                 'pmra_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr')
_GAIA_STRICT_COLS = ('ipd_gof_harmonic_amplitude', 'visibility_periods_used',
                     'phot_bp_n_blended_transits', 'phot_rp_n_blended_transits', 'phot_bp_n_obs', 'phot_rp_n_obs')

# Everything a cache must hold for the production corrections (load_gaia_data re-downloads otherwise; no fallback):
# required + quality cuts + strict cuts + L21 zero point + 6p pseudocolour conditioning.
_GAIA_EXPECTED_COLS = (_GAIA_REQUIRED_COLS | set(_GAIA_QUALITY_COLS) | set(_GAIA_STRICT_COLS)
                       | {'nu_eff_used_in_astrometry', 'pseudocolour', 'ecl_lat', 'astrometric_params_solved',
                          'pseudocolour_error', 'parallax_pseudocolour_corr', 'pmra_pseudocolour_corr',
                          'pmdec_pseudocolour_corr'})


def _strict_on():
    return any(v is not None for v in (QUALITY_IPD_GOF_MAX, QUALITY_VIS_MIN, QUALITY_BLEND_MAX))

# Columns that must be present in a valid QSO candidate cache file.
# The QSO cache stores the raw TAP result (not standardised).
_QSO_REQUIRED_COLS = frozenset({
    'source_id', 'ra', 'dec',
    'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'pmra_pmdec_corr',
    'parallax', 'parallax_error', 'parallax_pmra_corr', 'parallax_pmdec_corr',
    'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag', 'ruwe',
    'phot_g_mean_mag_error', 'phot_bp_mean_mag_error', 'phot_rp_mean_mag_error',
})


def load_lvd_catalog():
    return pd.read_csv(LVD_CATALOG_PATH)


def lvd_key_for(field, lvd_df=None):
    """
    LVD key for a field name, or None.  Order: the LVD_TRANSLATION alias table (legacy short
    names such as 'Leo_I'); an exact LVD key ('ursa_minor_1'); a case / separator-insensitive
    match on the LVD 'key' or 'name' columns ('Ursa Minor', 'ursa-minor-1', 'NGC 6752').
    """
    if field in LVD_TRANSLATION:
        return LVD_TRANSLATION[field]
    if lvd_df is None:
        try:
            lvd_df = load_lvd_catalog()
        except Exception:
            return None
    keys = lvd_df['key'].astype(str)
    if (keys == field).any():
        return field
    norm = lambda s: str(s).lower().replace(' ', '').replace('_', '').replace('-', '')
    nf = norm(field)
    for col in ('key', 'name'):
        if col not in lvd_df.columns:
            continue
        hit = lvd_df[lvd_df[col].astype(str).map(norm) == nf]
        if len(hit):
            return str(hit['key'].iloc[0])
    return None


def resolve_field_name(field, lvd_df=None):
    """
    Resolve *field* to the canonical CLI key used in LVD_TRANSLATION.

    Matching order:
    1. Exact match in LVD_TRANSLATION — return as-is.
    2. Case/separator-insensitive match on LVD_TRANSLATION keys
       (strips spaces, underscores, hyphens, lowercases).
    3. Case-insensitive match against the LVD catalog 'key' and 'name'
       columns, then back-maps the matched row's 'key' to a
       LVD_TRANSLATION entry.

    Raises ValueError (listing available fields) if nothing matches.
    """
    # Any field the LVD knows works directly: legacy aliases keep their names, other inputs are
    # canonicalised to the LVD key (so output directories are named by LVD key).
    if field in LVD_TRANSLATION:
        return field
    key = lvd_key_for(field, lvd_df)
    if key is not None:
        if key != field:
            print(f'  Note: resolved field "{field}" → LVD key "{key}"')
        return key
    raise ValueError(f'Field "{field}" not found in the LVD ({LVD_CATALOG_PATH}) by key or name, nor in the '
                     f'LVD_TRANSLATION alias table; use --priors-json for systems outside the LVD.')


_BAUMGARDT = None


def baumgardt_row(ra_deg, dec_deg, max_sep_arcmin=2.0):
    """Nearest Baumgardt GC entry within max_sep_arcmin of (ra, dec), or None.  Returns a dict with
    name, rt_arcmin (tidal radius), rhl_arcmin (projected half-light radius), sig0 (central
    velocity dispersion, km/s) and R_sun (kpc)."""
    global _BAUMGARDT
    from config import BAUMGARDT_TABLE
    if _BAUMGARDT is None:
        if not os.path.exists(BAUMGARDT_TABLE):
            _BAUMGARDT = pd.DataFrame()
        else:
            with open(BAUMGARDT_TABLE) as fh:
                names = fh.readline().lstrip('#').split()
            _BAUMGARDT = pd.read_csv(BAUMGARDT_TABLE, sep=r'\s+', comment='#', header=None, names=names)
    if _BAUMGARDT.empty or not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
        return None
    b = _BAUMGARDT
    cd = np.cos(np.radians(dec_deg))
    sep = np.hypot(((b['RA'].to_numpy(float) - ra_deg + 180) % 360 - 180) * cd, b['DEC'].to_numpy(float) - dec_deg) * 60
    k = int(np.argmin(sep))
    if sep[k] > max_sep_arcmin:
        return None
    r = b.iloc[k]
    to_arcmin = lambda pc: float(pc) / (float(r['R_Sun']) * 1e3) * 180.0 / np.pi * 60.0
    return dict(name=r['Cluster'], rt_arcmin=to_arcmin(r['rt']), rhl_arcmin=to_arcmin(r['rh,l']),
                sig0=float(r['sig0']), R_sun=float(r['R_Sun']), sep_arcmin=float(sep[k]))


def cluster_background_r_ell(field, lvd_df):
    """Background-region threshold in units of r_h: GAIA_BG_SPATIAL_THRESHOLD for galaxies, and
    max(that, CLUSTER_BG_RT_FACTOR r_t / r_h) for Baumgardt globular clusters (whose 7 r_h lies
    deep inside the tidal radius).  Returns (threshold, baumgardt_dict or None)."""
    from config import CLUSTER_BG_RT_FACTOR
    key = lvd_key_for(field, lvd_df)
    if key is None or lvd_df is None:
        return GAIA_BG_SPATIAL_THRESHOLD, None
    row = lvd_df.loc[lvd_df['key'] == key]
    if row.empty:
        return GAIA_BG_SPATIAL_THRESHOLD, None
    if 'confirmed_galaxy' in row and float(np.nan_to_num(row['confirmed_galaxy'].values[0], nan=0)) == 1:
        return GAIA_BG_SPATIAL_THRESHOLD, None           # a galaxy (e.g. Sagittarius, with M54 at its centre)
    br = baumgardt_row(float(row['ra'].values[0]), float(row['dec'].values[0]))
    rh = float(row['rhalf'].values[0]) if 'rhalf' in row and np.isfinite(row['rhalf'].values[0]) else np.nan
    if br is None or not np.isfinite(rh) or rh <= 0:
        return GAIA_BG_SPATIAL_THRESHOLD, br
    return max(GAIA_BG_SPATIAL_THRESHOLD, CLUSTER_BG_RT_FACTOR * br['rt_arcmin'] / rh), br


def _auto_search_radius_deg(field, lvd_df):
    """
    Search radius = GAIA_BG_RADIUS_FACTOR × rhalf, clamped to
    [GAIA_MIN_RADIUS_DEG, GAIA_MAX_RADIUS_DEG].
    """
    lvd_key = lvd_key_for(field, lvd_df)
    rhalf_arcmin = np.nan
    if lvd_key and lvd_df is not None:
        row = lvd_df.loc[lvd_df['key'] == lvd_key]
        if not row.empty:
            for col in ['rhalf', 'rad_sersic', 'rcore']:
                if col in row.columns:
                    v = float(row[col].values[0])
                    if np.isfinite(v) and v > 0:
                        rhalf_arcmin = v
                        break
    if not np.isfinite(rhalf_arcmin):
        rhalf_arcmin = 6.0
    radius = GAIA_BG_RADIUS_FACTOR * rhalf_arcmin / 60.0
    if lvd_key and lvd_df is not None and not row.empty:
        # globular clusters: the background region must lie beyond the tidal radius
        from config import CLUSTER_CONE_RT_FACTOR
        _gal = 'confirmed_galaxy' in row and float(np.nan_to_num(row['confirmed_galaxy'].values[0], nan=0)) == 1
        br = None if _gal else baumgardt_row(float(row['ra'].values[0]), float(row['dec'].values[0]))
        if br is not None:
            radius = max(radius, CLUSTER_CONE_RT_FACTOR * br['rt_arcmin'] / 60.0)
    return float(np.clip(radius, GAIA_MIN_RADIUS_DEG, GAIA_MAX_RADIUS_DEG))


def _get_field_center(field, lvd_df):
    """Return (ra, dec) in degrees for the field centre."""
    if field == 'Sagittarius_dSph':
        return tuple(float(x) for x in SAGITTARIUS_RADEC_CENTER)
    pd_entry = PROP_DICT.get(field, {})
    if pd_entry.get('ra') is not None:
        return float(pd_entry['ra']), float(pd_entry['dec'])
    lvd_key = lvd_key_for(field, lvd_df)
    if lvd_key and lvd_df is not None:
        row = lvd_df.loc[lvd_df['key'] == lvd_key]
        if not row.empty:
            return float(row['ra'].values[0]), float(row['dec'].values[0])
    raise ValueError(f'Cannot determine centre coordinates for field "{field}"')


# --- Gaia TAP access (same approach as bp3m.pipeline.download_gaia) ---------
# Default mirror: Heidelberg ARI (same gaiadr3 schema as ESA, much faster, not
# subject to the ESA archive's DR4-preparation outages).  'esa' selects ESA.
GAIA_TAP_URLS = {
    'heidelberg': 'https://gaia.ari.uni-heidelberg.de/tap',
    'esa':        None,          # astroquery's default GaiaClass
}
DEFAULT_GAIA_TAP = 'heidelberg'
# DaCHS (Heidelberg) silently truncates async jobs at 100,000 rows unless
# MAXREC is given; results exactly at a known limit are refused.
GAIA_MAXREC = 10_000_000
_TAP_TIMEOUT = 900      # seconds of wall clock per attempt
_TAP_RETRIES = 3
# Mirror failover (2026-10-18, user request after the 10-16..18 Heidelberg outage): the primary mirror gets
# _TAP_PRIMARY_BUDGET seconds in total (attempts of at most that length); on failure the query moves to the other
# mirror(s) with the normal timeout and retries.  Both mirrors serve the same gaiadr3 tables (identical rows and values
# for the production queries: pop_fit_review/kernel_v3/mirror_check, LAB_NOTEBOOK).  Which mirror served each query is
# printed and recorded in LAST_TAP_SERVER (load_gaia_data writes it next to the cache).
_TAP_PRIMARY_BUDGET = 300
TAP_FAILOVER = True
VERIFY_ROW_COUNT = True    # results >= 1000 rows are checked against COUNT(*) of the same query
LAST_TAP_SERVER = {}
# Portable build (2026-12-01): the Heidelberg ASYNC queue hung (5-row jobs > 300 s, repeatedly on 12-01) while its SYNC
# endpoint answered in < 1 s.  Heidelberg queries therefore POST to <url>/sync (REQUEST=doQuery, FORMAT=votable,
# MAXREC=GAIA_MAXREC) and the VOTable reply is read with astropy exactly as astroquery reads async results
# (Table.read(format='votable', use_names_over_ids=False) + astroquery's unit correction), so the cached catalogues are
# the same.  Unchanged: the exact-limit refusal, the COUNT(*) row check, the retries, the wall-clock cap and the mirror
# failover.  A DaCHS QUERY_STATUS OVERFLOW (truncated result) or ERROR, and any non-VOTable reply, is an error (no
# partial data).  POPFIT_TAP_ASYNC=1 restores the async jobs (the frozen behaviour).
TAP_SYNC_SERVERS = frozenset() if os.environ.get('POPFIT_TAP_ASYNC') == '1' else frozenset({'heidelberg'})


def _tap_sync_votable(url, query, timeout):
    """One synchronous TAP query (POST doQuery) on *url*; returns an astropy Table.  Truncation / error = exception."""
    import io, re, urllib.request, urllib.parse
    from astropy.table import Table
    from astroquery.utils.tap.xmlparser import utils as _aq_utils
    body = urllib.parse.urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='votable', MAXREC=str(GAIA_MAXREC),
                                       QUERY=query)).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data=body), timeout=timeout) as r:
        raw = r.read()
    head = raw[:4096].lstrip()
    if not (head.startswith(b'<?xml') or head.startswith(b'<VOTABLE')):
        raise RuntimeError(f'sync TAP reply is not a VOTable: {raw[:200]!r}')
    status = [m.group(1).decode() for m in
              re.finditer(rb'<INFO[^>]*name="QUERY_STATUS"[^>]*value="([A-Za-z]+)"', raw)]
    status += [m.group(1).decode() for m in
               re.finditer(rb'<INFO[^>]*value="([A-Za-z]+)"[^>]*name="QUERY_STATUS"', raw)]
    if 'ERROR' in status:
        raise RuntimeError(f'sync TAP query rejected (QUERY_STATUS ERROR): {raw[:600]!r}')
    if 'OVERFLOW' in status:
        raise RuntimeError(f'sync TAP result OVERFLOW at MAXREC={GAIA_MAXREC}: refusing a truncated catalogue')
    tbl = Table.read(io.BytesIO(raw), format='votable', use_names_over_ids=False)
    _aq_utils.modify_unrecognized_table_units(tbl)
    return tbl


def _run_gaia_tap(query, tap_server=None, what='Gaia query'):
    """
    Run an ADQL query on the chosen Gaia TAP mirror, failing over to the other mirror(s); returns an astropy Table.
    The primary gets _TAP_PRIMARY_BUDGET seconds; each fallback mirror _TAP_RETRIES attempts of _TAP_TIMEOUT.
    All mirrors failing is a hard error (no fallback data).
    """
    primary = (tap_server or DEFAULT_GAIA_TAP).lower()
    if primary not in GAIA_TAP_URLS:
        raise ValueError(f'unknown Gaia TAP server {tap_server!r}; use one of {list(GAIA_TAP_URLS)}')
    order = [primary] + ([s for s in GAIA_TAP_URLS if s != primary] if TAP_FAILOVER else [])
    errors = []
    for k, server in enumerate(order):
        last_mirror = k == len(order) - 1
        budget = None if last_mirror else _TAP_PRIMARY_BUDGET
        try:
            tbl = _run_gaia_tap_on(query, server, what, budget)
            if VERIFY_ROW_COUNT and len(tbl) >= 1000 and not query.lstrip().upper().startswith('SELECT COUNT'):
                # the ESA archive's 2026-10 release changed its row limits without stating them: confirm the full
                # result arrived (same query, server-side count)
                c = _run_gaia_tap_on(f'SELECT COUNT(*) AS n FROM ({query}) AS sub', server, f'{what} (row count)', budget)
                n_true = int(np.asarray(c[c.colnames[0]])[0])
                if n_true != len(tbl):
                    raise RuntimeError(f'{what} on {server}: {len(tbl):,} rows returned but COUNT(*) = {n_true:,}; '
                                       f'refusing a truncated catalogue')
            LAST_TAP_SERVER[what] = server
            if k > 0:
                print(f'  {what}: served by {server} (failover from {order[0]})', flush=True)
            return tbl
        except RuntimeError as exc:
            if 'refusing a truncated catalogue' in str(exc):
                raise                                   # a limit problem, not a mirror outage
            errors.append(f'{server}: {exc}')
            if not last_mirror:
                print(f'  {what}: {server} failed within {_TAP_PRIMARY_BUDGET}s; failing over to {order[k + 1]}', flush=True)
    raise RuntimeError(f'{what} failed on all Gaia TAP mirrors: ' + ' | '.join(errors))


def _run_gaia_tap_on(query, server, what='Gaia query', budget=None):
    """
    One mirror.  Each attempt runs in a daemon thread with a hard wall-clock cap (a hung TAP socket otherwise blocks
    for hours), with retries and back-off.  budget (s): total wall-clock allowance (attempts are capped to fit);
    None = _TAP_RETRIES attempts of _TAP_TIMEOUT.
    """
    import threading, time, queue as _q
    t_start = time.time()

    def _once():
        if GAIA_TAP_URLS[server] is None:
            from astroquery.gaia import Gaia
            Gaia.ROW_LIMIT = -1
            job = Gaia.launch_job_async(query, dump_to_file=False, verbose=False)
        elif server in TAP_SYNC_SERVERS:
            return _tap_sync_votable(GAIA_TAP_URLS[server].rstrip('/') + '/sync', query, _TAP_TIMEOUT)
        else:
            from astroquery.utils.tap.core import TapPlus
            job = TapPlus(url=GAIA_TAP_URLS[server], verbose=False).launch_job_async(
                query, maxrec=GAIA_MAXREC, dump_to_file=False, verbose=False)
        return job.get_results()

    last = None
    for attempt in range(_TAP_RETRIES):
        cap = _TAP_TIMEOUT if budget is None else budget - (time.time() - t_start)
        if cap <= 5:
            break
        cap = min(cap, _TAP_TIMEOUT)
        out = _q.Queue(maxsize=1)
        def _worker():
            try:
                out.put(('ok', _once()))
            except Exception as exc:          # noqa: BLE001
                out.put(('err', exc))
        threading.Thread(target=_worker, daemon=True).start()
        try:
            status, payload = out.get(timeout=cap)
        except _q.Empty:
            status, payload = 'err', TimeoutError(f'{what} timed out after {cap:.0f}s')
        if status == 'ok':
            n = len(payload)
            if n in (100_000, 2_000, 3_000_000, GAIA_MAXREC):
                raise RuntimeError(f'{what} returned exactly {n} rows — a TAP output limit, '
                                   f'not the true count; refusing a truncated catalogue')
            return payload
        last = payload
        if attempt < _TAP_RETRIES - 1:
            wait = 20 * (attempt + 1)
            if budget is not None and time.time() - t_start + wait > budget - 5:
                break
            print(f'  {what} on {server} failed ({payload}); retry {attempt + 2}/{_TAP_RETRIES} '
                  f'in {wait}s', flush=True)
            time.sleep(wait)
    raise RuntimeError(f'{what} failed on {server} after {attempt + 1} attempt(s) '
                       f'({time.time() - t_start:.0f}s): {last}') from last


_GAIA_BOOL_COLS = frozenset({
    'duplicated_source', 'in_qso_candidates', 'in_galaxy_candidates', 'in_andromeda_survey', 'has_xp_continuous',
    'has_xp_sampled', 'has_rvs', 'has_epoch_photometry', 'has_epoch_rv', 'has_mcmc_gspphot', 'has_mcmc_msc'})


def sanitize_bool_cols(df):
    """
    Normalise Gaia boolean flags (in_qso_candidates, in_galaxy_candidates,
    has_xp_*, ...) to numpy bool, whichever mirror or cache they came from.

    ESA returns real booleans; Heidelberg (DaCHS) returns 0/1 int16; CSV
    round-trips can leave 'True'/'False' strings, for which a plain
    astype(bool) would turn 'False' into True.  Missing values → False, the
    same convention as bp3m (fillna(False).astype(bool)).
    """
    for col in df.columns:
        # name prefixes plus the full gaiadr3.gaia_source boolean list: 'duplicated_source' was left as int 0/1 from
        # Heidelberg but bool from ESA (mirror round-trip test 2026-10-18)
        if not (col.startswith('in_') or col.startswith('has_') or col in _GAIA_BOOL_COLS):
            continue
        v = df[col]
        # string-like (object or pandas' str dtype): parse, never astype(bool)
        if not (pd.api.types.is_bool_dtype(v) or pd.api.types.is_numeric_dtype(v)):
            v = v.map(lambda x: str(x).strip().lower() in ('true', '1', 't')
                      if x is not None and x == x else False)
        df[col] = v.fillna(False).astype(bool).to_numpy()
    return df


def _query_gaia_dr3(ra_deg, dec_deg, radius_deg, tap_server=None):
    """
    TAP cone search on gaiadr3.gaia_source.  Returns a raw astropy Table.
    Stars without a 5- or 6-parameter astrometric solution are excluded so
    the result is limited to sources with proper motions and parallax.
    """
    query = f"""
    SELECT source_id, ra, dec,
           pmra, pmra_error, pmdec, pmdec_error, pmra_pmdec_corr,
           parallax, parallax_error, parallax_pmra_corr, parallax_pmdec_corr,
           phot_g_mean_mag, phot_g_mean_flux, phot_g_mean_flux_error,
           phot_bp_mean_mag, phot_bp_mean_flux, phot_bp_mean_flux_error,
           phot_rp_mean_mag, phot_rp_mean_flux, phot_rp_mean_flux_error,
           bp_rp, ruwe,
           phot_bp_rp_excess_factor, astrometric_excess_noise_sig,
           ipd_frac_multi_peak, classprob_dsc_combmod_galaxy,
           ipd_gof_harmonic_amplitude, visibility_periods_used,
           phot_bp_n_blended_transits, phot_rp_n_blended_transits, phot_bp_n_obs, phot_rp_n_obs,
           nu_eff_used_in_astrometry, pseudocolour, ecl_lat, astrometric_params_solved,
           pseudocolour_error, parallax_pseudocolour_corr, pmra_pseudocolour_corr, pmdec_pseudocolour_corr
    FROM gaiadr3.gaia_source
    WHERE CONTAINS(
        POINT('ICRS', ra, dec),
        CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f})
    ) = 1
    AND astrometric_params_solved >= 31
    """

    print(f'  Querying Gaia DR3 ({tap_server or DEFAULT_GAIA_TAP}): centre '
          f'({ra_deg:.4f}, {dec_deg:.4f}), r = {radius_deg * 60:.1f} arcmin...', flush=True)
    return _run_gaia_tap(query, tap_server, what='Gaia DR3 cone search')


def _standardise_gaia_df(tbl):
    """
    Convert a raw Gaia TAP Table to the DataFrame column layout that
    compute_kinematics() expects.  Computes magnitude errors from fluxes.
    """
    import math
    df = tbl.to_pandas()
    df.columns = [c.lower() for c in df.columns]    # mirrors differ in column-name case
    df = sanitize_bool_cols(df)
    _c = 2.5 / math.log(10)

    for flux_col, ferr_col, err_col in [
        ('phot_g_mean_flux',  'phot_g_mean_flux_error',  'gmag_error'),
        ('phot_bp_mean_flux', 'phot_bp_mean_flux_error', 'bpmag_error'),
        ('phot_rp_mean_flux', 'phot_rp_mean_flux_error', 'rpmag_error'),
    ]:
        flux = df[flux_col].to_numpy(dtype=float)
        ferr = df[ferr_col].to_numpy(dtype=float)
        with np.errstate(invalid='ignore', divide='ignore'):
            df[err_col] = np.where(flux > 0, _c * ferr / flux, np.nan)

    df['bp_rp_error'] = np.sqrt(df['bpmag_error']**2 + df['rpmag_error']**2)
    df = df.rename(columns={
        'phot_g_mean_mag':  'gmag',
        'phot_bp_mean_mag': 'bpmag',
        'phot_rp_mean_mag': 'rpmag',
    })
    drop_cols = [c for c in df.columns if 'flux' in c]
    return df.drop(columns=drop_cols, errors='ignore')


def query_gaia_qso_candidates(ra_deg, dec_deg, radius_deg, cache_path, redownload=False,
                              gmag_max=20.5, tap_server=None):
    """
    Download Gaia DR3 QSO candidates within radius_deg of (ra_deg, dec_deg).

    Filters on the native in_qso_candidates flag with quality cuts:
    ruwe < 1.4, ipd_gof_harmonic_amplitude < 0.2, G < gmag_max (default 20.5; fit.py passes --qso-gmax).
    Results are cached at cache_path (gzipped CSV).
    """
    need_download = redownload or not os.path.exists(cache_path)
    if need_download and _rel.is_dr4():
        df = _query_qso_dr4(ra_deg, dec_deg, radius_deg, gmag_max)
        df.to_csv(cache_path, index=False, compression='gzip')
        print(f'  DR4 local: {len(df):,} QSO candidates → {os.path.basename(cache_path)}')
        return apply_parallax_zeropoint(df, gcol='phot_g_mean_mag', what='QSO candidates')

    if not need_download:
        print(f'  Loading cached QSO candidates: {os.path.basename(cache_path)}')
        df = sanitize_bool_cols(pd.read_csv(cache_path))
        missing = _QSO_REQUIRED_COLS - set(df.columns)
        if missing:
            print(f'  Cache missing columns: {sorted(missing)} — re-downloading...')
            need_download = True
        else:
            return apply_parallax_zeropoint(df, gcol='phot_g_mean_mag', what='QSO candidates')

    # in_qso_candidates is a boolean whose ADQL literal differs between mirrors
    # ('True' on ESA, 1 on DaCHS); joining gaiadr3.qso_candidates is equivalent
    # (the flag marks membership of that table) and portable.
    query = f"""
    SELECT g.source_id, g.ra, g.dec,
           g.pmra, g.pmdec, g.pmra_error, g.pmdec_error, g.pmra_pmdec_corr,
           g.parallax, g.parallax_error, g.parallax_pmra_corr, g.parallax_pmdec_corr,
           g.phot_g_mean_mag, g.phot_g_mean_flux, g.phot_g_mean_flux_error,
           g.phot_bp_mean_mag, g.phot_bp_mean_flux, g.phot_bp_mean_flux_error,
           g.phot_rp_mean_mag, g.phot_rp_mean_flux, g.phot_rp_mean_flux_error,
           g.ruwe, g.nu_eff_used_in_astrometry, g.pseudocolour, g.ecl_lat,
           g.astrometric_params_solved
    FROM gaiadr3.gaia_source AS g
    JOIN gaiadr3.qso_candidates AS q ON q.source_id = g.source_id
    WHERE CONTAINS(
        POINT('ICRS', g.ra, g.dec),
        CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f})
    ) = 1
    AND g.astrometric_params_solved >= 31
    AND g.pmra IS NOT NULL
    AND g.pmdec IS NOT NULL
    AND g.parallax IS NOT NULL
    AND g.ruwe < 1.4
    AND g.ipd_gof_harmonic_amplitude < 0.2
    AND g.phot_g_mean_mag < {gmag_max:.2f}
    """

    print(f'  Querying Gaia DR3 QSO candidates ({tap_server or DEFAULT_GAIA_TAP}): centre '
          f'({ra_deg:.4f}, {dec_deg:.4f}), r = {radius_deg:.1f}°...', flush=True)
    df = _run_gaia_tap(query, tap_server, what='Gaia QSO-candidate query').to_pandas()
    df.columns = [c.lower() for c in df.columns]
    df = sanitize_bool_cols(df)

    import math
    _c = 2.5 / math.log(10)
    for flux_col, ferr_col, err_col in [
        ('phot_g_mean_flux',  'phot_g_mean_flux_error',  'phot_g_mean_mag_error'),
        ('phot_bp_mean_flux', 'phot_bp_mean_flux_error', 'phot_bp_mean_mag_error'),
        ('phot_rp_mean_flux', 'phot_rp_mean_flux_error', 'phot_rp_mean_mag_error'),
    ]:
        flux = df[flux_col].to_numpy(dtype=float)
        ferr = df[ferr_col].to_numpy(dtype=float)
        with np.errstate(invalid='ignore', divide='ignore'):
            df[err_col] = np.where(flux > 0, _c * ferr / flux, np.nan)
    df = df.drop(columns=[c for c in df.columns if 'flux' in c], errors='ignore')

    df.to_csv(cache_path, index=False, compression='gzip')
    print(f'  Downloaded {len(df):,} QSO candidates → {os.path.basename(cache_path)}')
    return apply_parallax_zeropoint(df, gcol='phot_g_mean_mag', what='QSO candidates')


def crf3_flags(source_ids, ra_deg=None, dec_deg=None, radius_deg=None, path=None, tap_server=None):
    """
    Boolean mask: source is in Gaia-CRF3 (gaiadr3.agn_cross_id, the DR3 sources cross-matched
    to external AGN catalogues).  ~99% pure and nearly complete for G < 21 QSOs in Gaia; used
    with MILLIQUAS as the high-purity QSO flag of the joint likelihood.
    Reads the all-sky id list (config.CRF3_IDS_PATH) or, if missing, queries the cone.
    """
    from config import CRF3_IDS_PATH
    if _rel.is_dr4():
        return _crf4_flags_dr4(source_ids)
    path = path or CRF3_IDS_PATH
    sid = np.asarray(source_ids, dtype=np.int64)
    if path and os.path.exists(path):
        ids = np.load(path)
        src = f'{len(ids):,} all-sky ids'
    else:
        if ra_deg is None:
            raise FileNotFoundError(f'CRF3 id list {path} missing and no cone given')
        q = (f"SELECT a.source_id FROM gaiadr3.agn_cross_id AS a JOIN gaiadr3.gaia_source AS g "
             f"ON g.source_id = a.source_id WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
             f"CIRCLE('ICRS', {ra_deg}, {dec_deg}, {radius_deg}))")
        ids = np.asarray(_run_gaia_tap(q, tap_server, 'CRF3 cone')['source_id'], dtype=np.int64)
        src = f'cone query ({len(ids):,} ids)'
    out = np.isin(sid, ids)
    print(f'  CRF3 (agn_cross_id) cross-match: {out.sum():,} / {len(sid):,} sources  [{src}]')
    return out


def crossmatch_milliquas(gaia_ra, gaia_dec, milliquas_path=None,
                          match_radius_arcsec=1.5):
    """
    Cross-match Gaia positions with the MILLIQUAS catalog using a 3-D
    unit-vector KD-tree (exact great-circle distances for small angles).

    Parameters
    ----------
    gaia_ra, gaia_dec   : (N,) degrees
    milliquas_path      : path to milliquas.fits; defaults to MILLIQUAS_PATH
    match_radius_arcsec : matching radius (default 1.5 arcsec)

    Returns
    -------
    matched : (N,) bool — True where a MILLIQUAS counterpart is found
    """
    from astropy.io import fits
    from scipy.spatial import cKDTree

    if milliquas_path is None:
        milliquas_path = MILLIQUAS_PATH

    print(f'  Loading MILLIQUAS from {os.path.basename(milliquas_path)}...')
    with fits.open(milliquas_path) as hdul:
        mq_ra  = hdul[1].data['RA'].astype(np.float64)
        mq_dec = hdul[1].data['DEC'].astype(np.float64)
    print(f'  {len(mq_ra):,} MILLIQUAS sources loaded')

    def _xyz(ra_deg, dec_deg):
        ra  = np.deg2rad(np.asarray(ra_deg,  dtype=np.float64))
        dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
        cd  = np.cos(dec)
        return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])

    gaia_xyz = _xyz(gaia_ra,  gaia_dec)
    mq_xyz   = _xyz(mq_ra,    mq_dec)

    tree    = cKDTree(mq_xyz)
    r_rad   = np.deg2rad(match_radius_arcsec / 3600.0)
    r_chord = 2.0 * np.sin(r_rad / 2.0)   # chord length ≈ θ for small angles

    dists, _ = tree.query(gaia_xyz, k=1, distance_upper_bound=r_chord * 1.01)
    return dists <= r_chord


def measure_pm_systematic(qso_df, min_qsos=20,
                           parallax_nsigma=3.0, pm_nsigma=3.0, n_iter=10):
    """
    Inverse-variance weighted mean PM of QSO candidates, with two-stage cleaning.

    Stage 1 — parallax cut: removes sources with |parallax| / parallax_error >
    parallax_nsigma.  True QSOs are at cosmological distances (parallax ≈ 0);
    stars with significantly non-zero parallax are rejected here.

    Stage 2 — iterative PM sigma-clipping: compute the inverse-variance
    weighted mean (mu_ra, mu_dec), remove sources where
    |pmra − mu_ra| / pmra_error > pm_nsigma or
    |pmdec − mu_dec| / pmdec_error > pm_nsigma, then repeat until convergence.
    Clipping relative to the running mean avoids biasing the result toward zero.

    Returns
    -------
    dict with keys:
        delta_pmra, delta_pmdec : float or None (None if < min_qsos survived)
        sigma_pmra, sigma_pmdec : float or None
        n_kept                  : int  — QSOs surviving all cleaning
        n_raw                   : int  — total rows in qso_df
        mask_valid              : (N,) bool — finite PM + error
        mask_plx_kept           : (N,) bool — survived parallax cut
        mask_kept               : (N,) bool — survived all cleaning
        parallax_nsigma, pm_nsigma : floats (echoed for plot labels)
    """
    N     = len(qso_df)
    pmra  = qso_df['pmra'].to_numpy(dtype=float)
    pmdec = qso_df['pmdec'].to_numpy(dtype=float)
    e_ra  = qso_df['pmra_error'].to_numpy(dtype=float)
    e_dec = qso_df['pmdec_error'].to_numpy(dtype=float)

    ok = (np.isfinite(pmra) & np.isfinite(pmdec)
          & np.isfinite(e_ra) & np.isfinite(e_dec)
          & (e_ra > 0) & (e_dec > 0))

    # Stage 1: parallax consistency cut
    ok_plx = ok.copy()
    if 'parallax' in qso_df.columns and 'parallax_error' in qso_df.columns:
        plx    = qso_df['parallax'].to_numpy(dtype=float)
        e_plx  = qso_df['parallax_error'].to_numpy(dtype=float)
        plx_ok = np.isfinite(plx) & np.isfinite(e_plx) & (e_plx > 0)
        ok_plx = ok & (~plx_ok | (np.abs(plx) < parallax_nsigma * e_plx))

    def _no_result(mask_kept):
        return dict(
            delta_pmra=None, delta_pmdec=None,
            sigma_pmra=None, sigma_pmdec=None,
            n_kept=int(mask_kept.sum()), n_raw=N,
            mask_valid=ok, mask_plx_kept=ok_plx, mask_kept=mask_kept,
            parallax_nsigma=parallax_nsigma, pm_nsigma=pm_nsigma,
        )

    if ok_plx.sum() < min_qsos:
        return _no_result(ok_plx)

    # Stage 2: iterative PM sigma-clipping around the running mean
    mask = ok_plx.copy()
    for _ in range(n_iter):
        w_ra  = 1.0 / e_ra[mask]**2
        w_dec = 1.0 / e_dec[mask]**2
        mu_ra  = np.sum(w_ra  * pmra[mask])  / np.sum(w_ra)
        mu_dec = np.sum(w_dec * pmdec[mask]) / np.sum(w_dec)

        chi_ra  = np.abs(pmra  - mu_ra)  / e_ra
        chi_dec = np.abs(pmdec - mu_dec) / e_dec
        new_mask = ok_plx & (chi_ra < pm_nsigma) & (chi_dec < pm_nsigma)
        if new_mask.sum() == mask.sum():
            break
        if new_mask.sum() < min_qsos:
            break
        mask = new_mask

    if mask.sum() < min_qsos:
        return _no_result(mask)

    w_ra  = 1.0 / e_ra[mask]**2
    w_dec = 1.0 / e_dec[mask]**2
    delta_pmra  = float(np.sum(w_ra  * pmra[mask])  / np.sum(w_ra))
    delta_pmdec = float(np.sum(w_dec * pmdec[mask]) / np.sum(w_dec))
    sigma_pmra  = float(np.sqrt(1.0 / np.sum(w_ra)))
    sigma_pmdec = float(np.sqrt(1.0 / np.sum(w_dec)))

    return dict(
        delta_pmra=delta_pmra, delta_pmdec=delta_pmdec,
        sigma_pmra=sigma_pmra, sigma_pmdec=sigma_pmdec,
        n_kept=int(mask.sum()), n_raw=N,
        mask_valid=ok, mask_plx_kept=ok_plx, mask_kept=mask,
        parallax_nsigma=parallax_nsigma, pm_nsigma=pm_nsigma,
    )


def build_qso_obs_arrays(qso_clean_df):
    """
    Build kinematic + photometric arrays from a cleaned QSO DataFrame.

    Rows with non-finite PM or parallax are silently dropped.

    Returns
    -------
    y_obs_qso   : (M, 3)    [pmra, pmdec, parallax] in mas(/yr)
    S_obs_qso   : (M, 3, 3) raw per-source measurement covariances
    gmags_qso   : (M,)      G magnitudes (NaN where unavailable)
    bpmags_qso  : (M,)      BP magnitudes
    rpmags_qso  : (M,)      RP magnitudes
    gmag_errs   : (M,)      G magnitude errors (NaN where unavailable)
    bpmag_errs  : (M,)      BP magnitude errors
    rpmag_errs  : (M,)      RP magnitude errors
    """
    df = qso_clean_df.copy()
    ok = (np.isfinite(df['pmra'].to_numpy(dtype=float)) &
          np.isfinite(df['pmdec'].to_numpy(dtype=float)) &
          np.isfinite(df['parallax'].to_numpy(dtype=float)))
    df = df[ok].reset_index(drop=True)
    M = len(df)

    pmra  = df['pmra'].to_numpy(dtype=float)
    pmdec = df['pmdec'].to_numpy(dtype=float)
    plx   = df['parallax'].to_numpy(dtype=float)
    e_ra  = df['pmra_error'].to_numpy(dtype=float)
    e_dec = df['pmdec_error'].to_numpy(dtype=float)
    e_plx = df['parallax_error'].to_numpy(dtype=float)

    y_obs_qso = np.column_stack([pmra, pmdec, plx])

    S = np.zeros((M, 3, 3))
    S[:, 0, 0] = e_ra**2
    S[:, 1, 1] = e_dec**2
    S[:, 2, 2] = e_plx**2

    for (i, j), col in [((0, 1), 'pmra_pmdec_corr'),
                         ((0, 2), 'parallax_pmra_corr'),
                         ((1, 2), 'parallax_pmdec_corr')]:
        if col in df.columns:
            c = df[col].to_numpy(dtype=float)
            c = np.where(np.isfinite(c), c, 0.0)
            ei = e_ra if i == 0 else e_dec
            ej = e_plx if j == 2 else e_dec
            S[:, i, j] = ei * ej * c
            S[:, j, i] = S[:, i, j]

    def _col(name, fallback=np.nan):
        return (df[name].to_numpy(dtype=float) if name in df.columns
                else np.full(M, fallback))

    gmags_qso  = _col('phot_g_mean_mag')
    bpmags_qso = _col('phot_bp_mean_mag')
    rpmags_qso = _col('phot_rp_mean_mag')
    gmag_errs  = _col('phot_g_mean_mag_error')
    bpmag_errs = _col('phot_bp_mean_mag_error')
    rpmag_errs = _col('phot_rp_mean_mag_error')

    return y_obs_qso, S, gmags_qso, bpmags_qso, rpmags_qso, gmag_errs, bpmag_errs, rpmag_errs


def compute_qso_surface_density(n_milliquas_clean, n_gaia_all, qso_radius_deg):
    """
    Geometric mean of MILLIQUAS (lower bound) and Gaia candidate (upper bound)
    QSO surface densities in QSOs per deg².

    MILLIQUAS-confirmed sources give a lower bound (high purity, incomplete).
    Gaia in_qso_candidates give an upper bound (complete but ~50% contaminated).
    """
    area = np.pi * float(qso_radius_deg)**2
    rho_lower = max(n_milliquas_clean, 0) / area
    rho_upper = max(n_gaia_all, 0) / area
    return float(np.sqrt(rho_lower * rho_upper))


def register_custom_field(field, values):
    """
    Register a field that is not in the LVD (e.g. a synthetic test field).

    *values* uses LVD column names (ra, dec, rhalf[_em/_ep], ellipticity[...],
    position_angle[...], distance[...], pmra[...], pmdec[...], vlos_sigma[...]).
    Returns a one-row LVD-shaped DataFrame; LVD_TRANSLATION[field] is set so that
    load_field_priors / get_radec_center run their normal code on it.
    """
    cols = ['key', 'name', 'ra', 'dec']
    for base in ('rhalf', 'rcore', 'rad_sersic', 'ellipticity', 'position_angle',
                 'distance', 'pmra', 'pmdec', 'vlos_sigma', 'metallicity'):
        cols += [base, f'{base}_em', f'{base}_ep']
    cols += ['vlos_sigma_ul']
    key = f'custom_{field}'
    row = {c: np.nan for c in cols}
    row.update({k: v for k, v in values.items() if k in row})
    row['key'], row['name'] = key, field
    LVD_TRANSLATION[field] = key
    return pd.DataFrame([row])


def load_gaia_data(field, lvd_df=None, search_radius_deg=None, redownload=False,
                   apply_quality=True, tap_server=None, csv_path=None):
    """
    Load Gaia DR3 data for *field*, using a local cache when available.

    Search radius defaults to GAIA_BG_RADIUS_FACTOR × rhalf (from the LVD
    catalog), clamped to [GAIA_MIN_RADIUS_DEG, GAIA_MAX_RADIUS_DEG].  This
    is large enough to include a generous background population without
    relying on any kinematic cuts to define it.

    No fallback (2026-10-17): a failed download is a hard error, and a cache lacking any column the corrections
    need (_GAIA_EXPECTED_COLS: quality cuts, L21 zero point, 6p conditioning, strict cuts) is re-downloaded; if
    the fresh download still lacks one, that is a hard error too.  Production uses only the data it expects.
    Applies the RUWE < RUWE_MAX (default 1.4) quality cut before returning.
    """
    if csv_path is not None:
        # Prepared catalogue (e.g. a synthetic field) in the cache's column layout.
        df = sanitize_bool_cols(pd.read_csv(csv_path))
        missing = _GAIA_REQUIRED_COLS - set(df.columns)
        if missing:
            raise ValueError(f'{csv_path} lacks columns {sorted(missing)}')
        print(f'  Loaded {len(df):,} sources from {csv_path}')
        if 'ruwe' in df.columns:
            df = df[df['ruwe'] < RUWE_MAX].reset_index(drop=True)
        df = _drop_no_g(df)
        df = apply_parallax_zeropoint(df, what='field stars')
        df = condition_6p_on_colour(df, what='field stars')
        return apply_bright_frame_correction(apply_quality_cuts(df) if apply_quality else df)

    # Cache lives in the field's output folder for a self-contained run.
    gaia_dir = os.path.join('gal_fitting_results', field)
    os.makedirs(gaia_dir, exist_ok=True)

    if search_radius_deg is None:
        search_radius_deg = _auto_search_radius_deg(field, lvd_df)
    radius_arcmin = search_radius_deg * 60.0
    cache_name    = f'{_rel.tag()}_{radius_arcmin:.0f}arcmin.csv.gz'          # dr3: the frozen name
    cache_path    = os.path.join(gaia_dir, cache_name)

    need_download = redownload or not os.path.exists(cache_path)

    if not need_download:
        print(f'  Loading cached Gaia data: {cache_name}')
        df = sanitize_bool_cols(pd.read_csv(cache_path))
        missing = (_GAIA_EXPECTED_COLS_DR4 if _rel.is_dr4() else _GAIA_EXPECTED_COLS) - set(df.columns)
        if missing:
            print(f'  Cache missing columns: {sorted(missing)} — re-downloading...')
            need_download = True

    if need_download and _rel.is_dr4():
        ra_c, dec_c = _get_field_center(field, lvd_df)
        df = _load_gaia_dr4_local(ra_c, dec_c, search_radius_deg, cache_path)
        need_download = False
    if need_download:
        try:
            ra_c, dec_c = _get_field_center(field, lvd_df)
            tbl = _query_gaia_dr3(ra_c, dec_c, search_radius_deg, tap_server=tap_server)
            df  = _standardise_gaia_df(tbl)
        except Exception as exc:
            raise RuntimeError(f'Gaia DR3 download failed for field "{field}" ({exc}); no fallback '
                               f'(cache {cache_path} absent or incomplete).  Retry when the TAP service responds.') from exc
        missing = _GAIA_EXPECTED_COLS - set(df.columns)
        if missing:
            raise RuntimeError(f'Gaia DR3 download for "{field}" lacks expected columns {sorted(missing)}')
        df.to_csv(cache_path, index=False, compression='gzip')
        with open(cache_path + '.source', 'w') as fh:
            fh.write(f"mirror {LAST_TAP_SERVER.get('Gaia DR3 cone search', '?')}\n")
        print(f'  Downloaded {len(df):,} stars → {cache_path} '
              f"(mirror {LAST_TAP_SERVER.get('Gaia DR3 cone search', '?')})")

    if 'ruwe' in df.columns:
        n_before = len(df)
        _rmax = _rel.cut('ruwe_max') if _rel.is_dr4() else RUWE_MAX
        if _rmax is None:      # DR4 cuts file says "ruwe_max": null (user 12-02: no RUWE cut in DR4; gof_al replaces it)
            print(f'  DR4: no RUWE cut (ruwe_max = null in --dr4-cuts); {n_before:,} stars')
        else:
            df = df[df['ruwe'] < _rmax].reset_index(drop=True)
            print(f'  RUWE < {_rmax:g}: {len(df):,} / {n_before:,} stars kept')
    df = _drop_no_g(df)
    df = apply_parallax_zeropoint(df, what='field stars')
    df = condition_6p_on_colour(df, what='field stars')
    if apply_quality:
        df = apply_quality_cuts(df)
    # last: apply_quality_cuts restores unconditioned 6p astrometry for C* rescues, which would undo an earlier correction
    return apply_bright_frame_correction(df)


APPLY_PARALLAX_ZP = True        # fit.py sets this from --no-parallax-zp
BRIGHT_FRAME = None             # fit.py --bright-frame-correction: None (off; r4 / r4p) or 'cgb21' (user 11-04, LAB_NOTEBOOK 11-04)
# Cantat-Gaudin & Brandt 2021 (A&A 649, A124) Table 1: spin (µas/yr) of the Gaia EDR3/DR3 bright (G < 13) reference frame,
# rows (G_min, G_max, omega_X, omega_Y, omega_Z); transcribed from arXiv:2103.07432v1, checked against their Appendix A function.
_CGB21 = np.array([[0.0, 9.0, 18.4, 33.8, -11.3], [9.0, 9.5, 14.0, 30.7, -19.4], [9.5, 10.0, 12.8, 31.4, -11.8],
                   [10.0, 10.5, 13.6, 35.7, -10.5], [10.5, 11.0, 16.2, 50.0, 2.1], [11.0, 11.5, 19.4, 59.9, 0.2],
                   [11.5, 11.75, 21.8, 64.2, 1.0], [11.75, 12.0, 17.7, 65.6, -1.9], [12.0, 12.25, 21.3, 74.8, 2.1],
                   [12.25, 12.5, 25.7, 73.6, 1.0], [12.5, 12.75, 27.3, 76.6, 0.5], [12.75, 13.0, 34.9, 68.9, -2.9]])


def bright_frame_delta(ra, dec, g):
    """CG&B 2021 Eq. 5: (DR3 - ICRF) proper-motion offset (mas/yr) of each source; zero for G >= 13 or non-finite G."""
    g = np.asarray(g, float); w = np.zeros((len(g), 3))
    for gmin, gmax, wx, wy, wz in _CGB21:
        s = (g >= gmin) & (g < gmax); w[s] = (wx, wy, wz)
    a = np.radians(np.asarray(ra, float)); d = np.radians(np.asarray(dec, float))
    dra = -np.sin(d) * np.cos(a) * w[:, 0] - np.sin(d) * np.sin(a) * w[:, 1] + np.cos(d) * w[:, 2]
    dde = np.sin(a) * w[:, 0] - np.cos(a) * w[:, 1]
    return dra / 1e3, dde / 1e3


# ab_1120 (gaia-sys 11-18, S22 d / S27; user-approved (iii)): OC-calibrated residual spins on top of CG&B21, referenced to G >= 14.5 members
# (checks_1117/gh/s14i/s22_joint.log, J2 all-OC fit, µas/yr): extra spin at G < 13 and a ramp spin x (14.5 - G)/1.5 at 13 <= G < 14.5.
_J2_EXTRA = np.array([6.7, 12.6, -11.0]); _J2_RAMP = np.array([-19.0, -3.1, -4.1])


def j2_extra_delta(ra, dec, g):
    """J2 residual (DR3 - ICRF) PM offset (mas/yr) on top of CG&B21; zero for G >= 14.5 or non-finite G."""
    g = np.asarray(g, float); gg = np.where(np.isfinite(g), g, 99.0)
    w = (gg < 13)[:, None] * _J2_EXTRA[None] + (((gg >= 13) & (gg < 14.5)) * np.clip((14.5 - gg) / 1.5, 0, 1))[:, None] * _J2_RAMP[None]
    a = np.radians(np.asarray(ra, float)); d = np.radians(np.asarray(dec, float))
    dra = -np.sin(d) * np.cos(a) * w[:, 0] - np.sin(d) * np.sin(a) * w[:, 1] + np.cos(d) * w[:, 2]
    dde = np.sin(a) * w[:, 0] - np.cos(a) * w[:, 1]
    return dra / 1e3, dde / 1e3


def apply_bright_frame_correction(df, gcol='gmag', what='field stars'):
    """
    BRIGHT_FRAME == 'cgb21': subtract the Cantat-Gaudin & Brandt (2021) bright-frame spin from the proper motions of G < 13
    sources (pm_ICRF = pm_DR3 - delta; raw values kept in pmra_preframe / pmdec_preframe).  The HR24 open clusters measure
    the same spin relative to their faint members (checks_1104/spin, LAB_NOTEBOOK 11-04); the kernel-v3 real4 calibration
    inputs carry this correction.  Applied last in load_gaia_data (after the 6p conditioning and quality cuts).
    """
    if BRIGHT_FRAME is None or 'pmra_preframe' in df.columns:
        return df
    if BRIGHT_FRAME not in ('cgb21', 'cgb21j2'):
        raise ValueError(f'unknown bright-frame correction {BRIGHT_FRAME!r}')
    dra, dde = bright_frame_delta(df['ra'], df['dec'], df[gcol])
    if BRIGHT_FRAME == 'cgb21j2':
        _ja, _jd = j2_extra_delta(df['ra'], df['dec'], df[gcol]); dra = np.asarray(dra) + _ja; dde = np.asarray(dde) + _jd
        print(f'  + J2 residual spins (OC-calibrated, S22): {int(np.sum((_ja != 0) | (_jd != 0))):,} sources with G < 14.5')
    hit = (dra != 0) | (dde != 0)
    df = df.copy()
    df['pmra_preframe'] = df['pmra']; df['pmdec_preframe'] = df['pmdec']
    df['pmra'] = df['pmra'] - dra; df['pmdec'] = df['pmdec'] - dde
    amp = np.hypot(dra, dde)[hit] * 1e3
    print(f'  Bright-frame correction (Cantat-Gaudin & Brandt 2021) applied to {hit.sum():,}/{len(df):,} {what} with G < 13'
          + (f': |Δµ| median {np.median(amp):.1f}, max {amp.max():.1f} µas/yr' if hit.any() else ''))
    return df
CONDITION_6P = True             # fit.py sets this from --pseudocolour-conditioning
CONDITION_6P_MODE = 'mean-preserving'   # exact per-bin weighted-mean preservation (2026-10-21); 'median-centred' = the
                                        # r2 behaviour (median-Δν centring only); 'full' shifts the 6p mean (reference-dependent)
NU_FORMULA_SCATTER = 0.02       # µm⁻¹: scatter of ν_eff(BP−RP) about the true effective wavenumber


def nu_eff_from_bp_rp(bp_rp):
    """Effective wavenumber (µm⁻¹) from BP−RP, Lindegren et al. (2021, A&A 649, A2):
    ν = 1.76 − (1.61/π) atan(0.531 (BP−RP))."""
    return 1.76 - (1.61 / np.pi) * np.arctan(0.531 * np.asarray(bp_rp, float))


def condition_6p_on_colour(df, what='sources'):
    """
    Six-parameter solutions fit the pseudocolour together with the astrometry, so their PM and
    parallax errors are correlated with the pseudocolour error.  Condition (pmra, pmdec, parallax)
    on the photometric colour, ν_phot = ν_eff(BP−RP) with variance (dν/dC σ_C)² + NU_FORMULA_SCATTER²:
        x_c = x − C_xν / (σ_ν² + σ_p²) · (ν_pseudo − ν_phot),   C_c = C − C_xν C_νx / (σ_ν² + σ_p²).
    (Lindegren+2021 recommend external colour information for 6p sources.)  In the member samples
    the PM residual tracks ν_pseudo − ν_phot at 0.6–0.8 mas/yr per µm⁻¹ in µδ (5.7–12.9σ).
    Raw values are kept as <col>_raw.  Needs the pseudocolour correlation columns (re-download).
    """
    need = ['pseudocolour', 'pseudocolour_error', 'parallax_pseudocolour_corr', 'pmra_pseudocolour_corr',
            'pmdec_pseudocolour_corr', 'astrometric_params_solved', 'bp_rp']
    if _rel.is_dr4():
        print(f'  6p colour conditioning OFF for --release dr4 ({what}): the DR4 6p solutions already carry the colour '
              f'prior (HANDOFF §4.3)')
        return df
    if not CONDITION_6P:
        return df
    missing = [c for c in need if c not in df.columns]
    if missing:
        print(f'  WARNING: 6p pseudocolour conditioning skipped for {what} (columns {missing} missing; use --redownload)')
        return df
    df = df.copy()
    six = (df['astrometric_params_solved'].to_numpy() == 95)
    br = df['bp_rp'].to_numpy(float)
    ok = six & np.isfinite(br) & np.isfinite(df['pseudocolour'].to_numpy(float)) \
        & np.isfinite(df['pseudocolour_error'].to_numpy(float))
    for c in ('pmra', 'pmdec', 'parallax', 'pmra_error', 'pmdec_error', 'parallax_error',
              'pmra_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr'):
        df[c] = df[c].astype('float64')            # TAP returns some as float32; no lossy setitem
        df[c + '_raw'] = df[c]
    if not ok.any():
        return df
    idx = np.where(ok)[0]
    br_err = df['bp_rp_error'].to_numpy(float)[idx] if 'bp_rp_error' in df.columns else np.full(len(idx), 0.05)
    br_err = np.nan_to_num(br_err, nan=0.05)
    dnudc = -(1.61 / np.pi) * 0.531 / (1.0 + (0.531 * br[idx])**2)
    var_p = (dnudc * br_err)**2 + NU_FORMULA_SCATTER**2
    nu_ps = df['pseudocolour'].to_numpy(float)[idx]
    s_nu = df['pseudocolour_error'].to_numpy(float)[idx]
    nu_ref = nu_eff_from_bp_rp(br[idx])
    # Empirical calibration of the colour reference against this field's 5p stars: Gaia's own
    # nu_eff (computed from earlier photometry) differs from ν(DR3 BP−RP) by up to a few
    # 0.01 µm⁻¹ for faint stars, and an uncorrected offset shifts the mean 6p PM (slope × offset).
    five = (df['astrometric_params_solved'].to_numpy() == 31) & np.isfinite(br) \
        & np.isfinite(df['nu_eff_used_in_astrometry'].to_numpy(float))
    if five.sum() >= 50:
        g = df['gmag'].to_numpy(float) if 'gmag' in df.columns else df['phot_g_mean_mag'].to_numpy(float)
        off5 = df['nu_eff_used_in_astrometry'].to_numpy(float)[five] - nu_eff_from_bp_rp(br[five])
        cb, gb = np.array([-1, 0.5, 0.9, 1.2, 1.6, 2.2, 10]), np.array([0, 18.5, 19.5, 20.2, 30])
        glob_off = float(np.median(off5)); off = np.full(len(idx), glob_off)
        c5, g5 = br[five], g[five]; c6, g6 = br[idx], g[idx]
        for i in range(len(cb) - 1):
            for j in range(len(gb) - 1):
                in5 = (c5 >= cb[i]) & (c5 < cb[i + 1]) & (g5 >= gb[j]) & (g5 < gb[j + 1])
                in6 = (c6 >= cb[i]) & (c6 < cb[i + 1]) & (g6 >= gb[j]) & (g6 < gb[j + 1])
                if in5.sum() >= 20 and in6.any():
                    off[in6] = np.median(off5[in5])
        nu_ref = nu_ref + off
        var_p = var_p + (1.4826 * np.median(np.abs(off5 - glob_off)))**2 / max(five.sum() / 50.0, 1.0)
        cal = f'reference calibrated on {five.sum():,} 5p stars (global offset {glob_off:+.4f} µm⁻¹)'
    else:
        cal = 'reference uncalibrated (< 50 5p stars)'
    dnu = nu_ps - nu_ref
    if CONDITION_6P_MODE in ('mean-preserving', 'median-centred'):
        # Remove only the per-star coupling: subtract the median Δν of the 6p sources in each
        # colour x G bin, so the 6p mean PM is preserved in every CMD region.  The bulk shift of
        # the full version depends on the colour reference at the 0.02-0.05 µm⁻¹ level for faint
        # crowded stars (Leo I: 0.014 mas/yr in µδ between two references); any 6p mean offset is
        # left to the model (joint.build_joint_model pm6p_offset, constrained by the 5p members).
        g6 = (df['gmag'].to_numpy(float) if 'gmag' in df.columns else df['phot_g_mean_mag'].to_numpy(float))[idx]
        c6 = br[idx]
        cb, gb = np.array([-1, 0.5, 0.9, 1.2, 1.6, 2.2, 10]), np.array([0, 18.5, 19.5, 20.2, 30])
        med_all = float(np.median(dnu))
        centre = np.full(len(idx), med_all)
        for i in range(len(cb) - 1):
            for j in range(len(gb) - 1):
                m = (c6 >= cb[i]) & (c6 < cb[i + 1]) & (g6 >= gb[j]) & (g6 < gb[j + 1])
                if m.sum() >= 20:
                    centre[m] = np.median(dnu[m])
        dnu = dnu - centre
        cal = cal + '; mean-preserving (per-bin median Δν removed)'
    names = ['pmra', 'pmdec', 'parallax']
    x = np.column_stack([df[n].to_numpy(float)[idx] for n in names])
    e = np.column_stack([df[n + '_error'].to_numpy(float)[idx] for n in names])
    r_nu = np.column_stack([np.nan_to_num(df[f'{n}_pseudocolour_corr'].to_numpy(float)[idx]) for n in names])
    C_xnu = r_nu * e * s_nu[:, None]
    denom = s_nu**2 + var_p
    xc = x - C_xnu * (dnu / denom)[:, None]
    if CONDITION_6P_MODE == 'mean-preserving':
        # EXACT mean preservation (2026-10-21, LAB_NOTEBOOK 2.39): the median-Δν centring alone left a net mean shift
        # (per-star coefficients C_xν/denom vary and correlate with Δν; median ≠ mean) — Fornax: the 6p members moved
        # −14 ± 4 µas/yr in µα* relative to the 5p members.  Subtract the inverse-variance-weighted mean shift in each
        # colour x G bin (same bins; sources outside any ≥ 20-source bin form one group), so every bin's weighted mean
        # PM / parallax is unchanged while the per-star pseudocolour-correlated noise is still removed.
        sh = xc - x; wv = 1.0 / e**2
        grp = np.full(len(idx), -1)
        k_ = 0
        for i in range(len(cb) - 1):
            for j in range(len(gb) - 1):
                m = (c6 >= cb[i]) & (c6 < cb[i + 1]) & (g6 >= gb[j]) & (g6 < gb[j + 1])
                if m.sum() >= 20:
                    grp[m] = k_; k_ += 1
        for gv in np.unique(grp):
            m = grp == gv
            sh[m] -= np.sum(wv[m] * sh[m], 0) / np.sum(wv[m], 0)
        xc = x + sh
        cal = cal.replace('mean-preserving (per-bin median Δν removed)', 'mean-preserving (exact per-bin weighted mean)')
    C = np.zeros((len(idx), 3, 3))
    for i in range(3):
        C[:, i, i] = e[:, i]**2
    pairs = {(0, 1): 'pmra_pmdec_corr', (0, 2): 'parallax_pmra_corr', (1, 2): 'parallax_pmdec_corr'}
    for (i, j), col in pairs.items():
        C[:, i, j] = C[:, j, i] = np.nan_to_num(df[col].to_numpy(float)[idx]) * e[:, i] * e[:, j]
    Cc = C - np.einsum('ni,nj->nij', C_xnu, C_xnu) / denom[:, None, None]
    ec = np.sqrt(np.clip(np.einsum('nii->ni', Cc), 1e-12, None))
    rows = df.index[idx]
    for k, n in enumerate(names):
        df.loc[rows, n] = xc[:, k]
        df.loc[rows, n + '_error'] = ec[:, k]
    for (i, j), col in pairs.items():
        df.loc[rows, col] = Cc[:, i, j] / (ec[:, i] * ec[:, j])
    shift = xc - x
    print(f'  6p pseudocolour conditioning ({what}): {len(idx):,} sources, {cal}; Δν = ν_pseudo − ν_ref median '
          f'{np.median(dnu):+.4f} µm⁻¹; PM shifts rms ({1e3 * np.sqrt(np.mean(shift[:, 0]**2)):.1f}, '
          f'{1e3 * np.sqrt(np.mean(shift[:, 1]**2)):.1f}) µas/yr, mean ({1e3 * np.mean(shift[:, 0]):+.1f}, '
          f'{1e3 * np.mean(shift[:, 1]):+.1f}) µas/yr; PM errors reduced by a median '
          f'({100 * (1 - np.median(ec[:, 0] / e[:, 0])):.1f}%, {100 * (1 - np.median(ec[:, 1] / e[:, 1])):.1f}%)')
    return df


_ZP_COLS = ('nu_eff_used_in_astrometry', 'pseudocolour', 'ecl_lat', 'astrometric_params_solved')


def apply_parallax_zeropoint(df, gcol='gmag', what='sources'):
    """
    Subtract the Lindegren et al. (2021b) Gaia (E)DR3 parallax zero point (gaiadr3-zeropoint
    package) from df['parallax'], keeping the raw value in 'parallax_raw'.  Inputs are clipped
    to the calibration ranges (G 6-21; nu_eff 1.1-1.9 for 5p; pseudocolour 1.24-1.72 for 6p),
    as the authors recommend instead of extrapolating.  The typical zero point (-0.02 to
    -0.04 mas) is comparable to the parallaxes of the dwarfs themselves and enters the QSO
    (parallax = 0) likelihood directly.  No-op (with a warning) if the columns are missing.
    """
    if not APPLY_PARALLAX_ZP or 'parallax_raw' in df.columns:
        return df
    if _rel.is_dr4():
        return _apply_parallax_bias_dr4(df, what)
    if any(c not in df.columns for c in _ZP_COLS):
        print(f'  WARNING: parallax zero point not applied to {what} (columns '
              f'{[c for c in _ZP_COLS if c not in df.columns]} missing; use --redownload)')
        return df
    import warnings
    from zero_point import zpt
    zpt.load_tables()
    # clip strictly INSIDE the calibration ranges: the package returns NaN for values exactly
    # on a boundary (36% of NGC 300's 6p sources had pseudocolour clipped to 1.24/1.72)
    eps = 1e-4
    g = np.clip(df[gcol].to_numpy(float), 6.0 + eps, 21.0 - eps)
    sol = df['astrometric_params_solved'].to_numpy(float)
    nu = np.clip(df['nu_eff_used_in_astrometry'].to_numpy(float), 1.1 + eps, 1.9 - eps)
    pc = np.clip(df['pseudocolour'].to_numpy(float), 1.24 + eps, 1.72 - eps)
    nu = np.where(sol == 31, nu, np.nan); pc = np.where(sol == 95, pc, np.nan)
    ok = np.isfinite(g) & ((sol == 31) & np.isfinite(nu) | (sol == 95) & np.isfinite(pc)) \
        & np.isfinite(df['ecl_lat'].to_numpy(float))
    zp = np.zeros(len(df))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        zp[ok] = zpt.get_zpt(g[ok], nu[ok], pc[ok], df['ecl_lat'].to_numpy(float)[ok],
                             sol[ok].astype(int), _warnings=False)
    # any remaining NaN: median zero point of the same solution type (reported)
    bad = ok & ~np.isfinite(zp)
    for st in (31, 95):
        good_st = ok & np.isfinite(zp) & (sol == st)
        fill = (bad & (sol == st))
        if fill.any():
            zp[fill] = np.median(zp[good_st]) if good_st.any() else 0.0
    zp[~np.isfinite(zp)] = 0.0
    if bad.any():
        print(f'    ({bad.sum()} {what} with an undefined zero point given the median of their solution type)')
    df = df.copy()
    df['parallax_raw'] = df['parallax']
    df['parallax_zp'] = zp
    df['parallax'] = df['parallax'] - zp
    print(f'  Parallax zero point (Lindegren+2021b) applied to {ok.sum():,}/{len(df):,} {what}: '
          f'median {np.median(zp[ok]) * 1e3:+.1f} uas (range {np.percentile(zp[ok], 5) * 1e3:+.1f} '
          f'to {np.percentile(zp[ok], 95) * 1e3:+.1f})')
    return df


def _drop_no_g(df):
    """Drop sources without G photometry: a few DR3 sources have 5/6-parameter astrometry
    but no (or rejected) G-band photometry; they carry no CMD information."""
    bad = ~np.isfinite(df['gmag'].to_numpy(dtype=float))
    if bad.any():
        print(f'  Dropped {bad.sum():,} sources without G photometry')
    return df[~bad].reset_index(drop=True)


def corrected_bp_rp_excess(excess, bp_rp):
    """C* of Riello et al. (2021), eq. 6 / Table 2."""
    x = np.asarray(bp_rp, dtype=float)
    c = np.full_like(x, np.nan)
    lo  = x < 0.5
    mid = (x >= 0.5) & (x < 4.0)
    hi  = x >= 4.0
    c[lo]  = 1.154360 + 0.033772 * x[lo] + 0.032277 * x[lo]**2
    c[mid] = (1.162004 + 0.011464 * x[mid] + 0.049255 * x[mid]**2
              - 0.005879 * x[mid]**3)
    c[hi]  = 1.057572 + 0.140537 * x[hi]
    return np.asarray(excess, dtype=float) - c


def apply_quality_cuts(df):
    """
    Remove sources whose photometry or astrometry is unreliable for the CMD
    prior and the kinematic mixture: BP/RP flux excess (|C*| beyond
    QUALITY_CSTAR_NSIGMA sigma_C*(G)), astrometric excess noise, multi-peaked
    image parameters, and a high DSC galaxy probability.  Each cut is skipped
    if its column is absent; NaN values pass (e.g. no BP/RP photometry, since
    such stars carry no CMD information anyway).
    """
    if _rel.is_dr4():
        return _apply_quality_cuts_dr4(df)
    missing = [c for c in _GAIA_QUALITY_COLS if c not in df.columns]
    if missing:
        print(f'  WARNING: quality columns {missing} not in the Gaia cache; '
              f'those cuts are skipped (use --redownload to refresh).')
    keep = np.ones(len(df), dtype=bool)
    phot_bad = np.zeros(len(df), dtype=bool)       # photometric flags (C*, blend): colour contaminated
    report = []
    if 'phot_bp_rp_excess_factor' in df.columns:
        cstar = corrected_bp_rp_excess(df['phot_bp_rp_excess_factor'], df['bp_rp'])
        g     = df['gmag'].to_numpy(dtype=float)
        sig_c = 0.0059898 + 8.817481e-12 * g**7.618399
        bad   = np.isfinite(cstar) & (np.abs(cstar) > QUALITY_CSTAR_NSIGMA * sig_c)
        phot_bad |= bad; report.append(f'C* {bad.sum():,}')
    for col, thr, lab in [('astrometric_excess_noise_sig', QUALITY_AEN_SIG_MAX, 'AEN_sig'),
                          ('ipd_frac_multi_peak', QUALITY_IPD_MULTI_MAX, 'ipd_multi'),
                          ('classprob_dsc_combmod_galaxy', QUALITY_GALAXY_PROB_MAX, 'P_gal')]:
        if col in df.columns:
            v   = df[col].to_numpy(dtype=float)
            bad = np.isfinite(v) & (v > thr)
            keep &= ~bad; report.append(f'{lab} {bad.sum():,}')
    if _strict_on():
        miss = [c for c in _GAIA_STRICT_COLS if c not in df.columns]
        if miss:
            raise RuntimeError(f'strict quality cuts need {miss} (use --redownload)')
        if QUALITY_IPD_GOF_MAX is not None:
            v = df['ipd_gof_harmonic_amplitude'].to_numpy(dtype=float)
            bad = np.isfinite(v) & (v > QUALITY_IPD_GOF_MAX)
            keep &= ~bad; report.append(f'ipd_gof {bad.sum():,}')
        if QUALITY_VIS_MIN is not None:
            v = df['visibility_periods_used'].to_numpy(dtype=float)
            bad = ~(v >= QUALITY_VIS_MIN)
            keep &= ~bad; report.append(f'vis_periods {bad.sum():,}')
        if QUALITY_BLEND_MAX is not None:
            nb = df['phot_bp_n_blended_transits'].to_numpy(float) + df['phot_rp_n_blended_transits'].to_numpy(float)
            no = df['phot_bp_n_obs'].to_numpy(float) + df['phot_rp_n_obs'].to_numpy(float)
            with np.errstate(invalid='ignore', divide='ignore'):
                beta = np.where(no > 0, nb / no, np.nan)
            bad = np.isfinite(beta) & (beta > QUALITY_BLEND_MAX)      # no BP/RP: passes (no CMD information)
            phot_bad |= bad; report.append(f'blend {bad.sum():,}')
    df = df.copy()
    df['colour_masked'] = False
    rescue = keep & phot_bad
    if QUALITY_CSTAR_AS_MISSING_COLOUR and rescue.any():
        for c in _COLOUR_COLS:
            if c in df.columns:
                df[c] = df[c].astype('float64'); df.loc[rescue, c] = np.nan
        six = rescue & (df['astrometric_params_solved'].to_numpy() == 95) if 'astrometric_params_solved' in df else rescue & False
        n6 = 0
        if six.any() and all(c + '_raw' in df.columns for c in _COND_6P_COLS):
            for c in _COND_6P_COLS:
                df.loc[six, c] = df.loc[six, c + '_raw']
            n6 = int(six.sum())
        df.loc[rescue, 'colour_masked'] = True
        report.append(f'kept with colour masked {rescue.sum():,} ({n6:,} 6p unconditioned)')
    else:
        keep &= ~phot_bad
    if report:
        print(f'  Quality cuts removed {(~keep).sum():,} / {len(df):,} '
              f'(C*/AEN/ipd/galaxy flags overlap: {", ".join(report)})')
    return df[keep].reset_index(drop=True)


def get_radec_center(field, lvd_df):
    """Return (ra, dec) centre for *field* from the LVD catalog."""
    if field == 'Sagittarius_dSph':
        return SAGITTARIUS_RADEC_CENTER.copy()
    lvd_key = lvd_key_for(field, lvd_df)
    if lvd_key is None:
        raise ValueError(f'Field "{field}" is neither an LVD key / name nor in the LVD_TRANSLATION alias table.')
    row = lvd_df.loc[lvd_df['key'] == lvd_key]
    if row.empty:
        raise ValueError(f'LVD key "{lvd_key}" not found in catalog.')
    return row[['ra', 'dec']].to_numpy()[0]


def _read_lvd_row(field, lvd_df):
    lvd_key = lvd_key_for(field, lvd_df)
    if lvd_key is None:
        raise ValueError(f'Field "{field}" not found in the LVD.')
    row = lvd_df.loc[lvd_df['key'] == lvd_key]
    if row.empty:
        raise ValueError(f'LVD key "{lvd_key}" not found in catalog.')
    return row


def load_field_priors(field, lvd_df):
    """
    Extract per-field priors from the LVD catalog.

    Returns a dict with keys:
        radec_center, mean_pm, mean_pm_err, mean_parallax, mean_parallax_err,
        vlos_implied_pm_sig, vlos_implied_pm_sig_err,
        ellipticity_mean, ellipticity_err,
        rhalf_mean, rhalf_err, pa_mean, pa_err,
        bad_rhalf, pm_and_para_mean, pm_and_para_mean_scatters,
        gmag_limit
    """
    row = _read_lvd_row(field, lvd_df)

    radec_center = get_radec_center(field, lvd_df)

    # Proper motion
    pmra_info  = row[['pmra',  'pmra_em',  'pmra_ep']].to_numpy()[0]
    pmdec_info = row[['pmdec', 'pmdec_em', 'pmdec_ep']].to_numpy()[0]
    # (A Leo_I-specific pmra/pmdec swap used to live here, for an old LVD release with
    #  the columns transposed; the current LVD values (-0.063, -0.111) are in order.)

    mean_pm = np.array([pmra_info[0], pmdec_info[0]])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean_pm_err = np.array([np.nanmean(pmra_info[1:]), np.nanmean(pmdec_info[1:])])
    if not np.all(np.isfinite(mean_pm)):
        mean_pm     = np.array([0.0, 0.0])
        mean_pm_err = np.array([0.5, 0.5])

    # Distance / parallax
    dist_info     = row[['distance', 'distance_em', 'distance_ep']].to_numpy()[0]
    mean_dist     = dist_info[0]
    mean_dist_err = np.nanmean(dist_info[1:])

    # 11-24 (src_v6_dmerr): LVD leaves distance_em / _ep empty or 0 for most globular clusters but gives distance_modulus_em / _ep;
    # use that error instead of the 10 % of the parallax below (which widened the CMD templates by 0.22 mag and set the sigma_plx prior).
    if np.isfinite(mean_dist) and (not np.isfinite(mean_dist_err) or mean_dist_err == 0):
        _dm = row[['distance_modulus_em', 'distance_modulus_ep']].to_numpy(float)[0]
        _dm = _dm[np.isfinite(_dm) & (_dm > 0)]
        if len(_dm):
            mean_dist_err = mean_dist * np.log(10) / 5 * float(_dm.mean())
            print(f'  Distance error from the LVD distance modulus error {_dm.mean():.3f} mag ({100 * mean_dist_err / mean_dist:.1f} %)')

    mean_parallax     = 1.0 / mean_dist if np.isfinite(mean_dist) else 0.0
    mean_parallax_err = mean_dist_err / mean_dist**2 if np.isfinite(mean_dist) else 0.1
    if not np.isfinite(mean_parallax_err) or mean_parallax_err == 0:
        mean_parallax_err = 0.1 * abs(mean_parallax)

    # Line-of-sight velocity dispersion → implied PM dispersion
    vlos_info         = row[['vlos_sigma', 'vlos_sigma_em', 'vlos_sigma_ep',
                              'vlos_sigma_ul']].to_numpy()[0]
    mean_vlos_sig     = vlos_info[0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean_vlos_sig_err = np.nanmean(vlos_info[1:3])

    if np.isfinite(mean_vlos_sig) and np.isfinite(mean_dist) and mean_dist > 0:
        vlos_implied_pm_sig = mean_vlos_sig / (PM_TO_VEL_FACT * mean_dist)
        vlos_implied_pm_sig_err = np.sqrt(
            (mean_vlos_sig_err / (PM_TO_VEL_FACT * mean_dist))**2
            + (mean_dist_err * mean_vlos_sig / (PM_TO_VEL_FACT * mean_dist**2))**2
        )
    else:
        # no LVD dispersion: 10 km/s for galaxies, 5 km/s for star clusters
        _is_cluster = ('confirmed_galaxy' in row.columns and float(np.nan_to_num(row['confirmed_galaxy'].values[0], nan=1)) == 0)
        _sig_default = 5.0 if _is_cluster else 10.0
        vlos_implied_pm_sig     = _sig_default / (PM_TO_VEL_FACT * mean_dist) if np.isfinite(mean_dist) else 0.1
        vlos_implied_pm_sig_err = vlos_implied_pm_sig

    # Morphology
    ellipticity_info = row[['ellipticity', 'ellipticity_em', 'ellipticity_ep']].to_numpy()[0]
    ellipticity_mean = ellipticity_info[0] if np.isfinite(ellipticity_info[0]) else 0.0
    ellipticity_err  = np.nanmean(ellipticity_info[1:])
    if not np.isfinite(ellipticity_err):
        ellipticity_err = 0.1

    pa_info  = row[['position_angle', 'position_angle_em', 'position_angle_ep']].to_numpy()[0]
    pa_mean  = pa_info[0] if np.isfinite(pa_info[0]) else 0.0
    pa_err   = np.nanmean(pa_info[1:])
    if not np.isfinite(pa_err):
        pa_err = 45.0

    # Half-light radius: rhalf → rad_sersic → rcore.  rcore (King core radius)
    # is only a last resort: it is not a half-light radius and can differ from
    # it by ~40% (Draco, Sculptor).  Same order as _auto_search_radius_deg.
    rhalf_mean = np.nan
    rhalf_err  = np.nan
    for key in ['rhalf', 'rad_sersic', 'rcore']:
        info = row[[key, f'{key}_em', f'{key}_ep']].to_numpy()[0]
        if np.isfinite(info[0]):
            rhalf_mean = info[0]
            rhalf_err  = np.nanmean(info[1:])
            break

    bad_rhalf = not np.isfinite(rhalf_mean)
    if not np.isfinite(rhalf_err):
        rhalf_err = 0.5 * rhalf_mean if not bad_rhalf else 5.0

    # gmag bright cutoff
    gmag_limit = GMAG_LIMITS.get(field, None)
    if gmag_limit is None:
        gmag_limit = -10000.0

    metallicity = np.nan
    for col in ('metallicity', 'metallicity_spectroscopic', 'metallicity_photometric'):
        if col in row.columns and np.isfinite(float(row[col].values[0])):
            metallicity = float(row[col].values[0])
            break

    pm_and_para_mean      = np.array([mean_pm[0], mean_pm[1], mean_parallax])
    pm_and_para_mean_scatters = np.array([PRIOR_MEAN_UNCERT, PRIOR_MEAN_UNCERT,
                                          mean_parallax_err])

    return dict(
        radec_center              = radec_center,
        mean_pm                   = mean_pm,
        mean_pm_err               = mean_pm_err,
        mean_parallax             = mean_parallax,
        mean_parallax_err         = mean_parallax_err,
        vlos_implied_pm_sig       = vlos_implied_pm_sig,
        vlos_implied_pm_sig_err   = vlos_implied_pm_sig_err,
        ellipticity_mean          = ellipticity_mean,
        ellipticity_err           = ellipticity_err,
        rhalf_mean                = rhalf_mean,
        rhalf_err                 = rhalf_err,
        pa_mean                   = pa_mean,
        pa_err                    = pa_err,
        bad_rhalf                 = bad_rhalf,
        gmag_limit                = gmag_limit,
        pm_and_para_mean          = pm_and_para_mean,
        pm_and_para_mean_scatters = pm_and_para_mean_scatters,
        metallicity               = metallicity,
    )


def compute_kinematics(gaia_df, priors):
    """
    Build all photometric / astrometric arrays needed for modelling.

    Returns a dict with radec_offsets, pms, pm_and_paras, covariances,
    distances, selection masks, and survey geometry.
    """
    radec_center = priors['radec_center']
    mean_pm      = priors['mean_pm']
    mean_parallax= priors['mean_parallax']

    # --- Positions ---
    radecs         = gaia_df[['ra', 'dec']].to_numpy()
    radec_offsets  = radecs - radec_center
    #account for wrapping around
    radec_offsets[:, 0] = (radec_offsets[:, 0] + 180.0)%360.0 - 180.0
    radec_offsets[:, 0] *= np.cos(np.deg2rad(radec_center[1]))
    radec_dists    = np.sqrt(np.sum(radec_offsets**2, axis=1))

    survey_area       = np.pi * np.nanmax(radec_dists)**2
    survey_mean_width = np.mean(np.nanmax(radec_offsets, axis=0)
                                - np.nanmin(radec_offsets, axis=0))

    # --- Photometry ---
    gmags   = gaia_df[['gmag',  'gmag_error']].to_numpy()
    bpmags  = gaia_df[['bpmag', 'bpmag_error']].to_numpy()
    rpmags  = gaia_df[['rpmag', 'rpmag_error']].to_numpy()
    colors  = gaia_df[['bp_rp', 'bp_rp_error']].to_numpy()

    # --- Proper motions ---
    pms = gaia_df[['pmra', 'pmdec']].to_numpy()

    pm_covs = np.zeros((len(pms), 2, 2))
    pm_covs[:, 0, 0] = gaia_df['pmra_error'].to_numpy()**2
    pm_covs[:, 1, 1] = gaia_df['pmdec_error'].to_numpy()**2
    corr = gaia_df['pmra_pmdec_corr'].to_numpy()
    pm_covs[:, 0, 1] = gaia_df['pmra_error'] * gaia_df['pmdec_error'] * corr
    pm_covs[:, 1, 0] = pm_covs[:, 0, 1]

    pm_inv_covs = np.linalg.inv(pm_covs)
    pm_dists = np.sqrt(np.einsum('ni,ni->n',
                                  pms - mean_pm,
                                  np.einsum('nij,nj->ni', pm_inv_covs, pms - mean_pm)))

    # --- Parallax ---
    parallaxes      = gaia_df['parallax'].to_numpy()
    parallax_errors = gaia_df['parallax_error'].to_numpy()

    # --- Joint PM + parallax (3-D) ---
    pm_and_paras = np.zeros((len(pms), 3))
    pm_and_paras[:, :2] = pms
    pm_and_paras[:,  2] = parallaxes

    pm_and_para_covs = np.zeros((len(pms), 3, 3))
    pm_and_para_covs[:, :2, :2] = pm_covs
    pm_and_para_covs[:,  2,  2] = parallax_errors**2

    corr_pmra_plx = gaia_df['parallax_pmra_corr'].to_numpy()
    corr_pmdec_plx = gaia_df['parallax_pmdec_corr'].to_numpy()
    pm_and_para_covs[:, 0, 2] = gaia_df['pmra_error'] * parallax_errors * corr_pmra_plx
    pm_and_para_covs[:, 2, 0] = pm_and_para_covs[:, 0, 2]
    pm_and_para_covs[:, 1, 2] = gaia_df['pmdec_error'] * parallax_errors * corr_pmdec_plx
    pm_and_para_covs[:, 2, 1] = pm_and_para_covs[:, 1, 2]

    # Inflated inverse covariance for outlier rejection
    mean_pm_err               = priors['mean_pm_err']
    mean_parallax_err         = priors['mean_parallax_err']
    pm_and_para_sys_errs      = np.array([PM_SYS_ERR, PM_SYS_ERR, PARALLAX_SYS_ERR])
    pm_and_para_mean_errs     = np.array([mean_pm_err[0], mean_pm_err[1], mean_parallax_err])

    inflated_covs = (GAIA_MEAN_INFLATE**2 * pm_and_para_covs
                     + np.eye(3) * (pm_and_para_mean_errs * 2)**2
                     + np.eye(3) * pm_and_para_sys_errs**2)
    larger_pm_and_para_inv_covs = np.linalg.inv(inflated_covs)

    pm_and_para_mean = priors['pm_and_para_mean']
    pm_and_para_dists = np.sqrt(np.einsum(
        'ni,ni->n',
        pm_and_paras - pm_and_para_mean,
        np.einsum('nij,nj->ni', larger_pm_and_para_inv_covs,
                  pm_and_paras - pm_and_para_mean)
    ))

    has_pms = np.isfinite(pms[:, 0]) & np.isfinite(parallaxes)
    good_mags = (np.isfinite(gmags[:, 0])
                 & np.isfinite(bpmags[:, 0])
                 & np.isfinite(rpmags[:, 0]))

    return dict(
        radec_offsets               = radec_offsets,
        radec_dists                 = radec_dists,
        survey_area                 = survey_area,
        survey_mean_width           = survey_mean_width,
        gmags                       = gmags,
        bpmags                      = bpmags,
        rpmags                      = rpmags,
        colors                      = colors,
        pms                         = pms,
        pm_covs                     = pm_covs,
        pm_dists                    = pm_dists,
        parallaxes                  = parallaxes,
        parallax_errors             = parallax_errors,
        pm_and_paras                = pm_and_paras,
        pm_and_para_covs            = pm_and_para_covs,
        pm_and_para_dists           = pm_and_para_dists,
        larger_pm_and_para_inv_covs = larger_pm_and_para_inv_covs,
        has_pms                     = has_pms,
        good_mags                   = good_mags,
    )


def apply_field_spatial_cutoff(field, gaia_df, radec_offsets, radec_dists):
    """
    For certain large/contaminated fields, hard-clip the catalogue to a smaller
    region immediately after loading.  Returns updated (gaia_df, radec_offsets,
    radec_dists).
    """
    cutoff = FIELD_SPATIAL_CUTOFFS.get(field)
    if cutoff is None:
        return gaia_df, radec_offsets, radec_dists
    mask = np.all(np.abs(radec_offsets) < cutoff, axis=1)
    return (gaia_df[mask].reset_index(drop=True),
            radec_offsets[mask],
            radec_dists[mask])


def galactic_pm_rotation_matrices(ra, dec):
    """
    Per-star 2×2 rotation matrices that transform (pmra*, pmdec) to
    (pm_l_cosb, pm_b) via astropy's ICRS→Galactic PM transform.

    Parameters
    ----------
    ra, dec : array-like, degrees  (length N)

    Returns
    -------
    R : (N, 2, 2)  — R[i] @ [pmra*, pmdec] = [pm_l_cosb, pm_b]
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    ra_a  = np.asarray(ra,  dtype=float)
    dec_a = np.asarray(dec, dtype=float)
    N     = len(ra_a)
    kw    = dict(ra=ra_a*u.deg, dec=dec_a*u.deg,
                 distance=np.ones(N)*u.kpc, frame='icrs')

    # Transform two orthogonal unit PM vectors to Galactic frame
    g1 = SkyCoord(pm_ra_cosdec=np.ones(N)*u.mas/u.yr,
                  pm_dec=np.zeros(N)*u.mas/u.yr, **kw).galactic
    g2 = SkyCoord(pm_ra_cosdec=np.zeros(N)*u.mas/u.yr,
                  pm_dec=np.ones(N)*u.mas/u.yr, **kw).galactic

    # Columns of R: R[:, :, 0] = image of e1, R[:, :, 1] = image of e2
    R = np.zeros((N, 2, 2))
    R[:, 0, 0] = g1.pm_l_cosb.to(u.mas/u.yr).value
    R[:, 1, 0] = g1.pm_b.to(u.mas/u.yr).value
    R[:, 0, 1] = g2.pm_l_cosb.to(u.mas/u.yr).value
    R[:, 1, 1] = g2.pm_b.to(u.mas/u.yr).value
    return R


def load_bp3m_data(bp3m_dir):
    """
    Load BP3M stellar astrometry from stellar_astrometry.csv.

    Reads the marginal PM+parallax means and full 3×3 covariances for all
    stars with at least one HST image used (n_hst_used > 0) and a valid
    BP3M proper motion.

    The covariance returned is C_obs = C_vT + v_cov_marginalised — i.e. the
    marginal covariance already summed over the image-transformation
    uncertainty — read directly from the sigma and correlation columns.

    Parameters
    ----------
    bp3m_dir : str or Path
        Directory containing BP3M outputs with stellar_astrometry.csv.

    Returns
    -------
    bp3m_df : pd.DataFrame
        Per-star table (reset index) with columns including:
        Gaia_id, ra, dec, pmra_bp3m, pmdec_bp3m, parallax_bp3m,
        n_hst_used, gmag, bpmag, rpmag, plus raw sigma/corr columns.
    C_pm : (N, 3, 3) ndarray
        Marginal [pmra, pmdec, parallax] covariance matrices.
    """
    csv_path = os.path.join(str(bp3m_dir), 'stellar_astrometry.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f'BP3M stellar_astrometry.csv not found: {csv_path}')

    # Gaia source IDs exceed 2^53: never let them pass through float64.
    df = pd.read_csv(csv_path, dtype={'Gaia_id': 'Int64'})

    pmra_arr = df['pmra_bp3m'].to_numpy(dtype=float)
    has_bp3m = (df['n_hst_used'].to_numpy(dtype=int) > 0) & np.isfinite(pmra_arr)
    df = df[has_bp3m].reset_index(drop=True)
    N = len(df)
    if N == 0:
        raise ValueError(f'No BP3M stars with valid PMs found in {csv_path}')

    s_ra  = df['sigma_pmra_bp3m'].to_numpy(dtype=float)
    s_dec = df['sigma_pmdec_bp3m'].to_numpy(dtype=float)
    s_plx = df['sigma_parallax_bp3m'].to_numpy(dtype=float)
    c_ra_dec = np.where(np.isfinite(df['corr_pmra_pmdec'].to_numpy(dtype=float)),
                        df['corr_pmra_pmdec'].to_numpy(dtype=float), 0.0)
    c_ra_plx = np.where(np.isfinite(df['corr_pmra_plx'].to_numpy(dtype=float)),
                        df['corr_pmra_plx'].to_numpy(dtype=float), 0.0)
    c_dec_plx = np.where(np.isfinite(df['corr_pmdec_plx'].to_numpy(dtype=float)),
                         df['corr_pmdec_plx'].to_numpy(dtype=float), 0.0)

    C_pm = np.zeros((N, 3, 3))
    C_pm[:, 0, 0] = s_ra**2
    C_pm[:, 1, 1] = s_dec**2
    C_pm[:, 2, 2] = s_plx**2
    C_pm[:, 0, 1] = C_pm[:, 1, 0] = s_ra  * s_dec * c_ra_dec
    C_pm[:, 0, 2] = C_pm[:, 2, 0] = s_ra  * s_plx * c_ra_plx
    C_pm[:, 1, 2] = C_pm[:, 2, 1] = s_dec * s_plx * c_dec_plx

    g_a  = df['gmag'].to_numpy(dtype=float)
    g_b  = np.sum(np.isfinite(g_a) & (g_a > 20.7))
    _label = os.path.basename(str(bp3m_dir).rstrip('/\\')) or str(bp3m_dir)
    print(f'  BP3M: {N:,} stars with HST measurements '
          f'({g_b:,} faint, G > 20.7) from {_label}')
    return df, C_pm


def load_bp3m_latent_data(bp3m_dir, sigma_eff_threshold=0.015, lambda_min=1e-8):
    """
    Load BP3M data for the z-latent hierarchical model (v2).

    Reads K_matrices.npz, C_r.npy, C_vT.npy, star_indices.npz, and
    use_for_fit.npz produced by run_bp3m.py and constructs per-star
    sensitivity matrices S_i such that

        v_hat_i(r) ≈ v_hat_cond_i + S_i @ z,   z ~ Normal(0, I)

    where z encodes the image-transformation uncertainty as shared latent
    variables.  S_i @ S_i^T reconstructs the marginalised alignment
    covariance v_cov_marginalised[i] to the precision set by sigma_eff_threshold
    and lambda_min.

    Parameters
    ----------
    bp3m_dir : str or Path
        Directory containing BP3M outputs (K_matrices.npz etc.).
    sigma_eff_threshold : float
        Keep latent modes whose RMS PM sensitivity across stars exceeds
        this value (mas/yr).  Default 0.015 mas/yr retains the ~50 modes
        that account for ~99.5 % of alignment PM variance.
    lambda_min : float
        Minimum clamped C_r eigenvalue; modes below this are discarded
        before the sigma_eff filter.

    Returns
    -------
    S_pm : (N, 3, M) float64 ndarray
        Per-star sensitivity matrices in [pmra, pmdec, parallax] space.
        Rows of v_cov_marginalised[:, 2:5, 2:5] are reproduced by S@S^T.
    C_vT_pm : (N, 3, 3) float64 ndarray
        Conditional [pmra, pmdec, parallax] covariance (at MAP r_hat).
    cond_means : (N, 3) float64 ndarray
        Conditional means [pmra_bp3m_cond, pmdec_bp3m_cond, parallax_bp3m_cond].
    gaia_ids : (N,) int64 ndarray
        Gaia source IDs for the N stars (matching order of S_pm rows).

    Raises
    ------
    FileNotFoundError
        If K_matrices.npz or stellar_astrometry.csv are absent.
    ValueError
        If stellar_astrometry.csv lacks the *_cond columns written by
        the current run_bp3m.py (old-format output).
    """
    from pathlib import Path
    bp3m_dir = Path(bp3m_dir)

    K_path = bp3m_dir / 'K_matrices.npz'
    if not K_path.exists():
        raise FileNotFoundError(
            f'K_matrices.npz not found in {bp3m_dir}. '
            'This file is produced by the current run_bp3m.py. '
            'Use --bp3m-dir without --bp3m-latent for older BP3M runs.')

    csv_path = bp3m_dir / 'stellar_astrometry.csv'
    if not csv_path.exists():
        raise FileNotFoundError(f'stellar_astrometry.csv not found: {csv_path}')

    df = pd.read_csv(csv_path)

    if 'pmra_bp3m_cond' not in df.columns:
        raise ValueError(
            f'stellar_astrometry.csv in {bp3m_dir} is missing pmra_bp3m_cond. '
            'Re-run BP3M with the current run_bp3m.py to generate cond columns.')

    pmra_arr = df['pmra_bp3m'].to_numpy(dtype=float)
    has_bp3m = (df['n_hst_used'].to_numpy(dtype=int) > 0) & np.isfinite(pmra_arr)
    filtered_rows = np.where(has_bp3m)[0]  # row indices into full df / C_vT
    df_filt = df.iloc[filtered_rows].reset_index(drop=True)
    N = len(df_filt)

    gaia_ids = df_filt['Gaia_id'].to_numpy(dtype=np.int64)

    cond_means = np.column_stack([
        df_filt['pmra_bp3m_cond'].to_numpy(dtype=float),
        df_filt['pmdec_bp3m_cond'].to_numpy(dtype=float),
        df_filt['parallax_bp3m_cond'].to_numpy(dtype=float),
    ])

    # Conditional covariance directly from C_vT.npy (rows 2:5 = pmra,pmdec,plx)
    C_vT_full = np.load(bp3m_dir / 'C_vT.npy')   # (N_all, 5, 5)
    C_vT_pm = C_vT_full[filtered_rows, 2:5, 2:5]  # (N, 3, 3)

    # Image ordering from image_transformations.csv (matches C_r block layout)
    img_df = pd.read_csv(bp3m_dir / 'image_transformations.csv')
    image_names = img_df['image_name'].tolist()
    N_images = len(image_names)

    C_r = np.load(bp3m_dir / 'C_r.npy')
    n_r = C_r.shape[0]
    N_R = n_r // N_images   # transformation parameters per image

    # Eigendecompose C_r with clamped eigenvalues (matching sample_posteriors
    # fallback in solver.py which clamps negative eigenvalues to zero).
    vals, vecs = np.linalg.eigh(C_r)
    vals_clamped = np.maximum(vals, 0.0)
    mode_mask = vals_clamped > lambda_min
    V_kept   = vecs[:, mode_mask]                # (n_r, M_pre)
    sqrt_lam = np.sqrt(vals_clamped[mode_mask])  # (M_pre,)
    M_pre    = int(mode_mask.sum())

    # Load K matrices (keyed by image name)
    K_npz    = np.load(K_path, allow_pickle=False)
    sidx_npz = np.load(bp3m_dir / 'star_indices.npz', allow_pickle=False)
    use_npz  = np.load(bp3m_dir / 'use_for_fit.npz',  allow_pickle=False)

    # Pre-filter K matrices to used stars only; build global-index → image lookup.
    # star_to_images[g] = [(j_idx, local_used_row), ...]
    K_used_cache = {}    # j_idx → (n_used, 5, N_R)
    star_to_images = {}  # global_row → [(j_idx, local_used_row)]
    for j_idx, img in enumerate(image_names):
        if img not in K_npz:
            continue
        sidx_j = sidx_npz[img].astype(int)
        use_j  = use_npz[img].astype(bool)
        K_used_cache[j_idx] = K_npz[img][use_j]  # (n_used, 5, N_R)
        for loc, g in enumerate(sidx_j[use_j]):
            star_to_images.setdefault(int(g), []).append((j_idx, loc))

    # Build S_i = A_i @ V_kept * sqrt(λ) for each filtered star.
    # A_i[:, j*N_R:(j+1)*N_R] = C_vT_i @ K_i_j  (5, N_R)
    S_all = np.zeros((N, 5, M_pre))
    for i, g in enumerate(filtered_rows):
        imgs = star_to_images.get(int(g))
        if imgs is None:
            continue
        CvT_i = C_vT_full[g]     # (5, 5)
        A_i   = np.zeros((5, n_r))
        for j_idx, loc in imgs:
            K_ij = K_used_cache[j_idx][loc]          # (5, N_R)
            cs   = j_idx * N_R
            A_i[:, cs:cs + N_R] = CvT_i @ K_ij
        S_all[i] = A_i @ V_kept * sqrt_lam[None, :]  # (5, M_pre)

    # Filter modes by RMS PM sensitivity (modes k where σ_eff_pm_k > threshold).
    S_pm_pre     = S_all[:, 2:5, :]   # (N, 3, M_pre): pmra/pmdec/plx rows
    sigma_eff_pm = np.sqrt(np.mean(
        S_pm_pre[:, 0, :]**2 + S_pm_pre[:, 1, :]**2, axis=0))  # (M_pre,)
    pm_mask = sigma_eff_pm > sigma_eff_threshold
    S_pm = S_pm_pre[:, :, pm_mask]    # (N, 3, M_final)
    M_final = int(pm_mask.sum())

    _label = bp3m_dir.name or str(bp3m_dir)
    print(f'  BP3M latent ({_label}): {N} stars | '
          f'{M_pre} modes (λ>λ_min) → {M_final} kept '
          f'(σ_eff_pm > {sigma_eff_threshold:.3f} mas/yr)')

    return S_pm, C_vT_pm, cond_means, gaia_ids


def fit_background_gmm(pm_and_paras, good_backgrounds, n_components=5):
    """
    Fit a K-component sklearn GMM to background stars in (μ_α*, μ_δ, ϖ) space.

    Returns
    -------
    means   : (K, 3)
    covs    : (K, 3, 3)
    weights : (K,)
    """
    from sklearn.mixture import GaussianMixture

    X = pm_and_paras[good_backgrounds]
    ok = np.all(np.isfinite(X), axis=1)
    X = X[ok]

    K = min(n_components, max(1, len(X) // 10))
    gm = GaussianMixture(n_components=K, covariance_type='full',
                         random_state=42, n_init=3, max_iter=200)
    gm.fit(X)
    return gm.means_, gm.covariances_, gm.weights_


def compute_background_stats(pm_and_paras, r_ell, has_pms,
                              spatial_threshold=None):
    """
    Estimate the MW background from stars that are spatially far from the galaxy.

    Background is defined purely by elliptical radius: r_ell > spatial_threshold
    (in units of rhalf).  No PM-space cut is applied so that sources with PMs
    near zero (extragalactic background objects, halo stars) are not excluded.

    Parameters
    ----------
    pm_and_paras     : (N, 3)  [pmra, pmdec, parallax]
    r_ell            : (N,)    elliptical radius in units of rhalf (NaN = bad_rhalf)
    has_pms          : (N,) bool
    spatial_threshold: r_ell cut (default: GAIA_BG_SPATIAL_THRESHOLD from config)

    Returns
    -------
    background_mu, background_cov, background_errs, background_rhos,
    good_backgrounds (bool mask)
    """
    if spatial_threshold is None:
        spatial_threshold = GAIA_BG_SPATIAL_THRESHOLD

    valid_pm = has_pms & np.all(np.isfinite(pm_and_paras), axis=1)
    bad_rhalf = not np.any(np.isfinite(r_ell))

    if bad_rhalf:
        good_backgrounds = valid_pm
    else:
        # Try the requested threshold; lower it progressively if too few stars.
        used_threshold = spatial_threshold
        good_backgrounds = (r_ell >= used_threshold) & valid_pm
        for fallback in np.arange(GAIA_BG_SPATIAL_THRESHOLD, GAIA_BG_MIN_THRESHOLD - 1e-10,
                                  -0.5).astype(float):
            if good_backgrounds.sum() >= GAIA_BG_MIN_STARS:
                break
            if fallback < used_threshold:
                used_threshold = fallback
                good_backgrounds = (r_ell >= used_threshold) & valid_pm
                warnings.warn(
                    f'Background sample below {GAIA_BG_MIN_STARS} at r_ell≥'
                    f'{spatial_threshold}; fell back to r_ell≥{used_threshold}.',
                    RuntimeWarning, stacklevel=2,
                )
        if good_backgrounds.sum() < GAIA_BG_MIN_STARS:
            warnings.warn(
                f'Only {good_backgrounds.sum()} background stars found. '
                'Results may be unreliable.', RuntimeWarning, stacklevel=2,
            )

    background_mu   = np.nanmedian(pm_and_paras[good_backgrounds], axis=0)
    background_cov  = np.cov(pm_and_paras[good_backgrounds], rowvar=False)
    background_errs = np.sqrt(np.diag(background_cov))
    background_rhos = np.array([
        background_cov[0, 1] / (background_errs[0] * background_errs[1]),
        background_cov[0, 2] / (background_errs[0] * background_errs[2]),
        background_cov[1, 2] / (background_errs[1] * background_errs[2]),
    ])

    return background_mu, background_cov, background_errs, background_rhos, good_backgrounds


# ---------------------------------------------------------------------------
# MW background kinematic model (GMM or extreme deconvolution, optional G bins)
# ---------------------------------------------------------------------------

def xd_fit(X, S, n_components=5, n_iter=300, tol=1e-6, reg=1e-6, seed=42, w=None):
    """
    Extreme-deconvolution GMM (Bovy, Hogg & Roweis 2011) by EM.

    Models the *intrinsic* distribution: y_i ~ sum_k a_k N(m_k, V_k + S_i).

    X : (N, D) observations;  S : (N, D, D) per-point measurement covariances.
    Initialised from an sklearn GMM of the observed points (whose covariances
    are then shrunk by the median S so the start is roughly deconvolved).
    Returns means (K, D), intrinsic covariances V (K, D, D), weights (K,).
    w (src_v8_dev --bg-train-weight first-pass): optional (N,) non-negative point weights (weighted EM: responsibilities x w;
    convergence on the weighted mean log-likelihood).  The sklearn initialisation stays unweighted.  None: unchanged code path.
    """
    from sklearn.mixture import GaussianMixture
    N, D = X.shape
    K = min(n_components, max(1, N // 10))
    gm = GaussianMixture(n_components=K, covariance_type='full',
                         random_state=seed, n_init=3, max_iter=200).fit(X)
    m, a = gm.means_.copy(), gm.weights_.copy()
    S_med = np.median(S, axis=0)
    V = np.empty((K, D, D))
    for k in range(K):
        vals, vecs = np.linalg.eigh(gm.covariances_[k] - S_med)
        V[k] = (vecs * np.maximum(vals, 1e-4 * np.max(np.abs(vals)))) @ vecs.T
    I = np.eye(D)
    prev = -np.inf
    for it in range(n_iter):
        T     = V[None, :, :, :] + S[:, None, :, :]                 # (N,K,D,D)
        Tinv  = np.linalg.inv(T)
        _, ld = np.linalg.slogdet(T)                                # (N,K)
        delta = X[:, None, :] - m[None, :, :]                       # (N,K,D)
        maha  = np.einsum('nki,nkij,nkj->nk', delta, Tinv, delta)
        logp  = np.log(np.maximum(a, 1e-300))[None, :] - 0.5 * (D * np.log(2 * np.pi) + ld + maha)
        lse   = np.logaddexp.reduce(logp, axis=1)
        r     = np.exp(logp - lse[:, None])                         # (N,K)
        if w is not None:                                           # src_v8_dev weighted EM
            r = r * np.asarray(w, float)[:, None]
            mean_ll = float(np.sum(np.asarray(w, float) * lse) / np.sum(w))
        else:
            mean_ll = lse.mean()
        # E-step conditional moments of the intrinsic value
        VT    = np.einsum('kij,nkjl->nkil', V, Tinv)                # V_k T^-1
        b     = m[None, :, :] + np.einsum('nkij,nkj->nki', VT, delta)
        B     = V[None, :, :, :] - np.einsum('nkij,kjl->nkil', VT, V)
        # M-step
        rk    = r.sum(axis=0) + 1e-300
        a     = rk / N if w is None else rk / float(np.sum(w))
        m     = np.einsum('nk,nki->ki', r, b) / rk[:, None]
        db    = b - m[None, :, :]
        V     = (np.einsum('nk,nki,nkj->kij', r, db, db)
                 + np.einsum('nk,nkij->kij', r, B)) / rk[:, None, None] + reg * I
        if np.abs(mean_ll - prev) < tol:
            break
        prev = mean_ll
    return m, V, a


def fit_background_model(pm_and_paras, pm_and_para_covs, gmags, good_backgrounds,
                         n_components=5, kind='gmm', n_mag_bins=1):
    """
    Fit the MW background kinematic model to the spatially selected background.

    kind='gmm' reproduces the original behaviour: an sklearn GMM of the
    *observed* (error-convolved) distribution, whose covariances are used as-is
    for every star.  kind='xd' fits the *intrinsic* distribution with extreme
    deconvolution, using GAIA_MEAN_INFLATE^2 S_i + diag(PM_SYS_ERR, PM_SYS_ERR,
    PARALLAX_SYS_ERR)^2 as the measurement covariance; the GMM then convolves
    each component with that star's own k(G)^2 S_i + S_floor.

    n_mag_bins > 1 splits the background into G-quantile bins and fits one
    mixture per bin, so faint (large-error, distant) and bright background
    stars are not forced to share one PM distribution.

    Returns a dict:
        kind, convolve (bool), edges (B+1,), means (B,K,3), covs (B,K,3,3),
        weights (B,K), S_typical (B,3,3) — median measurement covariance per
        bin (used only to draw XD components in observed space in plots).
    """
    ok = good_backgrounds & np.all(np.isfinite(pm_and_paras), axis=1)
    G  = np.asarray(gmags, dtype=float)
    ok &= np.isfinite(G) | (n_mag_bins == 1)
    B  = max(1, int(n_mag_bins))
    if B > 1:
        inner = np.nanpercentile(G[ok], np.linspace(0, 100, B + 1)[1:-1])
        edges = np.concatenate([[-np.inf], inner, [np.inf]])
    else:
        edges = np.array([-np.inf, np.inf])
    sys_cov = np.diag(np.array([PM_SYS_ERR, PM_SYS_ERR, PARALLAX_SYS_ERR])**2)
    S_all   = GAIA_MEAN_INFLATE**2 * pm_and_para_covs + sys_cov[None]

    K = n_components
    means   = np.zeros((B, K, 3))
    covs    = np.tile(np.eye(3), (B, K, 1, 1))
    weights = np.full((B, K), 1e-300)
    S_typ   = np.zeros((B, 3, 3))
    for bi in range(B):
        sel = ok & (G >= edges[bi]) & (G < edges[bi + 1]) if B > 1 else ok
        X = pm_and_paras[sel]
        S = S_all[sel]
        S_typ[bi] = np.median(S, axis=0)
        if kind == 'xd':
            m, V, a = xd_fit(X, S, n_components=K)
        else:
            m, V, a = fit_background_gmm(X, np.ones(len(X), dtype=bool), n_components=K)
        Kb = len(a)
        means[bi, :Kb], covs[bi, :Kb], weights[bi, :Kb] = m, V, a
        print(f'    background {kind.upper()} bin {bi}: G in [{edges[bi]:.2f}, {edges[bi+1]:.2f}), '
              f'N={sel.sum():,}, K={Kb}')
    return dict(kind=kind, convolve=(kind == 'xd'), edges=edges, means=means,
                covs=covs, weights=weights, S_typical=S_typ)


def bg_model_from_legacy(bg_means, bg_covs, bg_weights):
    """Wrap an old-style (K,3)/(K,3,3)/(K,) background into the dict format."""
    return dict(kind='gmm', convolve=False, edges=np.array([-np.inf, np.inf]),
                means=np.asarray(bg_means)[None], covs=np.asarray(bg_covs)[None],
                weights=np.asarray(bg_weights)[None],
                S_typical=np.zeros((1, 3, 3)))


def bg_per_star(bg_model, gmags):
    """
    Per-star background parameters, selecting each star's G bin.

    Returns means (N,K,3), covs (N,K,3,3), log_weights (N,K).  Stars with NaN G
    go to the middle bin.
    """
    edges = np.asarray(bg_model['edges'])
    B = len(edges) - 1
    G = np.asarray(gmags, dtype=float)
    idx = np.clip(np.searchsorted(edges, G, side='right') - 1, 0, B - 1)
    idx = np.where(np.isfinite(G), idx, B // 2)
    means = np.asarray(bg_model['means'])[idx]
    covs  = np.asarray(bg_model['covs'])[idx]
    logw  = np.log(np.maximum(np.asarray(bg_model['weights'])[idx], 1e-300))
    return means, covs, logw


def bg_flat_for_plot(bg_model):
    """
    Flatten a (possibly binned) background model into one (B*K) mixture in
    observed space for the existing diagnostic plots.  Bins are weighted
    equally (they are quantile bins); XD components have the bin's typical
    measurement covariance added back so the ellipses stay comparable with
    the plotted data.
    """
    B, K = np.asarray(bg_model['weights']).shape
    covs = np.asarray(bg_model['covs']).copy()
    if bg_model['convolve']:
        covs = covs + np.asarray(bg_model['S_typical'])[:, None]
    w = np.asarray(bg_model['weights']) / B
    keep = w.ravel() > 1e-100
    return (np.asarray(bg_model['means']).reshape(B * K, 3)[keep],
            covs.reshape(B * K, 3, 3)[keep], w.ravel()[keep])


def bg_logpdf_numpy(bg_model, y, gmags, S_total=None):
    """
    log p(y | MW background) for N stars (numpy).

    For a convolving (XD) model S_total (N,3,3) — the star's full measurement
    covariance, e.g. k(G)² S_i + S_floor — is added to every component;
    for the legacy GMM the component covariances are used as-is.
    """
    means, covs, logw = bg_per_star(bg_model, gmags)          # (N,K,3) (N,K,3,3) (N,K)
    if bg_model['convolve']:
        if S_total is None:
            raise ValueError('convolving background model needs S_total')
        covs = covs + S_total[:, None, :, :]
    delta = y[:, None, :] - means
    Cinv  = np.linalg.inv(covs)
    _, ld = np.linalg.slogdet(covs)
    maha  = np.einsum('nki,nkij,nkj->nk', delta, Cinv, delta)
    return np.logaddexp.reduce(logw - 0.5 * (3 * np.log(2 * np.pi) + ld + maha), axis=1)


# ---------------------------------------------------------------------------
# Joint (astrometry + photometry) MW background for the joint likelihood
# ---------------------------------------------------------------------------

def fit_background_joint(pm_and_paras, pm_and_para_covs, gmags, bpmags, rpmags, mask,
                         n_components=20, phot_floor=0.01, seed=42, weights=None):
    """
    Extreme-deconvolution Gaussian mixture of the MW in 6-D
    x = (μ_α*, μ_δ, ϖ, G, BP, RP), fitted to the stars in *mask* that have full
    photometry.  Measurement covariance: GAIA_MEAN_INFLATE² S_i + sys² for the
    astrometric block, diag(σ_G², σ_BP², σ_RP²) + phot_floor² for photometry
    (uncorrelated with astrometry).  Captures how the MW PM distribution depends on
    colour and magnitude (e.g. the reflex-motion clump of distant halo giants), which
    a factorised p(PM | G) p(CMD) background cannot.
    Returns dict(kind='xd6', means (K,6), covs (K,6,6), weights (K,)).
    weights (src_v8_dev --bg-train-weight first-pass): optional (N_all,) training-star weights (1 - P_dwarf of a first pass);
    weighted EM and weighted held-out scores.  None: unchanged.
    """
    ok = mask & np.all(np.isfinite(pm_and_paras), axis=1) & np.isfinite(gmags[:, 0]) \
        & np.isfinite(bpmags[:, 0]) & np.isfinite(rpmags[:, 0])
    X = np.column_stack([pm_and_paras[ok], gmags[ok, 0], bpmags[ok, 0], rpmags[ok, 0]])
    n = ok.sum()
    _w = None if weights is None else np.asarray(weights, float)[ok]
    S = np.zeros((n, 6, 6))
    sys_cov = np.diag(np.array([PM_SYS_ERR, PM_SYS_ERR, PARALLAX_SYS_ERR])**2)
    S[:, :3, :3] = GAIA_MEAN_INFLATE**2 * pm_and_para_covs[ok] + sys_cov
    for j, arr in enumerate((gmags, bpmags, rpmags)):
        S[:, 3 + j, 3 + j] = np.nan_to_num(arr[ok, 1], nan=0.02)**2 + phot_floor**2
    if np.ndim(n_components) == 0:
        Ks = [int(n_components)]
    else:
        Ks = sorted(int(k) for k in n_components)
    if len(Ks) > 1:
        # choose K by held-out (error-convolved) log-likelihood on a 20% split, then refit on all
        te = np.random.default_rng(seed).uniform(size=n) < 0.2
        scores = {}
        for K in Ks:
            if K * 30 > (~te).sum():          # too few stars per component
                continue
            if weights is None:
                m, V, a = xd_fit(X[~te], S[~te], n_components=K, seed=seed)
                scores[K] = float(np.mean(_xd_loglike(X[te], S[te], m, V, a)))
            else:
                m, V, a = xd_fit(X[~te], S[~te], n_components=K, seed=seed, w=_w[~te])
                scores[K] = float(np.sum(_w[te] * _xd_loglike(X[te], S[te], m, V, a)) / np.sum(_w[te]))
        best = max(scores, key=scores.get)
        print('    joint MW background: held-out <log L> per star by K: '
              + ', '.join(f'{k}: {v:+.3f}' for k, v in scores.items()) + f'  -> K={best}')
        Ks = [best]
    if weights is None:
        m, V, a = xd_fit(X, S, n_components=Ks[0], seed=seed)
        print(f'    joint MW background: 6-D XD on {n:,} stars, K={len(a)}')
    else:
        m, V, a = xd_fit(X, S, n_components=Ks[0], seed=seed, w=_w)
        print(f'    joint MW background: 6-D XD on {n:,} stars (weighted, sum w {np.sum(_w):,.1f}: --bg-train-weight), K={len(a)}')
    return dict(kind='xd6', means=m, covs=V, weights=a)


def _xd_loglike(X, S, m, V, a):
    """Per-point log Σ_k a_k N(x; m_k, V_k + S_i) for an XD mixture."""
    from scipy.special import logsumexp
    D = X.shape[1]
    out = np.empty((len(X), len(a)))
    for k in range(len(a)):
        T = V[k][None] + S
        d = X - m[k][None]
        ld = np.linalg.slogdet(T)[1]
        out[:, k] = (np.log(max(a[k], 1e-300)) - 0.5 * (D * np.log(2 * np.pi) + ld
                     + np.einsum('ni,nij,nj->n', d, np.linalg.inv(T), d)))
    return logsumexp(out, axis=1)


# =====================================================================================================================
# --release dr4 (dr4 branch; HANDOFF_CCA_DR4.md §4).  Nothing below runs under the default --release dr3.
# =====================================================================================================================
_GAIA_EXPECTED_COLS_DR4 = (_GAIA_REQUIRED_COLS
                           | {'phot_bp_rp_excess_factor', 'ipd_frac_multi_peak', 'classprob_dsc_combmod_galaxy',
                              'astrometric_gof_al', 'astrometric_excess_noise', 'tentative_parallax_bias',
                              'nu_eff_used_in_astrometry', 'pseudocolour', 'ecl_lat', 'astrometric_params_solved',
                              'pseudocolour_error', 'parallax_pseudocolour_corr', 'pmra_pseudocolour_corr',
                              'pmdec_pseudocolour_corr'} | set(_GAIA_STRICT_COLS))


def _dr4_lib():
    import sys as _sys
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dr4_local')
    if d not in _sys.path:
        _sys.path.insert(0, d)
    import gaia_dr4_local
    return gaia_dr4_local


def _dr4_internal(df, what):
    """DR4 rows -> the internal (DR3-named) layout the pipeline reads.  Explicit, no silent stand-ins:
    astrometric_params -> astrometric_params_solved (main AGIS rows are all 95); C = (I_BP + I_RP) / I_G from the
    fluxes (DR4 publishes no excess factor; the DR3 catalogue value is reproduced to 6e-8 by this formula, §4.4);
    astrometric_excess_noise_sig does not exist in DR4 and is NOT created (the DR4 cut uses the --dr4-cuts column)."""
    df = df.rename(columns={'astrometric_params': 'astrometric_params_solved'})
    with np.errstate(invalid='ignore', divide='ignore'):
        df['phot_bp_rp_excess_factor'] = ((df['phot_bp_mean_flux'].astype(float) + df['phot_rp_mean_flux'].astype(float))
                                          / df['phot_g_mean_flux'].astype(float))
    bad = ~np.isfinite(df['tentative_parallax_bias'].to_numpy(float))
    if bad.any():
        raise RuntimeError(f'{what}: {int(bad.sum())} main-AGIS 6p rows without tentative_parallax_bias (hard error)')
    return df


def _dr4_main_mask(d, log):
    """Main-AGIS, high-confidence 6p rows: astro_pipeline = 3 & astrometric_params = 95 & quality_flag = 0 (the CRF4 /
    Lindegren+26 selection; DR4 papers 12-02).  quality_flag != 0 among 6p rows = duplicate losers (8), spurious, ...:
    dropped (no double counting).  Counts of every dropped class go to log."""
    pipe = d['astro_pipeline'].to_numpy(float); par = d['astrometric_params'].to_numpy(float)
    qf = d['quality_flag'].to_numpy(float)
    m6 = (pipe == 3) & (par == 95)
    keep = m6 & (qf == 0)
    log['astro_pipeline_counts'] = {str(k): int(v) for k, v in zip(*np.unique(pipe, return_counts=True))}
    log['dropped_6p_quality_flag_nonzero'] = {str(int(k)): int(v) for k, v in zip(*np.unique(qf[m6 & (qf != 0)],
                                                                                            return_counts=True))}
    return keep


def _load_gaia_dr4_local(ra_c, dec_c, radius_deg, cache_path):
    """DR4 field cone from the local mirror (dr4_local/gaia_dr4_local.cone_joined): all_source_astrometry + photometry
    / flags / DSC / gaia_source provenance.  Keeps main-AGIS high-confidence 6p (_dr4_main_mask); every dropped row is counted in
    <cache>.dr4log.json (HANDOFF §4.5).  Rows in source_id order (row-order policy, user 12-01)."""
    import json as _json
    import astropy.table as _at
    G4 = _dr4_lib()
    t, log = G4.cone_joined(float(ra_c), float(dec_c), float(radius_deg))
    d = t.to_pandas()
    keep = _dr4_main_mask(d, log)
    log['kept_main_6p'] = int(keep.sum()); log['dropped_not_6p'] = int((~keep).sum())
    if not keep.any():
        raise RuntimeError(f'DR4 cone: no main-AGIS high-confidence 6p rows among {len(d):,} (astro_pipeline '
                           f'{log["astro_pipeline_counts"]}, astrometric_params {log.get("astrometric_params_counts")})')
    if 'astrometry_origin' in d:
        o = d.loc[keep, 'astrometry_origin'].astype(str)
        log['kept_rows_gaia_source_origin'] = o.value_counts().to_dict()
    d = d[keep].reset_index(drop=True)
    d = _dr4_internal(d, 'DR4 field cone')
    df = _standardise_gaia_df(_at.Table.from_pandas(d))
    missing = _GAIA_EXPECTED_COLS_DR4 - set(df.columns)
    if missing:
        raise RuntimeError(f'DR4 cone lacks expected columns {sorted(missing)}')
    df.to_csv(cache_path, index=False, compression='gzip')
    with open(cache_path + '.dr4log.json', 'w') as fh:
        _json.dump({k: v for k, v in log.items()}, fh, indent=1, default=str)
    with open(cache_path + '.source', 'w') as fh:
        fh.write(f'local DR4 mirror {G4.root()}\n')
    print(f'  DR4 local: {len(df):,} main-AGIS 6p sources -> {cache_path}; dropped {log["dropped_not_6p"]:,} '
          f'(astrometric_params {log["astrometric_params_counts"]}); gaia_source origin of kept rows '
          f'{log.get("kept_rows_gaia_source_origin")}')
    return df


def _query_qso_dr4(ra_deg, dec_deg, radius_deg, gmag_max):
    """DR4 analogue of query_gaia_qso_candidates: in_qso_candidates (all_source_flags), main AGIS 6p, finite
    astrometry, RUWE / ipd_gof cuts from --dr4-cuts, G < gmag_max.  Same output columns as the DR3 cache."""
    import math
    G4 = _dr4_lib()
    t, log = G4.cone_joined(float(ra_deg), float(dec_deg), float(radius_deg))
    d = t.to_pandas()
    q_ruwe, q_ipd = _rel.cut('qso_ruwe_max'), _rel.cut('qso_ipd_gof_max')
    m = (d['in_qso_candidates'].fillna(False).astype(bool) & _dr4_main_mask(d, log)
         & np.isfinite(d['pmra'].astype(float)) & np.isfinite(d['pmdec'].astype(float))
         & np.isfinite(d['parallax'].astype(float))
         & ((d['ruwe'].astype(float) < q_ruwe) if q_ruwe is not None else True)   # null = no RUWE cut (user 12-02)
         & (d['ipd_gof_harmonic_amplitude'].astype(float) < q_ipd) & (d['phot_g_mean_mag'].astype(float) < gmag_max)
         # gof_al > 3 QSOs: parallax -14 uas and 52 % galaxies (Lindegren+26 §6.3); user 12-02: cut in both releases
         & (d['astrometric_gof_al'].astype(float) < _rel.cut('qso_gof_al_max')))
    d = _dr4_internal(d[m].reset_index(drop=True), 'DR4 QSO candidates')
    cols = ['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'pmra_pmdec_corr', 'parallax',
            'parallax_error', 'parallax_pmra_corr', 'parallax_pmdec_corr', 'phot_g_mean_mag', 'phot_g_mean_flux',
            'phot_g_mean_flux_error', 'phot_bp_mean_mag', 'phot_bp_mean_flux', 'phot_bp_mean_flux_error',
            'phot_rp_mean_mag', 'phot_rp_mean_flux', 'phot_rp_mean_flux_error', 'ruwe', 'nu_eff_used_in_astrometry',
            'pseudocolour', 'ecl_lat', 'astrometric_params_solved', 'tentative_parallax_bias']
    df = d[cols].copy()
    _c = 2.5 / math.log(10)
    for flux_col, ferr_col, err_col in [('phot_g_mean_flux', 'phot_g_mean_flux_error', 'phot_g_mean_mag_error'),
                                        ('phot_bp_mean_flux', 'phot_bp_mean_flux_error', 'phot_bp_mean_mag_error'),
                                        ('phot_rp_mean_flux', 'phot_rp_mean_flux_error', 'phot_rp_mean_mag_error')]:
        flux = df[flux_col].to_numpy(dtype=float); ferr = df[ferr_col].to_numpy(dtype=float)
        with np.errstate(invalid='ignore', divide='ignore'):
            df[err_col] = np.where(flux > 0, _c * ferr / flux, np.nan)
    return df.drop(columns=[c for c in df.columns if 'flux' in c])


def _apply_parallax_bias_dr4(df, what):
    """--release dr4: parallax - tentative_parallax_bias ("to be subtracted from parallax to get the corrected
    parallax", DR4 data model §1.1).  Raw kept as parallax_raw; a missing value is a hard error (no fill)."""
    if 'tentative_parallax_bias' not in df.columns:
        raise RuntimeError(f'{what}: tentative_parallax_bias missing (DR4 cache built by another code version?)')
    b = df['tentative_parallax_bias'].to_numpy(float)
    if not np.all(np.isfinite(b)):
        raise RuntimeError(f'{what}: {int((~np.isfinite(b)).sum())} rows without tentative_parallax_bias')
    df = df.copy()
    df['parallax_raw'] = df['parallax'].to_numpy(float)
    df['parallax'] = df['parallax_raw'] - b
    df['parallax_zp'] = b
    print(f'  DR4 tentative_parallax_bias subtracted from {what}: median {1e3 * np.median(b):+.1f} µas '
          f'(range {1e3 * b.min():+.1f} .. {1e3 * b.max():+.1f})')
    return df


def corrected_bp_rp_excess_dr4(excess, bp_rp):
    """C* with the DR4 colour trend from --dr4-cuts 'cstar_poly' (Riello+21 piecewise form, recalibrated on DR4)."""
    p = _rel.cut('cstar_poly')
    x = np.asarray(bp_rp, dtype=float)
    e1, e2 = p['edges']
    poly = lambda co, v: sum(c * v ** i for i, c in enumerate(co))
    c = np.full_like(x, np.nan)
    lo, mid, hi = x < e1, (x >= e1) & (x < e2), x >= e2
    c[lo], c[mid], c[hi] = poly(p['blue'], x[lo]), poly(p['mid'], x[mid]), poly(p['red'], x[hi])
    return np.asarray(excess, dtype=float) - c


def _apply_quality_cuts_dr4(df):
    """DR4 version of apply_quality_cuts: same cut families and the same colour-masking logic, thresholds and the C*
    trend from --dr4-cuts (HANDOFF §4.4).  6p conditioning is off in DR4, so masked rows keep their astrometry."""
    keep = np.ones(len(df), dtype=bool)
    phot_bad = np.zeros(len(df), dtype=bool)
    report = []
    g = df['gmag'].to_numpy(dtype=float)
    # DR3-equivalent acceptance (Hernandez+26 Eq. 44; user 12-02): N_vpu >= 9 & sigma5d_max < 1.2 gamma4(G)
    gam4 = np.minimum(10 ** (0.2 * np.maximum(np.maximum(6 - g, 0), g - 18)), 10)
    acc = (df['visibility_periods_used'].to_numpy(float) >= 9) & \
          (df['astrometric_sigma5d_max'].to_numpy(float) < 1.2 * gam4)
    keep &= acc; report.append(f'Eq.44 acceptance (N_vpu>=9, sigma5d_max<1.2 gamma4) {(~acc).sum():,}')
    # unreliable_astrometry: logged only, never cut (97.5 % at G* = 21; user 12-02)
    ua = df['unreliable_astrometry'].astype(bool).to_numpy()
    report.append(f'[not cut] unreliable_astrometry {ua.sum():,} (G<19: {(ua & (g < 19)).sum():,}, '
                  f'G 19-20: {(ua & (g >= 19) & (g < 20)).sum():,}, G>=20: {(ua & (g >= 20)).sum():,})')
    if EXCLUDE_NSS:
        # bits (checked on the Sculptor cone vs gaia_source.astrometry_origin, 12-02): 1 = astrometric orbit /
        # acceleration, 2 / 4 = spectroscopic / eclipsing (DR3 convention), 8 = new in DR4, AGIS astrometry kept
        # (resolved-pair / nss_multiplicity list, inferred) -> a neighbour indicator: logged, not cut
        fl = df['non_single_star'].fillna(0).to_numpy(float).astype(int)
        nss = (fl & 7) > 0
        keep &= ~nss
        pass
    for _c, _lab in [('blended', 'blended>0'), ('sea_env_flag', 'sea_env_flag 2|3 (extended)')]:
        if _c in df.columns:      # logged only (DR4 papers: candidate covariates / cuts, not adopted)
            _v = df[_c].to_numpy(float)
            _n = int((_v > 0).sum()) if _c == 'blended' else int(np.isin(_v, [2, 3]).sum())
            report.append(f'[not cut] {_lab} {_n:,}')
    if EXCLUDE_NSS:
        report.append(f'non_single_star bits 1|2|4 (--exclude-nss) {nss.sum():,}; [not cut] bit 8 only {((fl & 8) > 0).sum() - ((fl & 8 > 0) & nss).sum():,}')
    cstar = corrected_bp_rp_excess_dr4(df['phot_bp_rp_excess_factor'], df['bp_rp'])
    a, b, c = _rel.cut('cstar_sigma')
    bad = np.isfinite(cstar) & (np.abs(cstar) > _rel.cut('cstar_nsigma') * (a + b * g ** c))
    phot_bad |= bad; report.append(f'C* {bad.sum():,}')
    for col, thr, lab in [(_rel.cut('aen_column'), _rel.cut('aen_max'), 'AEN-replacement'),
                          ('ipd_frac_multi_peak', _rel.cut('ipd_multi_max'), 'ipd_multi'),
                          ('classprob_dsc_combmod_galaxy', _rel.cut('galaxy_prob_max'), 'P_gal')]:
        if col not in df.columns:
            raise RuntimeError(f'DR4 quality cut column {col} not in the cache')
        v = df[col].to_numpy(dtype=float)
        bad = np.isfinite(v) & (v > thr)
        keep &= ~bad; report.append(f'{lab}({col} > {thr}) {bad.sum():,}')
    if _strict_on():
        raise SystemExit('--strict-quality is not defined for --release dr4 yet')
    df = df.copy()
    df['colour_masked'] = False
    rescue = keep & phot_bad
    if QUALITY_CSTAR_AS_MISSING_COLOUR and rescue.any():
        for col in _COLOUR_COLS:
            if col in df.columns:
                df[col] = df[col].astype('float64'); df.loc[rescue, col] = np.nan
        df.loc[rescue, 'colour_masked'] = True
        report.append(f'kept with colour masked {rescue.sum():,}')
    else:
        keep &= ~phot_bad
    print(f'  DR4 quality cuts removed {(~keep).sum():,} / {len(df):,} ({", ".join(report)})')
    return df[keep].reset_index(drop=True)


def _crf4_flags_dr4(source_ids):
    """High-purity QSO flag for DR4: gaia_crf4.in_crf4 (audit §D.6), from the all-sky id list built on day 0."""
    from config import popfit_data_path
    path = popfit_data_path('gaiadr4_crf4_in_crf4_source_ids.npy', must_exist=False)
    if not os.path.exists(path):
        raise RuntimeError(f'--release dr4: {path} missing; build it from gaia_crf4 (in_crf4 = true) on day 0 '
                           f'(dr4_tools/build_crf4_ids.py)')
    ids = np.load(path)
    sid = np.asarray(source_ids, dtype=np.int64)
    out = np.isin(sid, ids)
    print(f'  Gaia-CRF4 (in_crf4) cross-match: {out.sum():,} / {len(sid):,} sources  [{len(ids):,} all-sky ids]')
    return out
