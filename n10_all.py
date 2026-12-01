"""All-source Gaia neighbour counts n10 for the kernel-v3 crowding terms (LAB_NOTEBOOK 2.44; user 10-29: 2p sources count
toward real Gaia crowding).

n10_all = number of OTHER gaiadr3.gaia_source entries (any astrometric solution, any G) within 10″ of each source, counted
server-side by a TAP upload join (no download of the surrounding field, no edge effects).  real2p's n10 counted 5p/6p
neighbours only (pop_fit downloads exclude 2p); a calibration JSON with "n10_sources": "all" pairs with these counts.
Validation 10-29 (Leo I, 2,000 sources inside the BP3M all-source table): server = local count for 99.3%, max |Δ| = 1
(boundary rounding); mean n10 2.10 all-source vs 1.32 5p/6p.

count(source_id, ra, dec)       -> (N,) int counts; hard error on any failure (no fallback data)
cached(cache_csv, source_id, ra, dec) -> counts for a pop_fit download, cached next to it as <cache>.n10all.csv.gz
"""
import os, time
import numpy as np, pandas as pd

TAP_URLS = {'heidelberg': 'https://gaia.ari.uni-heidelberg.de/tap', 'esa': 'https://gea.esac.esa.int/tap-server/tap'}
RADIUS_ARCSEC = 10.0
CHUNK = 50_000
QUERY = """SELECT u.source_id, COUNT(*) AS n FROM TAP_UPLOAD.t AS u JOIN gaiadr3.gaia_source AS g
ON 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', u.ra, u.dec, {r:.10f}))
WHERE g.source_id <> u.source_id GROUP BY u.source_id"""


def _run(tbl, retries=3):
    import pyvo
    errors = []
    for server, url in TAP_URLS.items():
        for k in range(retries):
            try:
                res = pyvo.dal.TAPService(url).run_async(QUERY.format(r=RADIUS_ARCSEC / 3600.0), uploads={'t': tbl},
                                                         maxrec=10_000_000)
                return res.to_table().to_pandas(), server
            except Exception as exc:                     # noqa: BLE001 - retry / fail over, then hard error
                errors.append(f'{server} attempt {k + 1}: {str(exc)[:200]}')
                time.sleep(15 * (k + 1))
    raise RuntimeError('n10_all: all TAP mirrors failed: ' + ' | '.join(errors))


def count(source_id, ra, dec, verbose=True):
    from astropy.table import Table
    sid = np.asarray(source_id, np.int64); ra = np.asarray(ra, float); dec = np.asarray(dec, float)
    if len(np.unique(sid)) != len(sid):
        raise ValueError('n10_all.count: duplicate source_ids')
    out = np.zeros(len(sid), np.int64)
    pos = pd.Series(np.arange(len(sid)), index=sid)
    t0 = time.time()
    for i in range(0, len(sid), CHUNK):
        sl = slice(i, i + CHUNK)
        tbl = Table({'source_id': sid[sl], 'ra': ra[sl], 'dec': dec[sl]})
        r, server = _run(tbl)
        r_id = r.source_id.to_numpy(np.int64)
        if not np.isin(r_id, sid[sl]).all():
            raise RuntimeError('n10_all.count: unknown source_ids returned')
        out[pos.loc[r_id].to_numpy()] = r.n.to_numpy(np.int64)       # sources absent from the result have 0 neighbours
        if verbose:
            print(f'    n10_all: {min(i + CHUNK, len(sid)):,}/{len(sid):,} sources ({server}, {time.time() - t0:.0f}s)', flush=True)
    return out


def cached(cache_csv, source_id, ra, dec):
    """Counts for the sources of one pop_fit download; cache file keyed by the download's source_id set."""
    path = cache_csv + '.n10all.csv.gz'
    sid = np.asarray(source_id, np.int64)
    if os.path.exists(path):
        c = pd.read_csv(path, dtype={'source_id': np.int64, 'n10_all': np.int64})
        if len(c) == len(sid) and set(c.source_id) == set(sid):
            return c.set_index('source_id').n10_all.loc[sid].to_numpy()
        raise RuntimeError(f'{path}: source set differs from the download (delete it to recount)')
    n = count(sid, ra, dec)
    pd.DataFrame({'source_id': sid, 'n10_all': n}).to_csv(path, index=False)
    return n
