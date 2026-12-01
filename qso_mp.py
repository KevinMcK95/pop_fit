"""ipd_frac_multi_peak of the GP-conditioning QSOs (prod_v3j2cand11, 2026-11-20; v3j2cand 1.1 quasar rule: the multi-peak terms are SHARED by stars
and quasars, so the conditioning QSOs need their real multi-peak; the QSO-candidate cache of data.query_gaia_qso_candidates has no such column).

fetch(source_id)            -> pd.Series(ipd_frac_multi_peak, index=source_id); TAP upload join on gaiadr3.gaia_source; hard error on any failure,
                               any missing source or any null value (no fallback data)
cached(qso_cache, source_id) -> the same, cached next to the QSO cache as <qso_cache>.ipdmp.csv.gz, keyed by the cache's source_id set
                               (a different set is a hard error: delete the sidecar to refetch)
"""
import os, time
import numpy as np, pandas as pd

TAP_URLS = {'heidelberg': 'https://gaia.ari.uni-heidelberg.de/tap', 'esa': 'https://gea.esac.esa.int/tap-server/tap'}
CHUNK = 50_000
QUERY = 'SELECT g.source_id, g.ipd_frac_multi_peak FROM gaiadr3.gaia_source AS g JOIN TAP_UPLOAD.t AS u ON g.source_id = u.source_id'


def _run(tbl, n, retries=3):
    import pyvo
    errors = []
    for server, url in TAP_URLS.items():
        for k in range(retries):
            try:
                job = pyvo.dal.TAPService(url).submit_job(QUERY, uploads={'t': tbl}, maxrec=n + 10)
                job.run(); job.wait(phases=['COMPLETED', 'ERROR', 'ABORTED'], timeout=1800)
                if job.phase != 'COMPLETED':
                    raise RuntimeError(f'job phase {job.phase}')
                r = job.fetch_result().to_table().to_pandas()
                try:
                    job.delete()
                except Exception:                             # noqa: BLE001 - cleanup only
                    pass
                return r, server
            except Exception as exc:                          # noqa: BLE001 - retry / fail over, then hard error
                errors.append(f'{server} attempt {k + 1}: {str(exc)[:200]}')
                time.sleep(15 * (k + 1))
    raise RuntimeError('qso_mp: all TAP mirrors failed: ' + ' | '.join(errors))


def fetch(source_id, verbose=True):
    from astropy.table import Table
    sid = np.asarray(source_id, np.int64)
    if len(np.unique(sid)) != len(sid):
        raise ValueError('qso_mp.fetch: duplicate source_ids')
    out = []
    t0 = time.time()
    for i in range(0, len(sid), CHUNK):
        part = sid[i:i + CHUNK]
        r, server = _run(Table({'source_id': part}), len(part))
        r.columns = [c.lower() for c in r.columns]
        r_id = r.source_id.to_numpy(np.int64)
        if len(r) != len(part) or set(r_id) != set(part):
            raise RuntimeError(f'qso_mp.fetch: {len(part)} ids sent, {len(r)} rows returned ({len(set(part) - set(r_id))} missing) - truncated / incomplete')
        out.append(pd.Series(r.ipd_frac_multi_peak.to_numpy(float), index=r_id))
        if verbose:
            print(f'    qso_mp: {min(i + CHUNK, len(sid)):,}/{len(sid):,} QSOs ({server}, {time.time() - t0:.0f}s)', flush=True)
    s = pd.concat(out).loc[sid]
    if not np.isfinite(s.to_numpy()).all():
        raise RuntimeError(f'qso_mp.fetch: {int((~np.isfinite(s.to_numpy())).sum())} null ipd_frac_multi_peak values')
    return s


def cached(qso_cache, source_id):
    path = qso_cache + '.ipdmp.csv.gz'
    sid = np.asarray(source_id, np.int64)
    if os.path.exists(path):
        c = pd.read_csv(path, dtype={'source_id': np.int64, 'ipd_frac_multi_peak': float})
        if len(c) == len(np.unique(sid)) and set(c.source_id) == set(sid) and np.isfinite(c.ipd_frac_multi_peak).all():
            return c.set_index('source_id').ipd_frac_multi_peak
        raise RuntimeError(f'{path}: source set differs from the QSO cache or has nulls (delete it to refetch)')
    s = fetch(np.unique(sid))
    pd.DataFrame({'source_id': s.index.to_numpy(np.int64), 'ipd_frac_multi_peak': s.to_numpy(float)}).to_csv(path, index=False)
    return s
