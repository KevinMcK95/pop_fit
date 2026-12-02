"""DR4 target cone from the local mirror: all_source_astrometry (main AGIS, HANDOFF §4.5) + photometry / flags /
DSC / gaia_source-provenance left joins.  Writes <out>.parquet and <out>.log.json (row counts per
astrometric_params, rows missing from each joined table, gaia_source astrometry_origin counts = the
SEAPipe / CF / NSS rows that pass 0 drops, which §4.5 asks us to log).  Diagnostics + the DR3-vs-DR4 comparisons;
fit.py gets its cones through the release switch, not from here.

    python dr4_cone.py --target sculptor --out ~/home/pop_fit_work/cones_dr4/sculptor
    python dr4_cone.py --ra 15.0183 --dec -33.7186 --radius 1.4893 --out x
Centre and radius default to fit.py's (_get_field_center, _auto_search_radius_deg) -- identical to the DR3 cones.
"""
import argparse
import json
import os
import sys

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.environ.get('POPFIT_REPO', os.path.expanduser('~/home/pop_fit_work/popfit')))
import gaia_dr4_local as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target')
    ap.add_argument('--ra', type=float); ap.add_argument('--dec', type=float); ap.add_argument('--radius', type=float)
    ap.add_argument('--out', required=True, help='path stem')
    a = ap.parse_args()
    if a.target:
        import data
        lvd = data.load_lvd_catalog()
        ra, dec = data._get_field_center(a.target, lvd)
        r = a.radius or data._auto_search_radius_deg(a.target, lvd)
    else:
        ra, dec, r = a.ra, a.dec, a.radius
    t, log = G.cone_joined(float(ra), float(dec), float(r))
    log.update(target=a.target, root=str(G.root()))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    meta = {b'cone': json.dumps({k: v for k, v in log.items() if k != 'regions'}).encode()}
    pq.write_table(t.replace_schema_metadata({**(t.schema.metadata or {}), **meta}), a.out + '.parquet',
                   compression='zstd')
    json.dump(log, open(a.out + '.log.json', 'w'), indent=1)
    print(f"{a.target or 'cone'}: {t.num_rows:,} rows, {len(log['regions'])} regions; astrometric_params "
          f"{log['astrometric_params_counts']}; join gaps {log['missing_join']}; gaia_source origin "
          f"{log.get('gaia_source_astrometry_origin_counts')} -> {a.out}.parquet")


if __name__ == '__main__':
    main()
