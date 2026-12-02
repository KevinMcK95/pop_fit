"""Day-0 DR4 schema check against the live mirror (first thing at 6am, before any query).

For every table our code uses (dr4_local.gaia_dr4_local.TABLE_HINTS): resolve its directory, count region partitions
and files, read ONE file's schema (and, with --rows, every footer for the row count), then compare
  * the columns our code requests (gaia_dr4_local.COLS, the CRF4 builder, data.py DR4 path) -> MISSING = must fix;
  * the draft data model column list (dr4_prep/datamodel_draft/_audit_work/tables.json) -> added / dropped vs draft;
  * the region partition list across tables (must be identical for region-wise joins).
Writes a markdown report (default ./DR4_SCHEMA_CHECK.md) + JSON; exit 1 if anything our code needs is missing.

    python dr4_tools/dr4_schema_check.py [--rows] [--out DR4_SCHEMA_CHECK]
"""
import argparse
import json
import os
import sys

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'dr4_local'))
import gaia_dr4_local as G  # noqa: E402

DRAFT = os.path.expanduser('~/home/pop_fit_work/dr4_prep/datamodel_draft/_audit_work/tables.json')
EXTRA_NEEDED = {   # beyond gaia_dr4_local.COLS: CRF4 builder + data.py DR4 path
    'gaia_crf4': ['source_id', 'in_crf4', 'source_category', 'in_crf3', 'source_id_dr3', 'in_dr3_astrometric_selection'],
    'dr3_neighbourhood': ['source_id', 'dr3_source_id', 'angular_distance', 'magnitude_difference', 'probable_match'],
    'frame_rotator_source': ['source_id', 'used_for_reference_frame_spin', 'used_for_reference_frame_orientation'],
    'qso_candidates': ['source_id'],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', action='store_true', help='sum row counts from every file footer (slower)')
    ap.add_argument('--out', default='DR4_SCHEMA_CHECK')
    a = ap.parse_args()
    draft = json.load(open(DRAFT)) if os.path.exists(DRAFT) else {}
    need = {k: list(v) for k, v in G.COLS.items()}
    for k, v in EXTRA_NEEDED.items():
        need[k] = sorted(set(need.get(k, [])) | set(v))
    rep, bad, regsets = {}, [], {}
    for name in G.TABLE_HINTS:
        r = dict(table=name)
        try:
            d = G.table_dir(name)
            regs = G.regions(name); regsets[name] = regs
            files = G.files_in_regions(name, regs)
            sch = pq.read_schema(files[0])
            cols = sch.names
            r.update(dir=str(d), n_regions=len(regs), n_files=len(files),
                     levels=[min(map(len, regs)) - 1, max(map(len, regs)) - 1], n_columns=len(cols),
                     types={f.name: str(f.type) for f in sch})
            if a.rows:
                r['n_rows'] = int(sum(pq.ParquetFile(f).metadata.num_rows for f in files))
            miss = [c for c in need.get(name, []) if c not in cols]
            r['missing_needed'] = miss
            if miss:
                bad.append(f'{name}: {miss}')
            dc = list(draft.get(name, {}).get('cols', {}))
            r['vs_draft_added'] = [c for c in cols if dc and c not in dc]
            r['vs_draft_dropped'] = [c for c in dc if c not in cols]
            sid = sch.field('source_id').type if 'source_id' in cols else None
            r['source_id_type'] = str(sid)
        except Exception as e:      # report every table, then fail
            r['error'] = f'{type(e).__name__}: {e}'
            if name in need:
                bad.append(f'{name}: {r["error"]}')
        rep[name] = r
    ref = regsets.get('all_source_astrometry')
    same = {n: (rs == ref) for n, rs in regsets.items()} if ref else {}
    json.dump(dict(root=str(G.root()), tables=rep, same_regions_as_asa=same, problems=bad),
              open(a.out + '.json', 'w'), indent=1)
    with open(a.out + '.md', 'w') as fh:
        fh.write(f'# DR4 schema check (live mirror {G.root()})\n\n')
        fh.write('| table | dir | regions | files | rows | cols | missing (needed by our code) | added vs draft | '
                 'dropped vs draft | same regions as asa |\n|' + '---|' * 10 + '\n')
        for n, r in rep.items():
            if 'error' in r:
                fh.write(f"| {n} | ERROR: {r['error']} |||||||||\n"); continue
            fh.write(f"| {n} | {r['dir']} | {r['n_regions']} (lev {r['levels'][0]}-{r['levels'][1]}) | {r['n_files']} | "
                     f"{r.get('n_rows', '')} | {r['n_columns']} | {', '.join(r['missing_needed']) or '-'} | "
                     f"{', '.join(r['vs_draft_added']) or '-'} | {', '.join(r['vs_draft_dropped']) or '-'} | "
                     f"{same.get(n, '')} |\n")
        fh.write('\n## Problems\n' + ('\n'.join(f'- {b}' for b in bad) if bad else 'none') + '\n')
    print(open(a.out + '.md').read())
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
