"""DR4 Gaia-CRF4 quasar table from the tables readable on 2026-12-02: the CRF4 id list is qso_candidates with
gaia_crf_source = true (dr4/qso_candidates_flags.parquet from scan_qsocand_crf.py; 2,827,696 ids = the published
CRF4 size), joined per region to all_source_astrometry (hard error if an id is missing) + all_source_photometry, and
to dr3_neighbourhood (probable_match) for source_id_dr3.  Output column in_crf4 = true for every row, derived from
gaia_crf_source (gaia_crf4 itself unreadable: no source_category / in_crf3 columns here).

A DR4 quasar with exactly one probable DR3 match gets source_id_dr3; with 0 or > 1 it gets null (counted).  A DR3 id
claimed by > 1 CRF4 quasar is nulled for all of them at --combine (no double counting).
No quality cut, no P_gal cut.  Resumable, random region order (seed 2026), --combine [--partial].
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.expanduser('~/home/pop_fit_work/local_dr4'))
import gaia_dr4_local as G  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_crf4_dr4_local import read_region  # noqa: E402
from build_crf3track_dr4_local import ASA_LITE, ASP_LITE  # noqa: E402

N3_COLS = ['source_id', 'dr3_source_id', 'probable_match']
FLAGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dr4', 'qso_candidates_flags.parquet')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--combine', action='store_true')
    ap.add_argument('--partial', action='store_true')
    a = ap.parse_args()
    parts = os.path.join(a.out, 'parts_crf4q'); os.makedirs(parts, exist_ok=True)
    tabs = ['dr3_neighbourhood', 'all_source_astrometry', 'all_source_photometry']
    for n, c in zip(tabs, [N3_COLS, ASA_LITE, ASP_LITE]):
        G.require_columns(n, c)
    regs = G.same_regions(tabs)
    fl = pq.read_table(FLAGS)
    fl = fl.filter(fl['gaia_crf_source']).drop_columns(['gaia_crf_source'])
    fl = fl.rename_columns(['source_id'] + ['qc_' + c for c in fl.column_names[1:]])
    crf_ids = fl['source_id'].to_numpy()
    if len(crf_ids) != 2827696:
        raise SystemExit(f'CRF4 id list has {len(crf_ids):,} ids, expected 2,827,696')

    if a.combine:
        pf = sorted(glob.glob(os.path.join(parts, 'region=*.parquet')))
        if len(pf) != len(regs) and not a.partial:
            raise SystemExit(f'only {len(pf)} / {len(regs)} region parts; rerun without --combine (or --partial)')
        t = pa.concat_tables([pq.read_table(p) for p in pf], promote_options='default').sort_by('source_id')
        sid = t['source_id'].to_numpy()
        if len(np.unique(sid)) != len(sid):
            raise SystemExit('duplicate DR4 source_id (hard error)')
        if len(pf) == len(regs) and not np.array_equal(sid, np.sort(crf_ids)):
            raise SystemExit(f'id set mismatch: {len(sid):,} rows vs {len(crf_ids):,} CRF4 ids')
        # all in int64 (a float round trip corrupts 19-digit ids): null the DR3 link of ids claimed by > 1 quasar
        c3 = t['source_id_dr3'].combine_chunks()
        valid = c3.is_valid().to_numpy(zero_copy_only=False)
        s3 = c3.fill_null(0).to_numpy()
        u, c = np.unique(s3[valid], return_counts=True)
        dup = valid & np.isin(s3, u[c > 1])
        col = pa.array(s3, type=pa.int64(), mask=~valid | dup)
        t = t.set_column(t.column_names.index('source_id_dr3'), 'source_id_dr3', col)
        logs = [json.load(open(p[:-len('.parquet')] + '.json')) for p in pf]
        summ = {k: int(sum(l[k] for l in logs)) for k in logs[0] if isinstance(logs[0][k], int)}
        summ.update(regions_done=len(pf), regions_total=len(regs), rows_out=t.num_rows,
                    dr3_link_nulled_shared=int(dup.sum()), with_dr3_link=int(t.num_rows - t['source_id_dr3'].null_count))
        for c_ in ('astro_pipeline', 'quality_flag', 'astrometric_params'):
            v, n_ = np.unique(t[c_].to_numpy(zero_copy_only=False).astype(float), return_counts=True)
            summ[c_] = dict(zip(v.tolist(), n_.tolist()))
        name = 'crf4q_dr4_local' + (f'_partial{len(pf)}of{len(regs)}' if len(pf) != len(regs) else '')
        out = os.path.join(a.out, name + '.parquet')
        pq.write_table(t, out + '.tmp', compression='zstd'); os.replace(out + '.tmp', out)
        json.dump(summ, open(out[:-len('.parquet')] + '.log.json', 'w'), indent=1, default=str)
        print(json.dumps(summ, indent=1, default=str)); print('->', out)
        return

    rid = G.region_of_ids(crf_ids, regs)
    by_reg = {}
    order_idx = np.argsort(rid, kind='stable'); rs = np.asarray(rid)[order_idx]
    bounds = np.flatnonzero(np.r_[True, rs[1:] != rs[:-1], True])
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        by_reg[rs[b0]] = order_idx[b0:b1]
    t0 = time.time(); done = 0; nrow = 0
    order = [regs[j] for j in np.random.default_rng(2026).permutation(len(regs))]
    for i, reg in enumerate(order):
        dst = os.path.join(parts, f'region={reg}.parquet')
        if os.path.exists(dst):
            continue
        key = reg if reg in by_reg else regs.index(reg)
        idx = by_reg.get(key, np.array([], int))
        t = fl.take(pa.array(idx)).append_column('in_crf4', pa.array(np.ones(len(idx), bool)))
        ids = t['source_id'].to_numpy()
        lg = {'region': reg, 'crf4_ids': len(ids)}
        if len(ids):
            n3 = pa.concat_tables([pq.read_table(f, columns=N3_COLS) for f in G.files_in_regions('dr3_neighbourhood', [reg])])
            n3 = n3.filter(pc.and_(pc.is_in(n3['source_id'], value_set=pa.array(ids)), pc.equal(n3['probable_match'], True)))
            d4 = n3['source_id'].to_numpy(); u4, c4 = np.unique(d4, return_counts=True)
            one = np.isin(d4, u4[c4 == 1])
            lg['dr4_multi_probable'] = int((c4 > 1).sum()); lg['dr4_no_probable'] = int(len(ids) - len(u4))
            n3 = n3.filter(pa.array(one)).select(['source_id', 'dr3_source_id']).rename_columns(['source_id', 'source_id_dr3'])
        else:
            n3 = pa.table({'source_id': pa.array([], pa.int64()), 'source_id_dr3': pa.array([], pa.int64())})
            lg['dr4_multi_probable'] = 0; lg['dr4_no_probable'] = 0
        t = t.join(n3, 'source_id', join_type='left outer')
        for n, cols in [('all_source_astrometry', ASA_LITE), ('all_source_photometry', ASP_LITE)]:
            x = read_region(n, reg, cols, ids) if len(ids) else pa.table(
                {c: pa.array([], type=G.schema(n).field(c).type) for c in cols})
            if n == 'all_source_astrometry' and x.num_rows != len(ids):
                raise SystemExit(f'region={reg}: all_source_astrometry has {x.num_rows} of {len(ids)} CRF4 ids (hard error)')
            t = t.join(x, 'source_id', join_type='left outer')
        t = t.sort_by('source_id')
        pq.write_table(t, dst + '.tmp', compression='zstd'); os.replace(dst + '.tmp', dst)
        json.dump(lg, open(dst[:-len('.parquet')] + '.json', 'w'))
        done += 1; nrow += t.num_rows
        if done % 25 == 0 or done == 1:
            el = time.time() - t0
            print(f'{i + 1}/{len(regs)} regions, {nrow:,} rows, {el / 60:.1f} min ({el / done:.2f} s/region)', flush=True)
    print(f'done: {done} regions this session, {nrow:,} rows, {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
