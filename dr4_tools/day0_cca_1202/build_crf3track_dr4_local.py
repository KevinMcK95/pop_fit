"""DR4 astrometry for the DR3 CRF3 quasars, matched through the official DR3 -> DR4 cross-match (Cross_match/
Dr3Neighbourhood, probable_match = true).  Day-0 route while gaia_crf4 / gaia_source / ap_class are unreadable on the
mirror (permissions): it gives the SAME-QUASAR DR3-vs-DR4 comparison (the maps' default `common` sample) without
the DR4 in_crf4 flag.  The output has NO in_crf4 column on purpose: it is not the DR4 calibrator set.  When gaia_crf4
is readable, the reference build is build_crf4_dr4_local.py.

Per region (Dr3Neighbourhood is partitioned by the DR4 source_id, like every big table):
  * Dr3Neighbourhood rows with dr3_source_id in the CRF3 id list and probable_match = true;
  * a DR3 quasar with > 1 probable DR4 match, or a DR4 source matched by > 1 CRF3 quasar: dropped and counted
    (no double counting); a CRF3 quasar with no probable match anywhere is counted at --combine;
  * join all_source_astrometry (all rows must exist -- hard error) and all_source_photometry (left join).
No quality cut, no P_gal cut (user 12-01).  Resumable, random region order (seed 2026), --combine [--partial].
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
from build_crf4_dr4_local import ASA_COLS, ASP_COLS, read_region  # noqa: E402

# --lite: only what qso_dr3_dr4_maps.py / qso_local_field.py read (+ the main quality columns); ~3x fewer bytes decoded
ASA_LITE = ['source_id', 'ra', 'dec', 'l', 'b', 'pmra', 'pmdec', 'parallax', 'pmra_error', 'pmdec_error', 'parallax_error',
            'pmra_pmdec_corr', 'astrometric_params', 'tentative_parallax_bias', 'ruwe', 'astrometric_gof_al',
            'astrometric_excess_noise', 'ipd_gof_harmonic_amplitude', 'ipd_frac_multi_peak', 'visibility_periods_used',
            'nu_eff_used_in_astrometry', 'pseudocolour',
            # selection / logging columns (DR4 papers: astro_pipeline = 3 & quality_flag = 0 & params = 95 is the
            # main-AGIS high-confidence set; quality_flag 8 = duplicate loser)
            'astro_pipeline', 'quality_flag', 'unreliable_astrometry', 'blended', 'sea_env_flag', 'raw_g_mean_mag',
            'duplicated_source']
ASP_LITE = ['source_id', 'phot_g_mean_mag', 'bp_rp']
N3_COLS = ['source_id', 'dr3_source_id', 'angular_distance', 'magnitude_difference', 'proper_motion_propagation',
           'probable_match']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crf3', default=os.path.expanduser('~/home/systematics_work/crf3_local/crf3_dr3_local.parquet'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--combine', action='store_true')
    ap.add_argument('--partial', action='store_true')
    ap.add_argument('--lite', action='store_true', help='minimal columns (ASA_LITE / ASP_LITE); own parts dir + output name')
    a = ap.parse_args()
    sfx = '_lite2' if a.lite else ''   # _lite2: + astro_pipeline / quality_flag etc. (12-02); old _lite parts lack them
    asa_cols, asp_cols = (ASA_LITE, ASP_LITE) if a.lite else (ASA_COLS, ASP_COLS)
    parts = os.path.join(a.out, 'parts_crf3track' + sfx); os.makedirs(parts, exist_ok=True)
    tabs = ['dr3_neighbourhood', 'all_source_astrometry', 'all_source_photometry']
    for n, c in zip(tabs, [N3_COLS, asa_cols, asp_cols]):
        G.require_columns(n, c)
    regs = G.same_regions(tabs)
    crf3 = pq.read_table(a.crf3, columns=['source_id'])['source_id']
    crf3_set = pa.array(np.unique(crf3.to_numpy()))

    if a.combine:
        pf = sorted(glob.glob(os.path.join(parts, 'region=*.parquet')))
        if len(pf) != len(regs) and not a.partial:
            raise SystemExit(f'only {len(pf)} / {len(regs)} region parts; rerun without --combine (or --partial)')
        t = pa.concat_tables([pq.read_table(p) for p in pf], promote_options='default').sort_by('source_id')
        logs = [json.load(open(p[:-len('.parquet')] + '.json')) for p in pf]
        sid, s3 = t['source_id'].to_numpy(), t['source_id_dr3'].to_numpy()
        # cross-region duplicates (a DR3 id matched in two regions) -> drop all copies, counted
        u, c = np.unique(s3, return_counts=True)
        dup3 = np.isin(s3, u[c > 1])
        if dup3.any():
            t = t.filter(pa.array(~dup3))
        if len(np.unique(t['source_id'].to_numpy())) != t.num_rows:
            raise SystemExit('duplicate DR4 source_id after combine (hard error)')
        summ = {k: int(sum(l[k] for l in logs)) for k in logs[0] if isinstance(logs[0][k], int)}
        summ.update(regions_done=len(pf), regions_total=len(regs), dropped_dr3_multi_region=int(dup3.sum()),
                    rows_out=t.num_rows, crf3_input=len(crf3_set),
                    crf3_unmatched_if_complete=(len(crf3_set) - t.num_rows - int(summ.get('dropped_dr3_multi', 0)))
                    if len(pf) == len(regs) else None,
                    astrometric_params=dict(zip(*[x.tolist() for x in np.unique(t['astrometric_params'].to_numpy(
                        zero_copy_only=False).astype(float), return_counts=True)])))
        name = 'crf3track_dr4_local' + sfx + (f'_partial{len(pf)}of{len(regs)}' if len(pf) != len(regs) else '')
        out = os.path.join(a.out, name + '.parquet')
        pq.write_table(t, out + '.tmp', compression='zstd'); os.replace(out + '.tmp', out)
        json.dump(summ, open(out[:-len('.parquet')] + '.log.json', 'w'), indent=1, default=str)
        print(json.dumps(summ, indent=1, default=str)); print('->', out)
        return

    t0 = time.time(); done = 0; nrow = 0
    order = [regs[j] for j in np.random.default_rng(2026).permutation(len(regs))]
    for i, reg in enumerate(order):
        dst = os.path.join(parts, f'region={reg}.parquet')
        if os.path.exists(dst):
            continue
        n3 = pa.concat_tables([pq.read_table(f, columns=N3_COLS) for f in G.files_in_regions('dr3_neighbourhood', [reg])])
        n3 = n3.filter(pc.is_in(n3['dr3_source_id'], value_set=crf3_set))
        lg = {'region': reg, 'n3_rows_crf3': n3.num_rows}
        n3 = n3.filter(pc.equal(n3['probable_match'], True))
        lg['probable'] = n3.num_rows
        d3, d4 = n3['dr3_source_id'].to_numpy(), n3['source_id'].to_numpy()
        u3, c3 = np.unique(d3, return_counts=True); u4, c4 = np.unique(d4, return_counts=True)
        bad = np.isin(d3, u3[c3 > 1]) | np.isin(d4, u4[c4 > 1])
        lg['dropped_dr3_multi'] = int(np.isin(d3, u3[c3 > 1]).sum()); lg['dropped_dr4_multi'] = int(np.isin(d4, u4[c4 > 1]).sum())
        n3 = n3.filter(pa.array(~bad)).rename_columns(['source_id', 'source_id_dr3', 'n3_angular_distance',
                                                        'n3_magnitude_difference', 'n3_pm_propagation', 'n3_probable_match'])
        ids = n3['source_id'].to_numpy()
        t = n3
        for n, cols in [('all_source_astrometry', asa_cols), ('all_source_photometry', asp_cols)]:
            x = read_region(n, reg, cols, ids) if len(ids) else pa.table(
                {c: pa.array([], type=G.schema(n).field(c).type) for c in cols})
            if n == 'all_source_astrometry' and x.num_rows != len(ids):
                raise SystemExit(f'region={reg}: all_source_astrometry has {x.num_rows} of {len(ids)} matched ids (hard error)')
            lg[f'{n}_rows'] = x.num_rows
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
