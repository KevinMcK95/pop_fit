"""Build the DR4 quasar table (gaia_crf4 x all_source_astrometry x all_source_photometry [x ap_class]) from the
local Flatiron DR4 mirror -- the DR4 counterpart of crf3_local/build_crf3_dr3_local.py.

Sample: EVERY gaia_crf4 row (the candidates considered, ~4.2 M [ESA]), with its flags in_crf4 (= accepted, the
calibrator set), source_category, in_crf3, source_id_dr3, in_dr3_astrometric_selection.  Downstream selects
in_crf4 = true by default (audit §D.6).  Astrometry from all_source_astrometry (main AGIS, as the pop fits: HANDOFF
§4.5) -- the DR3 CRF3 table also had AGIS astrometry, so DR3-vs-DR4 compares like with like.
Columns: the qso_bins CANON set under DR4 names (astrometric_params replaces astrometric_params_solved) + the
extra quality / scan columns.  NO P_gal cut, no quality cut: this is the raw table (user 12-01: P_gal > 0.5 is not
applied to quasars).

Resumable: one part per region in <out>/parts/ (atomic writes); --combine checks the id set equals the gaia_crf4
id set exactly (no missing ids in all_source_astrometry -- hard error) and writes <out>/crf4_dr4_local.parquet.

    GAIA_DR4_ROOT=... python -I build_crf4_dr4_local.py --out DIR [--fast] [--combine [--partial]]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.expanduser('~/home/pop_fit_work/local_dr4'))
import gaia_dr4_local as G  # noqa: E402

CRF_COLS = ['source_id', 'in_crf4', 'source_category', 'in_crf3', 'source_id_dr3', 'in_dr3_astrometric_selection']
ASA_COLS = ['source_id', 'ra', 'dec', 'l', 'b', 'ecl_lat', 'pmra', 'pmdec', 'parallax',
            'pmra_error', 'pmdec_error', 'parallax_error', 'pmra_pmdec_corr', 'parallax_pmra_corr',
            'parallax_pmdec_corr', 'astrometric_params', 'astro_pipeline', 'quality_flag', 'nu_eff_used_in_astrometry',
            'pseudocolour', 'pseudocolour_error', 'parallax_pseudocolour_corr', 'pmra_pseudocolour_corr',
            'pmdec_pseudocolour_corr', 'visibility_periods_used', 'ruwe', 'tentative_parallax_bias',
            'astrometric_excess_noise', 'astrometric_gof_al', 'astrometric_n_good_obs_al', 'ipd_gof_harmonic_amplitude',
            'ipd_frac_multi_peak', 'ipd_frac_odd_win', 'ipd_frac_high_gof', 'duplicated_source', 'in_gaia_source',
            'unreliable_astrometry', 'blended_transits', 'matched_transits',
            'scan_direction_strength_k1', 'scan_direction_strength_k2', 'scan_direction_strength_k3',
            'scan_direction_strength_k4', 'scan_direction_mean_k1', 'scan_direction_mean_k2', 'scan_direction_mean_k3',
            'scan_direction_mean_k4']
ASP_COLS = ['source_id', 'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag', 'bp_rp',
            'phot_g_mean_flux', 'phot_bp_mean_flux', 'phot_rp_mean_flux', 'phot_g_mean_flux_error',
            'phot_bp_mean_flux_error', 'phot_rp_mean_flux_error', 'phot_bp_n_obs', 'phot_rp_n_obs',
            'phot_bp_n_blended_transits', 'phot_rp_n_blended_transits', 'nu_eff', 'nu_eff_error']
APC_COLS = ['source_id', 'classprob_dsc_combmod_galaxy', 'classprob_dsc_combmod_quasar']
# --fast: one table (gaia_source = consolidated best astrometry + photometry + DSC) instead of three; astrometry_origin
# kept so like-for-like AGIS rows can be selected (astrometry_origin == 'all_source_astrometry').  Quasars outside
# gaia_source are counted (hard error only in the full mode).
GS_COLS = ['source_id', 'ra', 'dec', 'l', 'b', 'ecl_lat', 'pmra', 'pmdec', 'parallax', 'pmra_error', 'pmdec_error',
           'parallax_error', 'pmra_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr', 'astrometric_params',
           'astrometry_origin', 'nu_eff_used_in_astrometry', 'pseudocolour', 'pseudocolour_error',
           'parallax_pseudocolour_corr', 'pmra_pseudocolour_corr', 'pmdec_pseudocolour_corr', 'visibility_periods_used',
           'ruwe', 'tentative_parallax_bias', 'astrometric_excess_noise', 'astrometric_gof_al',
           'ipd_gof_harmonic_amplitude', 'ipd_frac_multi_peak', 'ipd_frac_odd_win', 'phot_g_mean_mag', 'phot_bp_mean_mag',
           'phot_rp_mean_mag', 'bp_rp', 'phot_g_mean_flux', 'phot_bp_mean_flux', 'phot_rp_mean_flux',
           'classprob_dsc_combmod_galaxy', 'classprob_dsc_combmod_quasar']


def read_region(name, reg, cols, ids):
    parts = []
    for f in G.files_in_regions(name, [reg]):
        t = pq.read_table(f, columns=cols)
        parts.append(t.filter(pc.is_in(t['source_id'], value_set=pa.array(ids))))
    return pa.concat_tables(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--combine', action='store_true')
    ap.add_argument('--no-ap-class', action='store_true', help='skip the DSC join (ap_class)')
    ap.add_argument('--fast', action='store_true', help='gaia_crf4 x gaia_source only (one big table read per region)')
    ap.add_argument('--order', choices=['sorted', 'random'], default='random',
                    help='region processing order; random (seeded) makes any partial build an unbiased all-sky subsample')
    ap.add_argument('--partial', action='store_true', help='with --combine: combine the regions done so far')
    a = ap.parse_args()
    parts = os.path.join(a.out, 'parts_fast' if a.fast else 'parts'); os.makedirs(parts, exist_ok=True)
    if a.fast:
        tabs, spec = ['gaia_crf4', 'gaia_source'], [('gaia_source', GS_COLS)]
        G.require_columns('gaia_crf4', CRF_COLS); G.require_columns('gaia_source', GS_COLS)
    else:
        tabs = ['gaia_crf4', 'all_source_astrometry', 'all_source_photometry'] + ([] if a.no_ap_class else ['ap_class'])
        for n, c in zip(tabs, [CRF_COLS, ASA_COLS, ASP_COLS, APC_COLS]):
            G.require_columns(n, c)
        spec = [('all_source_astrometry', ASA_COLS), ('all_source_photometry', ASP_COLS)] + \
            ([] if a.no_ap_class else [('ap_class', APC_COLS)])
    regs = G.same_regions(tabs)
    outname = 'crf4_dr4_local' + ('_fast' if a.fast else '')

    if a.combine:
        pf = sorted(glob.glob(os.path.join(parts, 'region=*.parquet')))
        done_regs = [os.path.basename(p)[len('region='):-len('.parquet')] for p in pf]
        if len(pf) != len(regs) and not a.partial:
            raise SystemExit(f'only {len(pf)} / {len(regs)} region parts; rerun without --combine (or --partial)')
        t = pa.concat_tables([pq.read_table(p) for p in pf], promote_options='default').sort_by('source_id')
        crf_ids = pa.concat_tables([pq.read_table(f, columns=['source_id']) for f in
                                    G.files_in_regions('gaia_crf4', done_regs)])['source_id'].to_numpy()
        sid = t['source_id'].to_numpy()
        if len(sid) != len(np.unique(sid)) or not np.array_equal(np.sort(sid), np.sort(crf_ids)):
            raise SystemExit(f'id set mismatch: {len(sid):,} rows vs {len(crf_ids):,} gaia_crf4 ids')
        out = os.path.join(a.out, outname + (f'_partial{len(pf)}of{len(regs)}' if len(pf) != len(regs) else '') + '.parquet')
        pq.write_table(t, out + '.tmp', compression='zstd'); os.replace(out + '.tmp', out)
        n4 = int(pc.sum(t['in_crf4']).as_py())
        print(f'wrote {t.num_rows:,} rows x {t.num_columns} cols -> {out}; in_crf4 {n4:,}; '
              f'id set == gaia_crf4 exactly')
        return

    t0 = time.time(); done = 0; nrow = 0; n_absent = 0
    order = list(regs) if a.order == 'sorted' else [regs[j] for j in np.random.default_rng(2026).permutation(len(regs))]
    for i, reg in enumerate(order):
        dst = os.path.join(parts, f'region={reg}.parquet')
        if os.path.exists(dst):
            continue
        crf = pa.concat_tables([pq.read_table(f, columns=CRF_COLS) for f in G.files_in_regions('gaia_crf4', [reg])])
        ids = crf['source_id'].to_numpy()
        t = crf
        for n, cols in spec:
            x = read_region(n, reg, cols, ids) if len(ids) else pa.table({c: pa.array([], type=G.schema(n).field(c).type) for c in cols})
            if n not in ('ap_class', 'gaia_source') and x.num_rows != len(ids):
                raise SystemExit(f'region={reg}: {n} has {x.num_rows} of {len(ids)} gaia_crf4 ids (hard error)')
            n_absent += len(ids) - x.num_rows if n == 'gaia_source' else 0
            t = t.join(x, 'source_id', join_type='left outer')
        t = t.sort_by('source_id')
        pq.write_table(t, dst + '.tmp', compression='zstd'); os.replace(dst + '.tmp', dst)
        done += 1; nrow += t.num_rows
        if done % 50 == 0:
            el = time.time() - t0
            print(f'{i + 1}/{len(regs)} regions, {nrow:,} rows, {el / 60:.1f} min ({el / done:.2f} s/region)'
                  + (f'; {n_absent:,} gaia_crf4 rows not in gaia_source' if a.fast else ''), flush=True)
    print(f'done: {done} regions this session, {nrow:,} rows, {(time.time() - t0) / 60:.1f} min'
          + (f'; {n_absent:,} gaia_crf4 rows not in gaia_source' if a.fast else ''))


if __name__ == '__main__':
    main()
