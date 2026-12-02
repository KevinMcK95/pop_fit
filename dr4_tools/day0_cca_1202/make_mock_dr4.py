"""Synthetic DR4 mirror for testing the DR4 tooling BEFORE the release (2026-12-01).  NOT DR4 DATA.

Built from local DR3 rows (the CRF3 quasar table and the diagnostic target cones), re-laid out the way the real
mirror is documented (<root>/<Category>/<Table>/data/region=<cell>/sector_001/*.parquet; one adaptive region tree
shared by every table) under DR4 column names (draft data model):

  * DR4 source_id = DR3 source_id + 2 (same level-12 HEALPix bits; NOT a multiple of 128, to catch DR3 id checks);
  * astrometric_params: DR3 5p/6p -> 95, 2p -> 3 (DR4 main AGIS has no 5p class);
  * astrometry values = DR3 values unchanged (so DR4-DR3 same-quasar differences must come out exactly 0);
  * tentative_parallax_bias = -0.017 mas everywhere (a constant, so its subtraction is testable);
  * no phot_bp_rp_excess_factor, no astrometric_excess_noise_sig (removed in DR4);
  * gaia_crf4: every CRF3 quasar with in_crf4 = true, in_crf3 = true, source_id_dr3 = DR3 id, plus 2 % fake
    rejected candidates (in_crf4 = false);
  * gaia_source: every all_source row with a 6p solution; 1 % of cone rows flagged astrometry_origin =
    'gaia_source_environment' (to exercise the provenance log);
  * dr3_neighbourhood: one probable match per source (DR3 id).
The region tree is level 2 everywhere, refined to level 5 around the target cones (adaptive, like the real one).

    python make_mock_dr4.py --qso CRF3.parquet --cone NAME=PARQUET ... --out ROOT
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = '0123456789AB'
LAYOUT = {'all_source_astrometry': 'Astrometry/AllSourceAstrometry',
          'all_source_photometry': 'Photometry/AllSourcePhotometry',
          'all_source_flags': 'AllSourceFlags',
          'ap_class': 'Astrophysical_parameters/ApClass',
          'gaia_source': 'GaiaSource',
          'gaia_crf4': 'Reference_frame/GaiaCrf4',
          'dr3_neighbourhood': 'Cross-match/Dr3Neighbourhood'}


def cell(level, pix):
    s = BASE[pix >> (2 * level)]
    for k in range(level - 1, -1, -1):
        s += str((pix >> (2 * k)) & 3)
    return s


def main():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gaia_dr4_local as G
    import healpy as hp
    ap = argparse.ArgumentParser()
    ap.add_argument('--qso', required=True)
    ap.add_argument('--cone', action='append', default=[])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        shutil.rmtree(a.out)

    q = pd.read_parquet(a.qso)
    cones = []
    for s in a.cone:
        n, p = s.split('=', 1)
        cones.append(pd.read_parquet(p))
    d = pd.concat([q] + cones, ignore_index=True).drop_duplicates('source_id').sort_values('source_id')
    d = d.reset_index(drop=True)
    rng = np.random.default_rng(4)
    dr3_id = d['source_id'].to_numpy(np.int64)
    sid = dr3_id + 2
    sol = d['astrometric_params_solved'].to_numpy()
    if np.any(~np.isin(sol, [3, 31, 95])):
        raise SystemExit('unexpected DR3 solution codes')
    n = len(d)
    col = lambda c, fill=np.nan: d[c].to_numpy() if c in d else np.full(n, fill)

    # region tree: level 2, refined to 5 within 2 deg of each cone centre
    hot = set()
    for c in cones:
        ra0, de0 = float(np.median(c['ra'])), float(np.median(c['dec']))
        for p in hp.query_disc(32, hp.ang2vec(ra0, de0, lonlat=True), np.radians(2.0), nest=True, inclusive=True):
            nm = cell(5, int(p)); hot |= {nm[:k] for k in range(1, 7)}
    regs = []

    def split(nm, lev):
        if lev >= 5 or (lev >= 2 and nm not in hot):
            regs.append(nm); return
        for k in range(4):
            split(nm + str(k), lev + 1)
    for b in BASE:
        split(b, 0)
    regs = sorted(regs)
    rid = G.region_of_ids(sid, regs)

    asa = {c: col(c) for c in G.COLS['all_source_astrometry'] if c in d}
    asa.update(source_id=sid, astrometric_params=np.where(sol == 3, 3, 95).astype(np.int16),
               astro_pipeline=np.full(n, 3, np.int16), tentative_parallax_bias=np.full(n, -0.017),
               ref_epoch=np.full(n, 2017.5), astrometric_chi2_al=np.full(n, np.nan, np.float32),
               astrometric_n_obs_al=col('astrometric_n_good_obs_al'), astrometric_sigma5d_max=1.3 * np.nanmax(np.stack([col('parallax_error'), col('pmra_error'),
                                                                   col('pmdec_error')]), 0),
               astrometric_matched_transits=np.full(n, 30, np.int16), mean_parallax_factor_al=np.zeros(n, np.float32),
               ipd_frac_high_gof=np.zeros(n, np.int8), blended_transits=np.zeros(n, np.int16),
               matched_transits=np.full(n, 30, np.int16), in_gaia_source=sol != 3,
               unreliable_astrometry=np.zeros(n, bool),
               quality_flag=np.where((sol != 3) & (rng.random(n) < 0.01), 8, 0).astype(np.int8),  # 1 % fake dup. losers
               spurious_class=np.zeros(n, np.int8), ipd_gof_harmonic_phase=col('ipd_gof_harmonic_phase', 0.0),
               duplicated_source=col('duplicated_source', False).astype(bool))
    for c in G.COLS['all_source_astrometry']:
        if c not in asa:
            asa[c] = np.full(n, np.nan)
    asp = {c: col(c) for c in G.COLS['all_source_photometry'] if c in d}
    asp.update(source_id=sid, nu_eff=col('nu_eff_used_in_astrometry'), nu_eff_error=np.full(n, 0.01),
               phot_g_n_obs=np.full(n, 300, np.int16), phot_bp_n_contaminated_transits=np.zeros(n, np.int16),
               phot_rp_n_contaminated_transits=np.zeros(n, np.int16), unreliable_g=np.zeros(n, bool),
               unreliable_bp=np.zeros(n, bool), unreliable_rp=np.zeros(n, bool))
    for c in G.COLS['all_source_photometry']:
        if c not in asp:
            asp[c] = np.zeros(n, np.int16)
    asf = dict(source_id=sid, in_qso_candidates=col('in_qso_candidates', False).astype(bool),
               in_galaxy_candidates=col('in_galaxy_candidates', False).astype(bool),
               non_single_star=col('non_single_star', 0).astype(np.int16), phot_variable_flag=np.full(n, 'NOT_AVAILABLE'))
    apc = dict(source_id=sid, **{c: col(c) for c in G.COLS['ap_class'][1:]})
    in_gs = sol != 3
    origin = np.where(rng.random(n) < 0.01, 'gaia_source_environment', 'all_source_astrometry')
    origin[np.isin(dr3_id, q['source_id'])] = 'all_source_astrometry'
    gs = {**asa, **asp, **apc}           # consolidated table: astrometry + photometry + DSC (draft gaia_source has all)
    gs.update(source_id=sid, astrometry_origin=origin, winning_source_id_astro=sid,
              g_photometry_origin=np.full(n, 'PhotPipe'), colour_origin=np.full(n, 'PhotPipe'))
    isq = np.isin(dr3_id, q['source_id'])
    crf = dict(source_id=sid[isq], in_crf4=np.ones(isq.sum(), bool), source_category=np.zeros(isq.sum(), np.int16),
               in_crf3=np.ones(isq.sum(), bool), source_id_dr3=dr3_id[isq],
               in_dr3_astrometric_selection=np.ones(isq.sum(), bool), found_in_catalogue=np.ones(isq.sum(), np.int64))
    # fake rejected candidates: 2 % of non-quasar rows
    fake = np.where(~isq)[0]; fake = fake[rng.random(len(fake)) < 0.02]
    crf_fake = dict(source_id=sid[fake], in_crf4=np.zeros(len(fake), bool),
                    source_category=np.full(len(fake), 9, np.int16), in_crf3=np.zeros(len(fake), bool),
                    source_id_dr3=dr3_id[fake], in_dr3_astrometric_selection=np.zeros(len(fake), bool),
                    found_in_catalogue=np.zeros(len(fake), np.int64))
    crf = {k: np.concatenate([crf[k], crf_fake[k]]) for k in crf}
    o = np.argsort(crf['source_id']); crf = {k: v[o] for k, v in crf.items()}
    nb = dict(source_id=sid, dr3_source_id=dr3_id, angular_distance=np.zeros(n, np.float32),
              magnitude_difference=np.zeros(n, np.float32), proper_motion_propagation=np.ones(n, bool),
              probable_match=np.ones(n, bool))

    tables = {'all_source_astrometry': (asa, None), 'all_source_photometry': (asp, None),
              'all_source_flags': (asf, None), 'ap_class': (apc, None), 'gaia_source': (gs, in_gs),
              'gaia_crf4': (crf, 'crf'), 'dr3_neighbourhood': (nb, None)}
    for name, (cols, mask) in tables.items():
        df = pd.DataFrame(cols)
        if isinstance(mask, str):           # gaia_crf4: its own row set
            r = G.region_of_ids(df['source_id'].to_numpy(np.int64), regs)
        elif mask is not None:
            df, r = df[mask].reset_index(drop=True), rid[mask]
        else:
            r = rid
        base = os.path.join(a.out, LAYOUT[name], 'data')
        tname = os.path.basename(LAYOUT[name])
        for reg in regs:   # every region exists in every table (possibly empty), as in the mirror
            sub = df[r == reg]
            dd = os.path.join(base, f'region={reg}', 'sector_001')
            os.makedirs(dd, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(sub, preserve_index=False),
                           os.path.join(dd, f'{tname}_{reg}_001_0.parquet'), compression='zstd')
        print(f'{name:24s} {len(df):>10,} rows -> {base}')
    with open(os.path.join(a.out, 'MOCK_NOT_DR4.txt'), 'w') as fh:
        fh.write(__doc__)
    print(f'{len(regs)} regions (levels {min(map(len, regs)) - 1}-{max(map(len, regs)) - 1})')


if __name__ == '__main__':
    main()
