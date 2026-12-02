"""DR3 vs DR4 quasar sky maps of binned PM and parallax, split by G (day-1 "how much better is DR4?").

Inputs: the DR3 CRF3 table (crf3_local/crf3_dr3_local.parquet) and the DR4 gaia_crf4 table
(crf4_local/crf4_dr4_local.parquet).  Describes the data; NO model fitting; no quality or P_gal cut (user 12-01).

Samples (--sample):
  own     each release's own calibrator set: DR3 = all CRF3 (5p + 6p), DR4 = gaia_crf4.in_crf4 with
          astrometric_params = 95 (main AGIS 6p; other codes are counted and left out).  G = each release's own G.
  common  the same quasars in both (DR4 in_crf4 & source_id_dr3 in CRF3, 1:1), binned by DR3 G, so DR3, DR4 and
          the per-quasar difference DR4 - DR3 use identical objects.  [default]
Quantities: pmra, pmdec minus the secular-aberration dipole (Klioner+2021 kappa 5.05 uas/yr, both releases; the
same constant so the DR4 - DR3 difference is untouched by it), parallax minus the release's own zero point
(DR3 L21; DR4 tentative_parallax_bias, subtracted as the data model says) and raw parallax (tables only).
Per pixel: inverse-variance weighted mean and its s.e.  Per (release, G bin, nside, quantity): global weighted mean,
pixel rms, median pixel s.e., EXCESS rms = sqrt(max(var(pixel means) - mean(se^2), 0)) (the sky-correlated
systematic on that pixel scale, noise removed), chi2/dof of the pixel means about the global mean.
--split dr3class (common sample only): also per DR3 solution class (5p / 6p).

Outputs (new files only): tables/summary.csv (+ .md), tables/pix_nside{N}.parquet, figs/sky_<G>_nside8.png
(rows µα*, µδ, ϖ; columns DR3 | DR4 | DR4 - DR3; DR3 and DR4 share one colour scale per row), figs/excess_rms_vs_G.png
(excess rms vs G for nside 4/8/16/32 = pixel scales ~15/7/3.7/1.8 deg).

    python qso_dr3_dr4_maps.py --dr3 CRF3.parquet --dr4 CRF4.parquet --out DIR [--sample common|own]
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd

QB_PATH = os.path.expanduser('~/home/pop_fit_work/dr4_prep/baselines/qso/qso_bins.py')
_spec = importlib.util.spec_from_file_location('qso_bins', QB_PATH)
qb = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(qb)   # SA dipole, L21, bins, palette

G_EDGES, G_LABELS = qb.G_EDGES, qb.G_LABELS          # identical bins to the B3 baseline
NSIDES = (4, 8, 16, 32)
MIN_N = 10
QTY = [('pmra', 'pmra_error', r'$\mu_{\alpha*}$ − SA', 'µas/yr'),
       ('pmdec', 'pmdec_error', r'$\mu_\delta$ − SA', 'µas/yr'),
       ('parallax', 'parallax_error', r'$\varpi$ − zp', 'µas')]


GLIDE_DR4_EQ = np.array([-0.13e-3, -4.94e-3, -3.11e-3])   # mas/yr; Klioner+26e Table 2 (user 12-02: DR4 uses the DR4 glide)


def glide_pm_vector(ra, dec, g):
    ra = np.deg2rad(np.asarray(ra, float)); dec = np.deg2rad(np.asarray(dec, float))
    return (-np.sin(ra) * g[0] + np.cos(ra) * g[1],
            -np.sin(dec) * np.cos(ra) * g[0] - np.sin(dec) * np.sin(ra) * g[1] + np.cos(dec) * g[2])


def prep(df, rel, gcol='phot_g_mean_mag'):
    # each release's own glide: DR3 the frozen EDR3 5.05 uas/yr toward the GC (qso_bins), DR4 the DR4 vector
    sa_ra, sa_de = qb.secular_aberration_pm(df.ra, df.dec) if rel == 'dr3' else glide_pm_vector(df.ra, df.dec, GLIDE_DR4_EQ)
    o = pd.DataFrame({'source_id': df.source_id.to_numpy(), 'ra': df.ra.to_numpy(float), 'dec': df.dec.to_numpy(float),
                      'l': df.l.to_numpy(float), 'b': df.b.to_numpy(float), 'G': df[gcol].to_numpy(float)})
    o['pmra'] = df.pmra.to_numpy(float) - sa_ra
    o['pmdec'] = df.pmdec.to_numpy(float) - sa_de
    o['parallax_raw'] = df.parallax.to_numpy(float)
    if rel == 'dr3':
        zp = qb.zp_l21(df); o['sol'] = df.astrometric_params_solved.map({31: '5p', 95: '6p'}).to_numpy()
    else:
        zp = df.tentative_parallax_bias.to_numpy(float); o['sol'] = '6p'
    o['zp'] = zp; o['parallax'] = o.parallax_raw - zp
    for c in ('pmra_error', 'pmdec_error', 'parallax_error'):
        o[c] = df[c].to_numpy(float)
    gi = np.searchsorted(G_EDGES, o.G.to_numpy(), side='left') - 1
    gi = np.where(np.isfinite(o.G) & (o.G <= G_EDGES[-1]), gi, -1)
    o['gbin'] = np.where(gi >= 0, np.array(G_LABELS)[np.clip(gi, 0, None)], 'none')
    return o


def load(a):
    d3 = pd.read_parquet(a.dr3)
    d4 = pd.read_parquet(a.dr4)
    if 'source_id_dr3' in d4:      # nullable int64 read exactly (pandas would turn int64-with-nulls into float64
        import pyarrow as _pa      # and corrupt 19-digit ids)
        import pyarrow.parquet as _pq
        d4['source_id_dr3'] = _pq.read_table(a.dr4, columns=['source_id_dr3']).to_pandas(
            types_mapper={_pa.int64(): pd.Int64Dtype()}.get)['source_id_dr3'].to_numpy(dtype=object)
        d4['source_id_dr3'] = d4['source_id_dr3'].astype('Int64')
    log = {'dr3_rows': len(d3), 'dr4_rows': len(d4)}
    if getattr(a, 'dr4_set', 'crf4') == 'crf3track':
        # build_crf3track_dr4_local.py: DR3 CRF3 quasars matched to DR4 via Dr3Neighbourhood; no in_crf4 flag exists
        if 'in_crf4' in d4:
            raise SystemExit('--dr4-set crf3track given a table with in_crf4 (use the default --dr4-set crf4)')
        log['dr4_set'] = 'crf3track: DR3 CRF3 quasars via Dr3Neighbourhood (probable_match); NOT the DR4 in_crf4 set'
    else:
        if 'in_crf4' not in d4:
            raise SystemExit('DR4 table has no in_crf4 column; for the Dr3Neighbourhood-matched table pass --dr4-set crf3track')
        d4 = d4[d4.in_crf4.astype(bool)]
        log['dr4_set'] = 'crf4: gaia_crf4.in_crf4'
    log['dr4_in_crf4'] = len(d4)
    log['dr4_in_crf4_astrometric_params'] = {str(k): int(v) for k, v in d4.astrometric_params.value_counts(dropna=False).items()}
    if 'astrometry_origin' in d4:        # fast (gaia_source) build: keep AGIS-origin rows, like the DR3 table
        log['dr4_astrometry_origin'] = {str(k): int(v) for k, v in d4.astrometry_origin.value_counts(dropna=False).items()}
        d4 = d4[d4.astrometry_origin.astype(str) == 'all_source_astrometry']
    if {'astro_pipeline', 'quality_flag'} <= set(d4.columns):
        # main-AGIS high-confidence 6p (CRF4 / Lindegren+26 selection): astro_pipeline 3, quality_flag 0 (8 = duplicate loser)
        m6 = (d4.astro_pipeline == 3) & (d4.astrometric_params == 95)
        log['dr4_6p_quality_flag'] = {str(k): int(v) for k, v in d4.quality_flag[m6].value_counts(dropna=False).items()}
        log['dr4_astro_pipeline'] = {str(k): int(v) for k, v in d4.astro_pipeline.value_counts(dropna=False).items()}
        d4 = d4[m6 & (d4.quality_flag == 0)]
    elif 'astrometry_origin' not in d4:
        raise SystemExit('DR4 table lacks astro_pipeline / quality_flag (rebuild with the 12-02 builders)')
    d4 = d4[d4.astrometric_params == 95]
    bad = ~(np.isfinite(d4.pmra) & np.isfinite(d4.pmdec) & np.isfinite(d4.parallax))
    if bad.any():
        raise SystemExit(f'{int(bad.sum())} DR4 6p quasars with non-finite astrometry (hard error)')
    gmax = getattr(a, 'gof_max', 3.0)
    if gmax and gmax > 0:
        # user 12-02: QSO calibrators need astrometric_gof_al < 3 in BOTH releases (each release's own gof_al;
        # Lindegren+26 §6.3: gof_al > 3 quasars have parallax -14 uas and are 52 % galaxies)
        log['gof_max'] = gmax
        log['dr3_gof_removed'] = int((~(d3.astrometric_gof_al < gmax)).sum())
        log['dr4_gof_removed'] = int((~(d4.astrometric_gof_al < gmax)).sum())
        d3 = d3[d3.astrometric_gof_al < gmax]; d4 = d4[d4.astrometric_gof_al < gmax]
    log['dr4_used'] = len(d4)
    if a.sample == 'common':
        x = d4.dropna(subset=['source_id_dr3'])
        x = x[x.source_id_dr3.astype(np.int64).isin(d3.source_id)]
        if x.source_id_dr3.duplicated().any():
            raise SystemExit('a DR3 quasar maps to more than one DR4 in_crf4 source (hard error: no double counting)')
        d3 = d3.set_index('source_id').loc[x.source_id_dr3.astype(np.int64).to_numpy()].reset_index()
        p3, p4 = prep(d3, 'dr3'), prep(x.reset_index(drop=True), 'dr4')
        p4['gbin'] = p3['gbin'].to_numpy(); p4['dr3_sol'] = p3['sol'].to_numpy(); p3['dr3_sol'] = p3['sol']
        log['common'] = len(x)
        dd = p4[['source_id', 'l', 'b', 'gbin', 'dr3_sol']].copy()
        for q, e, *_ in QTY:            # per-quasar difference; its error = quadrature sum (independent releases:
            dd[q] = p4[q].to_numpy() - p3[q].to_numpy()          # an upper bound -- the epochs overlap, see notes)
            dd[e] = np.hypot(p4[e].to_numpy(), p3[e].to_numpy())
        dd['parallax_raw'] = p4.parallax_raw.to_numpy() - p3.parallax_raw.to_numpy()
        return {'dr3': p3, 'dr4': p4, 'diff': dd}, log
    return {'dr3': prep(d3, 'dr3'), 'dr4': prep(d4, 'dr4')}, log


def pix_stats(p, nside, groups):
    import healpy as hp
    pix = hp.ang2pix(nside, p.l.to_numpy(), p.b.to_numpy(), lonlat=True, nest=False)
    rows = []
    for gname, gmask in groups:
        for q, e, *_ in QTY:
            w = 1.0 / p[e].to_numpy()[gmask] ** 2
            v = p[q].to_numpy()[gmask]
            ok = np.isfinite(v) & np.isfinite(w)
            px = pix[gmask][ok]; w = w[ok]; v = v[ok]
            sw = np.bincount(px, w, minlength=hp.nside2npix(nside))
            swv = np.bincount(px, w * v, minlength=hp.nside2npix(nside))
            n = np.bincount(px, minlength=hp.nside2npix(nside))
            with np.errstate(invalid='ignore', divide='ignore'):
                rows.append(pd.DataFrame({'group': gname, 'q': q, 'pix': np.arange(len(n)), 'n': n,
                                          'wmean': swv / sw, 'se': 1 / np.sqrt(sw)}))
    return pd.concat(rows, ignore_index=True)


def summarise(px, p, groups, rel, nside):
    out = []
    for gname, gmask in groups:
        for q, e, *_ in QTY:
            t = px[(px.group == gname) & (px.q == q) & (px.n >= MIN_N)]
            w = 1 / p[e].to_numpy()[gmask] ** 2; v = p[q].to_numpy()[gmask]; ok = np.isfinite(v) & np.isfinite(w)
            gm = np.sum(w[ok] * v[ok]) / np.sum(w[ok]); gse = 1 / np.sqrt(np.sum(w[ok]))
            var = np.var(t.wmean); ms = np.mean(t.se ** 2)
            out.append(dict(release=rel, group=gname, nside=nside, q=q, n_src=int(ok.sum()), n_pix=len(t),
                            global_wmean_uas=gm * 1e3, global_se_uas=gse * 1e3, pix_rms_uas=np.sqrt(var) * 1e3,
                            pix_med_se_uas=np.median(t.se) * 1e3,
                            excess_rms_uas=np.sqrt(max(var - ms, 0)) * 1e3,
                            chi2_dof=float(np.mean(((t.wmean - gm) / t.se) ** 2)),
                            med_err_uas=float(np.nanmedian(p[e].to_numpy()[gmask][ok])) * 1e3))
    return out


def groups_for(p, split):
    g = [('all', np.ones(len(p), bool))] + [(gl, (p.gbin == gl).to_numpy()) for gl in G_LABELS]
    if split and 'dr3_sol' in p:
        g += [(f'{gn}|{s}', m & (p.dr3_sol == s).to_numpy()) for gn, m in list(g) for s in ('5p', '6p')]
    return [(n, m) for n, m in g if m.sum() > 0]


def fig_sky(pix8, gname, figdir, rels):
    import healpy as hp
    plt, div, _ = qb._mpl()
    npix = hp.nside2npix(8)
    fig = plt.figure(figsize=(4.3 * len(rels), 8.4))
    for i, (q, e, lab, unit) in enumerate(QTY):
        maps = {}
        for r in rels:
            t = pix8[r]; t = t[(t.group == gname) & (t.q == q) & (t.n >= MIN_N)]
            x = np.full(npix, np.nan); x[t.pix.to_numpy()] = t.wmean.to_numpy() * 1e3; maps[r] = x
        both = np.concatenate([maps[r][np.isfinite(maps[r])] for r in rels if r != 'diff'])
        lim = np.percentile(np.abs(both), 98) if both.size else 1
        for j, r in enumerate(rels):
            x = maps[r].copy()
            lm = lim if r != 'diff' else (np.percentile(np.abs(x[np.isfinite(x)]), 98) if np.isfinite(x).any() else 1) or 1
            x[~np.isfinite(x)] = hp.UNSEEN
            ttl = {'dr3': 'DR3', 'dr4': 'DR4', 'diff': 'DR4 − DR3 (same quasars)'}[r]
            hp.mollview(x, fig=fig.number, sub=(3, len(rels), i * len(rels) + j + 1), title=f'{ttl}: {lab} [{unit}]',
                        cmap=div, min=-lm, max=lm, badcolor='#d9d9d9', bgcolor='white', cbar=True, notext=True,
                        format='%.3g')
            hp.graticule(dpar=30, dmer=60, color='#9a9a9a', alpha=0.5, lw=0.4, verbose=False)
    fig.text(0.5, 1.02, f'Gaia quasars, G bin {gname}: weighted means per HEALPix nside-8 pixel (~7.3°), Galactic '
             f'Mollweide (l = 0 at centre, increasing left)', ha='center', fontsize=11, color=qb.INK)
    fig.text(0.5, 0.995, f'DR3 and DR4 share one symmetric colour scale per row (98th pct of |value|); the difference '
             f'column has its own. Grey: < {MIN_N} quasars.', ha='center', fontsize=8.5, color=qb.MUTED)
    p = os.path.join(figdir, f'sky_{gname.replace("|", "_")}_nside8.png')
    fig.savefig(p, dpi=120, bbox_inches='tight', pad_inches=0.15); plt.close(fig)
    return p


def fig_excess(S, figdir):
    plt, *_ = qb._mpl()
    cols = {'dr3': qb.SERIES[0] if hasattr(qb, 'SERIES') else '#1f77b4', 'dr4': qb.SERIES[1] if hasattr(qb, 'SERIES') else '#d62728',
            'diff': '#7a7a7a'}
    fig, ax = plt.subplots(len(NSIDES), 3, figsize=(13, 3.0 * len(NSIDES)), sharex=True)
    xs = np.arange(len(G_LABELS))
    for i, ns in enumerate(NSIDES):
        for j, (q, e, lab, unit) in enumerate(QTY):
            a = ax[i, j]
            for r in ('dr3', 'dr4', 'diff'):
                t = S[(S.release == r) & (S.nside == ns) & (S.q == q) & S.group.isin(G_LABELS)].set_index('group')
                if t.empty:
                    continue
                t = t.reindex(G_LABELS)
                a.plot(xs, t.excess_rms_uas, 'o-', color=cols[r], label={'dr3': 'DR3', 'dr4': 'DR4', 'diff': 'DR4−DR3'}[r])
                a.plot(xs, t.pix_med_se_uas, ':', color=cols[r], lw=1.2)
            a.set_title(f'{lab}, nside {ns} (~{58.6 / ns:.1f}°)', fontsize=9)
            a.set_ylabel(f'excess rms [{unit}]')
            if i == 0 and j == 0:
                a.legend(fontsize=8, frameon=False)
    for a in ax[-1]:
        a.set_xticks(xs); a.set_xticklabels(G_LABELS, rotation=30)
    fig.suptitle('Sky-correlated quasar signal (pixel-mean scatter beyond noise) vs G; dotted = median pixel s.e.',
                 fontsize=11, color=qb.INK)
    fig.tight_layout()
    p = os.path.join(figdir, 'excess_rms_vs_G.png'); fig.savefig(p, dpi=120); plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dr3', required=True); ap.add_argument('--dr4', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sample', choices=['common', 'own'], default='common')
    ap.add_argument('--split', choices=['none', 'dr3class'], default='dr3class')
    ap.add_argument('--gof-max', type=float, default=3.0, help='astrometric_gof_al < this in each release (0 = off)')
    ap.add_argument('--dr4-set', choices=['crf4', 'crf3track'], default='crf4',
                    help='crf3track = table from build_crf3track_dr4_local.py (no in_crf4 flag; same-quasar comparison only)')
    a = ap.parse_args()
    t0 = time.time()
    tdir, fdir = os.path.join(a.out, 'tables'), os.path.join(a.out, 'figs')
    os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)
    P, log = load(a)
    print(json.dumps(log))
    S, pix8 = [], {}
    for ns in NSIDES:
        allpx = []
        for r, p in P.items():
            g = groups_for(p, a.split == 'dr3class' and a.sample == 'common')
            px = pix_stats(p, ns, g); px.insert(0, 'release', r); allpx.append(px)
            S += summarise(px, p, g, r, ns)
            if ns == 8:
                pix8[r] = px
        pd.concat(allpx).to_parquet(os.path.join(tdir, f'pix_nside{ns}.parquet'))
    S = pd.DataFrame(S)
    S.to_csv(os.path.join(tdir, 'summary.csv'), index=False)
    # headline: DR4/DR3 ratios at nside 8 and 32
    H = []
    for ns in (8, 32):
        for g in ['all'] + G_LABELS:
            for q, *_ in QTY:
                r3 = S[(S.release == 'dr3') & (S.nside == ns) & (S.group == g) & (S.q == q)]
                r4 = S[(S.release == 'dr4') & (S.nside == ns) & (S.group == g) & (S.q == q)]
                if len(r3) and len(r4):
                    r3, r4 = r3.iloc[0], r4.iloc[0]
                    H.append(dict(nside=ns, G=g, q=q, n=int(r4.n_src), med_err_dr3=r3.med_err_uas, med_err_dr4=r4.med_err_uas,
                                  excess_dr3=r3.excess_rms_uas, excess_dr4=r4.excess_rms_uas,
                                  global_dr3=r3.global_wmean_uas, global_dr4=r4.global_wmean_uas))
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(tdir, 'headline_dr4_vs_dr3.csv'), index=False)
    with open(os.path.join(tdir, 'headline_dr4_vs_dr3.md'), 'w') as fh:
        cols = list(H.columns)
        fh.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
        for _, r in H.iterrows():
            fh.write('| ' + ' | '.join(f'{r[c]:.1f}' if isinstance(r[c], float) else str(r[c]) for c in cols) + ' |\n')
    rels = [r for r in ('dr3', 'dr4', 'diff') if r in pix8]
    for g in ['all'] + G_LABELS:
        print('  wrote', fig_sky(pix8, g, fdir, rels))
    print('  wrote', fig_excess(S, fdir))
    json.dump(dict(log, args=vars(a), seconds=time.time() - t0), open(os.path.join(a.out, 'run_meta.json'), 'w'), indent=1)
    print(H[H.nside == 8].to_string(index=False, float_format=lambda x: f'{x:.1f}'))


if __name__ == '__main__':
    main()
