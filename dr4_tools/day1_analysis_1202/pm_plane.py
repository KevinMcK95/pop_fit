"""PM plane across a target, DR3 vs DR4 on the SAME member stars, with a quasar control.

Members: DR4 pass-0 membership.csv with P_dwarf >= --pmin; DR3 astrometry of the same stars through dr3_neighbourhood
(probable_match, 1:1).  Model per PM component: mu = mu0 + gx * x + gy * y, (x, y) = tangent-plane offsets in deg
(x toward east), weighted least squares with the catalogue errors, 4-sigma clipping about the model (not about zero).
Quasar control: CRF4 quasars (gof_al < 3) within --qso-radius of the centre, each release's own glide removed; DR3
values of the same quasars via source_id_dr3.  Outputs: <out>/plane_<target>.csv / .png
"""
import argparse, os, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.expanduser('~/home/pop_fit_work/local_dr4'))
import gaia_dr4_local as G
W = os.path.expanduser('~/home/pop_fit_work'); S = os.path.expanduser('~/home/systematics_work')
T = {'sculptor': (15.0183, -33.7186), 'ngc_0300': (13.7229167, -37.68444444), 'leo_1': (152.1146, 12.3059)}
GLIDE4 = np.array([-0.13e-3, -4.94e-3, -3.11e-3]); KAP3 = 5.05e-3; GC = (266.40499, -28.93617)


def tangent(ra, dec, ra0, dec0):
    a, d, a0, d0 = map(np.deg2rad, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    return np.rad2deg(np.cos(d) * np.sin(a - a0) / c), np.rad2deg((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c)


def glide(ra, dec, g):
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    return -np.sin(a) * g[0] + np.cos(a) * g[1], -np.sin(d) * np.cos(a) * g[0] - np.sin(d) * np.sin(a) * g[1] + np.cos(d) * g[2]


def plane(x, y, v, e, clip=4.0):
    ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
    for _ in range(6):
        A = np.stack([np.ones(ok.sum()), x[ok], y[ok]], 1) / e[ok, None]
        cov = np.linalg.inv(A.T @ A); p = cov @ A.T @ (v[ok] / e[ok])
        r = (v - (p[0] + p[1] * x + p[2] * y)) / e
        new = np.isfinite(r) & (np.abs(r) < clip)
        if new.sum() == ok.sum():
            break
        ok = new
    chi2 = float(np.sum(r[ok] ** 2)); n = int(ok.sum())
    s = np.sqrt(np.diag(cov)) * max(1.0, np.sqrt(chi2 / (n - 3)))     # errors scaled by sqrt(chi2_nu) if > 1
    return p, s, n, chi2 / (n - 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', required=True); ap.add_argument('--membership', required=True)
    ap.add_argument('--out', default='.'); ap.add_argument('--pmin', type=float, default=0.95)
    ap.add_argument('--qso-radius', type=float, default=2.0); ap.add_argument('--gmax', type=float, default=99)
    ap.add_argument('--label', default='members P >= pmin from the DR4 pass-0 fit')
    a = ap.parse_args()
    ra0, dec0 = T[a.target]
    m = pd.read_csv(a.membership); m = m[m.P_dwarf >= a.pmin]
    c4 = pd.read_parquet(f'{W}/cones_dr4/{a.target}.parquet'); c3 = pd.read_parquet(f'{W}/cones_dr3/{a.target}.parquet')
    ids = m.source_id.to_numpy(np.int64)
    regs = sorted(set(G.region_of_ids(ids, G.regions('dr3_neighbourhood'))))
    n3 = pd.concat([pq.read_table(f, columns=['source_id', 'dr3_source_id', 'probable_match']).to_pandas()
                    for f in G.files_in_regions('dr3_neighbourhood', regs)])
    n3 = n3[n3.source_id.isin(ids) & n3.probable_match]
    n3 = n3[~n3.source_id.duplicated(keep=False) & ~n3.dr3_source_id.duplicated(keep=False)]
    cols = ['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'phot_g_mean_mag']
    s4 = m[['source_id', 'P_dwarf']].merge(c4[cols], on='source_id')
    s4 = s4[s4.phot_g_mean_mag < a.gmax]
    both = s4.merge(n3[['source_id', 'dr3_source_id']], on='source_id').merge(
        c3[cols[:1] + cols[3:7] + ['astrometric_params_solved']].rename(columns={'source_id': 'dr3_source_id'}),
        on='dr3_source_id', suffixes=('', '_dr3'))
    both = both[both.astrometric_params_solved.isin([31, 95])]
    # quasars
    q4 = pd.read_parquet(f'{S}/crf4_local/dr4/crf4q_dr4_local.parquet',
                         columns=['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'astrometric_gof_al'])
    q4['source_id_dr3'] = pq.read_table(f'{S}/crf4_local/dr4/crf4q_dr4_local.parquet', columns=['source_id_dr3']).to_pandas(
        types_mapper={pa.int64(): pd.Int64Dtype()}.get)['source_id_dr3'].to_numpy(dtype=object)
    qx, qy = tangent(q4.ra.to_numpy(), q4.dec.to_numpy(), ra0, dec0)
    near = (np.abs(q4.dec - dec0) < a.qso_radius + 0.1).to_numpy() & (np.hypot(qx, qy) < a.qso_radius) & (q4.astrometric_gof_al < 3).to_numpy()
    q4 = q4[near].copy(); q4['x'], q4['y'] = qx[near], qy[near]
    g = glide(q4.ra.to_numpy(), q4.dec.to_numpy(), GLIDE4); q4['pmra'] -= g[0]; q4['pmdec'] -= g[1]
    q3 = pd.read_parquet(f'{S}/crf3_local/crf3_dr3_local.parquet',
                         columns=['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'astrometric_gof_al'])
    q3 = q3[q3.astrometric_gof_al < 3]
    qq = q4.dropna(subset=['source_id_dr3']).copy(); qq['source_id_dr3'] = qq.source_id_dr3.astype('int64')
    qq = qq.merge(q3[['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error']].rename(
        columns={'source_id': 'source_id_dr3'}), on='source_id_dr3', suffixes=('', '_dr3'))
    a_gc, d_gc = np.deg2rad(GC[0]), np.deg2rad(GC[1])
    g3 = glide(qq.ra_dr3.to_numpy(), qq.dec_dr3.to_numpy(), KAP3 * np.array([np.cos(d_gc) * np.cos(a_gc), np.cos(d_gc) * np.sin(a_gc), np.sin(d_gc)]))
    qq['pmra_dr3'] -= g3[0]; qq['pmdec_dr3'] -= g3[1]

    rows = []
    def run(lab, d, sfx, x, y):
        for c in ('pmra', 'pmdec'):
            p, s, n, c2 = plane(x, y, d[c + sfx].to_numpy(float), d[c + '_error' + sfx].to_numpy(float))
            rows.append(dict(sample=lab, comp=c, n=n, mu0=1e3 * p[0], mu0_err=1e3 * s[0], gx=1e3 * p[1], gx_err=1e3 * s[1],
                             gy=1e3 * p[2], gy_err=1e3 * s[2], grad=1e3 * np.hypot(p[1], p[2]),
                             grad_snr=float(np.sqrt(p[1:] @ np.linalg.inv(np.diag(s[1:] ** 2)) @ p[1:])), chi2_nu=c2))
    x4, y4 = tangent(s4.ra.to_numpy(), s4.dec.to_numpy(), ra0, dec0)
    xb, yb = tangent(both.ra.to_numpy(), both.dec.to_numpy(), ra0, dec0)
    run('members DR4 (all P>=pmin)', s4, '', x4, y4)
    run('members DR4 (same stars)', both, '', xb, yb)
    run('members DR3 (same stars)', both, '_dr3', xb, yb)
    d = both.copy(); d['pmra_d'] = d.pmra - d.pmra_dr3; d['pmdec_d'] = d.pmdec - d.pmdec_dr3
    d['pmra_error_d'] = np.hypot(d.pmra_error, d.pmra_error_dr3); d['pmdec_error_d'] = np.hypot(d.pmdec_error, d.pmdec_error_dr3)
    run('members DR4-DR3 (same stars)', d, '_d', xb, yb)
    run(f'quasars DR4 (CRF4, r<{a.qso_radius})', q4, '', q4.x.to_numpy(), q4.y.to_numpy())
    run('quasars DR4 (in CRF3 too)', qq, '', qq.x.to_numpy(), qq.y.to_numpy())
    run('quasars DR3 (same quasars)', qq, '_dr3', qq.x.to_numpy(), qq.y.to_numpy())
    R = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); R.to_csv(os.path.join(a.out, f'plane_{a.target}.csv'), index=False)
    print(f'{a.target}: members {len(s4)} (same stars in DR3 {len(both)}), r_max {np.hypot(x4, y4).max():.2f} deg; quasars {len(q4)} / {len(qq)}')
    print('units: mu0 uas/yr, gradients uas/yr/deg')
    print(R.round(2).to_string(index=False))

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for i, c in enumerate(('pmra', 'pmdec')):
        for j, (lab, dd, sfx, xx, yy) in enumerate([('DR3 (same stars)', both, '_dr3', xb, yb), ('DR4 (same stars)', both, '', xb, yb), ('DR4 (all members)', s4, '', x4, y4)]):
            v = dd[c + sfx].to_numpy(float); e = dd[c + '_error' + sfx].to_numpy(float)
            # binned weighted means on a 6x6 grid
            L = np.percentile(np.abs(np.r_[xx, yy]), 98); ed = np.linspace(-L, L, 7); w = 1 / e ** 2
            sw = np.histogram2d(xx, yy, [ed, ed], weights=w)[0]; sv = np.histogram2d(xx, yy, [ed, ed], weights=w * v)[0]
            nn = np.histogram2d(xx, yy, [ed, ed])[0]
            mm = np.where(nn >= 8, sv / np.where(sw > 0, sw, 1), np.nan) * 1e3
            mm -= np.nanmedian(mm)
            im = ax[i, j].imshow(mm.T, origin='lower', extent=(-L, L, -L, L), cmap='RdBu_r', vmin=-150, vmax=150)
            ax[i, j].invert_xaxis(); ax[i, j].set_title(f'{lab}: {c} binned mean − median [µas/yr]', fontsize=9)
            r = R[(R['sample'].str.startswith('members ' + lab.split(' ')[0])) & (R.comp == c)].iloc[1 if j == 1 else 0] if j < 2 else R[(R['sample'] == 'members DR4 (all P>=pmin)') & (R.comp == c)].iloc[0]
            ax[i, j].set_xlabel(f'gx {r.gx:+.0f}±{r.gx_err:.0f}, gy {r.gy:+.0f}±{r.gy_err:.0f} µas/yr/deg (S/N {r.grad_snr:.1f})', fontsize=8)
            fig.colorbar(im, ax=ax[i, j], fraction=0.046)
    fig.suptitle(f'{a.target}: PM across the face, {a.label} (east left; 6×6 bins, ≥ 8 stars)', fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f'plane_{a.target}.png'), dpi=110)


if __name__ == '__main__':
    main()
