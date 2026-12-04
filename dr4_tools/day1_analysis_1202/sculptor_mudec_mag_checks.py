"""Sculptor: is the mu_delta vs G trend of likely members caused by (a) contamination (raise P cut), (b) different
spatial distribution of bright/faint members (radial bins; perspective removed), (c) a catalogue G-dependence seen in
quasars (CRF4, gof_al < 3, DR4 glide removed, within 5 deg)?  Weighted means with 4-sigma clip, errors scaled by
sqrt(chi2_nu) if > 1.  Output: magcol/sculptor_mudec_mag_checks.csv"""
import os, numpy as np, pandas as pd
W = os.path.expanduser('~/home/pop_fit_work'); S = os.path.expanduser('~/home/systematics_work')
ra0, dec0 = 15.0183, -33.7186
m = pd.read_csv(f'{W}/runs/dr4_sculptor_s42/gal_fitting_results/sculptor_1/membership.csv')
c4 = pd.read_parquet(f'{W}/cones_dr4/sculptor.parquet')
d = m[['source_id', 'P_dwarf']].merge(c4[['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'phot_g_mean_mag', 'bp_rp']], on='source_id')
a, de = np.deg2rad(d.ra), np.deg2rad(d.dec); a0, d0 = np.deg2rad(ra0), np.deg2rad(dec0)
cc = np.sin(d0) * np.sin(de) + np.cos(d0) * np.cos(de) * np.cos(a - a0)
d['x'] = np.rad2deg(np.cos(de) * np.sin(a - a0) / cc); d['y'] = np.rad2deg((np.cos(d0) * np.sin(de) - np.sin(d0) * np.cos(de) * np.cos(a - a0)) / cc)
d['r'] = np.hypot(d.x, d.y)
# perspective (v_los 111.4 km/s, d 83.95 kpc, mu0 from the fit): first order, mas/yr
mu0 = np.array([0.1031, -0.1599]); vl = 111.4 / (4.74047 * 83.95)
xr, yr = np.deg2rad(d.x), np.deg2rad(d.y)
d['pmdec_c'] = d.pmdec - (-yr * vl + xr * np.tan(d0) * mu0[0])          # dmu_delta = -y v/d - x tan(dec0) mu_a... sign: see note
def wm(v, e):
    v, e = np.asarray(v) * 1e3, np.asarray(e) * 1e3; ok = np.isfinite(v) & np.isfinite(e)
    for _ in range(5):
        w = 1 / e[ok] ** 2; mu = np.sum(w * v[ok]) / w.sum(); new = np.isfinite(v) & np.isfinite(e) & (np.abs((v - mu) / e) < 4)
        if new.sum() == ok.sum(): break
        ok = new
    x2 = np.sum(((v[ok] - mu) / e[ok]) ** 2) / (ok.sum() - 1)
    return mu, np.sqrt(1 / w.sum()) * max(1, np.sqrt(x2)), int(ok.sum())
rows = []
def split(lab, s, col='pmdec'):
    b = s[s.phot_g_mean_mag < 19.0]; f = s[(s.phot_g_mean_mag >= 19.0)]
    mb, eb, nb = wm(b[col], b.pmdec_error); mf, ef, nf = wm(f[col], f.pmdec_error)
    rows.append(dict(test=lab, bright=mb, e_bright=eb, n_bright=nb, faint=mf, e_faint=ef, n_faint=nf, diff=mf - mb, e_diff=np.hypot(eb, ef), sig=(mf - mb) / np.hypot(eb, ef)))
for p in (0.95, 0.99, 0.999): split(f'P >= {p}', d[d.P_dwarf >= p])
s = d[d.P_dwarf >= 0.95]
split('P >= 0.95, perspective removed', s, 'pmdec_c')
for lo, hi in [(0, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 2)]: split(f'P >= 0.95, r {lo}-{hi} deg', s[(s.r >= lo) & (s.r < hi)])
split('P >= 0.95, BP-RP > 0.9 (RGB only)', s[s.bp_rp > 0.9]); split('P >= 0.95, BP-RP <= 0.9', s[s.bp_rp <= 0.9])
r = pd.DataFrame(rows); pd.set_option('display.width', 250); print('mu_delta (uas/yr): bright = G < 19, faint = G >= 19'); print(r.round(2).to_string(index=False))
print('median r (deg) bright / faint:', s[s.phot_g_mean_mag < 19].r.median(), s[s.phot_g_mean_mag >= 19].r.median())
# quasars
q = pd.read_parquet(f'{S}/crf4_local/dr4/crf4q_dr4_local.parquet')
print([c for c in q.columns if 'mag' in c or 'pipeline' in c or 'quality' in c or 'params' in c])
q = q[(np.abs(q.dec - dec0) < 5.1)]
sep = np.rad2deg(np.arccos(np.clip(np.sin(d0) * np.sin(np.deg2rad(q.dec)) + np.cos(d0) * np.cos(np.deg2rad(q.dec)) * np.cos(np.deg2rad(q.ra) - a0), -1, 1)))
q = q[(sep < 5) & (q.astrometric_gof_al < 3) & (q.astro_pipeline == 3) & (q.astrometric_params == 95) & (q.quality_flag == 0)]
g = np.array([-0.13e-3, -4.94e-3, -3.11e-3]); A, D = np.deg2rad(q.ra), np.deg2rad(q.dec)
q['pmdec'] = q.pmdec - (-np.sin(D) * np.cos(A) * g[0] - np.sin(D) * np.sin(A) * g[1] + np.cos(D) * g[2])
q['pmra'] = q.pmra - (-np.sin(A) * g[0] + np.cos(A) * g[1])
print(f'quasars within 5 deg: {len(q)}')
for lo, hi in [(0, 19), (19, 20), (20, 20.5), (20.5, 22)]:
    k = q[(q.phot_g_mean_mag >= lo) & (q.phot_g_mean_mag < hi)]
    print(f'  G {lo}-{hi}: mu_delta {wm(k.pmdec, k.pmdec_error)}, mu_alpha {wm(k.pmra, k.pmra_error)}')
r.to_csv('magcol/sculptor_mudec_mag_checks.csv', index=False)
