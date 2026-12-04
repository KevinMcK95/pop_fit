"""PM of likely members vs G and BP-RP (DR4, and DR3 for the same stars).  Members: DR4 pass-0 membership.csv,
P_dwarf >= pmin.  Per component: weighted means in bins, and a WLS fit mu = a + b (G - G0) + c (C - C0) with
4-sigma model-centred clipping; errors scaled by sqrt(chi2_nu) if > 1.  Outputs <out>/magcol_<target>.csv / .png"""
import argparse, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.expanduser('~/home/pop_fit_work/local_dr4'))
import gaia_dr4_local as G
W = os.path.expanduser('~/home/pop_fit_work')
ap = argparse.ArgumentParser(); ap.add_argument('--target', required=True); ap.add_argument('--membership', required=True)
ap.add_argument('--out', default='.'); ap.add_argument('--pmin', type=float, default=0.95); a = ap.parse_args()
m = pd.read_csv(a.membership); m = m[m.P_dwarf >= a.pmin]
c4 = pd.read_parquet(f'{W}/cones_dr4/{a.target}.parquet'); c3 = pd.read_parquet(f'{W}/cones_dr3/{a.target}.parquet')
ids = m.source_id.to_numpy(np.int64)
regs = sorted(set(G.region_of_ids(ids, G.regions('dr3_neighbourhood'))))
n3 = pd.concat([pq.read_table(f, columns=['source_id', 'dr3_source_id', 'probable_match']).to_pandas()
                for f in G.files_in_regions('dr3_neighbourhood', regs)])
n3 = n3[n3.source_id.isin(ids) & n3.probable_match]
n3 = n3[~n3.source_id.duplicated(keep=False) & ~n3.dr3_source_id.duplicated(keep=False)]
cols = ['source_id', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'phot_g_mean_mag', 'bp_rp']
s4 = m[['source_id']].merge(c4[cols], on='source_id')
both = s4.merge(n3[['source_id', 'dr3_source_id']], on='source_id').merge(
    c3[['source_id', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'astrometric_params_solved']].rename(columns={'source_id': 'dr3_source_id'}),
    on='dr3_source_id', suffixes=('', '_dr3'))
both = both[both.astrometric_params_solved.isin([31, 95])]
print(f'{a.target}: {len(s4)} members, {s4.bp_rp.notna().sum()} with BP-RP, {len(both)} with DR3 5p/6p astrometry')

def fit(g, c, v, e, usec=True):
    ok = np.isfinite(v) & np.isfinite(e) & np.isfinite(g) & (np.isfinite(c) if usec else True)
    g0, c0 = np.median(g[ok]), np.nanmedian(c[ok]) if usec else 0.0
    for _ in range(6):
        X = [np.ones(len(v)), g - g0] + ([c - c0] if usec else [])
        A = np.stack(X, 1)
        Aw = A[ok] / e[ok, None]; cov = np.linalg.inv(Aw.T @ Aw); p = cov @ Aw.T @ (v[ok] / e[ok])
        r = (v - A @ p) / e; new = ok & (np.abs(r) < 4)
        if new.sum() == ok.sum(): break
        ok = new
    x2 = np.sum(r[ok] ** 2) / (ok.sum() - len(p))
    return p, np.sqrt(np.diag(cov)) * max(1, np.sqrt(x2)), int(ok.sum()), x2, g0, c0

def binned(x, v, e, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (x >= lo) & (x < hi) & np.isfinite(v) & np.isfinite(e)
        if k.sum() < 15: continue
        w = 1 / e[k] ** 2; mu = np.sum(w * v[k]) / w.sum(); r = (v[k] - mu) / e[k]
        k2 = np.abs(r) < 4; w = 1 / e[k][k2] ** 2; mu = np.sum(w * v[k][k2]) / w.sum()
        x2 = np.sum(((v[k][k2] - mu) / e[k][k2]) ** 2) / max(k2.sum() - 1, 1)
        out.append((np.median(x[k]), mu, np.sqrt(1 / w.sum()) * max(1, np.sqrt(x2)), int(k2.sum())))
    return np.array(out)

rows = []; fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharey='row')
sets = [('DR4 all members', s4, ''), ('DR4 same stars as DR3', both, ''), ('DR3 same stars', both, '_dr3')]
for lab, d, suf in sets:
    g = d.phot_g_mean_mag.to_numpy(); c = d.bp_rp.to_numpy()
    ge = np.quantile(g, np.linspace(0, 1, 7)); ge[-1] += 1e-6
    ce = np.nanquantile(c, np.linspace(0, 1, 7)); ce[-1] += 1e-6
    for j, comp in enumerate(['pmra', 'pmdec']):
        v = d[comp + suf].to_numpy() * 1e3; e = d[comp + '_error' + suf].to_numpy() * 1e3
        p, s, n, x2, g0, c0 = fit(g, c, v, e)
        pg, sg, ng, _, _, _ = fit(g, c, v, e, usec=False)
        rows.append(dict(set=lab, comp=comp, n=n, chi2nu=x2, G0=g0, C0=c0, slope_G=p[1], e_slope_G=s[1], slope_C=p[2], e_slope_C=s[2],
                         slope_G_only=pg[1], e_slope_G_only=sg[1], n_G_only=ng))
        for i, (x, ed) in enumerate([(g, ge), (c, ce)]):
            b = binned(x, v, e, ed)
            for q in b: rows.append(dict(set=lab, comp=comp, bin_of='G' if i == 0 else 'BP-RP', x=q[0], mu=q[1], e_mu=q[2], n=int(q[3])))
            ax[j, i].errorbar(b[:, 0] + 0.01 * sets.index((lab, d, suf)), b[:, 1], b[:, 2], fmt='o-', ms=4, capsize=2, label=lab)
            ax[j, i].set_xlabel('G' if i == 0 else 'BP − RP'); ax[j, i].set_ylabel(('µα*' if j == 0 else 'µδ') + ' (µas/yr)')
ax[0, 0].legend(fontsize=8); fig.suptitle(f'{a.target}: weighted mean PM of P ≥ {a.pmin} members in 6 equal-count bins')
fig.tight_layout(); fig.savefig(f'{a.out}/magcol_{a.target}.png', dpi=130)
r = pd.DataFrame(rows); r.to_csv(f'{a.out}/magcol_{a.target}.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.float_format', lambda x: f'{x:.2f}')
print(r[r.slope_G.notna()].drop(columns=['bin_of', 'x', 'mu', 'e_mu']).to_string(index=False))
print(r[r.bin_of.notna()][['set', 'comp', 'bin_of', 'x', 'mu', 'e_mu', 'n']].to_string(index=False))
