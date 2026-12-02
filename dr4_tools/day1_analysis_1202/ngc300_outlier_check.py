"""NGC 300 DR4: is the residual v_alpha* gradient / the edge structure driven by a few stars?"""
import os, sys, numpy as np, pandas as pd
W = os.path.expanduser('~/home/pop_fit_work'); os.environ.setdefault('POPFIT_DATA', f'{W}/popfit_data_dr3')
sys.path.insert(0, f'{W}/popfit'); sys.path.insert(0, W + '/dr4_day1_analysis')
import rotation as ROT
from fig12b_ngc300_gradient import wline
gp = ROT.galaxy('NGC_300'); d = gp['d_kpc']; KV = 4.74047 * d; KPA = d * np.deg2rad(1 / 60)
m = pd.read_csv(f'{W}/runs/dr4_ngc_0300_s42/gal_fitting_results/ngc_0300/membership.csv'); m = m[m.P_dwarf >= 0.95]
c = pd.read_parquet(f'{W}/cones_dr4/ngc_0300.parquet')
s = m[['source_id', 'P_dwarf']].merge(c, on='source_id')
x = ((s.ra - gp['ra_cen']) * np.cos(np.deg2rad(gp['dec_cen'])) * 60).to_numpy(); y = ((s.dec - gp['dec_cen']) * 60).to_numpy()
G = s.phot_g_mean_mag.to_numpy()
out = []
for comp, t, tl in [('pmra', x, 'x'), ('pmdec', y, 'y')]:
    v = s[comp].to_numpy(float) * KV; e = s[comp + '_error'].to_numpy(float) * KV; w = 1 / e ** 2
    v = v - np.sum(w * v) / w.sum()
    p, sp, n, c2 = wline(t, v, e)
    print(f'\n=== v_{comp[2:]} vs {tl}: baseline slope {p[1] / KPA:+.1f} ± {sp[1] / KPA:.1f} km/s/kpc (n {n}, chi2_nu {c2:.2f})')
    # weight concentration
    srt = np.sort(w)[::-1]
    print(f'  weights: top 1 % of stars ({int(0.01 * len(w))}) carry {srt[:int(0.01 * len(w))].sum() / w.sum():.1%}; top 10 % carry {srt[:int(0.1 * len(w))].sum() / w.sum():.1%}; '
          f'effective N = {w.sum() ** 2 / (w ** 2).sum():.0f} of {len(w)}')
    # per-bin table (same 8 equal-count bins as the figure)
    q = np.quantile(t, np.linspace(0, 1, 9)); q[-1] += 1e-9
    print('  bin        n   wmean    ±     median(unw)  N_eff  top-star weight share  G of top star   mean w/o top 3')
    for lo, hi in zip(q[:-1], q[1:]):
        mm = np.flatnonzero((t >= lo) & (t < hi)); ww = w[mm]; vv = v[mm]
        wm = np.sum(ww * vv) / ww.sum(); o = np.argsort(ww)[::-1]
        keep = o[3:]; wm3 = np.sum(ww[keep] * vv[keep]) / ww[keep].sum()
        c2b = np.sum(ww * (vv - wm) ** 2) / (len(mm) - 1)
        print(f'  [{lo:+5.1f},{hi:+5.1f}) {len(mm):4d} {wm:+7.0f} {np.sqrt(max(c2b, 1) / ww.sum()):5.0f}   {np.median(vv):+8.0f}     {ww.sum() ** 2 / (ww ** 2).sum():5.0f}   {ww[o[0]] / ww.sum():6.1%}               {G[mm][o[0]]:5.2f}        {wm3:+7.0f}')
    # influence: slope change when one star is removed (exact leave-one-out for WLS)
    A = np.stack([np.ones(len(t)), t], 1); Wm = w
    cov = np.linalg.inv((A * Wm[:, None]).T @ A); beta = cov @ (A * Wm[:, None]).T @ v
    r = v - A @ beta; h = Wm * np.einsum('ij,jk,ik->i', A, cov, A)
    dbeta = -(cov @ (A * (Wm * r / (1 - h))[:, None]).T)[1] / KPA           # change of slope if star i is dropped
    o = np.argsort(np.abs(dbeta))[::-1]
    print('  most influential stars (slope change if dropped, km/s/kpc):')
    for i in o[:8]:
        print(f'    {s.source_id.iloc[i]}  d_slope {dbeta[i]:+5.1f}  {tl} {t[i]:+5.1f}\'  G {G[i]:5.2f}  v {v[i]:+7.0f} ± {e[i]:5.0f} ({r[i] / e[i]:+.1f} sigma)  gof_al {s.astrometric_gof_al.iloc[i]:+.2f} ruwe {s.ruwe.iloc[i]:.2f} '
              f'ipd_multi {s.ipd_frac_multi_peak.iloc[i]:.0f} blended_transits {s.blended_transits.iloc[i]:.0f}/{s.matched_transits.iloc[i]:.0f} nss {s.non_single_star.iloc[i]} P {s.P_dwarf.iloc[i]:.3f}')
    for k in (5, 10, 20, 50):
        mk = np.ones(len(t), bool); mk[o[:k]] = False
        pk, spk, nk, c2k = wline(t[mk], v[mk], e[mk])
        print(f'  drop the {k:2d} most influential: slope {pk[1] / KPA:+.1f} ± {spk[1] / KPA:.1f} (chi2_nu {c2k:.2f})')
        out.append(dict(comp=comp, variant=f'drop top {k} influence', slope=pk[1] / KPA, err=spk[1] / KPA))
    # robust variants
    for lab, kw in [('clip 3 sigma', dict(clip=3.0)), ('clip 2.5 sigma', dict(clip=2.5))]:
        pk, spk, nk, c2k = wline(t, v, e, **kw); print(f'  {lab}: slope {pk[1] / KPA:+.1f} ± {spk[1] / KPA:.1f} (n {nk}, chi2_nu {c2k:.2f})')
    for fl in (0.05, 0.1, 0.2):
        ef = np.hypot(e, fl * KV); pk, spk, nk, c2k = wline(t, v, ef)
        print(f'  error floor {fl} mas/yr added in quadrature: slope {pk[1] / KPA:+.1f} ± {spk[1] / KPA:.1f} (chi2_nu {c2k:.2f})')
    for lab, mk in [('G > 18 only', G > 18), ('G > 19 only', G > 19), ('G <= 19 only', G <= 19), ('|t| < 6 arcmin (no edges)', np.abs(t) < 6), ('r < 8 arcmin', np.hypot(x, y) < 8)]:
        pk, spk, nk, c2k = wline(t[mk], v[mk], e[mk]); print(f'  {lab}: slope {pk[1] / KPA:+.1f} ± {spk[1] / KPA:.1f} (n {nk}, chi2_nu {c2k:.2f})')
    # unweighted Theil-Sen style: median of pairwise slopes on a random subset of pairs
    rng = np.random.default_rng(3); i1 = rng.integers(0, len(t), 400000); i2 = rng.integers(0, len(t), 400000); ok = np.abs(t[i1] - t[i2]) > 3
    ts = np.median((v[i1[ok]] - v[i2[ok]]) / (t[i1[ok]] - t[i2[ok]])) / KPA
    bs = [np.median(((v[a1] - v[a2]) / (t[a1] - t[a2]))[np.abs(t[a1] - t[a2]) > 3]) / KPA for a1, a2 in
          [(rng.integers(0, len(t), 20000) , rng.integers(0, len(t), 20000)) for _ in range(1)]]
    print(f'  unweighted median of pairwise slopes (pairs > 3 arcmin apart): {ts:+.1f} km/s/kpc')
