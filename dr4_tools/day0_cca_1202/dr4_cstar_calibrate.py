"""DR4 C* (BP/RP flux excess) recalibration for the pop fit (HANDOFF §4.4; phot_bp_rp_excess_factor is not published
in DR4, so C = (I_BP + I_RP) / I_G from all_source_photometry).

Sample: main-AGIS high-confidence 6p sources (astro_pipeline 3, params 95, quality_flag 0) from N random regions
(seeded), passing the approved astrometric cuts (gof_al < 3, ipd_frac_multi_peak <= 10), blended = 0, reliable
G / BP / RP, >= 5 BP and RP observations; a seeded sub-sample of at most --max-per-region rows per region.
Trend: Riello+21 piecewise form (blue quadratic bp_rp < 0.5, mid cubic 0.5-4, red linear >= 4) fitted to running
medians of C in colour bins for 13 < G < 18; a segment with too few bins keeps the DR3 coefficients and is marked.
sigma_C*(G) = a + b G^c fitted to robust widths (1.4826 MAD) of C* in G bins (13-21).
Outputs: <out>/cstar_dr4_calibration.json, cstar_dr4_calibration.png, cstar_dr4_sample.parquet, and the 3-sigma flag
fraction per G bin in the three target cones (cstar_dr4_cone_fractions.csv).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser('~/home/pop_fit_work/local_dr4'))
import gaia_dr4_local as G  # noqa: E402

RIELLO = {'edges': [0.5, 4.0], 'blue': [1.154360, 0.033772, 0.032277],
          'mid': [1.162004, 0.011464, 0.049255, -0.005879], 'red': [1.057572, 0.140537]}
SIG_DR3 = [0.0059898, 8.817481e-12, 7.618399]


def poly(co, v):
    return sum(c * v ** i for i, c in enumerate(co))


def trend(p, x):
    x = np.asarray(x, float); e1, e2 = p['edges']
    c = np.full_like(x, np.nan)
    lo, mid, hi = x < e1, (x >= e1) & (x < e2), x >= e2
    c[lo], c[mid], c[hi] = poly(p['blue'], x[lo]), poly(p['mid'], x[mid]), poly(p['red'], x[hi])
    return c


def sample(n_regions, max_per_region, seed):
    regs = G.same_regions(['all_source_astrometry', 'all_source_photometry'])
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(regs, n_regions, replace=False))
    con = G._con(); out = []
    for i, r in enumerate(pick):
        fa = G.files_in_regions('all_source_astrometry', [r]); fp = G.files_in_regions('all_source_photometry', [r])
        q = f"""
        SELECT a.source_id, a.b, a.astrometric_gof_al, p.phot_g_mean_mag AS g, p.bp_rp,
               p.phot_g_mean_flux AS fg, p.phot_bp_mean_flux AS fb, p.phot_rp_mean_flux AS fr
        FROM read_parquet({fa!r}, union_by_name=true, hive_partitioning=false) a
        JOIN read_parquet({fp!r}, union_by_name=true, hive_partitioning=false) p USING (source_id)
        WHERE a.astro_pipeline = 3 AND a.astrometric_params = 95 AND a.quality_flag = 0
          AND a.astrometric_gof_al < 3 AND a.ipd_frac_multi_peak <= 10 AND a.blended = 0
          AND NOT p.unreliable_g AND NOT p.unreliable_bp AND NOT p.unreliable_rp
          AND p.phot_bp_n_obs >= 5 AND p.phot_rp_n_obs >= 5
          AND p.phot_g_mean_mag BETWEEN 13 AND 21 AND p.phot_g_mean_flux > 0
          AND p.phot_bp_mean_flux > 0 AND p.phot_rp_mean_flux > 0 AND p.bp_rp IS NOT NULL
        USING SAMPLE reservoir({max_per_region} ROWS) REPEATABLE ({seed})"""
        d = con.execute(q).df(); d['region'] = r; out.append(d)
        print(f'{i + 1}/{n_regions} region={r}: {len(d):,}', flush=True)
    return pd.concat(out, ignore_index=True)


def fit_trend(x, c, min_n=300, width=0.05, min_n_ends=40):
    """Running medians -> piecewise polynomials.  mid: bins with >= min_n stars.  blue / red ends: bins with
    >= min_n_ends stars; if still too few bins, the end continues the mid fit linearly (its value and slope at the
    edge), so the trend has no jump.  Never falls back to the DR3 coefficients (DR4 C is offset from DR3's)."""
    edges = np.arange(-0.6, 5.5 + width, width)
    bi = np.digitize(x, edges) - 1
    xm, cm, nm = [], [], []
    for k in range(len(edges) - 1):
        m = bi == k
        if m.sum() >= min_n_ends:
            xm.append(np.median(x[m])); cm.append(np.median(c[m])); nm.append(int(m.sum()))
    xm, cm, nm = np.array(xm), np.array(cm), np.array(nm)
    P = np.polynomial.polynomial
    out = {'edges': [0.5, 4.0]}; src = {}
    m = (xm >= 0.5) & (xm < 4.0) & (nm >= min_n)
    out['mid'] = [float(v) for v in P.polyfit(xm[m], cm[m], 3)]
    src['mid'] = f'fitted to DR4 ({int(m.sum())} colour bins, bp_rp {xm[m].min():.2f}..{xm[m].max():.2f})'
    dmid = P.polyder(out['mid'])
    for key, lo, hi, deg, x0 in [('blue', -9, 0.5, 2, 0.5), ('red', 4.0, 9, 1, 4.0)]:
        m = (xm >= lo) & (xm < hi)
        v0, s0 = float(P.polyval(x0, out['mid'])), float(P.polyval(x0, dmid))
        if m.sum() >= deg + 4:
            # fit the offset from the mid value at the edge, so the segment joins the mid fit exactly
            A = np.stack([(xm[m] - x0) ** k for k in range(1, deg + 1)], 1)
            co = np.linalg.lstsq(A, cm[m] - v0, rcond=None)[0]
            full = np.zeros(deg + 1)
            for k, ck in enumerate(co, start=1):          # expand ck (x - x0)^k
                full[:k + 1] += ck * np.array([math.comb(k, j) * (-x0) ** (k - j) for j in range(k + 1)])
            full[0] += v0
            out[key] = [float(v) for v in full]
            src[key] = f'fitted to DR4, joined to mid at {x0} ({int(m.sum())} colour bins >= {min_n_ends} stars, bp_rp {xm[m].min():.2f}..{xm[m].max():.2f})'
        else:
            out[key] = [v0 - s0 * x0, s0] + [0.0] * (deg - 1)
            src[key] = f'linear continuation of the DR4 mid fit from {x0} (only {int(m.sum())} DR4 colour bins: no independent fit)'
    return out, src, xm[nm >= min_n_ends], cm[nm >= min_n_ends]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-regions', type=int, default=30)
    ap.add_argument('--max-per-region', type=int, default=150000)
    ap.add_argument('--seed', type=int, default=1202)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sp = os.path.join(a.out, 'cstar_dr4_sample.parquet')
    t0 = time.time()
    d = pd.read_parquet(sp) if os.path.exists(sp) else sample(a.n_regions, a.max_per_region, a.seed)
    if not os.path.exists(sp):
        d.to_parquet(sp, index=False)
    print(f'sample {len(d):,} rows, {time.time() - t0:.0f}s')
    x = d.bp_rp.to_numpy(float); g = d.g.to_numpy(float)
    C = ((d.fb + d.fr) / d.fg).to_numpy(float)
    cal = (g < 18)
    tr, src, xm, cm = fit_trend(x[cal], C[cal])
    cs = C - trend(tr, x)
    # sigma(G): robust width per 0.25-mag bin, then a + b G^c
    ge = np.arange(13, 21.01, 0.25); gc, sg, ng = [], [], []
    for lo, hi in zip(ge[:-1], ge[1:]):
        m = (g >= lo) & (g < hi) & np.isfinite(cs)
        if m.sum() >= 500:
            v = cs[m]; gc.append(np.median(g[m])); sg.append(1.4826 * np.median(np.abs(v - np.median(v)))); ng.append(int(m.sum()))
    gc, sg = np.array(gc), np.array(sg)
    from scipy.optimize import curve_fit
    f = lambda G_, a_, b_, c_: a_ + b_ * G_ ** c_
    popt, _ = curve_fit(f, gc, sg, p0=SIG_DR3, sigma=0.05 * sg + 1e-4, maxfev=20000)
    res = {'cstar_nsigma': 3.0, 'cstar_poly': tr, 'cstar_sigma': [float(v) for v in popt],
           '_cstar_segments': src, '_cstar_sample': f'{len(d):,} sources, {d.region.nunique()} random regions (seed {a.seed}); '
           f'trend from 13 < G < 18 ({int(cal.sum()):,}); sigma(G) from 1.4826 MAD in 0.25-mag bins 13-21',
           '_sigma_bins': {'G': gc.round(3).tolist(), 'sigma': [float(v) for v in sg], 'n': ng},
           '_median_cstar_by_G': {f'{lo:.0f}-{lo + 1:.0f}': float(np.nanmedian(cs[(g >= lo) & (g < lo + 1)])) for lo in range(13, 21)}}
    json.dump(res, open(os.path.join(a.out, 'cstar_dr4_calibration.json'), 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('cstar_poly', 'cstar_sigma', '_cstar_segments', '_median_cstar_by_G')}, indent=1))
    sig = lambda G_: f(G_, *popt)
    flag = np.abs(cs) > 3 * sig(g)
    print('calibration sample: 3-sigma flag fraction by G:', {f'{lo}-{lo + 1}': round(float(flag[(g >= lo) & (g < lo + 1)].mean()), 4) for lo in range(13, 21)})

    # the three target cones (fit rows: main 6p qf0 + Eq. 44)
    rows = []
    for t in ['sculptor', 'ngc_0300', 'leo_1']:
        c = pd.read_parquet(os.path.expanduser(f'~/home/pop_fit_work/cones_dr4/{t}.parquet'))
        c = c[(c.astro_pipeline == 3) & (c.astrometric_params == 95) & (c.quality_flag == 0)]
        gg = c.phot_g_mean_mag.to_numpy(float)
        gam = np.minimum(10 ** (0.2 * np.maximum(np.maximum(6 - gg, 0), gg - 18)), 10)
        c = c[(c.visibility_periods_used >= 9) & (c.astrometric_sigma5d_max < 1.2 * gam)]
        gg = c.phot_g_mean_mag.to_numpy(float)
        Cc = ((c.phot_bp_mean_flux + c.phot_rp_mean_flux) / c.phot_g_mean_flux).to_numpy(float)
        cc = Cc - trend(tr, c.bp_rp.to_numpy(float))
        fl = np.isfinite(cc) & (np.abs(cc) > 3 * sig(gg))
        fl_dr3form = np.isfinite(cc) & (np.abs(Cc - trend(RIELLO, c.bp_rp.to_numpy(float))) > 3 * f(gg, *SIG_DR3))
        for lab, lo, hi in [('all', 0, 30), ('<17', 0, 17), ('17-19', 17, 19), ('19-20', 19, 20), ('20-20.5', 20, 20.5), ('20.5-21', 20.5, 21), ('>21', 21, 30)]:
            m = (gg >= lo) & (gg < hi)
            rows.append(dict(target=t, G=lab, n=int(m.sum()), no_colour=float((~np.isfinite(cc))[m].mean()),
                             frac_flag_dr4cal=float(fl[m].mean()), frac_flag_dr3_trend_sigma=float(fl_dr3form[m].mean())))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, 'cstar_dr4_cone_fractions.csv'), index=False)
    print(R.round(4).to_string(index=False))

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    k = np.random.default_rng(1).choice(np.flatnonzero(cal), min(200000, int(cal.sum())), replace=False)
    ax[0].hexbin(x[k], C[k], gridsize=160, bins='log', cmap='Greys', extent=(-0.5, 4.5, 1.0, 2.2), mincnt=1)
    xx = np.linspace(-0.4, 4.4, 400)
    ax[0].plot(xx, trend(RIELLO, xx), color='#1f6fd1', ls='--', lw=1.5, label='DR3 trend (Riello+21)')
    ax[0].plot(xx, trend(tr, xx), color='#d62728', lw=1.8, label='DR4 fit')
    ax[0].plot(xm, cm, '.', color='#ff9f1c', ms=4, label='DR4 running median (13 < G < 18)')
    ax[0].set_xlabel('BP − RP'); ax[0].set_ylabel('C = (I_BP + I_RP) / I_G'); ax[0].set_ylim(1.0, 2.2); ax[0].legend(fontsize=8)
    ax[0].set_title('Colour trend of the flux excess', fontsize=10)
    k = np.random.default_rng(2).choice(len(d), min(300000, len(d)), replace=False)
    ax[1].hexbin(g[k], cs[k], gridsize=160, bins='log', cmap='Greys', extent=(13, 21, -0.6, 0.6), mincnt=1)
    gg_ = np.linspace(13, 21, 200)
    for sgn in (1, -1):
        ax[1].plot(gg_, sgn * 3 * sig(gg_), color='#d62728', lw=1.6, label='DR4 ±3σ' if sgn > 0 else None)
        ax[1].plot(gg_, sgn * 3 * f(gg_, *SIG_DR3), color='#1f6fd1', ls='--', lw=1.3, label='DR3 ±3σ (Riello+21)' if sgn > 0 else None)
    ax[1].set_xlabel('G'); ax[1].set_ylabel('C* (DR4 trend removed)'); ax[1].set_ylim(-0.6, 0.6); ax[1].legend(fontsize=8)
    ax[1].set_title('C* vs G with the 3σ flag boundary', fontsize=10)
    ax[2].semilogy(gc, sg, 'o', color='#333', ms=4, label='DR4 robust width (1.4826 MAD)')
    ax[2].semilogy(gg_, sig(gg_), color='#d62728', lw=1.8, label='DR4 fit a + b G^c')
    ax[2].semilogy(gg_, f(gg_, *SIG_DR3), color='#1f6fd1', ls='--', lw=1.3, label='DR3 (Riello+21)')
    ax[2].set_xlabel('G'); ax[2].set_ylabel('σ of C*'); ax[2].legend(fontsize=8); ax[2].set_title('Scatter σ_C*(G)', fontsize=10)
    for a_ in ax:
        a_.grid(alpha=0.25)
    fig.suptitle(f'DR4 C* recalibration: {len(d):,} clean main-pipeline sources in {d.region.nunique()} random regions', fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'cstar_dr4_calibration.png'), dpi=120); plt.close(fig)


if __name__ == '__main__':
    main()
