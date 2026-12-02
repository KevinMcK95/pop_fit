"""HANDOFF_CCA_DR4.md §4.4: choose DR4 pass-0 quality thresholds that REPRODUCE the DR3 rejection fractions per G bin
(on quasars and on test-target stars), and SHOW the distributions to the user before any number is fixed.

Inputs: a DR3 sample (rejection_fractions.py columns) and the DR4 sample of the same sky / objects (dr4_cone.py cone,
or the CRF4 table).  Domain: DR3 5p/6p, DR4 astrometric_params = 95 (main AGIS).
For each cut family:
  ruwe      DR3 ruwe >= 1.4                     -> DR4 ruwe (redefined)
  aen       DR3 astrometric_excess_noise_sig > 2 -> DR4 candidates astrometric_gof_al, astrometric_excess_noise, ruwe
  ipd_multi DR3 ipd_frac_multi_peak > 5          -> DR4 ipd_frac_multi_peak
  p_gal     DR3 classprob_dsc_combmod_galaxy > .5 -> DR4 same column (stars only; NOT applied to quasars, user 12-01)
the DR4 threshold t_G with  frac(DR4 metric > t_G | G bin) = frac(DR3 cut | G bin)  (quantile matching), and a single
global t matching the all-G fraction; the per-bin spread of t_G shows whether one number can do it.
C*: DR4 C = (I_BP + I_RP)/I_G; a DRAFT DR4 colour trend (Riello+21 piecewise form, edges 0.5 / 4.0) fitted to the
running median of C vs BP-RP of the DR4 sample with G < --cstar-gmax, compared with the DR3 trend; sigma_C*(G) kept
in the Riello form, rescaled so the DR4 3-sigma flag fraction per G bin matches DR3's (reported).
Outputs (new files only): <out>/match_<sample>.csv, <out>/dist_<sample>_<family>.png, <out>/cstar_<sample>.png,
<out>/PROPOSED_dr4_cuts_<sample>.json (labelled PROPOSED; the user approves or edits it -> --dr4-cuts).

    python dr4_threshold_match.py --dr3 DR3.parquet --dr4 DR4.parquet --name sculptor --out DIR [--quasars]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rejection_fractions as RF  # noqa: E402  (frozen thresholds, C*, G bins)

RIELLO = {'edges': [0.5, 4.0], 'blue': [1.154360, 0.033772, 0.032277], 'mid': [1.162004, 0.011464, 0.049255, -0.005879],
          'red': [1.057572, 0.140537]}
SIG_DR3 = [0.0059898, 8.817481e-12, 7.618399]


def dr3_flags(d):
    f, _ = RF.flags_dr3(d)
    return {'ruwe': f['ruwe'], 'aen': f['aen_sig'], 'ipd_multi': f['ipd_multi'], 'p_gal': f['p_gal'], 'cstar': f['cstar']}


def gbin(g):
    return pd.cut(pd.Series(g), RF.G_EDGES, labels=RF.G_LABELS).astype(str).to_numpy()


def match_threshold(x, frac):
    """t with mean(x > t) = frac over finite x (NaN passes, as in the DR3 cuts)."""
    x = x[np.isfinite(x)]
    if len(x) == 0 or not np.isfinite(frac):
        return np.nan
    return float(np.quantile(x, 1 - frac)) if frac > 0 else float(np.max(x))


def poly(co, v):
    return sum(c * v ** i for i, c in enumerate(co))


def trend(p, x):
    x = np.asarray(x, float); c = np.full_like(x, np.nan)
    e1, e2 = p['edges']
    lo, mid, hi = x < e1, (x >= e1) & (x < e2), x >= e2
    c[lo], c[mid], c[hi] = poly(p['blue'], x[lo]), poly(p['mid'], x[mid]), poly(p['red'], x[hi])
    return c


def fit_trend(x, c):
    """Running medians in BP-RP bins -> least-squares piecewise polynomials (Riello form; continuity not imposed)."""
    edges = np.arange(-0.5, 5.01, 0.05)
    xm, cm = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b) & np.isfinite(c)
        if m.sum() >= 30:
            xm.append(np.median(x[m])); cm.append(np.median(c[m]))
    xm, cm = np.array(xm), np.array(cm)
    out = {'edges': [0.5, 4.0]}
    for key, sel, deg in [('blue', xm < 0.5, 2), ('mid', (xm >= 0.5) & (xm < 4.0), 3), ('red', xm >= 4.0, 1)]:
        fitted = sel.sum() > deg + 1
        out[key] = np.polyfit(xm[sel], cm[sel], deg)[::-1].tolist() if fitted else RIELLO[key]
        out[key + '_n_bins'] = int(sel.sum())
        out[key + '_source'] = 'fitted to DR4' if fitted else 'DR3 Riello+21 (too few DR4 colour bins: NOT recalibrated)'
    return out, xm, cm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dr3', required=True); ap.add_argument('--dr4', required=True)
    ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--quasars', action='store_true', help='quasar sample: P_gal is reported but never proposed as a cut')
    ap.add_argument('--cstar-gmax', type=float, default=19.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d3 = pd.read_parquet(a.dr3); d3 = d3[d3.astrometric_params_solved.isin([31, 95])].reset_index(drop=True)
    d4 = pd.read_parquet(a.dr4)
    if 'in_crf4' in d4:
        d4 = d4[d4.in_crf4.astype(bool)]
    if not {'astro_pipeline', 'quality_flag'} <= set(d4.columns):
        raise SystemExit('DR4 table lacks astro_pipeline / quality_flag (needed for the main-AGIS high-confidence domain)')
    # domain = the rows the DR4 fit uses (data._dr4_main_mask): astro_pipeline 3, params 95, quality_flag 0
    d4 = d4[(d4.astro_pipeline == 3) & (d4.astrometric_params == 95) & (d4.quality_flag == 0)].reset_index(drop=True)
    # user 12-02 (decision 3): DR3-equivalent acceptance first (Hernandez+26 Eq. 44), then match the fractions
    _g = d4.phot_g_mean_mag.to_numpy(float)
    _gam = np.minimum(10 ** (0.2 * np.maximum(np.maximum(6 - _g, 0), _g - 18)), 10)
    _acc = (d4.visibility_periods_used.to_numpy(float) >= 9) & (d4.astrometric_sigma5d_max.to_numpy(float) < 1.2 * _gam)
    print(f'DR4 domain: {len(d4):,} main 6p qf0 rows; Eq. 44 acceptance removes {int((~_acc).sum()):,} '
          f'({100 * (~_acc).mean():.1f} %); unreliable_astrometry among the kept: '
          f'{100 * d4.unreliable_astrometry[_acc].astype(bool).mean():.1f} % (not cut)')
    d4 = d4[_acc].reset_index(drop=True)
    F3 = dr3_flags(d3)
    g3, g4 = gbin(d3.phot_g_mean_mag.to_numpy(float)), gbin(d4.phot_g_mean_mag.to_numpy(float))
    fam = {'ruwe': ['ruwe'], 'aen': ['astrometric_gof_al', 'astrometric_excess_noise', 'ruwe'],
           'ipd_multi': ['ipd_frac_multi_peak'], 'p_gal': ['classprob_dsc_combmod_galaxy']}
    rows = []
    for f, cands in fam.items():
        for col in cands:
            if col not in d4:
                rows.append(dict(sample=a.name, family=f, dr4_metric=col, G='all', note='column absent in DR4 input'))
                continue
            x4 = d4[col].to_numpy(float)
            for gl in ['all'] + RF.G_LABELS:
                m3 = np.ones(len(d3), bool) if gl == 'all' else g3 == gl
                m4 = np.ones(len(d4), bool) if gl == 'all' else g4 == gl
                if m3.sum() < 20 or m4.sum() < 20:
                    continue
                fr = float(F3[f][m3].mean())
                t = match_threshold(x4[m4], fr)
                rows.append(dict(sample=a.name, family=f, dr4_metric=col, G=gl, n_dr3=int(m3.sum()), n_dr4=int(m4.sum()),
                                 frac_dr3=fr, dr4_threshold=t,
                                 frac_dr4_at_dr3_number=float(np.mean(x4[m4][np.isfinite(x4[m4])] >
                                                                      {'ruwe': 1.4, 'aen': np.nan, 'ipd_multi': 5,
                                                                       'p_gal': 0.5}[f])) if f != 'aen' else np.nan))
    M = pd.DataFrame(rows)
    # global thresholds applied back per G bin: residual fraction mismatch
    for i, r in M[M.G != 'all'].iterrows():
        tg = M[(M.family == r.family) & (M.dr4_metric == r.dr4_metric) & (M.G == 'all')].dr4_threshold
        if len(tg) and np.isfinite(tg.iloc[0]):
            x4 = d4[r.dr4_metric].to_numpy(float)[g4 == r.G]; x4 = x4[np.isfinite(x4)]
            M.loc[i, 'frac_dr4_at_global_t'] = float(np.mean(x4 > tg.iloc[0])) if len(x4) else np.nan
    M.to_csv(os.path.join(a.out, f'match_{a.name}.csv'), index=False)

    # C*: DR4 C from fluxes, draft trend, sigma rescale to match DR3 flag fractions
    c4 = ((d4.phot_bp_mean_flux.astype(float) + d4.phot_rp_mean_flux.astype(float)) / d4.phot_g_mean_flux.astype(float)).to_numpy()
    x4 = d4.bp_rp.to_numpy(float); G4 = d4.phot_g_mean_mag.to_numpy(float)
    sel = np.isfinite(c4) & np.isfinite(x4) & (G4 < a.cstar_gmax)
    tr, xm, cm = fit_trend(x4[sel], c4[sel])
    cs4 = c4 - trend(tr, x4)
    sig = SIG_DR3[0] + SIG_DR3[1] * G4 ** SIG_DR3[2]
    fr3 = float(F3['cstar'].mean())
    ok = np.isfinite(cs4)
    # scale s: frac(|C*| > 3 s sigma(G)) = DR3 all-G fraction
    zs = np.abs(cs4[ok]) / (3 * sig[ok])
    s_scale = float(np.quantile(zs, 1 - fr3)) if fr3 > 0 else 1.0
    cst = []
    for gl in ['all'] + RF.G_LABELS:
        m3 = np.ones(len(d3), bool) if gl == 'all' else g3 == gl
        m4 = (np.ones(len(d4), bool) if gl == 'all' else g4 == gl) & ok
        if m3.sum() < 20 or m4.sum() < 20:
            continue
        cst.append(dict(G=gl, frac_dr3=float(F3['cstar'][m3].mean()),
                        frac_dr4_draft_trend_dr3_sigma=float(np.mean(np.abs(cs4[m4]) > 3 * sig[m4])),
                        frac_dr4_draft_trend_scaled_sigma=float(np.mean(np.abs(cs4[m4]) > 3 * s_scale * sig[m4]))))
    C = pd.DataFrame(cst); C.to_csv(os.path.join(a.out, f'cstar_{a.name}.csv'), index=False)

    figs(a, d3, d4, F3, g3, g4, fam, M, x4, c4, sel, xm, cm, tr)
    allrow = lambda f, col: M[(M.family == f) & (M.dr4_metric == col) & (M.G == 'all')].dr4_threshold
    prop = {'_comment': f'PROPOSED by dr4_threshold_match.py on sample {a.name} (global quantile match of the DR3 '
                        f'all-G rejection fraction). NOT APPROVED. The user decides (HANDOFF §4.4); see match_{a.name}.csv '
                        f'for the per-G-bin spread before accepting a single number.',
            'ruwe_max': float(allrow('ruwe', 'ruwe').iloc[0]) if len(allrow('ruwe', 'ruwe')) else None,
            'aen_column': 'astrometric_gof_al',
            'aen_max': float(allrow('aen', 'astrometric_gof_al').iloc[0]) if len(allrow('aen', 'astrometric_gof_al')) else None,
            'ipd_multi_max': float(allrow('ipd_multi', 'ipd_frac_multi_peak').iloc[0])
            if len(allrow('ipd_multi', 'ipd_frac_multi_peak')) else None,
            'galaxy_prob_max': None if a.quasars else (float(allrow('p_gal', 'classprob_dsc_combmod_galaxy').iloc[0])
                                                       if len(allrow('p_gal', 'classprob_dsc_combmod_galaxy')) else None),
            'cstar_nsigma': 3.0, 'cstar_sigma': [SIG_DR3[0] * s_scale, SIG_DR3[1] * s_scale, SIG_DR3[2]],
            'cstar_poly': {k: tr[k] for k in ('edges', 'blue', 'mid', 'red')},
            '_cstar_segments': {k: tr[k + '_source'] + f" ({tr[k + '_n_bins']} bins)" for k in ('blue', 'mid', 'red')}}
    json.dump(prop, open(os.path.join(a.out, f'PROPOSED_dr4_cuts_{a.name}.json'), 'w'), indent=1)
    show = M[M.G == 'all'][['family', 'dr4_metric', 'n_dr3', 'n_dr4', 'frac_dr3', 'dr4_threshold']]
    print(show.to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print(C.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(f'C* sigma scale (DR4 vs DR3 form) {s_scale:.3f}; draft trend {json.dumps({k: tr[k] for k in ("blue", "mid", "red")})}')


def figs(a, d3, d4, F3, g3, g4, fam, M, x4, c4, sel, xm, cm, tr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    blue, red = '#2370cd', '#ec4647'
    dr3col = {'ruwe': 'ruwe', 'aen': 'astrometric_excess_noise_sig', 'ipd_multi': 'ipd_frac_multi_peak',
              'p_gal': 'classprob_dsc_combmod_galaxy'}
    thr3 = {'ruwe': 1.4, 'aen': 2.0, 'ipd_multi': 5, 'p_gal': 0.5}
    for f, cands in fam.items():
        cands = [c for c in cands if c in d4]
        if not cands:
            continue
        gls = [g for g in RF.G_LABELS if (g3 == g).sum() >= 20 and (g4 == g).sum() >= 20]
        fig, ax = plt.subplots(len(cands) + 1, len(gls), figsize=(2.6 * len(gls), 2.4 * (len(cands) + 1)), squeeze=False)
        for j, gl in enumerate(gls):
            v = d3[dr3col[f]].to_numpy(float)[g3 == gl]; v = v[np.isfinite(v)]
            aa = ax[0, j]
            if len(v):
                lo, hi = np.percentile(v, [0.5, 99.5])
                aa.hist(np.clip(v, lo, hi), 60, color=blue, alpha=0.8)
            aa.axvline(thr3[f], color='#1f1f1f', lw=1)
            aa.set_title(f'DR3 {dr3col[f]}\nG {gl}: reject {F3[f][g3 == gl].mean():.3f}', fontsize=7)
            for i, col in enumerate(cands):
                v = d4[col].to_numpy(float)[g4 == gl]; v = v[np.isfinite(v)]
                aa = ax[i + 1, j]
                if len(v):
                    lo, hi = np.percentile(v, [0.5, 99.5])
                    aa.hist(np.clip(v, lo, hi), 60, color=red, alpha=0.8)
                t = M[(M.family == f) & (M.dr4_metric == col) & (M.G == gl)].dr4_threshold
                tg = M[(M.family == f) & (M.dr4_metric == col) & (M.G == 'all')].dr4_threshold
                if len(t) and np.isfinite(t.iloc[0]):
                    aa.axvline(t.iloc[0], color='#1f1f1f', lw=1, label='matched (bin)')
                if len(tg) and np.isfinite(tg.iloc[0]):
                    aa.axvline(tg.iloc[0], color='#1f1f1f', lw=1, ls='--', label='matched (all G)')
                aa.set_title(f'DR4 {col}, G {gl}', fontsize=7)
        for aa in ax.ravel():
            aa.tick_params(labelsize=6); aa.set_yticks([])
        fig.suptitle(f'{a.name}: {f} — DR3 metric (top, frozen threshold) vs DR4 candidates (quantile-matched thresholds: '
                     f'solid per G bin, dashed one global value)', fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(a.out, f'dist_{a.name}_{f}.png'), dpi=110); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    xx = np.linspace(-0.5, 5, 300)
    ax[0].scatter(x4[sel], c4[sel], s=1, color='#9a9a9a', alpha=0.3, rasterized=True)
    ax[0].plot(xm, cm, 'o', ms=3, color=red, label='DR4 running median')
    ax[0].plot(xx, trend(tr, xx), color=red, label='DR4 draft trend')
    ax[0].plot(xx, trend(RIELLO, xx), color=blue, ls='--', label='DR3 (Riello+21)')
    ax[0].set_xlabel('BP − RP'); ax[0].set_ylabel('C = (I_BP + I_RP) / I_G'); ax[0].set_ylim(1.0, 2.0); ax[0].legend(fontsize=8)
    ax[1].plot(xx, trend(tr, xx) - trend(RIELLO, xx), color='#1f1f1f'); ax[1].axhline(0, color='#9a9a9a', lw=0.6)
    ax[1].set_xlabel('BP − RP'); ax[1].set_ylabel('DR4 draft − DR3 trend')
    fig.suptitle(f'{a.name}: C colour trend (DR4 sample with G < {a.cstar_gmax})', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f'cstar_{a.name}.png'), dpi=110); plt.close(fig)


if __name__ == '__main__':
    main()
