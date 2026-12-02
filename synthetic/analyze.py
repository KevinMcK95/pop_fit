"""
Score a synthetic grid produced by run_grid.py against the truth.

Per run: PM pulls (posterior median − true bulk PM) / posterior σ, N_dwarf vs the
number of injected members that survive the pipeline's cuts, the recovered
scale radius, and membership completeness / purity at P > 0.5 and P > 0.95.
Per (N, distance, config) cell: pull mean μ and width σ (should be ≈ 0 and ≈ 1),
plus medians of the other metrics.  Writes grid_runs.csv, grid_summary.csv and
grid_summary.png in the grid base directory.

    python analyze.py --base DIR
"""
import os, glob, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIELD = 'Synth'


def post_summary(res_dir):
    df = pd.read_csv(os.path.join(res_dir, 'posterior_parameter_summaries.csv'))
    get = lambda p: df.loc[df.parameter == p].iloc[0] if (df.parameter == p).any() else None
    return get


def score_run(run_dir):
    tag_dir, cfg = os.path.split(run_dir)
    field = os.path.join(tag_dir, 'field')
    res = os.path.join(run_dir, 'gal_fitting_results', FIELD)
    if not os.path.exists(os.path.join(res, 'membership.csv')):
        return None
    meta = json.load(open(os.path.join(field, 'meta.json')))
    truth = pd.read_csv(os.path.join(field, 'truth.csv'))
    mem = pd.read_csv(os.path.join(res, 'membership.csv')).merge(
        truth[['source_id', 'is_member']], on='source_id', how='left')
    mem['is_member'] = mem['is_member'].fillna(False).astype(bool)
    get = post_summary(res)
    out = dict(tag=os.path.basename(tag_dir), config=cfg, N_target=meta['n_target'],
               dist=meta['dist_kpc'], n_injected=meta['n_injected'],
               n_true_in_sample=int(mem.is_member.sum()))
    # Compare in the raw Gaia frame: mu_dwarf + delta_pm_sys vs the injected bulk PM plus the
    # secular-aberration drift.  The injected members carry the drift (as real stars do) but not
    # the real field's local Gaia systematic, which delta_pm_sys estimates from the real QSOs.
    drift = meta.get('drift_center', [0.0, 0.0])
    for i, lab in enumerate(('pmra', 'pmdec')):
        r = get(f'mu_dwarf[{i}]')
        dl = get(f'delta_pm_sys[{i}]')
        dval = dl.posterior_median if dl is not None else 0.0
        sd = 0.5 * (r.posterior_q84 - r.posterior_q16)
        out[f'{lab}_med'], out[f'{lab}_sd'] = r.posterior_median, sd
        out[f'{lab}_delta'] = dval
        out[f'pull_{lab}'] = (r.posterior_median + dval - meta['pm'][i] - drift[i]) / sd
    r = get('N_dwarf')
    out['N_dwarf'] = r.posterior_median if r is not None else np.nan
    r = get('a_plummer')
    out['a_ratio'] = r.posterior_median / (meta['rh_arcmin'] / 1.678)     # Sérsic h truth
    r = get('sigma_intrinsic_dwarf[0]')
    out['sigma_int'] = r.posterior_median if r is not None else np.nan
    P, t = mem.P_dwarf.to_numpy(), mem.is_member.to_numpy()
    out['sumP'] = P.sum()
    out['sumP_nonmembers'] = P[~t].sum()
    for thr in (0.5, 0.95):
        sel = P > thr
        out[f'compl_{thr}'] = (sel & t).sum() / max(t.sum(), 1)
        out[f'purity_{thr}'] = (sel & t).sum() / max(sel.sum(), 1)
        out[f'n_false_{thr}'] = int((sel & ~t).sum())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', required=True)
    a = ap.parse_args()
    rows = [s for d in sorted(glob.glob(os.path.join(a.base, 'N*_d*_s*', '*')))
            if os.path.basename(d) != 'field' for s in [score_run(d)] if s]
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(a.base, 'grid_runs.csv'), index=False)

    def cell(g):
        return pd.Series({
            'n_runs': len(g),
            'n_true_in_sample': g.n_true_in_sample.median(),
            'pull_pmra_mu': g.pull_pmra.mean(), 'pull_pmra_sigma': g.pull_pmra.std(ddof=1) if len(g) > 1 else np.nan,
            'pull_pmdec_mu': g.pull_pmdec.mean(), 'pull_pmdec_sigma': g.pull_pmdec.std(ddof=1) if len(g) > 1 else np.nan,
            'pm_sd_median': g[['pmra_sd', 'pmdec_sd']].mean(axis=1).median(),
            'N_dwarf_over_true': (g.N_dwarf / g.n_true_in_sample.clip(lower=1)).median(),
            'sumP_over_true': (g.sumP / g.n_true_in_sample.clip(lower=1)).median(),
            'sumP_nonmembers': g.sumP_nonmembers.median(),
            'a_ratio': g.a_ratio.median(), 'sigma_int': g.sigma_int.median(),
            'compl_0.5': g['compl_0.5'].median(), 'purity_0.5': g['purity_0.5'].median(),
            'compl_0.95': g['compl_0.95'].median(), 'purity_0.95': g['purity_0.95'].median(),
            'n_false_0.95': g['n_false_0.95'].median()})
    summ = runs.groupby(['config', 'dist', 'N_target']).apply(cell).reset_index()
    summ.to_csv(os.path.join(a.base, 'grid_summary.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(summ.round(3).to_string(index=False))

    # figure: metric vs N_target, one line per (config, distance)
    panels = [('pull_pmra_mu', 'pull μ (μ_α*)', 0), ('pull_pmra_sigma', 'pull σ (μ_α*)', 1),
              ('pull_pmdec_mu', 'pull μ (μ_δ)', 0), ('pull_pmdec_sigma', 'pull σ (μ_δ)', 1),
              ('N_dwarf_over_true', 'N_dwarf / true members', 1), ('a_ratio', 'a / a_true', 1),
              ('purity_0.95', 'purity at P>0.95', 1), ('compl_0.95', 'completeness at P>0.95', 1)]
    fig, axs = plt.subplots(2, 4, figsize=(20, 9)); axs = axs.ravel()
    for ax, (col, lab, ref) in zip(axs, panels):
        for (cfg, d), g in summ.groupby(['config', 'dist']):
            g = g.sort_values('N_target')
            ax.plot(g.N_target, g[col], 'o-', label=f'{cfg}, {int(d)} kpc')
        ax.axhline(ref, color='k', lw=0.8, ls='--'); ax.set_xscale('log')
        ax.set_xlabel('target Gaia members'); ax.set_title(lab); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.suptitle('Synthetic dwarfs in a real blank Gaia field (PARSEC 12 Gyr, [M/H]=−2.2, Kroupa IMF)')
    try:
        fig.tight_layout()
    except Exception:
        pass
    out = os.path.join(a.base, 'grid_summary.png'); fig.savefig(out, dpi=110)
    print('figure:', out)


if __name__ == '__main__':
    main()
