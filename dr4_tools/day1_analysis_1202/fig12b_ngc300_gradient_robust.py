"""Robust companion to fig12b_ngc300_gradient.py (DR4 members): are the map structures driven by a few stars?

Top row: the weighted-mean maps after removing stars more than --clip sigma (default 2.5) from the weighted-mean
velocity in EITHER component (iterated).  Bottom row: unweighted local medians of ALL members (stars within --radius
arcmin; cells with < --min-n stars left blank) -- no weights, so no star can dominate.
Right: binned weighted means (all members, grey; clipped, white), unweighted bin medians (orange), the line fitted to
the clipped sample, and the HI rotation prediction.  Same velocity scale, colour map and bins as the main figure.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

W = os.path.expanduser('~/home/pop_fit_work')
os.environ.setdefault('POPFIT_DATA', f'{W}/popfit_data_dr3')
sys.path.insert(0, f'{W}/popfit'); sys.path.insert(0, f'{W}/dr4_day1_analysis')
import rotation as ROT  # noqa: E402
from fig12b_ngc300_gradient import wline  # noqa: E402


def wmedian(v, w):
    """Weighted median: the value where the cumulative weight reaches half.  No single star can move it far."""
    o = np.argsort(v); cw = np.cumsum(w[o])
    return v[o][np.searchsorted(cw, 0.5 * cw[-1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--membership', default=f'{W}/runs/dr4_ngc_0300_s42/gal_fitting_results/ngc_0300/membership.csv')
    ap.add_argument('--pmin', type=float, default=0.95); ap.add_argument('--clip', type=float, default=2.5)
    ap.add_argument('--smooth', type=float, default=3.0); ap.add_argument('--radius', type=float, default=3.0)
    ap.add_argument('--min-n', type=int, default=25); ap.add_argument('--min-cell', type=int, default=30)
    ap.add_argument('--nbin', type=int, default=8); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    gp = ROT.galaxy('NGC_300'); d_kpc = gp['d_kpc']; KV = 4.74047 * d_kpc; KPA = d_kpc * np.deg2rad(1 / 60)
    m = pd.read_csv(a.membership); m = m[m.P_dwarf >= a.pmin]
    c4 = pd.read_parquet(f'{W}/cones_dr4/ngc_0300.parquet', columns=['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error'])
    s = m[['source_id']].merge(c4, on='source_id')
    x = (s.ra.to_numpy() - gp['ra_cen']) * np.cos(np.deg2rad(gp['dec_cen'])) * 60; y = (s.dec.to_numpy() - gp['dec_cen']) * 60
    va, vd = s.pmra.to_numpy(float) * KV, s.pmdec.to_numpy(float) * KV
    ea, ed = s.pmra_error.to_numpy(float) * KV, s.pmdec_error.to_numpy(float) * KV
    wa, wd = 1 / ea ** 2, 1 / ed ** 2
    keep = np.ones(len(s), bool)
    for _ in range(10):                                   # iterate the clip about the weighted mean of the kept stars
        ma, md = np.sum(wa[keep] * va[keep]) / wa[keep].sum(), np.sum(wd[keep] * vd[keep]) / wd[keep].sum()
        new = (np.abs((va - ma) / ea) < a.clip) & (np.abs((vd - md) / ed) < a.clip)
        if (new == keep).all():
            break
        keep = new
    va = va - ma; vd = vd - md                             # mean of the clipped sample removed from everything
    rot, _ = ROT.rotation_pm(s.ra.to_numpy(), s.dec.to_numpy(), gp); ra_, rd_ = rot[:, 0] * KV, rot[:, 1] * KV
    vmax = float(np.max(gp['tilted_ring'][:, 1]))
    fits = {}
    for nm, t, v, e in [('a_all', x, va, ea), ('d_all', y, vd, ed), ('a_clip', x[keep], va[keep], ea[keep]), ('d_clip', y[keep], vd[keep], ed[keep])]:
        p, sp, n, c2 = wline(t, v, e, clip=99); fits[nm] = (p, sp[1] / KPA, n, c2)
    ga, ega, gd, egd = fits['a_clip'][0][1] / KPA, fits['a_clip'][1], fits['d_clip'][0][1] / KPA, fits['d_clip'][1]
    shear, eshear = (ga - gd) / 2, np.hypot(ega, egd) / 2
    res = dict(n_all=len(s), n_clipped_out=int((~keep).sum()), clip=a.clip, grad_va_x=ga, err_a=ega, chi2_nu_a=fits['a_clip'][3],
               grad_vd_y=gd, err_d=egd, chi2_nu_d=fits['d_clip'][3], shear_plus=shear, shear_err=eshear,
               all_members_grad_va_x=fits['a_all'][0][1] / KPA, all_members_grad_vd_y=fits['d_all'][0][1] / KPA)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rr = np.hypot(x, y)
    res['clipped_fraction_by_radius'] = {f'{lo}-{hi} arcmin': [int((~keep)[(rr >= lo) & (rr < hi)].sum()), int(((rr >= lo) & (rr < hi)).sum())] for lo, hi in [(0, 2), (2, 4), (4, 6), (6, 9), (9, 40)]}
    json.dump(res, open(a.out.replace('.png', '.json'), 'w'), indent=1); print(json.dumps(res, indent=1))

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.style.use('dark_background')
    cmap = LinearSegmentedColormap.from_list('brk', ['#a9d1ff', '#5aa0e0', '#1d3f5c', '#000000', '#5c1f0c', '#e2533a', '#ff9bbb'])
    L = 12.5; gx = np.linspace(-L, L, 120); GX, GY = np.meshgrid(gx, gx)

    def wmap(xx, yy, v, w):
        k = np.exp(-0.5 * ((GX[..., None] - xx) ** 2 + (GY[..., None] - yy) ** 2) / a.smooth ** 2)
        return (k * w * v).sum(-1) / (k * w).sum(-1), k.sum(-1)

    def medmap(v, w):
        out = np.full(GX.shape, np.nan); cnt = np.zeros(GX.shape)
        for i in range(GX.shape[0]):
            for j in range(GX.shape[1]):
                mm = (x - GX[i, j]) ** 2 + (y - GY[i, j]) ** 2 < a.radius ** 2
                cnt[i, j] = mm.sum()
                if cnt[i, j] >= a.min_n:
                    out[i, j] = wmedian(v[mm], w[mm])
        return out, cnt

    fig = plt.figure(figsize=(16.4, 10))
    axm = [fig.add_axes([0.125, 0.555, 0.205, 0.29]), fig.add_axes([0.36, 0.555, 0.205, 0.29]),
           fig.add_axes([0.125, 0.095, 0.205, 0.29]), fig.add_axes([0.36, 0.095, 0.205, 0.29])]
    cax = fig.add_axes([0.594, 0.065, 0.011, 0.81])
    axr = [fig.add_axes([0.707, 0.525, 0.197, 0.35]), fig.add_axes([0.707, 0.065, 0.197, 0.35])]
    for ax, v, w, ttl in [(axm[0], va, wa, r'v$_{\alpha*}$: weighted mean, clipped'), (axm[1], vd, wd, r'v$_\delta$: weighted mean, clipped')]:
        sm, dens = wmap(x[keep], y[keep], v[keep], w[keep])
        im = ax.imshow(sm, origin='lower', extent=(-L, L, -L, L), cmap=cmap, vmin=-600, vmax=600,
                       alpha=np.clip(dens / np.percentile(dens, 60), 0, 1), interpolation='bilinear')
        ax.plot(x[keep], y[keep], '.', color='#cfcfcf', ms=1.2, alpha=0.45)
        ax.plot(x[~keep], y[~keep], 'x', color='#ffd166', ms=4, mew=0.9, alpha=0.9)
        ax.set_title(ttl, fontsize=14)
    for ax, v, ttl in [(axm[2], va, r'v$_{\alpha*}$: weighted local median, all members'), (axm[3], vd, r'v$_\delta$: weighted local median, all members')]:
        mm_, cnt = medmap(v, wa if v is va else wd)
        ax.imshow(np.ma.masked_invalid(mm_), origin='lower', extent=(-L, L, -L, L), cmap=cmap, vmin=-600, vmax=600, interpolation='bilinear')
        ax.plot(x, y, '.', color='#cfcfcf', ms=1.2, alpha=0.45); ax.set_title(ttl, fontsize=12.5)
    ed_ = np.linspace(-10, 10, 6); cx = 0.5 * (ed_[1:] + ed_[:-1])
    for ax, mode in [(axm[0], 'w'), (axm[1], 'w'), (axm[2], 'm'), (axm[3], 'm')]:
        for i in range(5):
            for j in range(5):
                mm = (x >= ed_[i]) & (x < ed_[i + 1]) & (y >= ed_[j]) & (y < ed_[j + 1])
                if mode == 'w':
                    mm &= keep
                if mm.sum() >= a.min_cell:
                    uu, vv = (np.sum(wa[mm] * va[mm]) / wa[mm].sum(), np.sum(wd[mm] * vd[mm]) / wd[mm].sum()) if mode == 'w' else (wmedian(va[mm], wa[mm]), wmedian(vd[mm], wd[mm]))
                    ax.annotate('', xy=(cx[i] + uu / 150, cx[j] + vv / 150), xytext=(cx[i], cx[j]), arrowprops=dict(arrowstyle='-|>', color='white', lw=1.6, mutation_scale=9))
        ax.annotate('', xy=(-8.6, -9), xytext=(-6.6, -9), arrowprops=dict(arrowstyle='-|>', color='white', lw=1.6, mutation_scale=9))
        ax.set_xlim(L, -L); ax.set_ylim(-10.2, 11.2); ax.set_xlabel('x (arcmin, east ←)', fontsize=13)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    for ax in (axm[0], axm[2]):
        ax.set_ylabel('y (arcmin, north ↑)', fontsize=13)
    for ax in (axm[1], axm[3]):
        ax.text(-8.2, -8.0, '300 km/s', ha='center', fontsize=11)
    axm[0].text(12, -9.7, f'× = {int((~keep).sum())} stars beyond {a.clip}σ (removed)', fontsize=10, color='#ffd166', bbox=dict(fc='#111', ec='none'))
    axm[2].text(12, -9.7, f'weighted median of stars within {a.radius:.0f}′ (≥ {a.min_n})', fontsize=10, bbox=dict(fc='#111', ec='none'))
    cb = fig.colorbar(im, cax=cax); cb.set_label('transverse velocity, mean removed (km/s, smoothed)', fontsize=13); cb.solids.set_alpha(1)

    for ax, t, v, e, w, rv, key, g, eg, lab, tl in [(axr[0], x, va, ea, wa, ra_, 'a', ga, ega, r'v$_{\alpha*}$ (km/s)', 'x (arcmin, east)'),
                                                    (axr[1], y, vd, ed, wd, rd_, 'd', gd, egd, r'v$_\delta$ (km/s)', 'y (arcmin, north)')]:
        q = np.quantile(t, np.linspace(0, 1, a.nbin + 1)); q[-1] += 1e-9
        R = {k: [] for k in ('t', 'wall', 'eall', 'wcl', 'ecl', 'med', 'emed', 'rot')}
        for lo, hi in zip(q[:-1], q[1:]):
            mm = (t >= lo) & (t < hi); mc = mm & keep
            R['t'].append(np.mean(t[mm])); R['rot'].append(np.mean(rv[mm]))
            for kk, ek, sel in [('wall', 'eall', mm), ('wcl', 'ecl', mc)]:
                mu = np.sum(w[sel] * v[sel]) / w[sel].sum(); c2 = np.sum(w[sel] * (v[sel] - mu) ** 2) / max(sel.sum() - 1, 1)
                R[kk].append(mu); R[ek].append(np.sqrt(max(c2, 1.0) / w[sel].sum()))
            R['med'].append(wmedian(v[mm], w[mm])); idx = np.flatnonzero(mm); rng = np.random.default_rng(11)
            bs = [wmedian(v[b], w[b]) for b in (rng.choice(idx, len(idx)) for _ in range(300))]
            R['emed'].append(np.std(bs))
        R = {k: np.array(vv) for k, vv in R.items()}
        ax.axhspan(-vmax, vmax, color='#2a2a2a', alpha=0.7, label=f'±v$_{{max}}$ ({vmax:.0f} km/s)')
        p = fits[key + '_clip'][0]; tt = np.array([R['t'].min() - 0.7, R['t'].max() + 0.7])
        ax.plot(tt, p[0] + p[1] * tt, color='#e2533a', lw=2.3, label=f'gradient fit, {a.clip}σ-clipped')
        ax.plot(R['t'], R['rot'], '-s', color='#7CFC7C', ms=4, lw=1.8, label='HI rotation, sense +1')
        ax.plot(R['t'], -R['rot'], '--s', color='#7CFC7C', ms=4, lw=1.8, label='HI rotation, sense -1')
        ax.errorbar(R['t'] - 0.12, R['wall'], R['eall'], fmt='o', color='#777', ms=5, lw=1.0, label='weighted mean, all members')
        ax.errorbar(R['t'], R['wcl'], R['ecl'], fmt='o', color='#f2f2f2', ms=7, lw=1.4, label=f'weighted mean, {a.clip}σ-clipped')
        ax.errorbar(R['t'] + 0.12, R['med'], R['emed'], fmt='D', color='#ffa64d', ms=5.5, lw=1.2, label='weighted median, all members (bootstrap errors)')
        ax.axhline(0, color='#888', lw=0.8); ax.grid(alpha=0.15); ax.set_ylim(-950, 950)
        ax.set_ylabel(lab, fontsize=14); ax.set_xlabel(tl, fontsize=14)
        ax2 = ax.twinx(); ax2.set_ylim(-950 / KV * 1e3, 950 / KV * 1e3); ax2.set_ylabel('µas/yr', fontsize=12)
        ax.text(0.97, 0.04 if ax is axr[0] else 0.96, f'gradient, km/s per kpc:\nclipped {g:+.0f} ± {eg:.0f}\nall members, no clip {fits[key + "_all"][0][1] / KPA:+.0f} ± {fits[key + "_all"][1]:.0f}',
                transform=ax.transAxes, ha='right', va='bottom' if ax is axr[0] else 'top', fontsize=10.5, bbox=dict(fc='#000', ec='none', alpha=0.6))
        if ax is axr[0]:
            ax.invert_xaxis()
    h, l = axr[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper right', bbox_to_anchor=(0.992, 0.992), ncol=2, fontsize=9, frameon=False)
    fig.text(0.005, 0.975, f'NGC 300 ({d_kpc / 1e3:.2f} Mpc): Gaia DR4 member velocities, robust versions (outlier check)', fontsize=14.5, color='#cfcfcf', va='center')
    fig.text(0.005, 0.945, f'shear+ ({a.clip}σ-clipped): {shear:+.0f} ± {eshear:.0f} km/s/kpc ({abs(shear) / eshear:.1f}σ)', fontsize=12.5, color='#cfcfcf', va='center')
    fig.text(0.005, 0.012, f'{len(s):,} stars with P ≥ {a.pmin} in the DR4 pass-0 fit (seed 42); {int((~keep).sum())} removed by the {a.clip}σ clip (either component); '
             f'kernel σ = {a.smooth}′; χ²ν of the clipped fits = {fits["a_clip"][3]:.2f}, {fits["d_clip"][3]:.2f} (slope errors × sqrt(χ²ν) when > 1)', fontsize=8.5, color='#9a9a9a')
    fig.savefig(a.out, dpi=200); plt.close(fig)


if __name__ == '__main__':
    main()
