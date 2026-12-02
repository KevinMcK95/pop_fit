"""NGC 300: member proper motions as velocities vs the HI rotation field (layout of fig12b_ngc300_gradient_kms_vs_rotation.png,
the DR3 figure), for --release dr4 (members = P_dwarf >= pmin from the DR4 pass-0 fit) or dr3 (the DR3 astrometry of the
same stars through dr3_neighbourhood, as a check of this script against the DR3 figure).

Velocities: v = 4.74047 d mu, d from the rotation-model table (2.09 Mpc), weighted mean removed.
Maps: Gaussian-kernel inverse-variance weighted means (sigma --smooth arcmin), faded where the local weight is low.
Arrows: weighted mean vector in a coarse grid of cells with >= --min-cell stars.
Right panels: v_alpha* vs x and v_delta vs y in equal-count bins; weighted least-squares line through the individual
stars (4-sigma clipping about the line; slope errors scaled by sqrt(chi2_nu) when > 1); HI rotation prediction at the
member positions for both senses (popfit/rotation.py, Westmeier+2011 tilted rings).  shear+ = (dv_a/dx - dv_d/dy) / 2.
"""
import argparse, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq

W = os.path.expanduser('~/home/pop_fit_work')
os.environ.setdefault('POPFIT_DATA', f'{W}/popfit_data_dr3')
sys.path.insert(0, f'{W}/popfit'); sys.path.insert(0, f'{W}/local_dr4')
import rotation as ROT  # noqa: E402
import gaia_dr4_local as G  # noqa: E402


def wline(t, v, e, clip=4.0):
    ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
    for _ in range(8):
        A = np.stack([np.ones(ok.sum()), t[ok]], 1) / e[ok, None]
        cov = np.linalg.inv(A.T @ A); p = cov @ A.T @ (v[ok] / e[ok])
        r = (v - p[0] - p[1] * t) / e
        new = np.isfinite(r) & (np.abs(r) < clip)
        if new.sum() == ok.sum():
            break
        ok = new
    c2 = float(np.sum(r[ok] ** 2) / (ok.sum() - 2))
    return p, np.sqrt(np.diag(cov)) * max(1.0, np.sqrt(c2)), int(ok.sum()), c2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--release', choices=['dr3', 'dr4'], default='dr4')
    ap.add_argument('--membership', default=f'{W}/runs/dr4_ngc_0300_s42/gal_fitting_results/ngc_0300/membership.csv')
    ap.add_argument('--pmin', type=float, default=0.95); ap.add_argument('--smooth', type=float, default=3.0)
    ap.add_argument('--min-cell', type=int, default=30); ap.add_argument('--nbin', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    gp = ROT.galaxy('NGC_300'); d_kpc = gp['d_kpc']; ra0, dec0 = gp['ra_cen'], gp['dec_cen']
    KV = 4.74047 * d_kpc                       # km/s per mas/yr
    KPC_PER_ARCMIN = d_kpc * np.deg2rad(1 / 60)
    m = pd.read_csv(a.membership); m = m[m.P_dwarf >= a.pmin]
    c4 = pd.read_parquet(f'{W}/cones_dr4/ngc_0300.parquet', columns=['source_id', 'ra', 'dec', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error'])
    s = m[['source_id']].merge(c4, on='source_id')
    n_dr4 = len(s)
    if a.release == 'dr3':
        ids = s.source_id.to_numpy(np.int64)
        regs = sorted(set(G.region_of_ids(ids, G.regions('dr3_neighbourhood'))))
        n3 = pd.concat([pq.read_table(f, columns=['source_id', 'dr3_source_id', 'probable_match']).to_pandas()
                        for f in G.files_in_regions('dr3_neighbourhood', regs)])
        n3 = n3[n3.source_id.isin(ids) & n3.probable_match]
        n3 = n3[~n3.source_id.duplicated(keep=False) & ~n3.dr3_source_id.duplicated(keep=False)]
        c3 = pd.read_parquet(f'{W}/cones_dr3/ngc_0300.parquet', columns=['source_id', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'astrometric_params_solved'])
        c3 = c3[c3.astrometric_params_solved.isin([31, 95])].rename(columns={'source_id': 'dr3_source_id'})
        s = s[['source_id', 'ra', 'dec']].merge(n3[['source_id', 'dr3_source_id']], on='source_id').merge(c3, on='dr3_source_id')
    cd = np.cos(np.deg2rad(dec0))
    x = (s.ra.to_numpy() - ra0) * cd * 60; y = (s.dec.to_numpy() - dec0) * 60          # arcmin, x east
    va, vd = s.pmra.to_numpy(float) * KV, s.pmdec.to_numpy(float) * KV
    ea, ed = s.pmra_error.to_numpy(float) * KV, s.pmdec_error.to_numpy(float) * KV
    wa, wd = 1 / ea ** 2, 1 / ed ** 2
    va0, vd0 = np.sum(wa * va) / wa.sum(), np.sum(wd * vd) / wd.sum()
    va -= va0; vd -= vd0
    rot, _ = ROT.rotation_pm(s.ra.to_numpy(), s.dec.to_numpy(), gp)
    ra_, rd_ = rot[:, 0] * KV, rot[:, 1] * KV
    vmax = float(np.max(gp['tilted_ring'][:, 1]))

    (pa_, sa_, na_, c2a) = wline(x, va, ea); (pd_, sd_, nd_, c2d) = wline(y, vd, ed)
    ga, gd = pa_[1] / KPC_PER_ARCMIN, pd_[1] / KPC_PER_ARCMIN; ega, egd = sa_[1] / KPC_PER_ARCMIN, sd_[1] / KPC_PER_ARCMIN
    ra_g = np.polyfit(x, ra_, 1)[0] / KPC_PER_ARCMIN; rd_g = np.polyfit(y, rd_, 1)[0] / KPC_PER_ARCMIN
    shear, eshear = (ga - gd) / 2, np.hypot(ega, egd) / 2; rshear = (ra_g - rd_g) / 2
    res = dict(release=a.release, n=len(s), n_dr4_members=n_dr4, d_kpc=d_kpc, mean_removed_kms=[va0, vd0],
               grad_va_x_kms_kpc=ga, err=ega, chi2_nu_a=c2a, grad_vd_y_kms_kpc=gd, err_d=egd, chi2_nu_d=c2d,
               shear_plus=shear, shear_err=eshear, rot_grad_va_x=ra_g, rot_grad_vd_y=rd_g, rot_shear=rshear,
               side_to_side_va_kms=ga * KPC_PER_ARCMIN * (np.percentile(x, 97.5) - np.percentile(x, 2.5)),
               side_to_side_vd_kms=gd * KPC_PER_ARCMIN * (np.percentile(y, 97.5) - np.percentile(y, 2.5)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    import json; json.dump(res, open(a.out.replace('.png', '.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.style.use('dark_background')
    cmap = LinearSegmentedColormap.from_list('brk', ['#a9d1ff', '#5aa0e0', '#1d3f5c', '#000000', '#5c1f0c', '#e2533a', '#ff9bbb'])
    L = 12.5; gx = np.linspace(-L, L, 140); GX, GY = np.meshgrid(gx, gx)

    def smooth(v, w):
        d2 = (GX[..., None] - x) ** 2 + (GY[..., None] - y) ** 2
        k = np.exp(-0.5 * d2 / a.smooth ** 2)
        sw = (k * w).sum(-1); dens = k.sum(-1)
        return (k * w * v).sum(-1) / sw, dens

    def arrows(ax, u, v, wu, wv, col='white'):
        ed_ = np.linspace(-10, 10, 6); cx = 0.5 * (ed_[1:] + ed_[:-1])
        for i in range(5):
            for j in range(5):
                mm = (x >= ed_[i]) & (x < ed_[i + 1]) & (y >= ed_[j]) & (y < ed_[j + 1])
                if mm.sum() >= a.min_cell:
                    uu = np.sum(wu[mm] * u[mm]) / wu[mm].sum(); vv = np.sum(wv[mm] * v[mm]) / wv[mm].sum()
                    ax.annotate('', xy=(cx[i] + uu / 150, cx[j] + vv / 150), xytext=(cx[i], cx[j]),
                                arrowprops=dict(arrowstyle='-|>', color=col, lw=1.6, mutation_scale=9))   # 150 km/s per arcmin
        ax.annotate('', xy=(-8.6, -9), xytext=(-6.6, -9), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.6, mutation_scale=9))

    fig = plt.figure(figsize=(16.4, 10))
    axm = [fig.add_axes([0.125, 0.555, 0.205, 0.29]), fig.add_axes([0.36, 0.555, 0.205, 0.29]),
           fig.add_axes([0.125, 0.095, 0.205, 0.29]), fig.add_axes([0.36, 0.095, 0.205, 0.29])]
    cax = fig.add_axes([0.594, 0.065, 0.011, 0.81])
    axr = [fig.add_axes([0.707, 0.525, 0.197, 0.35]), fig.add_axes([0.707, 0.065, 0.197, 0.35])]
    ones = np.ones(len(x))
    for ax, v, w, ttl in [(axm[0], va, wa, r'Gaia members: v$_{\alpha*}$'), (axm[1], vd, wd, r'Gaia members: v$_\delta$'),
                          (axm[2], ra_, ones, r'HI rotation model: v$_{\alpha*}$'), (axm[3], rd_, ones, r'HI rotation model: v$_\delta$')]:
        sm, dens = smooth(v, w)
        alpha = np.clip(dens / np.percentile(dens, 60), 0, 1)
        im = ax.imshow(sm, origin='lower', extent=(-L, L, -L, L), cmap=cmap, vmin=-600, vmax=600, alpha=alpha, interpolation='bilinear')
        ax.plot(x, y, '.', color='#cfcfcf', ms=1.2, alpha=0.45)
        if ax in axm[:2]:
            arrows(ax, va, vd, wa, wd)
        else:
            arrows(ax, ra_, rd_, ones, ones)
        ax.set_xlim(L, -L); ax.set_ylim(-10.2, 11.2); ax.set_title(ttl, fontsize=15)
        ax.set_xlabel('x (arcmin, east ←)', fontsize=13)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    for ax in (axm[0], axm[2]):
        ax.set_ylabel('y (arcmin, north ↑)', fontsize=13)
    for ax in (axm[1], axm[3]):
        ax.text(-8.2, -8.0, '300 km/s', ha='center', fontsize=11)
    axm[2].text(12, -9.6, f'Westmeier+2011 tilted rings\nv$_{{max}}$ {vmax:.0f} km/s, i {np.min(gp["tilted_ring"][:, 3]):.0f}–{np.max(gp["tilted_ring"][:, 3]):.0f}°',
                fontsize=10.5, bbox=dict(fc='#111', ec='none'))
    cb = fig.colorbar(im, cax=cax); cb.set_label('transverse velocity, mean removed (km/s, smoothed)', fontsize=13)
    cb.solids.set_alpha(1)

    for ax, t, v, e, w, rv, p, g, eg, rg, lab, tl in [(axr[0], x, va, ea, wa, ra_, pa_, ga, ega, ra_g, r'v$_{\alpha*}$ (km/s)', 'x (arcmin, east)'),
                                                      (axr[1], y, vd, ed, wd, rd_, pd_, gd, egd, rd_g, r'v$_\delta$ (km/s)', 'y (arcmin, north)')]:
        q = np.quantile(t, np.linspace(0, 1, a.nbin + 1)); q[-1] += 1e-9
        tb, vb, eb, rb = [], [], [], []
        for lo, hi in zip(q[:-1], q[1:]):
            mm = (t >= lo) & (t < hi)
            tb.append(np.sum(w[mm] * t[mm]) / w[mm].sum()); vb.append(np.sum(w[mm] * v[mm]) / w[mm].sum())
            c2 = np.sum(w[mm] * (v[mm] - vb[-1]) ** 2) / max(mm.sum() - 1, 1)
            eb.append(np.sqrt(max(c2, 1.0) / w[mm].sum())); rb.append(np.mean(rv[mm]))
        tb, vb, eb, rb = map(np.array, (tb, vb, eb, rb))
        ax.axhspan(-vmax, vmax, color='#2a2a2a', alpha=0.7, label=f'±v$_{{max}}$ ({vmax:.0f} km/s)')
        tt = np.array([tb.min() - 0.7, tb.max() + 0.7])
        ax.plot(tt, p[0] + p[1] * tt, color='#e2533a', lw=2.3, label='Gaia gradient fit')
        ax.plot(tb, rb, '-s', color='#7CFC7C', ms=5, lw=2, label='HI rotation, sense +1')
        ax.plot(tb, -rb, '--s', color='#7CFC7C', ms=5, lw=2, label='HI rotation, sense -1')
        ax.errorbar(tb, vb, eb, fmt='o', color='#d9d9d9', ms=7, lw=1.4, label='Gaia members (binned)')
        ax.axhline(0, color='#888', lw=0.8); ax.grid(alpha=0.15)
        lim = 950 if a.release == 'dr3' else max(950, 1.15 * np.max(np.abs(vb) + eb)); lim = max(lim, 1.15 * np.max(np.abs(vb) + eb))
        ax.set_ylim(-lim, lim); ax.set_ylabel(lab, fontsize=14); ax.set_xlabel(tl, fontsize=14)
        ax2 = ax.twinx(); ax2.set_ylim(-lim / KV * 1e3, lim / KV * 1e3); ax2.set_ylabel('µas/yr', fontsize=12)
        ax.text(0.97, 0.05 if ax is axr[0] else 0.95, f'gradient, km/s per kpc:\nGaia {g:+.0f} ± {eg:.0f}\nrotation {rg:+.1f} / {-rg:+.1f}',
                transform=ax.transAxes, ha='right', va='bottom' if ax is axr[0] else 'top', fontsize=11, bbox=dict(fc='#000', ec='none', alpha=0.6))
        if ax is axr[0]:
            ax.invert_xaxis()
    h, l = axr[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper right', bbox_to_anchor=(0.975, 0.955), ncol=2, fontsize=10.5, frameon=False)
    rel = a.release.upper()
    extra = '' if a.release == 'dr4' else ' (same stars as the DR4 members)'
    fig.text(0.005, 0.975, f'NGC 300 ({d_kpc / 1e3:.2f} Mpc): Gaia {rel} member proper motions as velocities vs the HI rotation field{extra}',
             fontsize=14.5, color='#cfcfcf', va='center')
    fig.text(0.995, 0.975, f'shear+: Gaia {shear:+.0f} ± {eshear:.0f} km/s/kpc ({abs(shear) / eshear:.1f}σ);  HI rotation {rshear:+.1f} or {-rshear:+.1f} km/s/kpc',
             fontsize=13, color='#cfcfcf', va='center', ha='right')
    fig.text(0.005, 0.012, f'{len(s):,} stars with P ≥ {a.pmin} in the DR4 pass-0 fit (seed 42); kernel σ = {a.smooth}′; arrows: cells with ≥ {a.min_cell} stars; '
             f'slope errors × sqrt(χ²ν) (χ²ν = {c2a:.2f}, {c2d:.2f})', fontsize=8.5, color='#9a9a9a')
    fig.savefig(a.out, dpi=200); plt.close(fig)


if __name__ == '__main__':
    main()
