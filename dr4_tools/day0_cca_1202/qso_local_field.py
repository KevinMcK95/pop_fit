"""Small-scale quasar systematics around the pop-fit targets, DR3 vs DR4 (day-1).

For each target (default Sculptor, NGC 300, Leo I) and each release:
 1. Empirical angular covariance V(theta) of the quasar residuals (PM minus the SA dipole, parallax minus the
    release's zero point; minus the all-sky weighted mean of the quasar's G bin), pairs within --patch-radius
    (default 10 deg) of the target, weights 1/(sigma_i^2 sigma_j^2); jackknife errors (16 sectors x 2 rings).
    The same estimator all-sky for theta <= --allsky-max (default 2 deg) on a random --allsky-frac of the quasars.
 2. Kernel amplitudes: V(theta) = A/(1 + theta/0.3) + B exp(-theta/theta1) with the VB21 shapes (theta1 = 12 deg PM;
    parallax 30 deg x Gaussian 50 deg, x the VB21 factor max(G-17, 1) at the sample's median G) and A, B >= 0
    fitted by weighted least squares to the all-sky + patch bins.  VB21 (A, B) = (400, 300) uas^2/yr^2 for PM and
    (50, 70) uas^2 for parallax is the prior the pop fits use; these numbers show what each release says instead.
 3. GP field zoom: the quasar-conditioned GP mean and sd of the systematic field (gp_sys.py model: s ~ GP(0, k),
    y_q = s(x_q) + e_q, var(e_q) = (k_err sigma_q)^2) on a grid of half-width --zoom (default 3 deg) around the target,
    from quasars within --gp-radius (default 5 deg), for two kernels: 'vb21' (the pop-fit prior) and 'fit' (the
    release's own amplitudes from step 2).  Centre value s(centre) +- sd = the quasar-only constraint on the
    field at the target -- the number the bulk-PM systematic budget needs.
Describes the data; nothing feeds a fit.  New files only.

    python qso_local_field.py --dr3 CRF3.parquet --dr4 CRF4.parquet --out DIR [--sample common|own]
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location('qmaps', os.path.join(HERE, '..', 'qso_maps', 'qso_dr3_dr4_maps.py'))
qm = importlib.util.module_from_spec(_s); _s.loader.exec_module(qm)          # load()/prep(): identical samples
qb = qm.qb
sys.path.insert(0, os.environ.get('POPFIT_REPO', os.path.expanduser('~/home/pop_fit_work/popfit')))
import gp_sys  # noqa: E402   (VB21 kernels, angsep)

DEG = np.pi / 180
TARGETS = {'sculptor': (15.0183, -33.7186, 1.4893), 'ngc_0300': (13.7229167, -37.68444444, 0.6667),
           'leo_1': (152.1146, 12.3059, 0.5)}           # fit.py centres and auto radii (LVD)
THETA_EDGES = np.array([0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0])
Q = ['pmra', 'pmdec', 'parallax']
E = {'pmra': 'pmra_error', 'pmdec': 'pmdec_error', 'parallax': 'parallax_error'}


def unit(ra, dec):
    ra, dec = np.asarray(ra) * DEG, np.asarray(dec) * DEG
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def residuals(p):
    """Subtract the all-sky weighted mean per G bin (so V(theta) and the GP see the field, not the G offset)."""
    r = p.copy(); means = {}
    for g in qm.G_LABELS + ['none']:
        m = (p.gbin == g).to_numpy()
        for q in Q:
            w = 1 / p.loc[m, E[q]].to_numpy() ** 2; v = p.loc[m, q].to_numpy(); ok = np.isfinite(v * w)
            mu = np.sum(w[ok] * v[ok]) / np.sum(w[ok]) if ok.any() else 0.0
            r.loc[m, q] = v - mu; means[f'{g}|{q}'] = mu * 1e3
    return r, means


def pairs_within(u, tmax):
    """All pairs (i < j) closer than tmax deg: KD-tree on unit vectors (chord radius)."""
    from scipy.spatial import cKDTree
    pr = cKDTree(u).query_pairs(2 * np.sin(np.radians(tmax) / 2), output_type='ndarray')
    return pr[:, 0], pr[:, 1]


def cov_theta_full(u, v, s, lab, n_lab, tmax):
    """Weighted pair covariance per theta bin and component (weights 1/(sigma_i^2 sigma_j^2) per component),
    with delete-one-label jackknife errors.  v, s: (N, 3).  Returns [(V, se, npairs)] * 3 in mas^2."""
    nb = len(THETA_EDGES) - 1
    i, j = pairs_within(u, tmax)
    th = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', u[i], u[j]), -1, 1)))
    b = np.searchsorted(THETA_EDGES, th, side='right') - 1
    ok = (b >= 0) & (b < nb); i, j, b = i[ok], j[ok], b[ok]
    NP = np.bincount(b, minlength=nb)
    flat = (lab[i] * n_lab + lab[j]) * nb + b
    out = []
    for k in range(3):
        w = 1 / s[:, k] ** 2
        ww = w[i] * w[j]
        good = np.isfinite(ww) & np.isfinite(v[i, k] * v[j, k])
        SW = np.bincount(flat[good], ww[good], minlength=n_lab * n_lab * nb).reshape(n_lab, n_lab, nb)
        SV = np.bincount(flat[good], (ww * v[i, k] * v[j, k])[good], minlength=n_lab * n_lab * nb).reshape(n_lab, n_lab, nb)
        tw, tv = SW.sum((0, 1)), SV.sum((0, 1))
        with np.errstate(invalid='ignore', divide='ignore'):
            V = tv / tw
            jk = np.array([(tv - SV[q].sum(0) - SV[:, q].sum(0) + SV[q, q]) /
                           (tw - SW[q].sum(0) - SW[:, q].sum(0) + SW[q, q]) for q in range(n_lab)])
        se = np.sqrt((n_lab - 1) / n_lab * np.nansum((jk - np.nanmean(jk, 0)) ** 2, 0))
        out.append((V, se, NP))
    return out


def jk_labels(ra, dec, ra0, dec0, rmax, n_sect=16):
    d = gp_sys.angsep_deg(np.array([ra0]), np.array([dec0]), ra, dec)[0]
    pa = np.arctan2(np.sin((ra - ra0) * DEG) * np.cos(dec * DEG),
                    np.cos(dec0 * DEG) * np.sin(dec * DEG) - np.sin(dec0 * DEG) * np.cos(dec * DEG) * np.cos((ra - ra0) * DEG))
    sect = ((pa + np.pi) / (2 * np.pi) * n_sect).astype(int) % n_sect
    ring = (d > rmax / np.sqrt(2)).astype(int)
    return sect * 2 + ring, d


def kernel_shapes(q, gmed):
    t = lambda th: np.asarray(th, float)
    if q == 'parallax':
        f = max(gmed - 17, 1)
        return (lambda th: f / (1 + t(th) / 0.3), lambda th: f * np.exp(-t(th) / 30 - (t(th) / 50) ** 2))
    return (lambda th: 1 / (1 + t(th) / 0.3), lambda th: np.exp(-t(th) / 12))


def fit_amp(theta, V, se, q, gmed):
    """WLS for A, B >= 0 (in uas^2) on bins with finite se > 0 (theta bin centres)."""
    from scipy.optimize import nnls
    f1, f2 = kernel_shapes(q, gmed)
    ok = np.isfinite(V) & np.isfinite(se) & (se > 0)
    if ok.sum() < 3:
        raise SystemExit(f'fit_amp({q}): only {ok.sum()} usable theta bins -- refusing to fit')
    X = np.stack([f1(theta[ok]), f2(theta[ok])], 1) / se[ok, None]
    y = V[ok] / se[ok]
    (A, B), _ = nnls(X, y)
    J = np.linalg.pinv(X.T @ X)
    return float(A), float(B), float(np.sqrt(J[0, 0])), float(np.sqrt(J[1, 1]))


def gp_zoom(qra, qdec, qres, qerr, qG, ra0, dec0, half, kern, k_err, step=0.1):
    """GP mean / sd on a tangent-plane grid; kern[c] = (callable theta->mas^2 at unit amplitude, amp(G))."""
    from scipy.linalg import solve_triangular
    xs = np.arange(-half, half + 1e-9, step)
    X, Y = np.meshgrid(xs, xs)
    gra = ra0 + X / np.cos(dec0 * DEG); gdec = dec0 + Y
    gra, gdec = gra.ravel(), gdec.ravel()
    th_qq = gp_sys.angsep_deg(qra, qdec, qra, qdec)
    th_gq = gp_sys.angsep_deg(gra, gdec, qra, qdec)
    out = {}
    for c, q in enumerate(Q):
        k, amp = kern[c]
        aq = amp(qG); ag = amp(np.full(len(gra), 20.0))                       # field shown for G = 20 sources
        K = k(th_qq) * np.outer(aq, aq) + np.diag((k_err * qerr[:, c]) ** 2)
        L = np.linalg.cholesky(K + 1e-12 * np.eye(len(K)))
        Kg = k(th_gq) * np.outer(ag, aq)
        z = solve_triangular(L, qres[:, c], lower=True)
        al = solve_triangular(L, z, lower=True, trans='T')
        V = solve_triangular(L, Kg.T, lower=True)                                   # triangular solves, no LU
        mean = Kg @ al
        var = k(np.zeros(1))[0] * ag ** 2 - np.sum(V ** 2, 0)
        out[q] = (mean.reshape(X.shape) * 1e3, np.sqrt(np.maximum(var, 0)).reshape(X.shape) * 1e3)
    i0 = len(xs) // 2
    centre = {q: (float(out[q][0][i0, i0]), float(out[q][1][i0, i0])) for q in Q}
    return xs, out, centre


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dr3', required=True); ap.add_argument('--dr4', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--sample', choices=['common', 'own'], default='common')
    ap.add_argument('--targets', default='sculptor,ngc_0300,leo_1')
    ap.add_argument('--patch-radius', type=float, default=10.0)
    ap.add_argument('--gp-radius', type=float, default=5.0)
    ap.add_argument('--zoom', type=float, default=3.0)
    ap.add_argument('--allsky-max', type=float, default=2.0)
    ap.add_argument('--allsky-frac', type=float, default=0.25)
    ap.add_argument('--k-err', type=float, default=1.05, help='quasar error inflation (B3 baseline k ~ 1.05)')
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(os.path.join(a.out, 'figs'), exist_ok=True); os.makedirs(os.path.join(a.out, 'tables'), exist_ok=True)
    P, log = qm.load(argparse.Namespace(dr3=a.dr3, dr4=a.dr4, sample=a.sample))
    rels = [r for r in ('dr3', 'dr4') if r in P]
    R, means = {}, {}
    for r in rels:
        R[r], means[r] = residuals(P[r])
    rng = np.random.default_rng(7)
    sub = rng.random(len(R[rels[0]])) < a.allsky_frac                   # same subsample in both (common sample)
    rows_cov, rows_amp, rows_centre, figs = [], [], [], []
    thc = 0.5 * (THETA_EDGES[1:] + THETA_EDGES[:-1])
    for r in rels:
        d = R[r]
        s_ = sub if len(sub) == len(d) else rng.random(len(d)) < a.allsky_frac
        x = d[s_]
        u = unit(x.ra, x.dec)
        lab = (np.clip((x.l.to_numpy() // 30).astype(int), 0, 11) * 2 + (x.b.to_numpy() > 0)).astype(int)
        cs = cov_theta_full(u, x[Q].to_numpy(), x[[E[q] for q in Q]].to_numpy(), lab, 24, a.allsky_max)
        for k, q in enumerate(Q):
            for bi in range(len(thc)):
                rows_cov.append(dict(release=r, where='allsky', q=q, theta=thc[bi], V=cs[k][0][bi] * 1e6,
                                     se=cs[k][1][bi] * 1e6, npairs=int(cs[k][2][bi])))
        print(f'{r}: all-sky V(theta<={a.allsky_max}) on {len(x):,} quasars, {time.time() - t0:.0f}s', flush=True)
    for tg in a.targets.split(','):
        ra0, dec0, rt = TARGETS[tg]
        cen = {}
        for r in rels:
            d = R[r]
            lab, dist = jk_labels(d.ra.to_numpy(), d.dec.to_numpy(), ra0, dec0, a.patch_radius)
            m = dist <= a.patch_radius
            x = d[m]
            cs = cov_theta_full(unit(x.ra, x.dec), x[Q].to_numpy(), x[[E[q] for q in Q]].to_numpy(), lab[m], 32,
                                2 * a.patch_radius)
            gmed = float(np.nanmedian(x.G))
            for k, q in enumerate(Q):
                for bi in range(len(thc)):
                    rows_cov.append(dict(release=r, where=tg, q=q, theta=thc[bi], V=cs[k][0][bi] * 1e6,
                                         se=cs[k][1][bi] * 1e6, npairs=int(cs[k][2][bi])))
            # amplitudes: all-sky bins (theta <= allsky_max) + this patch's bins beyond
            C = pd.DataFrame(rows_cov)
            kern_fit = []
            for k, q in enumerate(Q):
                A_ = C[(C.release == r) & (C.q == q) & (((C['where'] == 'allsky') & (C.theta <= a.allsky_max)) |
                                                       ((C['where'] == tg) & (C.theta > a.allsky_max)))]
                A, B, sA, sB = fit_amp(A_.theta.to_numpy(), A_.V.to_numpy(), A_.se.to_numpy(), q, gmed)
                rows_amp.append(dict(release=r, target=tg, q=q, A=A, A_se=sA, B=B, B_se=sB, median_G=gmed,
                                     vb21_A=50 if q == 'parallax' else 400, vb21_B=70 if q == 'parallax' else 300,
                                     n_qso_patch=int(m.sum())))
                f1, f2 = kernel_shapes(q, 20.0 if q != 'parallax' else 17.0 + 1)   # unit amplitude shapes
                if q == 'parallax':
                    kern_fit.append(((lambda A, B: lambda th: (A / (1 + np.asarray(th) / 0.3) + B * np.exp(
                        -np.asarray(th) / 30 - (np.asarray(th) / 50) ** 2)) * 1e-6)(A, B),
                                     lambda g: np.sqrt(gp_sys.plx_mag_factor(g))))
                else:
                    kern_fit.append(((lambda A, B: lambda th: (A / (1 + np.asarray(th) / 0.3) + B * np.exp(
                        -np.asarray(th) / 12)) * 1e-6)(A, B), lambda g: np.ones_like(np.asarray(g, float))))
            kern_vb = [(gp_sys.k_pm, lambda g: np.ones_like(np.asarray(g, float))),
                       (gp_sys.k_pm, lambda g: np.ones_like(np.asarray(g, float))),
                       (gp_sys.k_plx_unit, lambda g: np.sqrt(gp_sys.plx_mag_factor(g)))]
            gm = dist <= a.gp_radius
            g_ = d[gm]
            for kn, kern in [('vb21', kern_vb), ('fit', kern_fit)]:
                xs, fld, centre = gp_zoom(g_.ra.to_numpy(), g_.dec.to_numpy(), g_[Q].to_numpy(),
                                          g_[[E[q] for q in Q]].to_numpy(), g_.G.to_numpy(), ra0, dec0, a.zoom,
                                          kern, a.k_err)
                cen[(r, kn)] = (xs, fld, g_)
                for q in Q:
                    rows_centre.append(dict(target=tg, release=r, kernel=kn, q=q, n_qso_gp=int(gm.sum()),
                                            s_centre=centre[q][0], sd_centre=centre[q][1],
                                            prior_sd=float(np.sqrt(kern[Q.index(q)][0](np.zeros(1))[0] *
                                                               kern[Q.index(q)][1](np.array([20.0]))[0] ** 2)) * 1e3))
            print(f'{tg} {r}: {int(m.sum()):,} quasars within {a.patch_radius} deg, {int(gm.sum()):,} in GP, '
                  f'{time.time() - t0:.0f}s', flush=True)
        figs.append(fig_zoom(tg, ra0, dec0, rt, cen, rels, a))
    C = pd.DataFrame(rows_cov); Am = pd.DataFrame(rows_amp); Ce = pd.DataFrame(rows_centre)
    C.to_csv(os.path.join(a.out, 'tables', 'cov_theta.csv'), index=False)
    Am.to_csv(os.path.join(a.out, 'tables', 'kernel_amplitudes.csv'), index=False)
    Ce.to_csv(os.path.join(a.out, 'tables', 'gp_centre.csv'), index=False)
    figs.append(fig_cov(C, Am, rels, a))
    json.dump(dict(log, args=vars(a), allsky_means_uas=means, seconds=time.time() - t0),
              open(os.path.join(a.out, 'run_meta.json'), 'w'), indent=1)
    for f in figs:
        print('  wrote', f)
    print(Am.to_string(index=False, float_format=lambda v: f'{v:.1f}'))
    print(Ce.to_string(index=False, float_format=lambda v: f'{v:.1f}'))


def fig_zoom(tg, ra0, dec0, rt, cen, rels, a):
    plt, div, seq = qb._mpl()
    cols = [(r, kn) for kn in ('vb21', 'fit') for r in rels]
    fig, ax = plt.subplots(6, len(cols), figsize=(3.3 * len(cols), 17), squeeze=False)
    for i, q in enumerate(Q):
        lim_m = max(np.nanpercentile(np.abs(cen[c][1][q][0]), 99) for c in cols) or 1
        lim_s = max(np.nanmax(cen[c][1][q][1]) for c in cols)
        for j, c in enumerate(cols):
            xs, fld, g_ = cen[c]
            ext = [xs[0], xs[-1], xs[0], xs[-1]]
            for row, (img, cm, lo, hi, what) in enumerate([(fld[q][0], div, -lim_m, lim_m, 'GP mean'),
                                                            (fld[q][1], seq, 0, lim_s, 'GP sd')]):
                aa = ax[2 * i + row, j]
                im = aa.imshow(img, origin='lower', extent=ext, cmap=cm, vmin=lo, vmax=hi)
                px = (g_.ra.to_numpy() - ra0) * np.cos(dec0 * DEG); py = g_.dec.to_numpy() - dec0
                inb = (np.abs(px) <= xs[-1]) & (np.abs(py) <= xs[-1])
                aa.plot(px[inb], py[inb], '.', ms=1.5, color='#1f1f1f', alpha=0.5)
                aa.add_patch(plt.Circle((0, 0), rt, fill=False, color='#1f1f1f', lw=1))
                aa.set_xlim(xs[-1], xs[0]); aa.grid(False)
                unit = 'µas' if q == 'parallax' else 'µas/yr'
                aa.set_title(f'{c[0].upper()} {c[1]}: {q} {what} [{unit}]', fontsize=8)
                fig.colorbar(im, ax=aa, fraction=0.046, pad=0.02)
    fig.suptitle(f'{tg}: quasar-conditioned GP systematic field (G = 20 amplitude), ±{a.zoom}° zoom;\n'
                 f'dots = quasars; circle = fit radius {rt:.2f}°. East left. Kernels: vb21 = pop-fit prior, fit = the release\'s own '
                 f'amplitudes', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(a.out, 'figs', f'gp_zoom_{tg}.png'); fig.savefig(p, dpi=110); plt.close(fig)
    return p


def fig_cov(C, Am, rels, a):
    plt, *_ = qb._mpl()
    wh = ['allsky'] + a.targets.split(',')
    colour = {'dr3': '#2370cd', 'dr4': '#ec4647'}
    fig, ax = plt.subplots(len(wh), 3, figsize=(13, 3.0 * len(wh)), squeeze=False)
    for i, w in enumerate(wh):
        for j, q in enumerate(Q):
            aa = ax[i, j]
            for r in rels:
                t = C[(C.release == r) & (C['where'] == w) & (C.q == q) & (C.npairs > 0)]
                aa.errorbar(t.theta, t.V, t.se, fmt='o', ms=3, color=colour[r], label=r.upper())
            th = np.logspace(-1.5, np.log10(20), 100)
            f1, f2 = kernel_shapes(q, 20.0)
            vbA, vbB = (50, 70) if q == 'parallax' else (400, 300)
            aa.plot(th, vbA * f1(th) + vbB * f2(th), '--', color='#5c5c5c', lw=1.2, label='VB21 (G=20)')
            aa.axhline(0, color='#9a9a9a', lw=0.6)
            aa.set_xscale('log'); aa.set_title(f'{w}: {q}', fontsize=9)
            aa.set_ylabel('V(θ) [µas²' + ('' if q == 'parallax' else '/yr²') + ']')
            if i == len(wh) - 1:
                aa.set_xlabel('θ [deg]')
            if i == 0 and j == 0:
                aa.legend(fontsize=8, frameon=False)
    fig.suptitle('Quasar angular covariance (residual products, weighted by 1/σ²σ²), jackknife errors', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(a.out, 'figs', 'cov_theta.png'); fig.savefig(p, dpi=110); plt.close(fig)
    return p


if __name__ == '__main__':
    main()
