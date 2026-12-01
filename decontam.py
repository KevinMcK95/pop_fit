"""
src_v9_dev (synthdiag_1125; user-approved candidate, NOT production): member decontamination of the MW training annulus with a
distant, member-free CONTROL cone (--bg-decontam control).

The annulus stays the MW training set (it has the right local MW); the control cone is used only to estimate how many of the
annulus stars are members of the target, without using the fit's own memberships:

  mirror_ctrl (main / user 11-26): the default control is the mirror cone (l, -b); its mu_b is sign-flipped (z-symmetry) before
               the comparison (galactic components; the chi2 against the target PM is rotation invariant);
  features x = (mu_l*, mu_b, parallax, G, BP-RP, Gaia-only flag) from the RAW catalogue rows of both cones (same columns, same
               quality cuts; PMs rotated per star into GALACTIC components so the MW kinematics of the two sky positions are comparable;
               v1 used equatorial PMs and failed: 148 estimated vs 77 true members with the control at mirrored b), standardised
               (robust scales); missing colour -> median + an indicator dimension;
  smooth MW ratio  r_s(x) = rho_ann,MW(x) / rho_ctrl(x)  from a logistic regression annulus-vs-control (linear in the PM offsets,
               quadratic in parallax, G, colour), trained on the SIDEBAND chi2_far < chi2 < chi2_side around the target's PM locus
               (PM chi2 against the catalogue (LVD) PM prior in the galactic frame, with the star's PM covariance + prior width +
               intrinsic width) -> the MW change between the two sky positions, interpolated into the locus;
  local ratio      R(x) = (n_ann / N_ann) / (n_ctrl / N_ctrl) from the k nearest neighbours in the joint feature space;
  weight           w_i = min(1, r_s(x_i) / R(x_i)) for annulus stars inside the PM locus (chi2 < chi2_far), 1 outside it
               (members cannot be far from the target PM);
  contamination    N_contam = sum_i (1 - w_i);  a false-positive check runs the same estimator on two random halves of the
               control (control-A as 'annulus', control-B as control): its sum (1 - w) is the noise floor.
Returns per-annulus-star weights and a diagnostics dict.  Gaia data only; no fallback (missing inputs = hard error upstream).
"""
import numpy as np


def _robust_scale(v):
    v = v[np.isfinite(v)]
    s = 1.4826 * np.median(np.abs(v - np.median(v)))
    return s if s > 0 else (np.std(v) if np.std(v) > 0 else 1.0)


def to_galactic(F):
    """Rotate (pmra, pmdec) and their covariance into (mu_l*, mu_b) per star (needs ra, dec); returns a new dict."""
    from astropy.coordinates import SkyCoord; import astropy.units as u
    ra, dec = np.asarray(F['ra'], float), np.asarray(F['dec'], float)
    c = SkyCoord(ra * u.deg, dec * u.deg); g = c.galactic
    # position angle of the galactic north pole direction at each star (rotation from (east, north) to (l, b) axes)
    ngp = SkyCoord(l=0 * u.deg, b=90 * u.deg, frame='galactic').icrs
    phi = c.position_angle(ngp).rad                       # angle of b-direction east of north
    cs, sn = np.cos(phi), np.sin(phi)
    pa, pd_ = np.asarray(F['pmra'], float), np.asarray(F['pmdec'], float)
    mb = cs * pd_ + sn * pa; ml = cs * pa - sn * pd_
    ea, ed = np.asarray(F['pmra_error'], float), np.asarray(F['pmdec_error'], float)
    rr = np.nan_to_num(np.asarray(F['pmra_pmdec_corr'], float))
    caa, cdd, cad = ea**2, ed**2, rr * ea * ed
    cll = cs**2 * caa - 2 * cs * sn * cad + sn**2 * cdd
    cbb = sn**2 * caa + 2 * cs * sn * cad + cs**2 * cdd
    clb = cs * sn * caa + (cs**2 - sn**2) * cad - cs * sn * cdd
    G = dict(F); G.update(pmra=ml, pmdec=mb, pmra_error=np.sqrt(cll), pmdec_error=np.sqrt(cbb), pmra_pmdec_corr=clb / np.sqrt(cll * cbb))
    return G


def _features(F, med, sc):
    """F dict of arrays: pmra, pmdec (galactic after to_galactic), plx, G, col, flag -> (N, 7) standardised features."""
    col = np.asarray(F['col'], float); nc = ~np.isfinite(col)
    X = np.column_stack([(F['pmra'] - med[0]) / sc[0], (F['pmdec'] - med[1]) / sc[1], (F['plx'] - med[2]) / sc[2],
                         (F['G'] - med[3]) / sc[3], (np.where(nc, med[4], col) - med[4]) / sc[4],
                         10.0 * nc.astype(float), 10.0 * (np.asarray(F['flag']) > 0).astype(float)])
    return X


PM_QUAD = True     # v4 (11-26): quadratic in the PM offsets too (the sideband ring surrounds the locus; v3 linear-in-PM failed the null test)


def _quad(X):
    """quadratic in all of (PM offsets, parallax, G, colour) incl. cross terms (PM_QUAD; else linear in PM), plus the colour / flag indicators."""
    Z = X[:, :5] if PM_QUAD else X[:, 2:5]
    lin = [] if PM_QUAD else [X[:, 0], X[:, 1]]
    cols = ([np.ones(len(X))] + lin + [Z[:, j] for j in range(Z.shape[1])] + [Z[:, i] * Z[:, j] for i in range(Z.shape[1]) for j in range(i, Z.shape[1])]
            + [X[:, 5] / 10, X[:, 6] / 10])
    return np.column_stack(cols)


def _logit_fit(Z, y, l2=1e-3, it=100):
    b = np.zeros(Z.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30))); W = p * (1 - p) + 1e-9
        H = Z.T @ (Z * W[:, None]) + l2 * np.eye(len(b)); st = np.linalg.solve(H, Z.T @ (y - p) - l2 * b); b += st
        if np.max(np.abs(st)) < 1e-8:
            break
    return b


def pm_chi2(pmra, pmdec, epmra, epmdec, rho, pm0, sd_prior, sd_int):
    """PM chi2 of each star against pm0 with its catalogue covariance + (prior width^2 + intrinsic^2) I."""
    a = np.asarray(epmra, float)**2 + sd_prior**2 + sd_int**2; d = np.asarray(epmdec, float)**2 + sd_prior**2 + sd_int**2
    c = np.nan_to_num(np.asarray(rho, float)) * np.asarray(epmra, float) * np.asarray(epmdec, float)
    x, y = np.asarray(pmra, float) - pm0[0], np.asarray(pmdec, float) - pm0[1]
    det = a * d - c * c
    return (d * x * x - 2 * c * x * y + a * y * y) / det


def estimate(ann, ctrl, pm0, k=40, chi2_far=25.0, chi2_side=400.0, sd_prior=0.1, sd_int=0.1, seed=0, selftest=True, centre=None,
             galactic=True, mirror_ctrl=False):
    """ann, ctrl: dicts of arrays ra, dec, pmra, pmdec, pmra_error, pmdec_error, pmra_pmdec_corr, plx, G, col, flag (equatorial PMs);
    pm0 = target PM (equatorial) at centre = (ra0, dec0).  Returns (w (N_ann,), diag dict)."""
    from scipy.spatial import cKDTree
    if galactic:
        if centre is None:
            raise ValueError('decontam.estimate: galactic frame needs the target centre')
        c0 = to_galactic(dict(ra=np.array([centre[0]]), dec=np.array([centre[1]]), pmra=np.array([pm0[0]]), pmdec=np.array([pm0[1]]),
                              pmra_error=np.ones(1), pmdec_error=np.ones(1), pmra_pmdec_corr=np.zeros(1)))
        pm0 = np.array([c0['pmra'][0], c0['pmdec'][0]])
        ann, ctrl = to_galactic(ann), to_galactic(ctrl)
        if mirror_ctrl:                 # control at the mirror position (l, -b): flip mu_b (z-symmetry) -> the target's frame
            ctrl = dict(ctrl, pmdec=-np.asarray(ctrl['pmdec'], float), pmra_pmdec_corr=-np.asarray(ctrl['pmra_pmdec_corr'], float))
    both = {kk: np.r_[np.asarray(ann[kk], float), np.asarray(ctrl[kk], float)] for kk in ('pmra', 'pmdec', 'plx', 'G', 'col')}
    med = [np.nanmedian(both[kk]) for kk in ('pmra', 'pmdec', 'plx', 'G', 'col')]
    sc = [_robust_scale(both[kk]) for kk in ('pmra', 'pmdec', 'plx', 'G', 'col')]
    Xa, Xc = _features(ann, med, sc), _features(ctrl, med, sc)
    ca = pm_chi2(ann['pmra'], ann['pmdec'], ann['pmra_error'], ann['pmdec_error'], ann['pmra_pmdec_corr'], pm0, sd_prior, sd_int)
    cc = pm_chi2(ctrl['pmra'], ctrl['pmdec'], ctrl['pmra_error'], ctrl['pmdec_error'], ctrl['pmra_pmdec_corr'], pm0, sd_prior, sd_int)
    Na, Nc = len(Xa), len(Xc)
    # smooth MW ratio from the sideband around the locus
    fa, fc = (ca > chi2_far) & (ca < chi2_side), (cc > chi2_far) & (cc < chi2_side)
    Z = np.r_[_quad(Xa[fa]), _quad(Xc[fc])]; y = np.r_[np.ones(fa.sum()), np.zeros(fc.sum())]
    b = _logit_fit(Z, y)
    prior_odds = fa.sum() / max(fc.sum(), 1)
    r_s = lambda X: np.exp(_quad(X) @ b) / prior_odds * (fa.sum() / Na) / (fc.sum() / Nc)  # MW density ratio, per-sample normalised
    # local kNN ratio at annulus stars inside the locus
    tree = cKDTree(np.r_[Xa, Xc])
    lab = np.r_[np.ones(Na, bool), np.zeros(Nc, bool)]
    w = np.ones(Na)
    inl = np.where(ca <= chi2_far)[0]
    if len(inl):
        _, nn = tree.query(Xa[inl], k=k + 1)
        nn = nn[:, 1:]                                           # drop self
        n_a = lab[nn].sum(1); n_c = k - n_a
        R = (n_a / Na) / ((n_c + 0.5) / Nc)
        q = r_s(Xa[inl]) / R
        w[inl] = np.minimum(1.0, q)
        N_unclipped = float(np.sum(1 - q))            # unbiased total (no min(1, .) noise rectification); can be negative
    diag = dict(N_contam_unclipped=N_unclipped if len(inl) else 0.0, mirror_ctrl=bool(mirror_ctrl), frame='galactic' if galactic else 'as given', pm0_frame=[float(v) for v in pm0], chi2_side=chi2_side, N_ann=Na, N_ctrl=Nc, n_in_locus=int(len(inl)), N_contam=float(np.sum(1 - w)), k=k, chi2_far=chi2_far,
                n_far_ann=int(fa.sum()), n_far_ctrl=int(fc.sum()), mw_ratio_median_in_locus=float(np.median(r_s(Xa[inl]))) if len(inl) else np.nan)
    if selftest and Nc >= 200:
        rng = np.random.default_rng(seed); h = rng.random(Nc) < 0.5
        sub = lambda d, m: {kk: np.asarray(v)[m] for kk, v in d.items()}
        w0, d0 = estimate(sub(ctrl, h), sub(ctrl, ~h), pm0, k=k, chi2_far=chi2_far, chi2_side=chi2_side, sd_prior=sd_prior,
                          sd_int=sd_int, selftest=False, galactic=False)          # ctrl already galactic, pm0 already galactic
        diag['selftest_N_contam'] = d0['N_contam']; diag['selftest_n_in_locus'] = d0['n_in_locus']; diag['selftest_N_unclipped'] = d0['N_contam_unclipped']
    return w, diag


# ---------------------------------------------------------------------------------------------------------------------------------
# Multiple symmetric control cones (user 11-26): for an axisymmetric, z-symmetric MW with V-dominated solar motion the reflex maps
#   b-mirror  (l, -b):  mu_l same, mu_b flipped        l-mirror (-l, b): mu_l same, mu_b flipped        lb-mirror (-l, -b): no change
# (U_sun breaks the l-mirror at ~4-5 % of the reflex, W_sun the b-mirror at ~3 %; bar / warp / extinction: the transfer function).
FLIP_MUB = {'b-mirror': True, 'l-mirror': True, 'lb-mirror': False, 'direct': False, 'outer': False}   # outer = the field's own outermost ring
# portable build: $POPFIT_DATA paths (config.popfit_data_path); HR24 clusters.parquet is NOT in the data bundle (only
# --bg-decontam control needs it; site_check() stops with a hard error when it is missing)
from config import popfit_data_path as _popfit_data_path
HR24_PATH = _popfit_data_path('hr24/clusters.parquet', must_exist=False)
BAUMGARDT_PATH = _popfit_data_path('baumgardt/combined_table.txt', must_exist=False)


def site_check(ra, dec, R, kind, k_rh=3.0):
    """Control-site rule: |b| >= 20; l-mirror types also need |l| >= 30 or |b| >= 30 (bar); margins (separation - k_rh x r_h / r50)
    > R + 0.5 deg from LVD systems, > R + 0.3 from compact HR24 clusters (r50 < 1 deg), > R + 1 from Baumgardt GCs; LMC > 30 deg,
    SMC > 20 deg (Bridge); Magellanic Stream: not (b < -25 and |B_MS| < 15, approximate pole (188.5, -7.5)); Sgr stream |B_Sgr| > 15
    (pole (273.8, -13.5)).  Returns (ok, reason string).  Missing catalogue = hard error."""
    import os, pandas as pd
    from astropy.coordinates import SkyCoord; import astropy.units as u
    from config import LVD_COMB_PATH
    for p in (LVD_COMB_PATH, HR24_PATH, BAUMGARDT_PATH):
        if not os.path.exists(p):
            raise SystemExit(f'decontam.site_check: catalogue missing {p}')
    c = SkyCoord(ra * u.deg, dec * u.deg); g = c.galactic
    l = ((g.l.deg + 180) % 360) - 180; b = g.b.deg
    why = []
    if abs(b) < 20:
        why.append(f'|b| {abs(b):.1f} < 20')
    if kind in ('l-mirror', 'lb-mirror') and abs(l) < 30 and abs(b) < 30:
        why.append(f'l-mirror near the bar (|l| {abs(l):.1f} < 30 and |b| < 30)')
    lvd = pd.read_csv(LVD_COMB_PATH); lvd = lvd[np.isfinite(lvd.ra) & np.isfinite(lvd.dec)]
    s = SkyCoord(lvd.ra.values * u.deg, lvd.dec.values * u.deg).separation(c).deg - k_rh * np.nan_to_num(lvd.rhalf.values, nan=1.0) / 60
    if s.min() <= R + 0.5:
        why.append(f'LVD {lvd.key.values[np.argmin(s)]} margin {s.min():.2f}')
    hr = pd.read_parquet(HR24_PATH); hr = hr[hr.ang_radius_50 < 1.0]
    s = SkyCoord(hr.ra.values * u.deg, hr.dec.values * u.deg).separation(c).deg - k_rh * hr.ang_radius_50.values
    if s.min() <= R + 0.3:
        why.append(f'HR24 {hr.name.values[np.argmin(s)]} margin {s.min():.2f}')
    with open(BAUMGARDT_PATH) as fh:
        names = fh.readline().lstrip('#').split()
    bg = pd.read_csv(BAUMGARDT_PATH, sep=r'\s+', comment='#', header=None, names=names)
    s = SkyCoord(bg.RA.values * u.deg, bg.DEC.values * u.deg).separation(c).deg
    if s.min() <= R + 1.0:
        why.append(f'GC {bg.Cluster.values[np.argmin(s)]} {s.min():.2f} deg')
    gal = lambda L_, B_: SkyCoord(L_ * u.deg, B_ * u.deg, frame='galactic')
    if g.separation(gal(280.47, -32.89)).deg < 30:
        why.append('LMC < 30 deg')
    if g.separation(gal(302.80, -44.30)).deg < 20:
        why.append('SMC < 20 deg')
    if b < -25 and abs(90 - g.separation(gal(188.5, -7.5)).deg) < 15:       # 11-26: 40 -> 15 deg (the Stream is gaseous; v1 excluded
        why.append('Magellanic Stream region')                              # most of the southern sky)
    if abs(90 - g.separation(gal(273.8, -13.5)).deg) < 15:
        why.append('Sgr stream |B_Sgr| < 15')
    return (len(why) == 0), ('; '.join(why) if why else 'ok')


def estimate_multi(ann, controls, pm0, centre, skip_site=False, **kw):
    """controls: list of dict(name, kind, ra, dec, R, F) (F = feature dict of the control rows, or None when the site check fails).
    Each cone that passes site_check is compared with the annulus (PMs transformed by its mirror type); cones whose N_contam
    disagrees with the median of the others by more than max(3 sqrt(median + 1), 0.3 median) are dropped (needs >= 3 cones);
    combined weight = per-star median (mean of two) over the kept cones; spread = sd of the kept cones' N_contam.
    Returns (w, diag)."""
    per, ws = [], []
    for c in controls:
        ok, why = (True, 'outer-ring control (no site rule)') if (skip_site or c['kind'] == 'outer') else site_check(c['ra'], c['dec'], c['R'], c['kind'])
        rec = dict(name=c['name'], kind=c['kind'], ra=c['ra'], dec=c['dec'], R=c['R'], site_ok=bool(ok), site=why)
        if ok:
            if c.get('F') is None:
                raise SystemExit(f"decontam: control {c['name']} passes the site check but has no data")
            w, d = estimate(ann, c['F'], pm0, centre=centre, mirror_ctrl=FLIP_MUB[c['kind']], **kw)
            rec.update(N_contam=d['N_contam'], N_contam_unclipped=d['N_contam_unclipped'], selftest_N_contam=d.get('selftest_N_contam'),
                       selftest_N_unclipped=d.get('selftest_N_unclipped'), n_in_locus=d['n_in_locus'], diag=d)
            ws.append(w)
        per.append(rec)
    used = [i for i, r in enumerate(per) if r['site_ok']]
    if not used:
        raise SystemExit('decontam: no control cone passes the site check: ' + ' | '.join(f"{r['name']}: {r['site']}" for r in per))
    keep = list(used); consistency = 'not tested (< 3 cones)'
    if len(used) >= 3:
        Ns = np.array([per[i]['N_contam'] for i in used])
        St = np.array([per[i].get('selftest_N_contam') or 0.0 for i in used])
        for j, i in enumerate(used):
            others = np.delete(Ns, j); m = np.median(others)
            tol = max(3 * np.sqrt(m + 1 + St[j]**2 + np.median(np.delete(St, j))**2), 0.3 * m)
            if abs(Ns[j] - m) > tol:
                per[i]['dropped'] = f'inconsistent: N {Ns[j]:.1f} vs median of the others {m:.1f} (tol {tol:.1f})'; keep.remove(i)
        consistency = 'ok' if len(keep) == len(used) else f'{len(used) - len(keep)} dropped'
        if not keep:                                 # never drop every cone: keep all and report the disagreement
            keep = list(used); consistency = 'ALL MUTUALLY INCONSISTENT - kept all, combined by median'
            for i in used:
                per[i]['dropped_overridden'] = per[i].pop('dropped', None)
    # AGGREGATE estimator (main 11-26): one contamination amplitude for the PM locus from the UNCLIPPED sums (no per-star
    # rectification), median over the kept cones; weights 1 - N_agg / n_locus uniformly inside the locus (clipped to [0, 1])
    N_agg = float(np.median([per[i]['N_contam_unclipped'] for i in keep]))
    W = np.array([ws[used.index(i)] for i in keep])
    w = np.median(W, axis=0) if len(keep) != 2 else W.mean(axis=0)
    Nk = np.array([per[i]['N_contam'] for i in keep])
    diag = dict(N_contam_aggregate=N_agg, N_contam_unclipped_per_cone=[float(per[i]['N_contam_unclipped']) for i in keep],
                selftest_N_unclipped=[per[i].get('selftest_N_unclipped') for i in keep],
                controls=[{k_: v for k_, v in r.items() if k_ != 'diag'} for r in per], n_kept=len(keep), consistency=consistency, N_contam=float(np.sum(1 - w)),
                N_contam_per_cone=[float(x) for x in Nk], N_contam_spread_sd=float(np.std(Nk, ddof=1)) if len(Nk) > 1 else np.nan,
                selftest_N_contam=[per[i].get('selftest_N_contam') for i in keep], n_in_locus=per[keep[0]]['n_in_locus'], chi2_far=kw.get('chi2_far', 25.0))
    return w, diag
