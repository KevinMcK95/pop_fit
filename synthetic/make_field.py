"""
Synthetic dwarf galaxy injected into a real blank Gaia field.

The MW and QSO foreground is real Gaia DR3 data from a field with no known
satellite, so its joint CMD / PM / parallax distribution, error correlations,
BP/RP availability and QSO content are exactly Gaia's.  Members are drawn from
a PARSEC isochrone with the isochrone's (Kroupa) IMF, placed at a distance, and
given the measurement properties of real blank-field "donor" stars of similar
G magnitude:

  photometry  true isochrone G, BP, RP (+ extinction) + noise from the donor's
              errors; BP/RP missing if the donor lacks them
  astrometry  true PM = bulk PM + intrinsic dispersion, parallax = 1/d, plus a
              draw from the donor's full 3x3 covariance
  quality     RUWE, astrometric_excess_noise_sig, ipd_frac_multi_peak, the DSC
              galaxy probability and the corrected BP/RP excess C* copied from the
              donor, so the pipeline's cuts act on members as on real stars
  selection   an empirical G completeness curve measured from the blank field
  structure   elliptical exponential (Sérsic n = 1) profile, truncated to the cone

Outputs (in out_dir):
  catalog.csv.gz  blank field + members, Gaia-cache column layout (--gaia-csv)
  priors.json     LVD-style field parameters (--priors-json)
  truth.csv       source_id, is_member and the true member properties
  meta.json       all generation parameters
"""

import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

# Gaia EDR3 extinction coefficients A_X / E(B-V) for old, metal-poor RGB colours
# (Casagrande et al. 2021 give colour-dependent values; constants suffice here).
EXT_COEFF = {'G': 2.74, 'BP': 3.37, 'RP': 2.04}
PM_TO_VEL = 4.74


def load_isochrone(path):
    iso = pd.read_csv(path)
    iso = iso[np.isfinite(iso['Gmag'])].sort_values('Mini').reset_index(drop=True)
    return iso


def completeness_curve(g_blank, g_fit=(16.5, 19.5), g_edges=np.arange(15, 21.6, 0.1)):
    """Observed / extrapolated power-law counts: an empirical G completeness curve."""
    h, e = np.histogram(g_blank, g_edges)
    c = 0.5 * (e[1:] + e[:-1])
    m = (c > g_fit[0]) & (c < g_fit[1]) & (h > 0)
    p = np.polyfit(c[m], np.log10(h[m]), 1)
    comp = np.clip(h / 10**np.polyval(p, c), 0, 1)
    comp[c < g_fit[1]] = 1.0
    return lambda g: np.interp(g, c, comp, left=1.0, right=0.0)


def sample_members(iso, dist_kpc, n_target, comp, ebv=0.0, gmax=21.3, rng=None):
    """
    Draw member photometry so that the *expected* number of detected (completeness-
    weighted, G < gmax) members is n_target.  Returns true G, BP, RP, Mini, label and
    the implied initial stellar mass.
    """
    dm = 5 * np.log10(dist_kpc * 100.0)
    G = iso['Gmag'].to_numpy() + dm + EXT_COEFF['G'] * ebv
    BP = iso['G_BPmag'].to_numpy() + dm + EXT_COEFF['BP'] * ebv
    RP = iso['G_RPmag'].to_numpy() + dm + EXT_COEFF['RP'] * ebv
    cum = iso['int_IMF'].to_numpy()                  # stars per Msun formed, cumulative in Mini
    bright = G < gmax
    i0 = np.argmax(bright)                           # first isochrone point brighter than gmax
    u_lo, u_hi = cum[i0 - 1] if i0 > 0 else cum[0], cum[-1]
    # expected detections per Msun: integrate completeness over the bright part
    uu = np.linspace(u_lo, u_hi, 20000)
    g_u = np.interp(uu, cum, G)
    n_per_msun = np.trapezoid(comp(g_u), uu)
    m_init = n_target / max(n_per_msun, 1e-12)
    n_draw = rng.poisson(m_init * (u_hi - u_lo))
    u = rng.uniform(u_lo, u_hi, n_draw)
    out = pd.DataFrame({
        'G_true': np.interp(u, cum, G), 'BP_true': np.interp(u, cum, BP),
        'RP_true': np.interp(u, cum, RP), 'Mini': np.interp(u, cum, iso['Mini'].to_numpy()),
        'label': np.round(np.interp(u, cum, iso['label'].to_numpy())).astype(int)})
    keep = rng.random(len(out)) < comp(out['G_true'].to_numpy())
    return out[keep].reset_index(drop=True), m_init


def exp_profile_positions(n, rh_deg, ell, pa_deg, cone_r_deg, rng):
    """Elliptical exponential profile (r_e = 1.678 h), truncated to the cone."""
    h = rh_deg / 1.678
    q = 1.0 - ell
    th = np.radians(pa_deg + 90.0)
    xs, ys = [], []
    while len(xs) < n:
        r = rng.gamma(2.0, h, 4 * n)
        phi = rng.uniform(0, 2 * np.pi, 4 * n)
        X, Y = r * np.cos(phi), q * r * np.sin(phi)            # major, minor axis
        x = -X * np.cos(th) + Y * np.sin(th)                    # inverse of utils rotation
        y = X * np.sin(th) + Y * np.cos(th)
        ok = x**2 + y**2 <= cone_r_deg**2
        xs.extend(x[ok]); ys.extend(y[ok])
    return np.array(xs[:n]), np.array(ys[:n])


def corrected_excess_poly(x):
    """f(BP-RP) such that C* = excess - f (Riello et al. 2021, eq. 6)."""
    x = np.asarray(x, float)
    return np.where(x < 0.5, 1.154360 + 0.033772 * x + 0.032277 * x**2,
                    np.where(x < 4.0, 1.162004 + 0.011464 * x + 0.049255 * x**2 - 0.005879 * x**3,
                             1.057572 + 0.140537 * x))


def make_field(blank_csv, iso_csv, out_dir, n_target, dist_kpc, rh_arcmin=6.0, ell=0.3,
               pa_deg=40.0, pm=(-0.4, -1.1), sigma_v=4.0, ebv=None, prior_pm_err=0.05,
               prior_rh_frac_err=0.1, center=None, cone_r=None, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    blank = pd.read_csv(blank_csv)
    ra0, dec0 = center if center is not None else (float(blank.ra.median()), float(blank.dec.median()))
    cos0 = np.cos(np.radians(dec0))
    if cone_r is None:
        cone_r = float(np.nanmax(np.hypot(((blank.ra - ra0 + 180) % 360 - 180) * cos0, blank.dec - dec0)))
    iso = load_isochrone(iso_csv)
    if ebv is None:
        # IRSA S&F11 at the field centre — the same reddening the template analysis uses
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from templates import irsa_ebv
        ebv = irsa_ebv(ra0, dec0, os.path.join(out_dir, '..', '..', 'ebv_cache.json'))
    comp = completeness_curve(blank['gmag'].to_numpy())
    mem, m_init = sample_members(iso, dist_kpc, n_target, comp, ebv=ebv, rng=rng)
    n = len(mem)

    # donors: nearest blank stars in G (random among the 15 nearest)
    order = np.argsort(blank['gmag'].to_numpy())
    g_sorted = blank['gmag'].to_numpy()[order]
    pos = np.clip(np.searchsorted(g_sorted, mem['G_true'].to_numpy()), 0, len(order) - 1)
    pick = np.clip(pos + rng.integers(-7, 8, n), 0, len(order) - 1)
    donor = blank.iloc[order[pick]].reset_index(drop=True)

    df = pd.DataFrame(index=range(n))
    # --- photometry ---
    df['gmag_error'] = donor['gmag_error'].to_numpy()
    df['bpmag_error'] = donor['bpmag_error'].to_numpy()
    df['rpmag_error'] = donor['rpmag_error'].to_numpy()
    has_c = np.isfinite(donor['bpmag']).to_numpy() & np.isfinite(donor['rpmag']).to_numpy()
    df['gmag'] = mem['G_true'] + rng.normal(0, 1, n) * np.nan_to_num(df['gmag_error'], nan=0.01)
    df['bpmag'] = np.where(has_c, mem['BP_true'] + rng.normal(0, 1, n) * np.nan_to_num(df['bpmag_error']), np.nan)
    df['rpmag'] = np.where(has_c, mem['RP_true'] + rng.normal(0, 1, n) * np.nan_to_num(df['rpmag_error']), np.nan)
    df.loc[~has_c, ['bpmag_error', 'rpmag_error']] = np.nan
    df['bp_rp'] = df['bpmag'] - df['rpmag']
    df['bp_rp_error'] = np.sqrt(df['bpmag_error']**2 + df['rpmag_error']**2)
    # quality: keep the donor's C* (so the C* cut acts identically)
    if 'phot_bp_rp_excess_factor' in donor.columns:
        cstar_donor = donor['phot_bp_rp_excess_factor'] - corrected_excess_poly(donor['bp_rp'])
        df['phot_bp_rp_excess_factor'] = cstar_donor.to_numpy() + corrected_excess_poly(df['bp_rp'])
    for c in ('ruwe', 'astrometric_excess_noise_sig', 'ipd_frac_multi_peak',
              'classprob_dsc_combmod_galaxy'):
        if c in donor.columns:
            df[c] = donor[c].to_numpy()
    # --- astrometry ---
    for c in ('pmra_error', 'pmdec_error', 'parallax_error', 'pmra_pmdec_corr',
              'parallax_pmra_corr', 'parallax_pmdec_corr'):
        df[c] = donor[c].to_numpy()
    sig_pm = sigma_v / (PM_TO_VEL * dist_kpc)
    true = np.column_stack([pm[0] + rng.normal(0, sig_pm, n), pm[1] + rng.normal(0, sig_pm, n),
                            np.full(n, 1.0 / dist_kpc)])
    e = df[['pmra_error', 'pmdec_error', 'parallax_error']].to_numpy()
    C = np.zeros((n, 3, 3))
    C[:, 0, 0], C[:, 1, 1], C[:, 2, 2] = e[:, 0]**2, e[:, 1]**2, e[:, 2]**2
    C[:, 0, 1] = C[:, 1, 0] = e[:, 0] * e[:, 1] * df['pmra_pmdec_corr']
    C[:, 0, 2] = C[:, 2, 0] = e[:, 0] * e[:, 2] * df['parallax_pmra_corr']
    C[:, 1, 2] = C[:, 2, 1] = e[:, 1] * e[:, 2] * df['parallax_pmdec_corr']
    L = np.linalg.cholesky(C + 1e-12 * np.eye(3))
    obs = true + np.einsum('nij,nj->ni', L, rng.standard_normal((n, 3)))
    df['pmra'], df['pmdec'], df['parallax'] = obs[:, 0], obs[:, 1], obs[:, 2]
    # --- positions ---
    dx, dy = exp_profile_positions(n, rh_arcmin / 60.0, ell, pa_deg, cone_r, rng)
    df['ra'] = ra0 + dx / cos0
    df['dec'] = dec0 + dy
    # Real Gaia PMs contain the secular-aberration drift (all sources), so add it to members.
    from utils import secular_aberration_pm
    drift = np.column_stack(secular_aberration_pm(df['ra'], df['dec']))
    df['pmra'] = df['pmra'] + drift[:, 0]
    df['pmdec'] = df['pmdec'] + drift[:, 1]
    drift_c = secular_aberration_pm(ra0, dec0)
    df['source_id'] = -(np.arange(n, dtype=np.int64) + 1)          # never collide with Gaia IDs

    cat = pd.concat([blank, df[[c for c in blank.columns if c in df.columns]]], ignore_index=True)
    cat.to_csv(os.path.join(out_dir, 'catalog.csv.gz'), index=False, compression='gzip')
    truth = pd.DataFrame({'source_id': cat['source_id'].to_numpy(np.int64),
                          'is_member': cat['source_id'].to_numpy() < 0})
    tm = mem.copy(); tm['source_id'] = df['source_id']
    tm['pmra_true'], tm['pmdec_true'] = true[:, 0], true[:, 1]
    truth = truth.merge(tm, on='source_id', how='left')
    truth.to_csv(os.path.join(out_dir, 'truth.csv'), index=False)
    # LVD-style priors: catalogue-quality structural parameters, PM known to prior_pm_err
    pm_prior = np.asarray(pm) + rng.normal(0, prior_pm_err, 2)
    priors = dict(ra=ra0, dec=dec0,
                  rhalf=rh_arcmin, rhalf_em=prior_rh_frac_err * rh_arcmin, rhalf_ep=prior_rh_frac_err * rh_arcmin,
                  ellipticity=ell, ellipticity_em=0.05, ellipticity_ep=0.05,
                  position_angle=pa_deg, position_angle_em=5.0, position_angle_ep=5.0,
                  distance=dist_kpc, distance_em=0.05 * dist_kpc, distance_ep=0.05 * dist_kpc,
                  pmra=float(pm_prior[0]), pmra_em=prior_pm_err, pmra_ep=prior_pm_err,
                  pmdec=float(pm_prior[1]), pmdec_em=prior_pm_err, pmdec_ep=prior_pm_err,
                  vlos_sigma=sigma_v, vlos_sigma_em=1.0, vlos_sigma_ep=1.0,
                  metallicity=float(iso['MH'].iloc[0]) if 'MH' in iso.columns else -2.2)
    json.dump(priors, open(os.path.join(out_dir, 'priors.json'), 'w'), indent=1)
    meta = dict(n_target=n_target, n_injected=int(n), dist_kpc=dist_kpc, rh_arcmin=rh_arcmin,
                ell=ell, pa_deg=pa_deg, pm=list(pm), sigma_v=sigma_v, sigma_pm=sig_pm, ebv=ebv,
                m_init_msun=float(m_init), seed=seed, iso=os.path.basename(iso_csv),
                blank=os.path.basename(blank_csv), cone_r=cone_r, center=[ra0, dec0],
                drift_center=[float(drift_c[0]), float(drift_c[1])],
                n_with_colour=int(has_c.sum()))
    json.dump(meta, open(os.path.join(out_dir, 'meta.json'), 'w'), indent=1)
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--blank', required=True); ap.add_argument('--iso', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--n-target', type=float, required=True)
    ap.add_argument('--dist', type=float, required=True); ap.add_argument('--rh', type=float, default=6.0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(make_field(a.blank, a.iso, a.out, a.n_target, a.dist, rh_arcmin=a.rh, seed=a.seed), indent=1))
