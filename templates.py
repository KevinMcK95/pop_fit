"""
Empirical CMD templates for old, metal-poor populations (no theoretical isochrones).

A template is a list of real stars in absolute, dereddened Gaia magnitudes
(M_G, M_BP, M_RP) with per-star weights and [Fe/H].  For a target at distance
modulus μ and reddening E(B−V) it is shifted into apparent magnitudes and used
as the member CMD density of the joint likelihood (--cmd-member template), so
the member CMD needs no member selection in the target field at all — the
regime of ultra-faint dwarfs with a handful of Gaia members.

Sources
-------
  Globular clusters : Vasiliev & Baumgardt 2021 (Gaia EDR3) members of metal-poor,
                      low-reddening clusters; BP/RP and their errors from Gaia DR3.
                      Crowded regions are excluded with the catalogue's source-
                      density column (BP/RP blending), plus the C* excess cut.
  Distances / [Fe/H]: LVD globular-cluster table (gc_harris.csv).
  Reddening         : Schlafly & Finkbeiner 2011 E(B−V) from the IRSA dust service.
  Extinction        : A_X = k_X E(B−V) with k_G, k_BP, k_RP = 2.74, 3.37, 2.04
                      (Casagrande et al. 2021 values for RGB colours; constant).

Luminosity function
-------------------
Each cluster is weighted so it contributes equal total weight in the reference
range M_G ∈ [0, 3] (sub-giant branch to lower RGB).  Stars there, and brighter, all
have ≈0.8 M_sun, so the relative numbers of SGB / RGB / HB stars are not biased by
mass segregation or by excluding the crowded centres.  (Main-sequence stars below
the turn-off are, which matters only for targets closer than ~20 kpc.)
"""

import os, json, re, urllib.request
import numpy as np
import pandas as pd

EXT_K = {'G': 2.74, 'BP': 3.37, 'RP': 2.04}

# Metal-poor ([Fe/H] <= -1.9), low-reddening clusters with good Gaia coverage.
DEFAULT_GCS = {                    # LVD key : VB21 catalogue file stem
    'ngc_6341': 'NGC_6341_M_92', 'ngc_7078': 'NGC_7078_M_15', 'ngc_7099': 'NGC_7099_M_30',
    'ngc_4590': 'NGC_4590_M_68', 'ngc_5053': 'NGC_5053', 'ngc_5466': 'NGC_5466',
    'ngc_5024': 'NGC_5024_M_53', 'ngc_6397': 'NGC_6397', 'ngc_2298': 'NGC_2298',
    'ngc_6809': 'NGC_6809_M_55',
}


def irsa_ebv(ra, dec, cache_path=None):
    """Schlafly & Finkbeiner (2011) E(B−V) at (ra, dec) from the IRSA dust service."""
    cache = {}
    if cache_path and os.path.exists(cache_path):
        cache = json.load(open(cache_path))
    key = f'{ra:.4f},{dec:.4f}'
    if key not in cache:
        url = ('https://irsa.ipac.caltech.edu/cgi-bin/DUST/nph-dust?'
               f'locstr={ra:.5f}+{dec:.5f}+equ+j2000&regSize=5.0')
        txt = urllib.request.urlopen(url, timeout=60).read().decode()
        m = re.search(r'<refPixelValueSandF>\s*([0-9.eE+-]+)', txt)
        if not m:
            raise RuntimeError(f'IRSA dust query failed at {key}')
        cache[key] = float(m.group(1))
        if cache_path:
            json.dump(cache, open(cache_path, 'w'), indent=1)
    return cache[key]


def foreground_ebv(ra, dec, dm, cache_path=None, ring_deg=2.0, n_ring=8, max_excess=0.2):
    """Foreground E(B-V) of a target: the S&F11 value at its centre, except for distant galaxies (dm > 21) whose own dust is in the map:
    when the centre exceeds the median of *n_ring* points on a *ring_deg* ring by more than *max_excess*, the ring median is used (and logged)."""
    e0 = irsa_ebv(ra, dec, cache_path)
    if not dm > 21.0:
        return e0
    d0, rr = np.radians(dec), np.radians(ring_deg)
    vals = []
    for p in np.arange(n_ring) * 2 * np.pi / n_ring:
        d = np.arcsin(np.sin(d0) * np.cos(rr) + np.cos(d0) * np.sin(rr) * np.cos(p))
        a = np.radians(ra) + np.arctan2(np.sin(p) * np.sin(rr) * np.cos(d0), np.cos(rr) - np.sin(d0) * np.sin(d))
        vals.append(irsa_ebv(float(np.degrees(a) % 360), float(np.degrees(d)), cache_path))
    ring = float(np.median(vals))
    if e0 - ring > max_excess:
        print(f'  E(B-V): centre {e0:.3f} exceeds the {ring_deg:.0f} deg ring median {ring:.3f} by > {max_excess} (own dust in the map): ring median used')
        return ring
    return e0


def _fetch_bp_rp(source_ids, tap_server=None):
    """Gaia DR3 BP/RP magnitudes, flux errors and excess factor for a list of source_ids."""
    from data import _run_gaia_tap
    out = []
    ids = np.asarray(source_ids, dtype=np.int64)
    for s in range(0, len(ids), 3000):
        chunk = ','.join(str(int(i)) for i in ids[s:s + 3000])
        q = (f"SELECT source_id, phot_g_mean_mag, phot_g_mean_flux, phot_g_mean_flux_error, "
             f"phot_bp_mean_mag, phot_bp_mean_flux, phot_bp_mean_flux_error, "
             f"phot_rp_mean_mag, phot_rp_mean_flux, phot_rp_mean_flux_error, "
             f"phot_bp_rp_excess_factor FROM gaiadr3.gaia_source WHERE source_id IN ({chunk})")
        t = _run_gaia_tap(q, tap_server, what='template BP/RP query').to_pandas()
        t.columns = [c.lower() for c in t.columns]
        out.append(t)
    df = pd.concat(out, ignore_index=True)
    c = 2.5 / np.log(10)
    for b in ('g', 'bp', 'rp'):
        f, e = df[f'phot_{b}_mean_flux'], df[f'phot_{b}_mean_flux_error']
        df[f'{b}_err'] = np.where(f > 0, c * e / f, np.nan)
    return df


def build_gc_template(vb21_dir, lvd_gc_csv, out_csv, gcs=None, pmin=0.9, max_sigma=5.0,
                      cstar_nsig=3.0, ebv_cache=None, tap_server=None, ref_range=(0.0, 3.0)):
    """
    Build the globular-cluster template (see module docstring) and write out_csv with
    columns gc, feh, M_G, M_BP, M_RP, e_G, e_BP, e_RP, weight.
    """
    from data import corrected_bp_rp_excess
    gcs = gcs or DEFAULT_GCS
    lvd = pd.read_csv(lvd_gc_csv)
    rows = []
    for key, stem in gcs.items():
        r = lvd[lvd.key == key]
        if r.empty:
            print(f'  {key}: not in {lvd_gc_csv}, skipped'); continue
        r = r.iloc[0]
        dm = 5 * np.log10(float(r.distance) * 100.0)          # distance in kpc
        feh = float(r.metallicity)
        ebv = irsa_ebv(float(r.ra), float(r.dec), ebv_cache)
        cat = pd.read_csv(os.path.join(vb21_dir, 'catalogues', f'{stem}.txt'), sep=r'\s+',
                          comment='#', header=None,
                          names=['source_id', 'ra', 'dec', 'x', 'y', 'plx', 'pmra', 'pmdec', 'plxe',
                                 'pmrae', 'pmdece', 'pmcorr', 'g_mag', 'bp_rp', 'Sigma', 'qflag',
                                 'memberprob'])
        sel = (cat.memberprob > pmin) & ((cat.qflag.astype(int) & 2) > 0) & (cat.Sigma < max_sigma)
        m = cat[sel]
        if len(m) < 20:
            print(f'  {key}: only {len(m)} uncrowded members, skipped'); continue
        ph = _fetch_bp_rp(m.source_id.to_numpy(np.int64), tap_server)
        m = m.merge(ph, on='source_id', how='inner')
        m = m[np.isfinite(m.phot_bp_mean_mag) & np.isfinite(m.phot_rp_mean_mag)]
        g = m.phot_g_mean_mag.to_numpy()
        cst = corrected_bp_rp_excess(m.phot_bp_rp_excess_factor, m.phot_bp_mean_mag - m.phot_rp_mean_mag)
        sig_c = 0.0059898 + 8.817481e-12 * g**7.618399
        m = m[np.abs(cst) < cstar_nsig * sig_c]
        t = pd.DataFrame({
            'gc': key, 'feh': feh, 'dm': dm, 'ebv': ebv,
            'M_G': m.phot_g_mean_mag - dm - EXT_K['G'] * ebv,
            'M_BP': m.phot_bp_mean_mag - dm - EXT_K['BP'] * ebv,
            'M_RP': m.phot_rp_mean_mag - dm - EXT_K['RP'] * ebv,
            'e_G': m.g_err, 'e_BP': m.bp_err, 'e_RP': m.rp_err})
        in_ref = (t.M_G >= ref_range[0]) & (t.M_G <= ref_range[1])
        t['weight'] = 1.0 / max(in_ref.sum(), 1)
        print(f'  {key}: [Fe/H]={feh:+.2f}, d={r.distance:.1f} kpc, E(B-V)={ebv:.3f}; '
              f'{len(t)} members (M_G {t.M_G.min():.1f}..{t.M_G.max():.1f}), {in_ref.sum()} in ref range')
        rows.append(t)
    tpl = pd.concat(rows, ignore_index=True)
    tpl.to_csv(out_csv, index=False)
    print(f'  template: {len(tpl):,} stars from {tpl.gc.nunique()} clusters → {out_csv}')
    return tpl


def template_log_density(gmags, bpmags, rpmags, tpl, dm, sig_dm, ebv, feh, sig_feh=0.3,
                         completeness=None, gmax=21.0, min_bw_g=0.15, min_bw_c=0.05,
                         n_dm_nodes=5, max_train=6000, seed=0):
    """
    log C_dwarf for query stars from an empirical template shifted to the target.

    Template stars are weighted by their cluster weight, a Gaussian in [Fe/H] around the
    target's metallicity (sig_feh) and the target field's completeness at their apparent G;
    stars fainter than gmax are dropped, so the density is normalised over the observable
    window.  The distance-modulus uncertainty is marginalised with Gauss–Hermite nodes (a
    distance shift moves G, BP and RP together, which a per-band bandwidth cannot express).
    Returns (N,) log densities; -inf where the query has no valid G/BP/RP.
    """
    from photometry import _kde_logpdf_3d
    rng = np.random.default_rng(seed)
    x, wq = np.polynomial.hermite_e.hermegauss(n_dm_nodes)
    wq = wq / wq.sum()
    ok = np.isfinite(gmags[:, 0]) & np.isfinite(bpmags[:, 0]) & np.isfinite(rpmags[:, 0])
    out = np.full(len(gmags), -np.inf)
    q = np.where(ok)[0]
    e = lambda a: np.clip(np.nan_to_num(a[q, 1], nan=0.02), 1e-3, None)
    w_feh = np.exp(-0.5 * ((tpl.feh.to_numpy() - feh) / sig_feh)**2)
    acc = None
    for xi, wi in zip(x, wq):
        mu = dm + xi * sig_dm
        G = tpl.M_G.to_numpy() + mu + EXT_K['G'] * ebv
        BP = tpl.M_BP.to_numpy() + mu + EXT_K['BP'] * ebv
        RP = tpl.M_RP.to_numpy() + mu + EXT_K['RP'] * ebv
        w = tpl.weight.to_numpy() * w_feh * (G < gmax)
        if completeness is not None:
            w = w * completeness(G)
        idx = np.where(w > 0)[0]
        if len(idx) > max_train:                       # weighted subsample for speed
            idx = rng.choice(idx, max_train, replace=False, p=w[idx] / w[idx].sum())
            wt = np.ones(len(idx))
        else:
            wt = w[idx]
        te = lambda c: np.clip(np.nan_to_num(tpl[c].to_numpy()[idx], nan=0.02), 1e-3, None)
        ld = _kde_logpdf_3d(gmags[q, 0], bpmags[q, 0], rpmags[q, 0], e(gmags), e(bpmags), e(rpmags),
                            G[idx], BP[idx], RP[idx], te('e_G'), te('e_BP'), te('e_RP'),
                            min_bw_g=min_bw_g, min_bw_bp=min_bw_c, min_bw_rp=min_bw_c, train_w=wt)
        acc = np.log(wi) + ld if acc is None else np.logaddexp(acc, np.log(wi) + ld)
    out[q] = acc
    return out


def completeness_curve(g_field, g_fit=(16.5, 19.5), g_edges=np.arange(15, 21.6, 0.1)):
    """Empirical G completeness of a field: observed / extrapolated power-law counts."""
    g_field = np.asarray(g_field, float)
    g_field = g_field[np.isfinite(g_field)]
    h, e = np.histogram(g_field, g_edges)
    c = 0.5 * (e[1:] + e[:-1])
    m = (c > g_fit[0]) & (c < g_fit[1]) & (h > 0)
    p = np.polyfit(c[m], np.log10(h[m]), 1)
    comp = np.clip(h / 10**np.polyval(p, c), 0, 1)
    comp[c < g_fit[1]] = 1.0
    return lambda g: np.interp(g, c, comp, left=1.0, right=0.0)


def template_log_density_gonly(gmags, tpl, dm, sig_dm, ebv, feh, sig_feh=0.3,
                               completeness=None, gmax=21.0, min_bw_g=0.15, n_dm_nodes=5):
    """G-only (1-D) template density, for sources without BP/RP photometry."""
    from scipy.special import logsumexp
    x, wq = np.polynomial.hermite_e.hermegauss(n_dm_nodes)
    wq = wq / wq.sum()
    g = np.asarray(gmags[:, 0], float)
    ge = np.clip(np.nan_to_num(gmags[:, 1], nan=0.02), 1e-3, None)
    w_feh = np.exp(-0.5 * ((tpl.feh.to_numpy() - feh) / sig_feh)**2)
    te = np.clip(np.nan_to_num(tpl.e_G.to_numpy(), nan=0.02), 1e-3, None)
    acc = None
    ok = np.isfinite(g)
    for xi, wi in zip(x, wq):
        G = tpl.M_G.to_numpy() + dm + xi * sig_dm + EXT_K['G'] * ebv
        w = tpl.weight.to_numpy() * w_feh * (G < gmax)
        if completeness is not None:
            w = w * completeness(G)
        k = w > 0
        lw = np.log(w[k] / w[k].sum())
        ld = np.full(len(g), -np.inf)
        _okw = np.where(ok)[0]

        def _chunk(s, G=G, k=k, lw=lw, ld=ld):    # src_v8_dev: same 2000-query chunks, threaded (photometry.run_chunks)
            qi = _okw[s:s + 2000]
            bw = np.sqrt(ge[qi, None]**2 + te[None, k]**2 + min_bw_g**2)
            ld[qi] = logsumexp(lw[None, :] - 0.5 * ((g[qi, None] - G[None, k]) / bw)**2
                               - np.log(bw * np.sqrt(2 * np.pi)), axis=1)
        from photometry import run_chunks
        run_chunks(_chunk, range(0, ok.sum(), 2000), mem_per_chunk=5 * 8 * int(k.sum()) * 2000)   # src_v8_dev_mem: budgeted
        acc = np.log(wi) + ld if acc is None else np.logaddexp(acc, np.log(wi) + ld)
    return acc


def target_template_density(kin, priors, tpl_csv, sig_feh=0.3, gmax=21.0, ebv_cache=None,
                            feh_default=-2.2, verbose=True):
    """
    Template member CMD density (log C_dwarf) for every source in *kin*, using the
    target's LVD distance (and error), [Fe/H] and IRSA reddening at its centre.
    """
    tpl = pd.read_csv(tpl_csv)
    d = float(priors['mean_parallax'])
    dist = 1.0 / d                                          # kpc
    dm = 5 * np.log10(dist * 100.0)
    sig_dm = 5 / np.log(10) * float(priors['mean_parallax_err']) / d
    feh = priors.get('metallicity')
    feh = feh_default if feh is None or not np.isfinite(feh) else float(feh)
    ra, dec = map(float, priors['radec_center'])
    ebv = irsa_ebv(ra, dec, ebv_cache)
    comp = completeness_curve(kin['gmags'][:, 0])
    ld = template_log_density(kin['gmags'], kin['bpmags'], kin['rpmags'], tpl, dm, sig_dm, ebv,
                              feh, sig_feh=sig_feh, completeness=comp, gmax=gmax)
    no_c = ~np.isfinite(ld) & np.isfinite(kin['gmags'][:, 0])
    if no_c.any():
        ld[no_c] = template_log_density_gonly(kin['gmags'][no_c], tpl, dm, sig_dm, ebv, feh,
                                              sig_feh=sig_feh, completeness=comp, gmax=gmax)
    if verbose:
        print(f'  Template CMD: {os.path.basename(tpl_csv)}, μ = {dm:.2f} ± {sig_dm:.2f}, '
              f'E(B−V) = {ebv:.3f} (IRSA S&F11), [Fe/H] = {feh:+.2f} ± {sig_feh:.2f}; '
              f'{no_c.sum()} sources G-only')
    return ld


# ---- mixture member-CMD prior (2026-11-09, user: "Is there some way to blend the template and KDE methods, and is there a way
# to have a template for the stranger stars (blue young stars or really red stars)?") -------------------------------------------
# Component templates (pop_fit_review/templates/build_component_templates.py): gc_template_metalpoor_comp.csv (comp rgb / hb /
# bss) and smc_template.csv (comp young / loop / rgb / agb / red / other).  Each component is a normalised density in (G, BP, RP)
# (G-only for sources without BP/RP) shifted to the target exactly as the GC template; the weights are free (fit.py
# --cmd-member mixture, joint.build_joint_model cmd_mix).
MIX_SOURCES = {          # name: (csv key, comps, [Fe/H] weighting)
    'gc_rgb': ('gc', ('rgb',), 'target'),
    'gc_blue': ('gc', ('hb', 'bss'), 'target'),       # 32 BSS alone are too few for a component
    'smc_young': ('smc', ('young',), 'own'),
    'smc_loop': ('smc', ('loop',), 'own'),
    'smc_agb': ('smc', ('agb',), 'own'),
    'smc_red': ('smc', ('red',), 'own'),
    'smc_rgb': ('smc', ('rgb',), 'own'),
    'smc_other': ('smc', ('other',), 'own'),
}


def target_component_densities(kin, priors, names, csvs, sig_feh=0.3, gmax=21.0, ebv_cache=None, feh_default=-2.2,
                               max_rows=20000, seed=0, verbose=True):
    """
    log densities (N, K) of the template components *names* (keys of MIX_SOURCES) for every source in *kin*, shifted with
    the target's LVD distance (+ error), IRSA E(B−V) at its centre and, for 'target' components, weighted around its LVD
    [Fe/H] (the SMC components keep their own population: no metallicity weighting).  Components with more than
    *max_rows* template stars are subsampled (by weight, seeded) first, so the G-only path stays in memory.
    A component with no template star brighter than gmax at this distance cannot contribute a single observable member: it is
    left out (logged) - exact, its density is zero over the observable window and its weight unidentifiable.
    csvs: {'gc': path, 'smc': path}.  Returns (L (N, K_kept), kept names).
    """
    d = float(priors['mean_parallax']); dm = 5 * np.log10(100.0 / d)
    sig_dm = 5 / np.log(10) * float(priors['mean_parallax_err']) / d
    feh = priors.get('metallicity')
    feh = feh_default if feh is None or not np.isfinite(feh) else float(feh)
    ra, dec = map(float, priors['radec_center'])
    ebv = foreground_ebv(ra, dec, dm, ebv_cache)
    comp = completeness_curve(kin['gmags'][:, 0])
    tables = {}
    rng = np.random.default_rng(seed)
    N = len(kin['gmags']); out = []; kept = []
    for nm in names:
        key, comps, fmode = MIX_SOURCES[nm]
        if key not in tables:
            if key not in csvs or csvs[key] is None:
                raise SystemExit(f'mixture component {nm} needs the {key} template csv')
            tables[key] = pd.read_csv(csvs[key])
            if 'comp' not in tables[key].columns:
                raise SystemExit(f'{csvs[key]} has no comp column (build_component_templates.py)')
        t = tables[key][tables[key].comp.isin(comps)].reset_index(drop=True)
        if len(t) > max_rows:
            t = t.iloc[np.sort(rng.choice(len(t), max_rows, replace=False, p=t.weight / t.weight.sum()))].reset_index(drop=True)
            t['weight'] = 1.0
        f_ = feh if fmode == 'target' else float(np.median(t.feh))
        if not ((t.M_G + dm + EXT_K['G'] * ebv) < gmax).any():
            print(f'    mixture component {nm:10s}: LEFT OUT - no template star brighter than G = {gmax} at μ = {dm:.2f}')
            continue
        ld = template_log_density(kin['gmags'], kin['bpmags'], kin['rpmags'], t, dm, sig_dm, ebv, f_, sig_feh=sig_feh,
                                  completeness=comp, gmax=gmax)
        no_c = ~np.isfinite(ld) & np.isfinite(kin['gmags'][:, 0])
        if no_c.any():
            ld[no_c] = template_log_density_gonly(kin['gmags'][no_c], t, dm, sig_dm, ebv, f_, sig_feh=sig_feh,
                                                  completeness=comp, gmax=gmax)
        out.append(ld); kept.append(nm)
        if verbose:
            print(f'    mixture component {nm:10s}: {len(t):6,} template stars ({"/".join(comps)}), [Fe/H] {f_:+.2f}; '
                  f'{int(no_c.sum())} sources G-only')
    if verbose:
        print(f'  Mixture templates: μ = {dm:.2f} ± {sig_dm:.2f}, E(B−V) = {ebv:.3f} (IRSA S&F11), target [Fe/H] {feh:+.2f}')
    return (np.column_stack(out) if out else np.zeros((N, 0))), kept
