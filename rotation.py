"""
Disk rotation model for the NGC galaxies (NGC 55, NGC 300, NGC 3109) in the joint likelihood.

Geometry and HI tilted-ring tables are copied verbatim from bp3m's
pipeline/run_pop_fit_rotation.py (GALAXY_PARAMS; see pop_fit_data/rotation_galaxy_params.json
for provenance).  For a thin disk this module reproduces bp3m's compute_rotation_offsets.

Extensions here (user, 2026-10-01):
 1. Two stellar populations: f_young (BP−RP < colour_split: young MS / blue supergiants, rotate
    with the gas) and f_old = f_young × r, r ∈ [0, 1] (evolved AGB / RSG / RGB stars lag by
    asymmetric drift).  f_young ∈ [−1, 1]: its sign is the near-side choice (bp3m rot_sign).
 2. Depth: the expected rotation PM of a star is averaged along its line of sight through a
    disk of finite thickness, weighted by sech²(Z / h_z) exp(−R / R_d); the along-LOS spread of
    rotation PMs enters that star's covariance (scaled by f²).  This matters for edge-on NGC 55,
    where tan i ≈ 5–10 turns a few-hundred-pc thickness into kpc of in-plane radius.
 3. Global kinematic offsets ΔPA (deg) and Δi (deg) added to every ring, through a quadratic
    expansion of the precomputed offsets (smooth for NUTS).
TODO (deferred by the user, 2026-10-01): replace the constant f by Jeans asymmetric drift,
    v_*² = v_gas² − σ_R² [−d ln(ν σ_R²)/d ln R − (1 − σ_φ²/σ_R²)], with σ_R from the fitted
    intrinsic dispersion — radius-dependent, physical lag instead of a free ratio.
"""
import json, os
import numpy as np

# portable build: the repository's own copy (sha256 8206ff4f..., byte-identical to the dev_1123/src file the frozen code read;
# = pop_fit_dev_lg's = pop_fit_data's + m31, m33, 11-12)
PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rotation_galaxy_params_lg.json')
KAPPA = 4.74047
ARCSEC2KPC = 4.84814e-6
DEG = np.pi / 180.0
# Disk structure for the depth average (approximate; h_z is the sensitive one for NGC 55).
DISK = {'NGC_55': dict(h_z_kpc=0.3, R_d_kpc=1.8, colour_split=1.0),
        'NGC_300': dict(h_z_kpc=0.3, R_d_kpc=1.3, colour_split=1.0),
        'NGC_3109': dict(h_z_kpc=0.3, R_d_kpc=1.2, colour_split=1.0),
        # 11-12 (approximate): M31 stellar disk scale length ~5.3 kpc (Courteau+2011), M33 ~1.4 kpc; thin young disk h_z 0.3 kpc
        'm31': dict(h_z_kpc=0.3, R_d_kpc=5.3, colour_split=1.0),
        'm33': dict(h_z_kpc=0.3, R_d_kpc=1.4, colour_split=1.0)}


def galaxy(field, params_path=None):
    """Tilted-ring + disk parameters of `field`.  params_path None (default): the built-in table (PARAMS_PATH + DISK), unchanged
    from src_v6_dmerr.  src_v7 --rotation-params FILE: read everything from FILE instead (no fallback to the built-in table)."""
    if params_path is not None:
        return galaxy_from_file(field, params_path)
    p = json.load(open(PARAMS_PATH))
    if field not in p:
        raise SystemExit(f'--rotation: no tilted-ring model for {field} (have {[k for k in p if not k.startswith("_")]})')
    gp = dict(p[field]); gp['tilted_ring'] = np.asarray(gp['tilted_ring'], float)
    gp.update(DISK[field])
    return gp


def _ring_geometry(x_as, y_as, tring, dpa_deg, dinc_deg):
    """Fixed-point elliptical ring radius exactly as bp3m (3 iterations) → r_ell (arcsec), PA, i (rad)."""
    r_tbl = tring[:, 0]
    r_ell = np.sqrt(x_as**2 + y_as**2)
    for _ in range(3):
        pa = (np.interp(r_ell, r_tbl, tring[:, 2]) + dpa_deg) * DEG
        inc = (np.interp(r_ell, r_tbl, tring[:, 3]) + dinc_deg) * DEG
        ci = np.maximum(np.abs(np.cos(inc)), 0.05)
        xi = x_as * np.sin(pa) + y_as * np.cos(pa)
        eta = x_as * np.cos(pa) - y_as * np.sin(pa)
        r_ell = np.sqrt(xi**2 + (eta / ci)**2)
    pa = (np.interp(r_ell, r_tbl, tring[:, 2]) + dpa_deg) * DEG
    inc = (np.interp(r_ell, r_tbl, tring[:, 3]) + dinc_deg) * DEG
    return r_ell, pa, inc


def rotation_pm(ra, dec, gp, dpa_deg=0.0, dinc_deg=0.0, n_z=41, thin=False):
    """
    Unit-f rotation PM offsets, depth-averaged: mean (N, 2) mas/yr and along-LOS covariance
    (N, 2, 2).  thin=True: zero thickness (identical to bp3m compute_rotation_offsets).
    """
    d = gp['d_kpc']; tring = gp['tilted_ring']
    cosd = np.cos(gp['dec_cen'] * DEG)
    x_as = (np.asarray(ra) - gp['ra_cen']) * cosd * 3600.0
    y_as = (np.asarray(dec) - gp['dec_cen']) * 3600.0
    r_ell, pa, inc = _ring_geometry(x_as, y_as, tring, dpa_deg, dinc_deg)
    ci = np.cos(inc); si = np.sin(inc)
    ci_s = np.where(np.abs(ci) > 0.05, ci, 0.05)
    scale = d * ARCSEC2KPC
    xi = x_as * np.sin(pa) + y_as * np.cos(pa)
    eta = x_as * np.cos(pa) - y_as * np.sin(pa)
    X = xi * scale                                            # kpc, along the major axis
    if thin:
        Zs = np.zeros(1); wz = np.ones(1)
    else:
        hz = gp['h_z_kpc']
        Zs = np.linspace(-4 * hz, 4 * hz, n_z)
        wz = 1.0 / np.cosh(Zs / hz)**2
    # points along the LOS: η·scale = Y cos i − Z sin i  →  Y = (η·scale + Z sin i) / cos i
    Y = (eta[:, None] * scale + Zs[None, :] * si[:, None]) / ci_s[:, None]          # (N, nz)
    R = np.sqrt(X[:, None]**2 + Y**2)
    w = wz[None, :] * (np.exp(-R / gp['R_d_kpc']) if not thin else 1.0)
    w = w / w.sum(axis=1, keepdims=True)
    # V_rot at the bp3m ring radius for Z = 0, shifted by the change of in-plane radius along the LOS
    R0 = np.sqrt(X**2 + (eta / ci_s * scale)**2)
    V = np.interp(r_ell[:, None] + (R - R0[:, None]) / scale, tring[:, 0], tring[:, 1])
    phi = np.arctan2(Y, X[:, None])
    v_xi = -V * np.sin(phi)
    v_eta = V * np.cos(phi) * ci[:, None]
    s_, c_ = np.sin(pa)[:, None], np.cos(pa)[:, None]
    mra = (v_xi * s_ + v_eta * c_) / (d * KAPPA)
    mdec = (v_xi * c_ - v_eta * s_) / (d * KAPPA)
    mean = np.column_stack([np.sum(w * mra, 1), np.sum(w * mdec, 1)])
    dra, ddec = mra - mean[:, :1], mdec - mean[:, 1:]
    cov = np.zeros((len(X), 2, 2))
    cov[:, 0, 0] = np.sum(w * dra * dra, 1); cov[:, 1, 1] = np.sum(w * ddec * ddec, 1)
    cov[:, 0, 1] = cov[:, 1, 0] = np.sum(w * dra * ddec, 1)
    return mean, cov


def rotation_basis(ra, dec, colour, gp, h=2.0, thin=False):
    """
    Quadratic expansion of the unit-f depth-averaged rotation PM in (ΔPA, Δi) [deg] around 0:
      u(Δp, Δi) ≈ u0 + Δp a_p + Δi a_i + ½ Δp² b_pp + ½ Δi² b_ii + Δp Δi b_pi
    plus the along-LOS covariance at (0, 0) and the young-population mask.
    """
    ev = lambda p, i: rotation_pm(ra, dec, gp, p, i, thin=thin)[0]
    u0, V0 = rotation_pm(ra, dec, gp, 0.0, 0.0, thin=thin)
    up, um = ev(h, 0.0), ev(-h, 0.0)
    ui, uim = ev(0.0, h), ev(0.0, -h)
    upi = ev(h, h)
    a_p = (up - um) / (2 * h); a_i = (ui - uim) / (2 * h)
    b_pp = (up - 2 * u0 + um) / h**2; b_ii = (ui - 2 * u0 + uim) / h**2
    b_pi = (upi - up - ui + u0) / h**2
    young = (np.asarray(colour, float) < gp['colour_split']).astype(float)
    return dict(u0=u0, a_p=a_p, a_i=a_i, b_pp=b_pp, b_ii=b_ii, b_pi=b_pi, V0=V0, young=young,
                field_info=dict(h_z=gp['h_z_kpc'], R_d=gp['R_d_kpc'], colour_split=gp['colour_split'], thin=thin))

# src_v7 (11-25, user decision): rotation parameters from a file named on the CLI (--rotation-params), for galaxies without an entry
# in the built-in table (the LMC).  The file is a JSON object keyed by the fit's field name; the entry must give EVERY parameter the
# model uses - ra_cen, dec_cen (deg), d_kpc, tilted_ring = [[r_arcsec, V_rot km/s, PA deg, inc deg], ...] (radius increasing),
# h_z_kpc, R_d_kpc (depth average), colour_split (BP-RP young / old split) - a missing one is a hard error (no defaults).
FILE_KEYS = ('ra_cen', 'dec_cen', 'd_kpc', 'tilted_ring', 'h_z_kpc', 'R_d_kpc', 'colour_split')


def galaxy_from_file(field, path):
    p = json.load(open(path))
    if field not in p:
        raise SystemExit(f'--rotation-params {path}: no entry for {field} (have {[k for k in p if not k.startswith("_")]})')
    gp = dict(p[field])
    miss = [k for k in FILE_KEYS if k not in gp]
    if miss:
        raise SystemExit(f'--rotation-params {path}: entry {field} lacks {miss}')
    tr = np.asarray(gp['tilted_ring'], float)
    if tr.ndim != 2 or tr.shape[1] != 4 or len(tr) < 2 or np.any(np.diff(tr[:, 0]) <= 0) or not np.all(np.isfinite(tr)):
        raise SystemExit(f'--rotation-params {path}: tilted_ring of {field} must be >= 2 finite rows [r_arcsec, V, PA, inc], r increasing')
    gp['tilted_ring'] = tr
    for k in ('ra_cen', 'dec_cen', 'd_kpc', 'h_z_kpc', 'R_d_kpc', 'colour_split'):
        gp[k] = float(gp[k])
    return gp

