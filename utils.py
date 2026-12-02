import numpy as np


def compute_elliptical_r(radec_offsets, delta_ra_arcmin, delta_dec_arcmin,
                         pa_deg, ellipticity, scale_deg):
    """
    Elliptical radius in units of *scale_deg*.

    Parameters
    ----------
    radec_offsets : (N, 2) array, degrees (RA offset already cos-corrected)
    delta_ra_arcmin, delta_dec_arcmin : centre offsets in arcmin
    pa_deg : position angle in degrees (N→E)
    ellipticity : e = 1 - b/a
    scale_deg : normalisation radius in degrees (e.g. rhalf_mean/60)
    """
    q = 1.0 - ellipticity
    theta = (pa_deg + 90.0) * np.pi / 180.0

    x = radec_offsets[:, 0] - delta_ra_arcmin / 60.0
    y = radec_offsets[:, 1] - delta_dec_arcmin / 60.0

    X_major = -x * np.cos(theta) + y * np.sin(theta)
    Y_minor =  x * np.sin(theta) + y * np.cos(theta)

    return np.sqrt(X_major**2 + (Y_minor / q)**2) / scale_deg


def batch_log_pdf(x, mu, covs):
    """
    Vectorised log-PDF of a multivariate Gaussian for N stars with
    per-star covariance matrices.

    x    : (N, D)
    mu   : (D,)
    covs : (N, D, D)
    """
    delta    = x - mu
    inv_covs = np.linalg.inv(covs)
    det      = np.linalg.det(covs)
    maha     = np.einsum('ni,nij,nj->n', delta, inv_covs, delta)
    D        = x.shape[1]
    return -0.5 * (D * np.log(2 * np.pi) + np.log(det) + maha)


def logdiffexp(a, b):
    """Numerically stable log(exp(a) - exp(b)).  Requires a >= b element-wise."""
    result = np.full_like(a, np.nan, dtype=float)
    result[a == b] = -np.inf
    good = a > b
    result[good] = a[good] + np.log1p(-np.exp(b[good] - a[good]))
    return result


def get_packed_init(sigmas, correlations):
    """
    Convert (sigmas, correlations) → packed lower-triangular Cholesky vector
    for a 3×3 covariance matrix.

    sigmas       : [s1, s2, s3]
    correlations : [r12, r13, r23]
    """
    C = np.eye(3)
    C[1, 0] = C[0, 1] = correlations[0]
    C[2, 0] = C[0, 2] = correlations[1]
    C[2, 1] = C[1, 2] = correlations[2]
    S   = np.diag(sigmas)
    cov = S @ C @ S
    L   = np.linalg.cholesky(cov)
    return L[np.tril_indices(3)]


def get_packed_init_from_cov(cov_matrix):
    """Cholesky-decompose a covariance matrix and return the packed lower triangle."""
    L = np.linalg.cholesky(cov_matrix)
    return L[np.tril_indices(3)]


def unpack_cholesky(packed_vals, n=3):
    """Reconstruct an (n, n) lower-triangular matrix from a packed 1-D vector."""
    L = np.zeros((n, n))
    L[np.tril_indices(n)] = packed_vals
    return L


# Secular (galactic) aberration drift, ported from bp3m.pipeline.secular_aberration.
# The Solar System barycentre accelerates (mostly) toward the Galactic centre, giving every
# source an apparent dipole proper motion of amplitude kappa toward the projected Galactic
# centre.  It is present in Gaia DR3 proper motions (the frame removes spin, not this glide),
# so QSOs show it instead of zero PM.  Klioner et al. 2021, A&A 649, A9: 5.05 +- 0.35 uas/yr.
_RA_GC_DEG, _DEC_GC_DEG = 266.40499, -28.93617
SECULAR_ABERRATION_KAPPA = 5.05e-3     # mas/yr


# --release dr4 (user 12-02): the DR4 glide, Gaia Collaboration, Klioner et al. 2026e Table 2, equatorial components
# (g_x, g_y, g_z) = (-0.13, -4.94, -3.11) uas/yr (|g| = 5.83 uas/yr toward ra 268.5, dec -32.2).  DR3 keeps the frozen
# EDR3 value above (bit-identical regression).
GLIDE_DR4_EQ = np.array([-0.13e-3, -4.94e-3, -3.11e-3])   # mas/yr


def secular_aberration_pm(ra, dec, kappa=SECULAR_ABERRATION_KAPPA):
    """Apparent (pmra*, pmdec) of extragalactic sources from secular aberration, mas/yr."""
    import release as _rel
    if _rel.is_dr4():
        if kappa is not SECULAR_ABERRATION_KAPPA:
            raise ValueError('--release dr4 uses the DR4 glide vector; a custom kappa is not supported')
        return glide_pm_vector(ra, dec, GLIDE_DR4_EQ)
    ra = np.deg2rad(np.asarray(ra, float)); dec = np.deg2rad(np.asarray(dec, float))
    a_gc, d_gc = np.deg2rad(_RA_GC_DEG), np.deg2rad(_DEC_GC_DEG)
    pmra = kappa * np.cos(d_gc) * np.sin(a_gc - ra)
    pmdec = kappa * (-np.sin(dec) * np.cos(d_gc) * np.cos(a_gc - ra) + np.cos(dec) * np.sin(d_gc))
    return pmra, pmdec


def glide_pm_vector(ra, dec, g):
    """(pmra*, pmdec) of a glide vector g = (g_x, g_y, g_z) [ICRS, mas/yr]: projection on the local (east, north)
    unit vectors.  For g = kappa * u(apex) this equals the amplitude/apex formula above."""
    ra = np.deg2rad(np.asarray(ra, float)); dec = np.deg2rad(np.asarray(dec, float))
    pmra = -np.sin(ra) * g[0] + np.cos(ra) * g[1]
    pmdec = -np.sin(dec) * np.cos(ra) * g[0] - np.sin(dec) * np.sin(ra) * g[1] + np.cos(dec) * g[2]
    return pmra, pmdec
