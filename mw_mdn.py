"""
Sky-wide MW astrometry model (mixture density network) for the joint likelihood's MW class.

The network (trained in pop_fit_review/mdn/mdn_sky.py on ~1.4M high-latitude Gaia DR3 stars
away from every LVD system) gives, for a star's photometry and sky position, a Gaussian
mixture for its INTRINSIC astrometry in a solar-reflex-removed Galactic frame
z = (µℓ*_pec, µb_pec, ϖ), µ_pec = µ − ϖ a(x), with a(x) the PM per mas of parallax of a
Galactocentric-rest star (astropy Galactocentric defaults: v_sun = (12.9, 245.6, 7.78) km/s).
Here each component is mapped to the star's observed ICRS frame,
        µ_ik = Rᵢᵀ Mᵢ m_k(xᵢ),   A_ik = Rᵢᵀ Mᵢ V_k(xᵢ) Mᵢᵀ Rᵢ,
(Mᵢ = I + a e_ϖᵀ; Rᵢ the ICRS→Galactic PM rotation), giving the same per-star
(log weight, mean, covariance) arrays as joint.mw_joint_per_star — but CONDITIONAL on the
photometry, so the MW CMD density stays the annulus KDE.
"""
import pickle
import numpy as np


def _gelu(x):          # jax.nn.gelu default (tanh approximation)
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def load(path):
    d = pickle.load(open(path, 'rb'))
    d['ps'] = [(np.asarray(W, np.float64), np.asarray(b, np.float64)) for W, b in d['ps']]
    d['zsc'] = np.asarray(d['zsc'], np.float64)
    return d


def _forward(model, X):
    K, zsc = model['K'], model['zsc']
    h = (X - model['fm']) / model['fs']
    for W, b in model['ps'][:-1]:
        h = _gelu(h @ W + b)
    W, b = model['ps'][-1]
    o = h @ W + b
    lw = o[:, :K] - np.logaddexp.reduce(o[:, :K], axis=1, keepdims=True)
    m = o[:, K:4 * K].reshape(-1, K, 3) * zsc
    t = o[:, 4 * K:].reshape(-1, K, 6)
    dg = np.logaddexp(0.0, t[..., :3]) + 1e-3                    # softplus
    L = np.zeros(t.shape[:2] + (3, 3))
    L[..., 0, 0], L[..., 1, 1], L[..., 2, 2] = dg[..., 0], dg[..., 1], dg[..., 2]
    L[..., 1, 0], L[..., 2, 0], L[..., 2, 1] = t[..., 3], t[..., 4], t[..., 5]
    L = L * zsc[:, None]
    return lw, m, L @ np.swapaxes(L, -1, -2)


def reflex_vectors(ra, dec):
    from astropy.coordinates import SkyCoord, Galactocentric
    import astropy.units as u
    n = len(ra)
    c = SkyCoord(ra=np.asarray(ra) * u.deg, dec=np.asarray(dec) * u.deg, distance=np.ones(n) * u.kpc, frame='icrs')
    gc = c.transform_to(Galactocentric())
    z = np.zeros(n) * u.km / u.s
    rest = SkyCoord(x=gc.x, y=gc.y, z=gc.z, v_x=z, v_y=z, v_z=z, frame=Galactocentric()).galactic
    return np.column_stack([rest.pm_l_cosb.to(u.mas / u.yr).value, rest.pm_b.to(u.mas / u.yr).value])


def mw_mdn_per_star(model, ra, dec, g, bp, rp, batch=20000):
    """(logc (N,K), mu (N,K,3), A (N,K,3,3)) in the observed ICRS frame; rows without full
    photometry get the mixture at the median colour of the sample (rare after the cuts)."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from data import galactic_pm_rotation_matrices
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    g, bp, rp = (np.asarray(v, float) for v in (g, bp, rp))
    ok = np.isfinite(g) & np.isfinite(bp) & np.isfinite(rp)
    c1 = np.where(ok, bp - rp, np.nanmedian(bp - rp)); c2 = np.where(ok, g - rp, np.nanmedian(g - rp))
    gal = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).galactic
    l, b = gal.l.rad, gal.b.rad
    X = np.column_stack([np.where(np.isfinite(g), g, np.nanmedian(g)), c1, c2,
                         np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)])
    a = reflex_vectors(ra, dec)
    R2 = galactic_pm_rotation_matrices(ra, dec)
    R = np.zeros((len(ra), 3, 3)); R[:, :2, :2] = R2; R[:, 2, 2] = 1.0
    out_l, out_m, out_A = [], [], []
    for s in range(0, len(ra), batch):
        sl = slice(s, s + batch)
        lw, m, V = _forward(model, X[sl])
        M = np.tile(np.eye(3), (len(lw), 1, 1)); M[:, 0, 2], M[:, 1, 2] = a[sl, 0], a[sl, 1]
        T = np.einsum('nji,njk->nik', R[sl], M)                    # Rᵀ M
        out_l.append(lw)
        out_m.append(np.einsum('nij,nkj->nki', T, m))
        out_A.append(np.einsum('nij,nkjl,nml->nkim', T, V, T))
    A = np.concatenate(out_A)
    A = 0.5 * (A + np.swapaxes(A, -1, -2)) + 1e-8 * np.eye(3)
    return np.concatenate(out_l), np.concatenate(out_m), A


def conditional_logp(ps, y, S):
    """log Σ_k exp(logc_k) N(y; µ_k, A_k + S) per star (numpy), for held-out scoring."""
    logc, mu, A = ps
    from scipy.special import logsumexp
    T = A + S[:, None]
    d = y[:, None, :] - mu
    ld = np.linalg.slogdet(T)[1]
    maha = np.einsum('nki,nki->nk', d, np.linalg.solve(T, d[..., None])[..., 0])
    return logsumexp(logc - 0.5 * (3 * np.log(2 * np.pi) + ld + maha), axis=1)
