"""Internal-kinematics geometry for --disp-profile (LAB_NOTEBOOK 2.43): exact projections, no small-field approximation.

perspective(ra, dec, ra0, dec0, d_kpc, vlos)
    A rigidly translating system with centre PM μ0 = (µα*, µδ) and systemic velocity v_los, all members at distance d:
    3-D velocity V = 4.74 d (µα* ê0 + µδ n̂0) + v_los r̂0 (km/s).  A member at direction r̂_i shows the apparent PM
    µ_i = (V·ê_i, V·n̂_i) / (4.74 d) in its own east / north frame, i.e.  µ_i = A_i µ0 + c_i  with
    A_i = [[ê_i·ê0, ê_i·n̂0], [n̂_i·ê0, n̂_i·n̂0]],  c_i = v_los / (4.74 d) (ê_i·r̂0, n̂_i·r̂0).
    First order in the separation ρ: a solid-body-like gradient ~ µ0 ρ and the perspective contraction −v_los ρ / (4.74 d)
    (NGC 6752: ~40 µas/yr at 0.5°) - without it the gradient is absorbed by the dispersion.
radial_tangential(ra, dec, ra0, dec0)
    Unit vectors (east, north components) at each member: ê_R points away from the centre along the great circle,
    ê_T = (ê_R,north, −ê_R,east) is ê_R turned counter-clockwise on the sky as displayed (north up, east left), so a positive
    mean tangential PM is counter-clockwise rotation.  Also the great-circle separation R (deg).
bin_edges_bgsub / member_cdf_bgsub / spline_basis
    Equal-member bin edges, or the member fraction u = F(R) and a clamped cubic B-spline basis in u for the smooth
    profiles (MODE:splineK; LAB_NOTEBOOK 2.43, user 10-30): log σ_R(R), log σ_T(R) and v_T(R) = B(u(R)) · coefficients
    with a second-order random-walk (P-spline) prior.
"""
import numpy as np

K_PM = 4.740470463533348          # km/s per (mas/yr × kpc)
DEG = np.pi / 180


def _frame(ra, dec):
    """Unit position r̂, east ê and north n̂ vectors (…, 3)."""
    a, d = np.asarray(ra, float) * DEG, np.asarray(dec, float) * DEG
    r = np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)
    e = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    n = np.stack([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)], -1)
    return r, e, n


def perspective(ra, dec, ra0, dec0, d_kpc, vlos):
    r, e, n = _frame(ra, dec)
    r0, e0, n0 = _frame(ra0, dec0)
    A = np.stack([np.stack([e @ e0, e @ n0], -1), np.stack([n @ e0, n @ n0], -1)], -2)       # (N, 2, 2)
    c = float(vlos) / (K_PM * float(d_kpc)) * np.stack([e @ r0, n @ r0], -1)                 # (N, 2) mas/yr
    return A, c


def radial_tangential(ra, dec, ra0, dec0):
    r, e, n = _frame(ra, dec)
    r0, _, _ = _frame(ra0, dec0)
    t = -(r0 - (r @ r0)[:, None] * r)                       # tangent at the member, pointing away from the centre
    eR = np.stack([np.einsum('ij,ij->i', t, e), np.einsum('ij,ij->i', t, n)], -1)
    nrm = np.linalg.norm(eR, axis=1)
    eR = np.where(nrm[:, None] > 0, eR / np.where(nrm > 0, nrm, 1)[:, None], np.array([0.0, 1.0]))
    eT = np.stack([eR[:, 1], -eR[:, 0]], -1)
    R = np.degrees(np.arccos(np.clip(r @ r0, -1, 1)))
    return eR, eT, R


def bin_edges(R_arcmin, n_bins):
    """Equal-count edges (arcmin) from a seed member sample; outer edges 0 and inf."""
    q = np.quantile(np.asarray(R_arcmin, float), np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.concatenate([[0.0], q, [np.inf]])


def bin_edges_bgsub(R_cand, bg_cand, R_mc, bg_mc, area_cone, n_bins):
    """Equal-member edges (same units as R) from PM-consistent candidates, background-subtracted.
    R_cand: candidates' radii; bg_cand: candidate is in the background region; R_mc, bg_mc: the same for uniform points in
    the cone (area area_cone).  N_mem(<R) = N_cand(<R) − Σ_bg A(<R), Σ_bg = N_cand,bg / A_bg; edges where N_mem(<R) reaches
    k/K of its maximum.  Returns (edges with 0 and inf outer edges, estimated members per bin, Σ_bg)."""
    r, n_mem, sig = _bgsub_cumulative(R_cand, bg_cand, R_mc, bg_mc, area_cone)
    tot = n_mem[-1]
    if tot < 20 * n_bins:
        raise ValueError(f'only ~{tot:.0f} background-subtracted members for {n_bins} bins')
    inner = [r[np.searchsorted(n_mem, tot * k / n_bins)] for k in range(1, n_bins)]
    edges = np.concatenate([[0.0], inner, [np.inf]])
    per = np.diff(np.interp(edges[:-1].tolist() + [r[-1]], r, n_mem, left=0.0))
    return edges, per, sig


def _bgsub_cumulative(R_cand, bg_cand, R_mc, bg_mc, area_cone):
    """Sorted candidate radii r and the background-subtracted cumulative member count N_mem(<= r) (non-decreasing)."""
    R_cand, R_mc = np.asarray(R_cand, float), np.asarray(R_mc, float)
    A_bg = area_cone * np.mean(bg_mc)
    if A_bg <= 0 or np.sum(bg_cand) == 0:
        raise ValueError('no background region / background candidates for the bin edges')
    sig = np.sum(bg_cand) / A_bg
    r = np.sort(R_cand)
    A_lt = area_cone * np.searchsorted(np.sort(R_mc), r, side='right') / len(R_mc)
    n_mem = np.maximum.accumulate(np.arange(1, len(r) + 1) - sig * A_lt)
    return r, n_mem, sig


def member_cdf_bgsub(R_cand, bg_cand, R_mc, bg_mc, area_cone, min_members=100):
    """Background-subtracted member fraction F(R) in [0, 1] (the spline coordinate of --disp-profile MODE:splineK; same
    inputs as bin_edges_bgsub).  Returns (r, F, n_members, Σ_bg) with r sorted and F non-decreasing, F = 0 below r[0]
    and 1 at the radius where N_mem first reaches its maximum (u = F(R) saturates outside the members)."""
    r, n_mem, sig = _bgsub_cumulative(R_cand, bg_cand, R_mc, bg_mc, area_cone)
    tot = n_mem[-1]
    if tot < min_members:
        raise ValueError(f'only ~{tot:.0f} background-subtracted members for a spline profile')
    F = np.clip(n_mem, 0, None) / tot
    return r, F, tot, sig


def spline_basis(u, n_basis, degree=3):
    """Clamped B-spline design matrix (len(u), n_basis) on [0, 1] with uniform interior knots; rows sum to 1, so a
    constant coefficient vector is a constant profile.  n_basis >= degree + 1."""
    from scipy.interpolate import BSpline
    if n_basis < degree + 1:
        raise ValueError(f'spline profile needs at least {degree + 1} basis functions')
    inner = np.linspace(0, 1, n_basis - degree + 1)[1:-1]
    t = np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    return BSpline.design_matrix(u, t, degree).toarray()
