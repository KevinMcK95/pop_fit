"""member_tail.py (ab_1119 dev copy only; gaia-sys 2026-11-18, S26, user-approved (ii)): per-star heavy-tail states for the MEMBER likelihood.
JSON: {"pm": {"coef": [t0, ruwe1, mp, g, six], "s": s}, "plx": {"coef": [...], "s": s, "nu": nu}, "n_quad": n}
  f_pm  = logistic(t0 + c1 (RUWE - 1) + c2 ln(1 + ipd_frac_multi_peak) + c3 (G - 19) + c4 [6p])   (harness fit_add4 features)
  PM broad state: both PM rows / columns of the noise covariance scaled by s (variance s^2), parallax unchanged.
  Parallax: (1 - f_plx) N(V) + f_plx t_nu(scale^2 = s^2 V), the t written as a Gaussian scale mixture over lambda ~ Gamma(nu/2, rate nu/2)
  (variance s^2 V / lambda) with a log-lambda trapezoid quadrature (n_quad nodes, default 12).
  States = {PM core, PM broad} x {plx core, plx t-node j}; returns log w (N, K) and noise scalings d (K, 3) (pmra, pmdec, plx)."""
import json, numpy as np
from scipy.special import expit, log_expit
last = {}
def quad(nu, n, lo=1e-5, hi=1 - 1e-10):
    """lambda ~ Gamma(nu/2, rate nu/2): n nodes equally spaced in log lambda between the lo / hi quantiles, trapezoid weights
    (log-density error vs the exact t <= 5e-3 out to 12 scale units for nu 3-5 with n = 12; self-test below)."""
    from scipy.stats import gamma
    a = nu / 2.0; Gd = gamma(a, scale=1.0 / a); u = np.linspace(np.log(Gd.ppf(lo)), np.log(Gd.ppf(hi)), n); lam = np.exp(u)
    q = Gd.pdf(lam) * lam; q = q / q.sum(); return lam, q
def _logit(c, G, ruwe, mp, six):
    x = np.log1p(np.where(np.isfinite(mp), mp, 0.0)); g = np.where(np.isfinite(G), G, 19.0) - 19.0
    r = np.where(np.isfinite(ruwe), ruwe, 1.0) - 1.0
    return c[0] + c[1] * r + c[2] * x + c[3] * g + c[4] * six.astype(float)
def states(path, G, ruwe, mp, six):
    P = json.load(open(path)); n = int(P.get('n_quad', 12))
    lp = _logit(P['pm']['coef'], G, ruwe, mp, six); lx = _logit(P['plx']['coef'], G, ruwe, mp, six)
    lam, q = quad(float(P['plx']['nu']), n); sx = float(P['plx']['s']); sp = float(P['pm']['s'])
    pm_states = [(log_expit(-lp), 1.0), (log_expit(lp), sp)]
    plx_states = [(log_expit(-lx), 1.0)] + [(log_expit(lx) + np.log(q[j]), sx / np.sqrt(lam[j])) for j in range(n)]
    LW, Dk = [], []
    for lwp, a in pm_states:
        for lwx, b in plx_states:
            LW.append(lwp + lwx); Dk.append([a, a, b])
    LW = np.stack(LW, 1); Dk = np.asarray(Dk, float)
    last.update(f_pm=expit(lp), f_plx=expit(lx))
    if not np.allclose(np.exp(LW).sum(1), 1.0, atol=1e-10): raise ValueError('state weights do not sum to 1')
    return LW, Dk
if __name__ == '__main__':      # self-test of the t quadrature: log density error vs the exact Student-t over |x| <= 12 scale units
    from scipy.stats import t as T, norm
    for nu in (3.0, 4.14, 5.0):
        for n in (8, 12, 16):
            lam, q = quad(nu, n); x = np.linspace(0, 12, 241)
            approx = np.log(np.sum(q[None] * norm.pdf(x[:, None], 0, 1 / np.sqrt(lam[None])), 1))
            print(f'nu {nu}: n {n:2d}  max |dlog p| (|x| <= 6) {np.abs(approx - T.logpdf(x, nu))[x <= 6].max():.2e}, (<= 12) {np.abs(approx - T.logpdf(x, nu)).max():.2e}')
