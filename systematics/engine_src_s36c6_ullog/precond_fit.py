"""Hessian-preconditioned continuation of the kernel-v3 joint fit (LAB_NOTEBOOK 2.41, 10-24).
real2c (plain L-BFGS from real2) crawls along a flat, ill-conditioned valley (Ls / Ll / theta_0 / Lv / floors; curvatures
from ~1 to 6.6e6 in real2_hess_v2b.npy): after 330 iterations theta_0, the floors and the large-scale pmdec amplitude still
drift monotonically.  Here the same objective (same patches, priors) is minimised in whitened coordinates
    theta = theta_start + U |Lambda|^-1/2 z,      H = U Lambda U^T  (a v2b central-difference Hessian; |lambda| floored at
LMIN so negative / flat directions get unit-scale steps), z starts at 0,
so L-BFGS sees a roughly isotropic problem.  The optimum is unchanged (a linear reparameterisation); only the path differs.
Checkpoints theta every 5 iterations to <tag>_theta.npy (resume: --start <tag>).
Usage: JOINT_NDEV=12 taskset -c ... python precond_fit.py START_TAG HESS_FILE TAG [MAXITER]"""
import os, sys, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_fit_v4 as V   # real4 copy
from scipy.optimize import minimize
START, HFILE, TAG = sys.argv[1:4]; MAXITER = int(sys.argv[4]) if len(sys.argv) > 4 else 300
LMIN = 1.0
patches, labels = V.load_patches(None, 300, 400, (), 5.0)       # = real2 / real2c (fit --mc-cells 300 --qso-tiles 400 --clip 5)
import shard_objective as SH   # 11-05: sharded single-device workers (JOINT_CPUS); the in-process pmap gradient races (LAB_NOTEBOOK)
spec = V.param_spec(len(labels)); obj = SH.objective(patches, spec, V.OUT)
th0 = np.load(V.OUT + f'{START}_theta.npy'); th0 = th0[-1] if th0.ndim == 2 else th0
H = np.load(V.OUT + HFILE); assert H.shape == (len(th0), len(th0))
lam, U = np.linalg.eigh(0.5 * (H + H.T)); s = 1 / np.sqrt(np.maximum(np.abs(lam), LMIN))
M = U * s                                                       # theta = th0 + M z
V.log(f'{TAG}: start {START}, preconditioner {HFILE} (eigenvalues {lam[0]:.3g} ... {lam[-1]:.3g}, '
      f'{int((lam < 0).sum())} negative, {int((np.abs(lam) < LMIN).sum())} below |{LMIN}|)')


def fz(z):
    v, g = obj(th0 + M @ z)
    return v, M.T @ g


t0 = time.time(); it = [0]; v0, g0 = fz(np.zeros(len(th0)))
V.log(f'{TAG}: start -ll {v0:.2f}, one evaluation {time.time() - t0:.1f} s (incl. compile)')
v1, g1 = fz(np.zeros(len(th0)))                                  # 11-05: determinism guard (a racing gradient is never bit-identical)
if v1 != v0 or not np.array_equal(g1, g0):
    raise SystemExit(f'{TAG}: objective not deterministic at the start (|dv| {abs(v1 - v0):.3g}, |dg|max {np.abs(g1 - g0).max():.3g})')
V.log(f'{TAG}: repeat evaluation bit-identical (|grad_z| {np.linalg.norm(g0):.4g})')


def cb(z):
    it[0] += 1
    if it[0] % 5 == 0:
        np.save(V.OUT + f'{TAG}_theta.npy', th0 + M @ z)
        v, g = fz(z)
        V.log(f'{TAG}: iter {it[0]}, -ll {v:.2f}, |grad_z| {np.linalg.norm(g):.3g} ({(time.time() - t0) / 60:.1f} min)')


res = minimize(fz, np.zeros(len(th0)), jac=True, method='L-BFGS-B', callback=cb, options=dict(maxiter=MAXITER))
th = th0 + M @ res.x
V.log(f'{TAG}: {res.message}; -ll {res.fun:.2f} (Δ vs start {v0 - res.fun:.2f}); {res.nit} iterations, '
      f'|grad_z| {np.linalg.norm(res.jac):.3g}, {(time.time() - t0) / 60:.1f} min')
np.save(V.OUT + f'{TAG}_theta.npy', th)
s = V.summary(th, spec)
json.dump(dict(fit=s, nll=float(res.fun), labels=labels, sint_mas=np.exp(V.unpack(th, spec)['log_sint']).tolist()),
          open(V.OUT + f'{TAG}_result.json', 'w'), indent=1)
V.log('=== JOINT FIT DONE')
