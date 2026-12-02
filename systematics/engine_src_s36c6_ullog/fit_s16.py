"""fit_s16.py (gaia-sys instance 3, 2026-11-18, S16 Gaia-only joint refit) = precond_fit.py (the published real4c fitting path: sharded workers,
Hessian-preconditioned L-BFGS-B, determinism guard, checkpoints every 5 iterations) with a START built for the S16 layout:
  * real4c parameters by NAME from kernel_v3/joint_real4c/real4c_theta.npy (+ labels in real4c_result.json); sigma_int labels new in S16 start at the
    median real4c log sigma_int of their kind;
  * the PROD-CAND harness coefficients (ab_1119/prod_cand.json, gh REML fold means: x_mp pm / plx, x_gr, c5G, cgG) mapped EXACTLY into the uncentred S16
    terms (centring constants into k0 / k3 / crowd c0 / c1; cgG constant + linear part into crowd c0 / c1 for G in the knot range); QSO class slopes 0
    (= the published quasar treatment); beta3 = beta_pm; OC hyper-parameters lf = log 1.3, log tau = log 0.5 (S20 start);
  * PRECONDITIONER: the published real4c central-difference Hessian (real4c_hess_v2b.npy) for every parameter it has (by name; new labels: median label
    curvature), and for the new noise blocks a diagonal-noise Fisher matrix computed from the patches at the start (I_ab = 1/2 sum dV_a dV_b / V^2 over
    unmasked components; kernel diagonal included in V); beta3 entries = the real4c beta_pm curvature / 3; OC hyper-parameters analytic.  Block diagonal
    (old | new).  The optimum does not depend on it (linear reparametrisation), only the path.
Usage: JOINT_OUT=<dir>/ JOINT_S16=<cfg.json> JOINT_NDEV=1 JOINT_CPUS=<cpus> taskset -c <main> python -I fit_s16.py TAG [MAXITER] [--resume]
  --resume: continue from <TAG>_theta.npy with the saved <TAG>_start.npz preconditioner (same layout).
Writes <TAG>_start.npz (theta0, H, names), <TAG>_theta.npy (checkpoints), <TAG>_result.json, log lines via V.log."""
import os, sys, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_fit_v4 as V
from scipy.optimize import minimize
TAG = sys.argv[1]; MAXITER = int(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 300
RESUME = '--resume' in sys.argv
R = '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/'; RC = R + 'kernel_v3/joint_real4c/'
LMIN = 1.0
patches, labels = V.load_patches(None, 300, 400, (), 5.0)       # = the published fit (--mc-cells 300 --qso-tiles 400 --clip 5); caps via JOINT_S16
import shard_objective as SH
spec = V.param_spec(len(labels))
names = [f'{k}[{i}]' for k, (n, _) in spec.items() for i in range(n)]
offs, i = {}, 0
for k, (n, _) in spec.items():
    offs[k] = i; i += n
npar = i; ng = npar - len(labels)


def start_theta():
    th4 = np.load(RC + 'real4c_theta.npy'); lab4 = json.load(open(RC + 'real4c_result.json'))['labels']
    # real4c layout = the published spec (no S16 blocks): global blocks in order, then log_sint
    glob4 = ['Ls', 'Lv', 'Ll', 'log_theta_s', 'log_theta_0', 'gamma', 'beta', 'log_a6', 'k_plx', 'k_pm', 'log_floor', 'zp', 'crowd_plx', 'crowd_pm']
    p4, j = {}, 0
    for k in glob4:
        n = spec[k][0]; p4[k] = th4[j:j + n].copy(); j += n
    ls4 = th4[j:]; assert len(ls4) == len(lab4), 'real4c layout'
    th = np.concatenate([v for _, v in spec.values()]).astype(float)
    for k in glob4:
        th[offs[k]:offs[k] + spec[k][0]] = p4[k]
    d4 = dict(zip(lab4, ls4)); med_oc = np.median([v for l, v in d4.items() if l.startswith('oc_')]); med_o = np.median([v for l, v in d4.items() if not l.startswith('oc_')])
    new = [l for l in labels if l not in d4]
    th[ng:] = [d4.get(l, med_oc if l.startswith('oc_') else med_o) for l in labels]
    V.log(f'start: real4c parameters by name; {len(labels) - len(new)} sigma_int labels from real4c, {len(new)} new ({new[:12]}...)')
    pc = json.load(open(R + 'ab_1119/prod_cand.json')); cp, cx = pc['cand_pm'], pc['cand_plx']
    kpm, kplx = offs['k_pm'], offs['k_plx']
    if 'xmp' in spec:
        th[offs['xmp']] = cp['x_mp']; th[offs['xmp'] + 1] = cx['x_mp']
        th[kpm] -= cp['x_mp'] * cp['mp_mean']; th[kplx] -= cx['x_mp'] * cx['mp_mean']
    if 'xgr' in spec:
        th[offs['xgr']] = cp['x_gr']; th[kpm] -= cp['x_gr'] * cp['gr_mean']
    if 'c5g' in spec:
        c = np.asarray(cp['c5G']['coef']); m = np.asarray(cp['c5G']['mean']); assert np.allclose(cp['c5G']['knots'], V.S16_C5G)
        th[offs['c5g']:offs['c5g'] + V.P5.shape[1]] = V.P5.T @ c
        th[kpm] += c.mean() - m @ c; th[kpm + 3] -= c.mean()
    if 'cgg' in spec:
        c = np.asarray(cp['cgG']['coef']); m = np.asarray(cp['cgG']['mean']); assert np.allclose(cp['cgG']['knots'], V.S16_CGG)
        z = V.PC.T @ c; cs = c - V.PC @ z; A = np.c_[np.ones(len(c)), V.greville(V.S16_CGG)]
        ab, *_ = np.linalg.lstsq(A, cs, rcond=None); assert np.allclose(A @ ab, cs, atol=1e-10)
        th[offs['cgg']:offs['cgg'] + V.PC.shape[1]] = z
        th[offs['crowd_pm']] += ab[0] + 19.0 * ab[1] - m @ c; th[offs['crowd_pm'] + 1] += ab[1]
    if 'beta3' in spec:
        th[offs['beta3']:offs['beta3'] + 2] = p4['beta'][1]
    if 'oc_hyp' in spec:
        th[offs['oc_hyp']] = np.log(1.3); th[offs['oc_hyp'] + 1] = np.log(0.5)
    return th, d4


def fisher_new(th):
    """diagonal-noise Fisher matrix of the new NOISE blocks (xmp, xgr, c5g, cgg, qcls) at th, summed over patches (numpy)"""
    p = V.unpack(th, spec); blk = [k for k in ('xmp', 'xgr', 'c5g', 'cgg', 'qcls') if k in spec]
    idx = np.concatenate([np.arange(offs[k], offs[k] + spec[k][0]) for k in blk]) if blk else np.zeros(0, int)
    F = np.zeros((len(idx), len(idx)))
    pos = {k: offs[k] - offs[blk[0]] for k in blk} if blk else {}
    # contiguous? (blocks are consecutive in the spec); map to local columns
    loc = {}; c0 = 0
    for k in blk:
        loc[k] = c0; c0 += spec[k][0]
    L = lambda k: np.asarray(V.chol3(np.asarray(p[k])))
    Bs, Bv, Bl = [L(k) @ L(k).T for k in ('Ls', 'Lv', 'Ll')]
    for P in patches:
        n0 = P['n0']; G = P['G'][:n0]; g = G - 19.0; six = P['six'][:n0].astype(float); dens = P['dens'][:n0]; r1 = P['ruwe'][:n0] - 1.0
        isq = P['isq'][:n0] if 'isq' in P else np.zeros(n0); st = 1.0 - isq if V.S16_QSO == 'class' else np.ones(n0)
        gb = np.minimum(G - V.G_BRIGHT, 0.0); xm = P['xm'][:n0] if 'xm' in P else np.zeros(n0)
        lk = lambda v: v[0] + v[1] * g + v[2] * dens + v[3] * six + v[4] * r1 + v[5] * gb
        lkp, lkx = lk(p['k_pm']), lk(p['k_plx'])
        if V.S16_QSO == 'class':
            q = p['qcls']; lkp = lkp + (q[1] - p['k_pm'][4]) * isq * r1; lkx = lkx + (q[0] - p['k_plx'][4]) * isq * r1
        if 'xmp' in spec:
            lkp = lkp + p['xmp'][0] * st * xm; lkx = lkx + p['xmp'][1] * st * xm
        if 'xgr' in spec:
            lkp = lkp + p['xgr'][0] * st * g * r1
        if 'c5g' in spec:
            lkp = lkp + P['B5'][:n0] @ p['c5g']
        kp2, kx2 = np.exp(2 * lkp), np.exp(2 * lkx); C = P['C'][:n0]
        ecr = p['crowd_pm'][0] + p['crowd_pm'][1] * g + (P['Bc'][:n0] @ p['cgg'] if 'cgg' in spec else 0.0)
        crpm = (np.exp(ecr) * dens)**2; crx = (np.exp(p['crowd_plx'][0] + p['crowd_plx'][1] * g) * dens)**2
        fl = np.exp(p['log_floor']); a6 = np.where(P['six'][:n0], np.exp(p['log_a6'][0]), 1.0)
        amp = np.stack([np.exp(p['beta'][0] * g), np.exp(p['beta'][1] * g), np.exp(p['beta'][1] * g)], 1) * a6[:, None]
        d2 = np.exp(2 * p['gamma'][0] * dens)
        Kd = amp**2 * (np.diag(Bs)[None] * d2[:, None] + np.diag(Bv)[None] + np.diag(Bl)[None])
        Vx = kx2 * C[:, 0, 0] + fl[0]**2 + crx + Kd[:, 0]
        Vp = [kp2 * C[:, c, c] + fl[1]**2 + crpm + Kd[:, c] for c in (1, 2)]
        m = P['m'][:n0]
        D = {}   # (component) -> (n0, nloc) dV
        dx = np.zeros((n0, len(idx))); dp = [np.zeros((n0, len(idx))) for _ in (1, 2)]
        def put(k, j, fx, fp):
            col = loc[k] + j
            dx[:, col] = fx; dp[0][:, col] = fp[0]; dp[1][:, col] = fp[1]
        z0 = np.zeros(n0)
        tk = lambda c: 2 * kp2 * C[:, c, c]
        if 'xmp' in spec:
            put('xmp', 0, z0, [tk(1) * st * xm, tk(2) * st * xm]); put('xmp', 1, 2 * kx2 * C[:, 0, 0] * st * xm, [z0, z0])
        if 'xgr' in spec:
            put('xgr', 0, z0, [tk(1) * st * g * r1, tk(2) * st * g * r1])
        if 'c5g' in spec:
            for j in range(spec['c5g'][0]):
                b = P['B5'][:n0, j]; put('c5g', j, z0, [tk(1) * b, tk(2) * b])
        if 'cgg' in spec:
            for j in range(spec['cgg'][0]):
                b = P['Bc'][:n0, j]; put('cgg', j, z0, [2 * crpm * b, 2 * crpm * b])
        if 'qcls' in spec:
            feats = [('x', isq * r1), ('p', isq * r1)] + ([('p', isq * xm), ('x', isq * xm)] if V.S16_MP else []) + ([('p', isq * g * r1)] if V.S16_GR else [])
            for j, (w, f) in enumerate(feats):
                put('qcls', j, 2 * kx2 * C[:, 0, 0] * f if w == 'x' else z0, [tk(1) * f, tk(2) * f] if w == 'p' else [z0, z0])
        F += 0.5 * (dx * (m[:, 0] / Vx**2)[:, None]).T @ dx
        for c in (0, 1):
            F += 0.5 * (dp[c] * (m[:, c + 1] / Vp[c]**2)[:, None]).T @ dp[c]
    return idx, F


if not RESUME:
    th0, d4 = start_theta()
    if os.environ.get('JOINT_START', 'v11') == 'neutral':                                        # S36: start-independence test
        th0 = np.concatenate([v for _, v in spec.values()]).astype(float); V.log('JOINT_START = neutral: param_spec initial values')
    H4 = np.load(RC + 'real4c_hess_v2b.npy'); lab4 = json.load(open(RC + 'real4c_result.json'))['labels']
    glob4n = [nm for nm in names[:ng] if nm.split('[')[0] in ('Ls', 'Lv', 'Ll', 'log_theta_s', 'log_theta_0', 'gamma', 'beta', 'log_a6', 'k_plx', 'k_pm',
                                                                 'log_floor', 'zp', 'crowd_plx', 'crowd_pm')]
    n4g = len(glob4n); assert H4.shape[0] == n4g + len(lab4)
    names4 = glob4n + [f'log_sint[{l}]' for l in lab4]; pos4 = {nm: i for i, nm in enumerate(names4)}
    mynames = names[:ng] + [f'log_sint[{l}]' for l in labels]
    H = np.zeros((npar, npar)); have = np.array([nm in pos4 for nm in mynames]); ii = np.flatnonzero(have); jj = np.array([pos4[mynames[i]] for i in ii])
    H[np.ix_(ii, ii)] = H4[np.ix_(jj, jj)]
    dl = np.diag(H4)[n4g:]; medl = np.median(dl)
    for i_ in range(ng, npar):
        if not have[i_]:
            H[i_, i_] = medl
    idx, F = fisher_new(th0)
    if len(idx):
        H[np.ix_(idx, idx)] = F
    if 'beta3' in spec:
        for j in range(2):
            H[offs['beta3'] + j, offs['beta3'] + j] = H4[pos4['beta[1]'], pos4['beta[1]']] / 3.0
    if 'oc_hyp' in spec:
        noc = int(np.isfinite(V.OC_LSV).sum()); H[offs['oc_hyp'], offs['oc_hyp']] = noc / 0.25; H[offs['oc_hyp'] + 1, offs['oc_hyp'] + 1] = 2.0 * noc
    np.savez(V.OUT + f'{TAG}_start.npz', theta0=th0, H=H, names=np.array(mynames))
    V.log(f'{TAG}: {npar} parameters ({ng} global, {len(labels)} sigma_int); new-block Fisher diag ' +
          ', '.join(f'{names[i]} {H[i, i]:.3g}' for i in idx[:8]) + ' ...')
    th_start = th0
else:
    S = np.load(V.OUT + f'{TAG}_start.npz'); H = S['H']; th0 = S['theta0']
    th_start = np.load(V.OUT + f'{TAG}_theta.npy'); assert len(th_start) == npar == len(th0)
    V.log(f'{TAG}: RESUME from {TAG}_theta.npy (checkpoint), preconditioner from {TAG}_start.npz')
obj = SH.objective(patches, spec, V.OUT)
lam, U = np.linalg.eigh(0.5 * (H + H.T)); s = 1 / np.sqrt(np.maximum(np.abs(lam), LMIN)); M = U * s
V.log(f'{TAG}: preconditioner eigenvalues {lam[0]:.3g} ... {lam[-1]:.3g}, {int((lam < 0).sum())} negative, {int((np.abs(lam) < LMIN).sum())} below |{LMIN}|')


def fz(z):
    v, g = obj(th_start + M @ z)
    return v, M.T @ g


t0 = time.time(); it = [0]; v0, g0 = fz(np.zeros(npar))
V.log(f'{TAG}: start -ll {v0:.2f}, one evaluation {time.time() - t0:.1f} s (incl. compile); worker RSS {obj.rss_gb():.1f} GB')
v1, g1 = fz(np.zeros(npar))
if v1 != v0 or not np.array_equal(g1, g0):
    raise SystemExit(f'{TAG}: objective not deterministic at the start (|dv| {abs(v1 - v0):.3g}, |dg|max {np.abs(g1 - g0).max():.3g})')
V.log(f'{TAG}: repeat evaluation bit-identical (|grad_z| {np.linalg.norm(g0):.4g})')
if MAXITER == 0:
    obj.close(); V.log('=== START EVAL DONE'); sys.exit()


def cb(z):
    it[0] += 1
    if it[0] % 5 == 0:
        np.save(V.OUT + f'{TAG}_theta.npy', th_start + M @ z)
        v, g = fz(z)
        V.log(f'{TAG}: iter {it[0]}, -ll {v:.2f}, |grad_z| {np.linalg.norm(g):.3g} ({(time.time() - t0) / 60:.1f} min)')


res = minimize(fz, np.zeros(npar), jac=True, method='L-BFGS-B', callback=cb, options=dict(maxiter=MAXITER))
th = th_start + M @ res.x
V.log(f'{TAG}: {res.message}; -ll {res.fun:.2f} (Δ vs start {v0 - res.fun:.2f}); {res.nit} iterations, '
      f'|grad_z| {np.linalg.norm(res.jac):.3g}, {(time.time() - t0) / 60:.1f} min')
np.save(V.OUT + f'{TAG}_theta.npy', th)
s_ = V.summary(th, spec); pp = V.unpack(th, spec)
for k in ('xmp', 'xgr', 'c5g', 'cgg', 'qcls', 'beta3', 'oc_hyp'):
    if k in spec:
        s_[k] = np.asarray(pp[k]).round(5).tolist()
json.dump(dict(fit=s_, nll=float(res.fun), labels=labels, names=names, sint_mas=np.exp(pp['log_sint']).tolist(), s16=V.S16),
          open(V.OUT + f'{TAG}_result.json', 'w'), indent=1)
obj.close()
V.log('=== JOINT FIT DONE')
