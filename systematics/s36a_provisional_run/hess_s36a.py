"""hess_s36a.py TAG  (synth_1125/sys/real/s36a_provisional, 2026-11-28; PROVISIONAL S36a shakedown; run by lane8b.sh AFTER the fit, same cores / env as lane8)
Laplace curvature at the fitted theta (<TAG>_theta.npy) of the FULL objective (likelihood + production prior_vg incl. the v3 sigma_int prior), unchanged engine via the same wrapper set-up as run_s36a.py:
  * global block: central differences of the full gradient along each global parameter (step 0.05 / sqrt(H_pre_jj), H_pre = the fit's start preconditioner) -> H_gg and H_sg;
  * sigma_int block: diagonal (each star patch holds one system) from ONE central difference with every log sigma_int moved together (2 evaluations);
  * cov_gg = inv(H_gg - H_gs diag(H_ss)^-1 H_sg) over the identified global parameters (FIXED / zero-curvature ones dropped and listed).
Writes <TAG>_hess.npz (H_gg, H_sg, H_ss, cov_gg, names, steps, idx_ok)."""
import os, sys, json, hashlib, numpy as np, pandas as pd, time
R = '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/dev_1123/'; SRC = R + 'src_s36c6_ullog/'; PRIOR = R + 'synth_1125/sys/real/sdisp_prior_v3.csv'
TAG = sys.argv[1]
if hashlib.sha256(open(PRIOR, 'rb').read()).hexdigest() != 'ea27a0dda0d4f3333194dd31f0f6874f822c4590d7966908cedf1300b635e16c': raise SystemExit('prior sha')
sys.path.insert(0, SRC); sys.dont_write_bytecode = True
import joint_fit_v4 as V
assert V.S36_C2 and V.S36_C2FI and V.S36_SINTPRIOR
o = [2, 0, 1]; FG = json.load(open(V.OUT + 'fgmm_by_fgid.json')); PT = pd.read_csv(PRIOR).set_index('sys')
for i, q in FG.items():
    w = np.asarray(q['w'], float); w = w / w.sum(); V.C2_FGMM[int(i)] = (np.log(w), np.asarray(q['m'], float)[:, o], np.asarray(q['S'], float)[:, o][:, :, o])
patches, labels = V.load_patches(None, 300, 400, (), 5.0)
V.SDP_MU = PT.loc[labels, 'mu_log'].to_numpy(float); V.SDP_SD = PT.loc[labels, 'sd_log'].to_numpy(float); V.SDP_HN_S = None
import shard_objective as SH
spec = V.param_spec(len(labels)); names = [f'{k}[{i}]' for k, (n, _) in spec.items() for i in range(n)]
offs, i = {}, 0
for k, (n, _) in spec.items():
    offs[k] = i; i += n
npar = i; ng = npar - len(labels)
th = np.load(V.OUT + f'{TAG}_theta.npy'); S0 = np.load(V.OUT + f'{TAG}_start.npz'); Hp = S0['H']; assert len(th) == npar
obj = SH.objective(patches, spec, V.OUT); t0 = time.time()
v0, g0 = obj(th); V.log(f'hess: base -ll {v0:.3f}, |g| {np.linalg.norm(g0):.3g}, {time.time() - t0:.0f} s')
steps = 0.05 / np.sqrt(np.maximum(np.diag(Hp)[:ng], 1.0)); Hcol = np.zeros((npar, ng))
for j in range(ng):
    e = np.zeros(npar); e[j] = steps[j]; vp, gp = obj(th + e); vm, gm = obj(th - e); Hcol[:, j] = (gp - gm) / (2 * steps[j])
    if j % 10 == 0: V.log(f'hess: column {j + 1}/{ng} {names[j]} H_jj {Hcol[j, j]:.4g} ({(time.time() - t0) / 60:.1f} min)')
h = 1e-3; e = np.zeros(npar); e[ng:] = h; vp, gp = obj(th + e); vm, gm = obj(th - e); Hss = (gp - gm)[ng:] / (2 * h)
Hgg = 0.5 * (Hcol[:ng] + Hcol[:ng].T); Hsg = Hcol[ng:]
ok = np.abs(np.diag(Hgg)) > 1e-6 * np.abs(np.diag(Hgg)).max()
Hs = np.where(Hss > 0, Hss, np.nan)
Sch = Hgg - (Hsg.T / np.where(np.isfinite(Hs), Hs, np.inf)[None, :]) @ Hsg
C = np.full((ng, ng), np.nan); ii = np.flatnonzero(ok); C[np.ix_(ii, ii)] = np.linalg.inv(Sch[np.ix_(ii, ii)])
ev = np.linalg.eigvalsh(Sch[np.ix_(ii, ii)])
V.log(f'hess: dropped (zero curvature) {[names[j] for j in np.flatnonzero(~ok)]}; Schur eigenvalues {ev[0]:.3g} .. {ev[-1]:.3g} ({int((ev <= 0).sum())} <= 0); H_ss <= 0: {int((Hss <= 0).sum())}')
np.savez(V.OUT + f'{TAG}_hess.npz', H_gg=Hgg, H_sg=Hsg, H_ss=Hss, cov_gg=C, names=np.array(names), steps=steps, idx_ok=ok, labels=np.array(labels), theta=th)
obj.close(); V.log(f'=== HESS DONE {(time.time() - t0) / 60:.1f} min')
