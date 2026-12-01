"""eval_s16.py (gaia-sys instance 3, 2026-11-18, S16 self-tests).
  zero      : one sharded evaluation at JOINT_OUT/jcvs_theta.npy (published real4c layout) mapped into the S16 layout with every new block at its
              neutral value (x_mp = x_gr = c5g = cgg = qcls = 0, beta3 = beta_pm); on the published inputs with qso_features 'stars' and no caps this
              must equal the published -ll (-1640593.0085) to rounding - checks the option wiring.
  gradcheck : in-process single-device value + gradient on the first NP patches (smallest buckets excluded) at a perturbed S16 start; central finite
              differences of the value for every NEW parameter (+ a few published ones); prints max relative error.
Usage: JOINT_OUT=<dir>/ JOINT_S16=<cfg> [JOINT_CPUS=...] python -I eval_s16.py zero|gradcheck [NP]"""
import os, sys, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_fit_v4 as V
MODE = sys.argv[1]
patches, labels = V.load_patches(None, 300, 400, (), 5.0)
spec = V.param_spec(len(labels)); offs, i = {}, 0
for k, (n, _) in spec.items():
    offs[k] = i; i += n
npar = i; ng = npar - len(labels)
th4 = np.load(V.OUT + 'jcvs_theta.npy'); lab4 = json.load(open(V.OUT + 'jcvs_labels.json'))
if MODE == 'zero':
    assert lab4 == labels, 'labels differ from the published layout (zero test needs the published inputs)'
glob4 = ['Ls', 'Lv', 'Ll', 'log_theta_s', 'log_theta_0', 'gamma', 'beta', 'log_a6', 'k_plx', 'k_pm', 'log_floor', 'zp', 'crowd_plx', 'crowd_pm']
th = np.concatenate([v for _, v in spec.values()]).astype(float); j = 0
for k in glob4:
    n = spec[k][0]; th[offs[k]:offs[k] + n] = th4[j:j + n]; j += n
th[ng:] = th4[j:] if lab4 == labels else np.log(0.05)
for k in ('xmp', 'xgr', 'c5g', 'cgg', 'qcls'):
    if k in spec:
        th[offs[k]:offs[k] + spec[k][0]] = 0.0
if 'beta3' in spec:
    th[offs['beta3']:offs['beta3'] + 2] = th[offs['beta'] + 1]
if MODE == 'zero':
    import shard_objective as SH
    obj = SH.objective(patches, spec, V.OUT); t0 = time.time(); v, g = obj(th)
    V.log(f'eval_s16 zero: S16 {V.S16}; -ll {v:.4f} (published -1640593.0085; diff {v + 1640593.0085:+.6f}); |grad| {np.linalg.norm(g):.4g}; {time.time() - t0:.0f}s; RSS {obj.rss_gb():.1f} GB')
    obj.close(); V.log('=== EVAL S16 DONE')
elif MODE == 'gradcheck':
    import jax, jax.numpy as jnp
    NP = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    rng = np.random.default_rng(5)
    sub = [P for P in patches if P['n0'] >= 100][:NP]
    keys = ['u', 'G', 'six', 'dens', 'r', 'm', 'C', 'H', 'F', 'padcol', 'sidx', 'zpflag', 'isrc', 'sfix', 'ruwe'] + V.extra_keys()
    sub = [{k: jnp.asarray(P[k]) for k in keys} for P in sub]
    f = jax.jit(jax.value_and_grad(lambda t, P: V.patch_ll(V.unpack(t, spec), P)))
    def vg(t):
        v = 0.0; g = np.zeros(npar)
        for P in sub:
            a, b = f(jnp.asarray(t), P); v += float(a); g += np.asarray(b)
        return v, g
    th = th.copy()
    for k in ('xmp', 'xgr', 'c5g', 'cgg', 'qcls', 'beta3'):
        if k in spec:
            th[offs[k]:offs[k] + spec[k][0]] += rng.normal(0, 0.05, spec[k][0])
    v0, g0 = vg(th); h = 1e-5; worst = 0.0
    check = [n_ for k in ('xmp', 'xgr', 'c5g', 'cgg', 'qcls', 'beta3') if k in spec for n_ in range(offs[k], offs[k] + spec[k][0])]
    check += [offs['k_pm'] + 4, offs['crowd_pm'], offs['beta'] + 1]
    for c in check:
        e = np.zeros(npar); e[c] = h
        fd = (vg(th + e)[0] - vg(th - e)[0]) / (2 * h); rel = abs(fd - g0[c]) / max(abs(fd), abs(g0[c]), 1e-3)
        worst = max(worst, rel); V.log(f'gradcheck {c} ({[k for k in offs if offs[k] <= c][-1]}): analytic {g0[c]:+.6e}  fd {fd:+.6e}  rel {rel:.2e}')
    V.log(f'gradcheck: {len(sub)} patches, {len(check)} parameters, max relative error {worst:.2e}'); V.log('=== GRADCHECK DONE')
