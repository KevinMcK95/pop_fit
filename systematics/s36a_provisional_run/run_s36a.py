"""run_s36a.py TAG [MAXITER]  (synth_1125/sys/real/s36a_provisional, 2026-11-28; PROVISIONAL S36a shakedown, NOT the M0 law)
Runs the UNCHANGED src_s36c6_ullog/fit_s16.py (production fitting path: sharded workers, preconditioned L-BFGS-B, v1.1 start = real4c theta + PROD-CAND, checkpoints) with two caller-set
module inputs the engine needs, injected by wrapping joint_fit_v4.load_patches (no source edit):
  C2_FGMM  (before the patches are built): fg_id -> (log w, m, S) in engine order (plx, pmra, pmdec), from RUN_DIR/fgmm_by_fgid.json (pop order pmra, pmdec, parallax);
  SDP_MU / SDP_SD (after the labels are known): mu_log / sd_log of real/sdisp_prior_v3.csv (sha ea27a0dd...) per sigma_int label; hard error on a missing or non-finite row.
Environment (set by lane8.sh): JOINT_OUT = RUN_DIR (inputs + outputs), JOINT_S16 = cfg_s36a_c2fi_sdisp.json, JOINT_NDEV = 1, JOINT_CPUS = worker CPUs."""
import os, sys, json, hashlib, runpy, numpy as np, pandas as pd
R = '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/dev_1123/'; SRC = R + 'src_s36c6_ullog/'; PRIOR = R + 'synth_1125/sys/real/sdisp_prior_v3.csv'
SHA_PRIOR = 'ea27a0dda0d4f3333194dd31f0f6874f822c4590d7966908cedf1300b635e16c'
if hashlib.sha256(open(PRIOR, 'rb').read()).hexdigest() != SHA_PRIOR: raise SystemExit('sdisp_prior_v3.csv sha differs')
for e in ('JOINT_OUT', 'JOINT_S16', 'JOINT_CPUS'):
    if not os.environ.get(e): raise SystemExit(f'{e} not set')
sys.path.insert(0, SRC); sys.dont_write_bytecode = True
import joint_fit_v4 as V
assert V.S36_C2 and V.S36_C2FI and V.S36_SINTPRIOR and not V.S36_TRUNC and not V.S36_SINTHIER and V.C2FI_K == 6, 'config flags'
assert os.path.dirname(os.path.abspath(V.__file__)) == SRC.rstrip('/'), V.__file__
o = [2, 0, 1]
FG = json.load(open(V.OUT + 'fgmm_by_fgid.json'))
PT = pd.read_csv(PRIOR).set_index('sys')
_orig = V.load_patches
def load_patches(*a, **k):
    V.C2_FGMM.clear()
    for i, q in FG.items():
        if q['order'] != 'pmra,pmdec,parallax': raise SystemExit('GMM order')
        w = np.asarray(q['w'], float); w = w / w.sum(); V.C2_FGMM[int(i)] = (np.log(w), np.asarray(q['m'], float)[:, o], np.asarray(q['S'], float)[:, o][:, :, o])
    V.log(f's36a: C2_FGMM set for {len(V.C2_FGMM)} systems')
    patches, labels = _orig(*a, **k)
    miss = [l for l in labels if l not in PT.index or not (np.isfinite(PT.loc[l, 'mu_log']) and np.isfinite(PT.loc[l, 'sd_log']) and PT.loc[l, 'sd_log'] > 0)]
    if miss: raise SystemExit(f's36a: sigma_int labels without a finite v3 prior: {miss}')
    V.SDP_MU = PT.loc[labels, 'mu_log'].to_numpy(float); V.SDP_SD = PT.loc[labels, 'sd_log'].to_numpy(float); V.SDP_HN_S = None
    V.log(f's36a: SDP prior set for {len(labels)} labels from sdisp_prior_v3.csv (types {PT.loc[labels, "prior_type"].value_counts().to_dict()})')
    return patches, labels
V.load_patches = load_patches
sys.argv = [SRC + 'fit_s16.py'] + sys.argv[1:]
runpy.run_path(SRC + 'fit_s16.py', run_name='__main__')
