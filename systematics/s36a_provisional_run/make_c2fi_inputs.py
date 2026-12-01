"""make_c2fi_inputs.py BASE_DIR RUN_DIR  (synth_1125/sys/real/s36a_provisional, 2026-11-28; PROVISIONAL S36a shakedown, user-approved 11-28; NOT the M0 law)
BASE_DIR = output of the UNCHANGED c2engine make_c2_inputs.py (build/cur2 stars, P0 >= 0.5, P >= 1e-6, --qso s16/in_all/stars_qso.parquet = full CRF3 set).
Adds the c3_fi columns the engine needs (c2_fi): c2y_plx / c2y_pmra / c2y_pmdec = the row's observed (corrected) astrometry (plx, pmra, pmdec of stars_own), fg_id = index of the system in
the sorted system list; writes RUN_DIR/stars_own.parquet, RUN_DIR/stars_qso.parquet (copy), RUN_DIR/fgmm_by_fgid.json (fg_id -> system, source JSON, GMM in pop order pmra, pmdec, parallax).
GMM sources (read-only): sysprep synth/cand/fieldgmm_b.json, sys/cand/fieldgmm_extra.json, sys/cand/fieldgmm_s36a_rest.json.  Hard errors: a system without a GMM, a system in more than
one JSON, non-finite c2y, int64 / %128 / duplicate ids, a member that is also a quasar."""
import os, sys, json, shutil, hashlib, numpy as np, pandas as pd
B, O = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'; os.makedirs(O, exist_ok=True)
R = '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/dev_1123/'; H = R + 'synth_1125/sys/'
SRCS = [R + 'agents_1124/sysprep/synth/cand/fieldgmm_b.json', H + 'cand/fieldgmm_extra.json', H + 'cand/fieldgmm_s36a_rest.json']
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
T = pd.read_parquet(B + 'stars_own.parquet'); Q = pd.read_parquet(B + 'stars_qso.parquet')
GM = {}
for f in SRCS:
    for k, v in json.load(open(f)).items():
        if k in GM: raise SystemExit(f'{k}: GMM in more than one JSON ({GM[k][0]}, {f})')
        GM[k] = (os.path.basename(f), v)
SY = sorted(T.sys.unique()); miss = [s for s in SY if s not in GM]
if miss: raise SystemExit(f'systems without a field GMM: {miss}')
fid = {s: i for i, s in enumerate(SY)}
T['c2y_plx'], T['c2y_pmra'], T['c2y_pmdec'] = T.plx.astype(float), T.pmra.astype(float), T.pmdec.astype(float); T['fg_id'] = T.sys.map(fid).astype(int)
c2 = T.c2.astype(bool) if 'c2' in T else pd.Series(True, index=T.index)
if not np.isfinite(T.loc[c2, ['c2y_plx', 'c2y_pmra', 'c2y_pmdec']].to_numpy(float)).all(): raise SystemExit('non-finite c2y on a C2 row')
for nm, t in (('own', T), ('qso', Q)):
    if t.source_id.dtype != np.int64 or t.source_id.duplicated().any() or not (t.source_id % 128 == 0).all(): raise SystemExit(f'{nm}: source_id integrity')
if np.isin(T.source_id, Q.source_id).any(): raise SystemExit('a member is also a quasar (double counting)')
if (T.c2.astype(bool) != True).any(): raise SystemExit('expected every star row to be a C2 row')
for k_ in GM:
    v = GM[k_][1]
    if len(v['w']) > 6: raise SystemExit(f'{k_}: more than 6 GMM components')
T.to_parquet(O + 'stars_own.parquet', index=False); shutil.copyfile(B + 'stars_qso.parquet', O + 'stars_qso.parquet')
json.dump({str(i): dict(sys=s, src=GM[s][0], order='pmra,pmdec,parallax', **GM[s][1]) for s, i in fid.items()}, open(O + 'fgmm_by_fgid.json', 'w'))
man = dict(base=B, n_own=len(T), n_sys=len(SY), n_qso=len(Q), gmm_src_count=pd.Series([GM[s][0] for s in SY]).value_counts().to_dict(), sha_gmm_json={os.path.basename(f): sha(f) for f in SRCS},
           sha_base_own=sha(B + 'stars_own.parquet'), sha_base_qso=sha(B + 'stars_qso.parquet'), sha_own=sha(O + 'stars_own.parquet'), sha_fgmm=sha(O + 'fgmm_by_fgid.json'))
json.dump(man, open(O + 'inputs_manifest.json', 'w'), indent=1); print(json.dumps(man, indent=1)); print('=== C2FI INPUTS DONE')
