"""compare_s36a.py TAG  (synth_1125/sys/real/s36a_provisional, 2026-11-28; PROVISIONAL S36a shakedown vs v1.1; ANALYSIS ONLY, cores 88-95; env JOINT_OUT=fit_all/, JOINT_S16=cfg)
Inputs: fit_all/<TAG>_theta.npy (fit), <TAG>_start.npz (theta0 = the v1.1 start: real4c + PROD-CAND = freeze_v3j2cand_1.1 law), <TAG>_hess.npz (hess_s36a.py), the same patches (rebuilt, same code).
(1) per-star noise law on the fitted rows (members, quasars): log k_pm, log k_plx (all terms: k0-k5, multi-peak, G x RUWE, 5p G spline), crowding sd (pm, plx), fit - v1.1 (x100 log);
    means by G bin x class (GC / dSph / UFD / LG_far / QSO) and by Galactic hemisphere x class (never pooled), s.e. by the delta method from cov_gg (bin means are linear in the law
    coefficients), pull = change / s.e.; reference star (5p, n10 0, RUWE 1, no multi-peak) at G 17 / 19 / 20 / 20.8.
(2) sigma_int per system: fit vs the pop fits' own sigma_int (sint_old, build/cur2) and vs the v1.1 / real4c start; s.e. 1 / sqrt(H_ss) (posterior, conditional); per type median and pull mu / sd.
(3) curvature census at the fit: likelihood curvature = H_ss - prior curvature (1 / sd_log^2 + 1/9 weak production prior); prior weight; cross-tab with the 11-27 census (real/curv_real.csv: constrained
    if curvature >= 30 at the v1.1 law; real/prior_effect_v2.csv: prior_dominated).
Type rule (stated): GC = prior-table cls GC; dwarfs: LVD distance > 300 kpc -> LG_far, else M_V > -7.7 -> UFD, else dSph.
Writes out_<TAG>_*.csv and figs/s36a_*.png (new files)."""
import os, sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/home/jupyter-kmckinnon/data_bootes/bp3m/pop_fit_review/dev_1123/'; SRC = R + 'src_s36c6_ullog/'; RL = R + 'synth_1125/sys/real/'; D = RL + 's36a_provisional/'
TAG = sys.argv[1]; sys.path.insert(0, SRC); sys.dont_write_bytecode = True
import joint_fit_v4 as V
o = [2, 0, 1]; FG = json.load(open(V.OUT + 'fgmm_by_fgid.json'))
for i, q in FG.items():
    w = np.asarray(q['w'], float); w = w / w.sum(); V.C2_FGMM[int(i)] = (np.log(w), np.asarray(q['m'], float)[:, o], np.asarray(q['S'], float)[:, o][:, :, o])
patches, labels = V.load_patches(None, 300, 400, (), 5.0)
spec = V.param_spec(len(labels)); names = [f'{k}[{i}]' for k, (n, _) in spec.items() for i in range(n)]
offs, i = {}, 0
for k, (n, _) in spec.items():
    offs[k] = i; i += n
ng = i - len(labels)
th1 = np.load(V.OUT + f'{TAG}_theta.npy'); th0 = np.load(V.OUT + f'{TAG}_start.npz')['theta0']; HZ = np.load(V.OUT + f'{TAG}_hess.npz'); C = HZ['cov_gg']; ok = HZ['idx_ok']
assert list(HZ['labels']) == labels and np.array_equal(HZ['theta'], th1)
Cz = np.where(np.isfinite(C), C, 0.0)
PT = pd.read_csv(RL + 'sdisp_prior_v3.csv').set_index('sys')
L = pd.read_csv('/home/jupyter-kmckinnon/data_bootes/bp3m/local_volume_database/data/comb_all.csv').drop_duplicates('key').set_index('key')
def typ(s):
    if PT.loc[s, 'cls'] == 'GC': return 'GC'
    l = L.loc[s]; return 'LG_far' if l.distance > 300 else ('UFD' if l.M_V > -7.7 else 'dSph')
TY = {s: typ(s) for s in labels}
ST = pd.read_parquet(V.OUT + 'stars_own.parquet', columns=['sys', 'ra', 'dec', 'sint_old']); so = ST.groupby('sys').sint_old.first()
cen = ST.groupby('sys')[['ra', 'dec']].median()
def gal_b(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec); dp, ap = np.radians(27.12825), np.radians(192.85948)
    return np.degrees(np.arcsin(np.sin(dec) * np.sin(dp) + np.cos(dec) * np.cos(dp) * np.cos(ra - ap)))
# ---------- (1) per-star design rows (law is linear in its coefficients)
blk = ['k_pm', 'k_plx', 'xmp', 'xgr', 'c5g', 'crowd_pm', 'cgg', 'crowd_plx']
rows = []
for P in patches:
    n0 = P['n0']; m = P['m'][:n0].min(1) > 0; G = P['G'][:n0]; g = G - 19.0; dens = P['dens'][:n0]; six = P['six'][:n0].astype(float); r1 = P['ruwe'][:n0] - 1.0
    gb = np.minimum(G - V.G_BRIGHT, 0.0); xm = P['xm'][:n0] if 'xm' in P else np.zeros(n0); B5 = P['B5'][:n0] if 'B5' in P else np.zeros((n0, 0)); Bc = P['Bc'][:n0] if 'Bc' in P else np.zeros((n0, 0))
    sidx = P['sidx'][:n0]; isrc = P['isrc'][:n0]
    rows.append(pd.DataFrame(dict(G=G, g=g, dens=dens, six=six, r1=r1, gb=gb, xm=xm, sidx=sidx, isrc=isrc, m=m)).join(pd.DataFrame(B5, columns=[f'B5_{j}' for j in range(B5.shape[1])])).join(pd.DataFrame(Bc, columns=[f'Bc_{j}' for j in range(Bc.shape[1])])).assign(ux=P['u'][:n0, 0], uy=P['u'][:n0, 1], uz=P['u'][:n0, 2]))
X = pd.concat(rows, ignore_index=True); X = X[X.m].reset_index(drop=True)
X['cls'] = np.where(X.sidx >= 0, [TY[labels[j]] if j >= 0 else 'QSO' for j in X.sidx], 'QSO')
X['b'] = np.degrees(np.arcsin(np.clip(X.uz, -1, 1)))      # equatorial z -> dec; convert below
X['dec'] = X.b; X['ra'] = np.degrees(np.arctan2(X.uy, X.ux)) % 360; X['b'] = gal_b(X.ra, X.dec); X['hemi'] = np.where(X.b < 0, 'b<0', 'b>0')
nB5 = sum(c.startswith('B5_') for c in X); nBc = sum(c.startswith('Bc_') for c in X)
def design(X, which):
    A = np.zeros((len(X), ng))
    if which in ('pm', 'plx'):
        k = 'k_pm' if which == 'pm' else 'k_plx'; o_ = offs[k]
        for j, c in enumerate(('one', 'g', 'dens', 'six', 'r1', 'gb')): A[:, o_ + j] = 1.0 if c == 'one' else X[c].to_numpy()
        if 'xmp' in spec: A[:, offs['xmp'] + (0 if which == 'pm' else 1)] = X.xm.to_numpy()
        if which == 'pm' and 'xgr' in spec: A[:, offs['xgr']] = (X.g * X.r1).to_numpy()
        if which == 'pm' and 'c5g' in spec: A[:, offs['c5g']:offs['c5g'] + nB5] = X[[f'B5_{j}' for j in range(nB5)]].to_numpy()
    elif which == 'crpm':
        A[:, offs['crowd_pm']] = 1.0; A[:, offs['crowd_pm'] + 1] = X.g.to_numpy()
        if 'cgg' in spec: A[:, offs['cgg']:offs['cgg'] + nBc] = X[[f'Bc_{j}' for j in range(nBc)]].to_numpy()
    elif which == 'crplx':
        A[:, offs['crowd_plx']] = 1.0; A[:, offs['crowd_plx'] + 1] = X.g.to_numpy()
    return A
dth = (th1 - th0)[:ng]
out = []
GB = [13, 15, 17, 18, 19, 19.5, 20, 20.5, 20.8, 21.6]
X['gbin'] = pd.cut(X.G, GB, right=False).astype(str)
for which in ('pm', 'plx', 'crpm', 'crplx'):
    A = design(X, which); d = A @ dth
    Xd = X.assign(d=d)
    if which.startswith('cr'): Xd = Xd[Xd.dens > 0]
    for keys, grp in (('gbin', ['cls', 'gbin']), ('hemi', ['cls', 'hemi']), ('hemi_gbin', ['cls', 'hemi', 'gbin'])):
        for kv, gdf in Xd.groupby(grp):
            if len(gdf) < 20: continue
            a = A[gdf.index].mean(0); se = float(np.sqrt(a @ Cz @ a)); dm = float(gdf.d.mean())
            out.append(dict(term=which, split=keys, **dict(zip(grp, kv if isinstance(kv, tuple) else (kv,))), n=len(gdf), d_mean_x100=100 * dm, d_median_x100=100 * float(gdf.d.median()), se_x100=100 * se, pull=dm / se if se > 0 else np.nan))
O1 = pd.DataFrame(out); O1.to_csv(D + f'out_{TAG}_law.csv', index=False)
# reference star
ref = []
for G in (17, 19, 20, 20.8):
    Xr = pd.DataFrame(dict(G=[G], g=[G - 19], dens=[0.0], six=[0.0], r1=[0.0], gb=[min(G - V.G_BRIGHT, 0)], xm=[0.0]))
    for j in range(nB5): Xr[f'B5_{j}'] = V._bsp(np.array([G], float), V.S16_C5G)[0, j] if hasattr(V, '_bsp') else np.nan
    for j in range(nBc): Xr[f'Bc_{j}'] = np.nan
    for which in ('pm', 'plx'):
        A = design(Xr, which); a = np.nan_to_num(A[0]); se = float(np.sqrt(a @ Cz @ a))
        ref.append(dict(G=G, term=which, v11=float(np.exp(a @ th0[:ng])), fit=float(np.exp(a @ th1[:ng])), d_x100=100 * float(a @ dth), se_x100=100 * se, pull=float(a @ dth) / se))
O0 = pd.DataFrame(ref); O0.to_csv(D + f'out_{TAG}_refstar.csv', index=False)
# ---------- (2) sigma_int, (3) census
ls = offs['log_sint']; Hss = HZ['H_ss']; sdp = PT.loc[labels, 'sd_log'].to_numpy(float); pc = 1 / sdp**2 + 1 / 9.0
S = pd.DataFrame(dict(sys=labels, type=[TY[s] for s in labels], prior_type=PT.loc[labels, 'prior_type'].to_numpy(), sint_fit=np.exp(th1[ls:]), sint_v11start=np.exp(th0[ls:]),
                      sint_popfit=so.reindex(labels).to_numpy(float), prior_med=np.exp(PT.loc[labels, 'mu_log'].to_numpy(float)), H_post=Hss, prior_curv=pc))
S['like_curv'] = S.H_post - S.prior_curv; S['se_log'] = np.where(S.H_post > 0, 1 / np.sqrt(S.H_post.clip(lower=1e-12)), np.nan); S['prior_weight'] = (S.prior_curv / S.H_post).clip(0, 1)
S['prior_dominated'] = S.prior_weight > 0.5; S['dlog_vs_popfit_x100'] = 100 * np.log(S.sint_fit / S.sint_popfit); S['pull_vs_popfit'] = np.log(S.sint_fit / S.sint_popfit) / S.se_log
S['dlog_vs_v11start_x100'] = 100 * np.log(S.sint_fit / S.sint_v11start); S['dlog_vs_prior_x100'] = 100 * np.log(S.sint_fit / S.prior_med)
S['b'] = gal_b(cen.reindex(labels).ra.to_numpy(), cen.reindex(labels).dec.to_numpy()); S['hemi'] = np.where(S.b < 0, 'b<0', 'b>0')
c27 = pd.read_csv(RL + 'curv_real.csv').set_index('sys'); p27 = pd.read_csv(RL + 'prior_effect_v2.csv').set_index('sys')
S['curv_1127'] = c27.curvature.reindex(labels).to_numpy(); S['constrained_1127'] = S.curv_1127 >= 30; S['constrained_now'] = S.like_curv >= 30
S['prior_dominated_1127v2'] = p27.prior_dominated.reindex(labels).to_numpy() if 'prior_dominated' in p27 else np.nan
S.to_csv(D + f'out_{TAG}_sigma_int.csv', index=False)
T2 = S.groupby('type').agg(n=('sys', 'size'), dlog_popfit_med=('dlog_vs_popfit_x100', 'median'), pull_mu=('pull_vs_popfit', 'mean'), pull_sd=('pull_vs_popfit', 'std'),
                           dlog_v11_med=('dlog_vs_v11start_x100', 'median'), n_prior_dom=('prior_dominated', 'sum'), n_constrained_now=('constrained_now', 'sum'), n_constrained_1127=('constrained_1127', 'sum'))
T2.to_csv(D + f'out_{TAG}_sigma_int_by_type.csv')
pd.set_option('display.width', 250)
print('reference star (5p, n10 0, RUWE 1):'); print(O0.round(4).to_string(index=False))
print('\nlaw by class x G (x100 log; pull = change / Laplace s.e.):')
for t in ('pm', 'plx'):
    q = O1[(O1.term == t) & (O1.split == 'gbin')]; print(f'-- k_{t}'); print(q.pivot(index='gbin', columns='cls', values='d_mean_x100').round(2).to_string()); print(q.pivot(index='gbin', columns='cls', values='pull').round(1).to_string())
    print(f'   pull mu {q.pull.mean():+.2f} sd {q.pull.std():.2f} over {len(q)} class x G cells')
print('\nper region (Galactic hemisphere x class):'); q = O1[O1.split == 'hemi']; print(q[['term', 'cls', 'hemi', 'n', 'd_mean_x100', 'se_x100', 'pull']].round(3).to_string(index=False))
for t in ('pm', 'plx', 'crpm', 'crplx'):
    qq = O1[(O1.term == t) & (O1.split == 'hemi_gbin')]
    if len(qq): print(f'   {t} hemi x class x G cells: pull mu {qq.pull.mean():+.2f} sd {qq.pull.std():.2f} (n {len(qq)})')
print('\nsigma_int by type:'); print(T2.round(3).to_string())
print(f'\ncensus: prior-dominated now {int(S.prior_dominated.sum())} / {len(S)}; likelihood-constrained (curv >= 30) now {int(S.constrained_now.sum())} vs 11-27 {int(S.constrained_1127.sum())}')
print(pd.crosstab(S.constrained_1127, S.constrained_now, rownames=['constrained 11-27'], colnames=['constrained now']).to_string())
if S.prior_dominated_1127v2.notna().any(): print(pd.crosstab(S.prior_dominated_1127v2, S.prior_dominated, rownames=['prior-dom 11-27 (v2)'], colnames=['prior-dom now (v3)']).to_string())
# ---------- figures
cols = {'GC': '#1f77b4', 'dSph': '#2ca02c', 'UFD': '#d62728', 'LG_far': '#9467bd', 'QSO': '#7f7f7f'}
fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
for r, split in enumerate(('gbin',)):
    for c, t in enumerate(('pm', 'plx')):
        q = O1[(O1.term == t) & (O1.split == 'gbin')]
        for cl, g_ in q.groupby('cls'):
            x = [float(s.split(',')[0][1:]) for s in g_.gbin]; ii = np.argsort(x)
            ax[0, c].errorbar(np.array(x)[ii] + 0.05 * list(cols).index(cl), g_.d_mean_x100.to_numpy()[ii], g_.se_x100.to_numpy()[ii], fmt='o-', ms=3, color=cols[cl], label=cl)
        ax[0, c].axhline(0, color='k', lw=0.6); ax[0, c].set_title(f'log k_{t}: S36a provisional - v1.1 (x100), by class', fontsize=9); ax[0, c].set_xlabel('G bin start'); ax[0, c].legend(fontsize=7)
for c, t in enumerate(('pm', 'plx')):
    q = O1[(O1.term == t) & (O1.split == 'hemi_gbin')]
    for (cl, he), g_ in q.groupby(['cls', 'hemi']):
        x = [float(s.split(',')[0][1:]) for s in g_.gbin]; ii = np.argsort(x)
        ax[1, c].plot(np.array(x)[ii], g_.d_mean_x100.to_numpy()[ii], 'o-' if he == 'b<0' else 's--', ms=3, color=cols[cl], label=f'{cl} {he}')
    ax[1, c].axhline(0, color='k', lw=0.6); ax[1, c].set_title(f'log k_{t} change per Galactic hemisphere x class (never pooled)', fontsize=9); ax[1, c].set_xlabel('G bin start'); ax[1, c].legend(fontsize=6, ncol=2)
fig.tight_layout(); fig.savefig(D + f'../../figs/s36a_law_vs_v11.png', dpi=110)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for t, g_ in S.groupby('type'):
    ax[0].errorbar(g_.sint_popfit, g_.sint_fit, yerr=g_.sint_fit * g_.se_log, fmt='o', ms=3, color=cols[t], label=t)
lim = [S[['sint_popfit', 'sint_fit']].min().min() * 0.8, S[['sint_popfit', 'sint_fit']].max().max() * 1.2]; ax[0].plot(lim, lim, 'k:', lw=0.8); ax[0].set_xscale('log'); ax[0].set_yscale('log')
ax[0].set_xlabel('pop-fit sigma_int (mas/yr)'); ax[0].set_ylabel('S36a provisional sigma_int'); ax[0].legend(fontsize=7); ax[0].set_title('sigma_int per system', fontsize=9)
for t, g_ in S.groupby('type'): ax[1].scatter(g_.prior_weight, g_.pull_vs_popfit, s=10, color=cols[t], label=t)
ax[1].axhline(0, color='k', lw=0.6); ax[1].set_xlabel('prior weight (prior curv / posterior curv)'); ax[1].set_ylabel('pull vs pop fit'); ax[1].set_title('pull (fit - pop fit) / s.e.', fontsize=9)
ax[2].scatter(np.clip(S.curv_1127, 0.1, None), np.clip(S.like_curv, 0.1, None), s=10, c=[cols[t] for t in S.type]); ax[2].set_xscale('log'); ax[2].set_yscale('log')
ax[2].axvline(30, color='0.5', lw=0.6); ax[2].axhline(30, color='0.5', lw=0.6); ax[2].plot([0.1, 1e6], [0.1, 1e6], 'k:', lw=0.8)
ax[2].set_xlabel('likelihood curvature 11-27 (v1.1 law, pop-fit sigma)'); ax[2].set_ylabel('likelihood curvature at the S36a fit'); ax[2].set_title('curvature census (30 = constrained)', fontsize=9)
fig.tight_layout(); fig.savefig(D + f'../../figs/s36a_sigma_int_census.png', dpi=110)
print('\nwrote out_* csv and figs/s36a_law_vs_v11.png, figs/s36a_sigma_int_census.png'); print('=== COMPARE DONE')
