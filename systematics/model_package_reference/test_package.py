"""test_package.py — acceptance tests for the v3j2cand model package (handoff §15.0 C1/C2), schema 2 (v3j2cand 1.1).  numpy + standard library only.
  1. strict load + self-test of the package passes;
  2. NEGATIVE (kept from 1.0.0): copies of the package with one change must be REFUSED at load:
     an extra JSON key (sha256 updated, so the key guard is what refuses it), an extra cand_pm key, an unknown manifest term, an unknown
     frame id, an unknown schema_version, a tampered file (sha256 not updated), a download spec missing an input;
  2b. NEGATIVE (new in 1.1): an extra c5G / cgG key; a MISSING off_below_G / clamp_max_G / quality_terms / model_version (no defaults);
     a non-numeric edge; an unknown quality-term feature or value (ruwe 'shared' is not implemented); manifest quality_terms != params
     quality_terms; a schema-1 manifest over the schema-2 parameter file; a manifest version that does not match model_version; a
     'supersedes' block with an extra key; a missing / non-CRF3 quasar_flag; inconsistent release strings (a release version X.Y.Z with a
     STAGING / NOT FROZEN status, or a -staging version with a FROZEN status);
  2c. a copy with a CHANGED but valid rule (multi_peak stars_only) loads without the self-test and gives different quasar covariances (the
     switch works), and with the edges set to null it differs only at the edges;
  3. inputs: a missing column and a NaN RUWE for a star are hard errors; a NaN RUWE / n10 for a quasar is allowed (RUWE, n10 star-only);
     under quality_terms.multi_peak = shared a NaN ipd_frac_multi_peak for a QUASAR is a hard error (the real value is used);
  3b. edge semantics on synthetic sources: 5p G < 12.75 has the 6p c5G value (k_pm ratio 5p/6p = the k-law 6p factor only), the c5G spline is
     unchanged at G >= 12.75, and the crowding amplitude is constant for G >= 20.5; a quasar's covariance depends on its multi-peak and not
     on its RUWE / n10;
  4. download spec: every model input has a recipe; required_gaia_columns / adql_template come from the manifest;
  5. incompatible consumer terms (hst_1111_real4c_kpm, or any term calibrated on another model_id) are refused.
Copies go to WORKDIR (argument 2; default: a fresh temporary directory) and are removed afterwards.
python -I test_package.py [package_dir] [workdir]   (exit 1 on any failure)"""
import os, sys, json, shutil, hashlib, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v3j2cand as V

PKG = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else HERE)
WORK = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else tempfile.mkdtemp(prefix='v3j2cand_negtest_')
os.makedirs(WORK, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
fails = []


def check(name, ok):
    print(('PASS ' if ok else 'FAIL ') + name); ok or fails.append(name)


m = V.load(PKG)
check(f"strict load + self-test (schema {m['schema']}, version {m['manifest']['version']}; max cov rel "
      f"{max(v for k, v in m['self_test'].items() if k.startswith('cov')):.1e}, max offset {max(m['self_test'][k] for k in ('dpmra_abs', 'dpmdec_abs', 'zp_abs')):.1e})", True)
P = m['manifest']['params_file']


def variant(name, edit, update_sha=True, self_test=False, keep=False):
    d = os.path.join(WORK, name)
    shutil.rmtree(d, ignore_errors=True); shutil.copytree(PKG, d, ignore=shutil.ignore_patterns('__pycache__', 'validation'))
    touched = edit(d)
    if update_sha and touched:
        mp = os.path.join(d, 'manifest.json'); M = json.load(open(mp))
        for f in touched:
            if f in M['files']:
                M['files'][f] = sha(os.path.join(d, f))
        json.dump(M, open(mp, 'w'), indent=1)
    try:
        mm = V.load(d, self_test=self_test); refused, msg = False, ''
    except V.ModelError as ex:
        refused, msg, mm = True, str(ex), None
    if not keep:
        shutil.rmtree(d, ignore_errors=True)
    return (refused, msg, mm) if keep else (refused, msg)


def jedit(fn, key_path, value, delete=False):
    def e(d):
        p = os.path.join(d, fn); c = json.load(open(p)); o = c
        for k in key_path[:-1]:
            o = o[k]
        if delete:
            o.pop(key_path[-1])
        else:
            o[key_path[-1]] = value
        json.dump(c, open(p, 'w'), indent=1); return [fn]
    return e


def medit(fn_edit):
    def e(d):
        mp = os.path.join(d, 'manifest.json'); M = json.load(open(mp)); fn_edit(M); json.dump(M, open(mp, 'w'), indent=1); return []
    return e


def both_quality(value):          # same (possibly invalid) quality_terms in params AND manifest, sha updated
    def e(d):
        jedit(P, ['quality_terms'], value)(d)
        mp = os.path.join(d, 'manifest.json'); M = json.load(open(mp)); M['quality_terms'] = value; json.dump(M, open(mp, 'w'), indent=1)
        return [P]
    return e


def drop_ipd(M):
    M['gaia_inputs']['model_inputs'].pop('ipd_frac_multi_peak')


def add_term(M):
    M['terms'].append('cand_pm.x_new')


NEG = [  # kept from 1.0.0
    ('extra_json_term', jedit(P, ['x_new_term'], 0.1), True, 'unknown key'),
    ('extra_cand_pm_key', jedit(P, ['cand_pm', 'x_ruwe2'], 0.05), True, 'unknown key'),
    ('unknown_manifest_term', medit(add_term), True, 'model terms differ'),
    ('unknown_frame_id', jedit('manifest.json', ['frame', 'id'], 'cgb21'), False, 'unknown frame id'),
    ('unknown_schema', jedit('manifest.json', ['schema_version'], '3'), False, 'unknown schema_version'),
    ('tampered_params_no_sha', jedit(P, ['floor_pm'], 0.02), False, 'sha256 mismatch'),
    ('download_spec_missing_input', medit(drop_ipd), False, 'must cover exactly the model inputs'),
    # new in 1.1
    ('extra_c5G_key', jedit(P, ['cand_pm', 'c5G', 'clamp_max_G'], 20.5), True, 'unknown key'),
    ('extra_cgG_key', jedit(P, ['cand_pm', 'cgG', 'off_below_G'], 12.75), True, 'unknown key'),
    ('missing_off_below_G', jedit(P, ['cand_pm', 'c5G', 'off_below_G'], None, delete=True), True, 'missing required key'),
    ('missing_clamp_max_G', jedit(P, ['cand_pm', 'cgG', 'clamp_max_G'], None, delete=True), True, 'missing required key'),
    ('missing_quality_terms', jedit(P, ['quality_terms'], None, delete=True), True, 'missing required key'),
    ('missing_model_version', jedit(P, ['model_version'], None, delete=True), True, 'missing required key'),
    ('edge_not_a_number', jedit(P, ['cand_pm', 'c5G', 'off_below_G'], '12.75'), True, 'finite number or null'),
    ('edge_bool', jedit(P, ['cand_pm', 'cgG', 'clamp_max_G'], True), True, 'finite number or null'),
    ('quality_unknown_feature', both_quality({'multi_peak': 'shared', 'ruwe': 'stars_only', 'n10': 'stars_only', 'aen': 'stars_only'}), True, 'unknown key'),
    ('quality_missing_feature', both_quality({'multi_peak': 'shared', 'ruwe': 'stars_only'}), True, 'missing required key'),
    ('quality_ruwe_shared', both_quality({'multi_peak': 'shared', 'ruwe': 'shared', 'n10': 'stars_only'}), True, 'this code implements'),
    ('quality_unknown_value', both_quality({'multi_peak': 'quasar_slopes', 'ruwe': 'stars_only', 'n10': 'stars_only'}), True, 'this code implements'),
    ('quality_string_schema2', both_quality('stars_only'), True, 'must be a mapping'),
    ('quality_manifest_vs_params', jedit('manifest.json', ['quality_terms', 'multi_peak'], 'stars_only'), False, 'quality_terms differ'),
    ('schema1_manifest_on_schema2_params', jedit('manifest.json', ['schema_version'], '1'), False, 'unknown key'),
    ('version_vs_model_version', jedit('manifest.json', ['version'], '1.2.0'), False, 'does not match'),
    ('supersedes_extra_key', jedit('manifest.json', ['supersedes', 'note'], 'x'), False, 'unknown key'),
    ('missing_quasar_flag', medit(lambda M: M.pop('quasar_flag')), False, 'missing required key'),
    ('quasar_flag_other_source', jedit('manifest.json', ['quasar_flag', 'source'], 'quaia'), False, 'unknown quasar_flag source'),
    ('quasar_flag_other_table', jedit('manifest.json', ['quasar_flag', 'table'], 'milliquas'), False, 'quasar_flag table differs'),
    ('release_version_with_staging_status', medit(lambda M: M.update(version=M['version'].split('-')[0], status='STAGING - NOT FROZEN')), False, 'needs a FROZEN status'),
    ('release_version_frozen_but_staging_text', medit(lambda M: M.update(version=M['version'].split('-')[0], status='FROZEN 2026-11-20; was STAGING - NOT FROZEN')), False, 'needs a FROZEN status'),
    ('staging_version_with_frozen_status', medit(lambda M: M.update(version=M['version'].split('-')[0] + '-staging', status='FROZEN 2026-11-20')), False, 'does not say STAGING'),
]
for name, ed, upd, expect in NEG:
    refused, msg = variant(name, ed, upd)
    check(f'NEGATIVE {name}: refused ({msg[:100]})', refused and expect in msg)

# 2c. valid switches (no self-test: the table is the shared / edged law)
n = 8
G8 = np.array([10.0, 12.0, 12.7, 13.2, 20.0, 20.7, 21.3, 19.0]); qso8 = np.array([False] * 7 + [True])
base8 = dict(ra=np.linspace(10, 300, n), dec=np.linspace(-60, 60, n), phot_g_mean_mag=G8, astrometric_params_solved=np.full(n, 31),
             ruwe=np.array([1.0, 1.1, 0.9, 1.0, 1.2, 1.0, 1.0, 1.05]), ipd_frac_multi_peak=np.array([0., 1., 0., 2., 0., 3., 0., 4.]),
             n10=np.array([0., 2., 0., 5., 10., 10., 20., 0.]), is_qso=qso8, cov_pop=np.tile(np.diag([0.04, 0.04, 0.03]), (n, 1, 1)))
o0 = V.evaluate(m, base8)['cov']
r, msg, m_so = variant('switch_mp_stars_only', both_quality({'multi_peak': 'stars_only', 'ruwe': 'stars_only', 'n10': 'stars_only'}), True, keep=True)
if not r:
    o1 = V.evaluate(m_so, base8)['cov']
    check('switch multi_peak -> stars_only: loads; quasar covariance changes, stars identical',
          np.array_equal(o1[~qso8], o0[~qso8]) and not np.allclose(o1[qso8], o0[qso8], rtol=1e-6, atol=0))
else:
    check(f'switch multi_peak -> stars_only loads ({msg[:80]})', False)
shutil.rmtree(os.path.join(WORK, 'switch_mp_stars_only'), ignore_errors=True)


def null_edges(d):
    jedit(P, ['cand_pm', 'c5G', 'off_below_G'], None)(d); jedit(P, ['cand_pm', 'cgG', 'clamp_max_G'], None)(d); return [P]


r, msg, m_ne = variant('null_edges', null_edges, True, keep=True)
if not r:
    o2 = V.evaluate(m_ne, base8)['cov']
    inside = (G8 >= 12.75) & (G8 < 20.5)
    check('edges null: loads; identical inside 12.75 <= G < 20.5, different at both edges',
          np.array_equal(o2[inside], o0[inside]) and not np.allclose(o2[G8 < 12.75], o0[G8 < 12.75]) and not np.allclose(o2[G8 > 20.5], o0[G8 > 20.5]))
else:
    check(f'edges null loads ({msg[:80]})', False)
shutil.rmtree(os.path.join(WORK, 'null_edges'), ignore_errors=True)

# download spec
M = m['manifest']; gi = M['gaia_inputs']
cols = V.required_gaia_columns(m)
cover = all((gi['model_inputs'][k]['source'] == 'column' and gi['model_inputs'][k]['adql_column'] in cols) or
            (gi['model_inputs'][k]['source'] == 'derived' and gi['model_inputs'][k]['recipe'] in gi['derived']) for k in V.MODEL_INPUTS)
check(f'download spec covers every model input ({len(V.MODEL_INPUTS)} inputs; {len(cols)} ADQL columns, {len(gi["derived"])} derived)', cover and V.check_download_spec(M))
qs = {k: V.adql_template(m, k) for k in gi['templates']}
check('ADQL templates format from the manifest (no unfilled fields; n10 radius = manifest radius)',
      all('{' not in q and '}' not in q for q in qs.values()) and repr(M['n10']['radius_arcsec'] / 3600.0) in qs['n10_count'] and gi['tables']['main'] in qs['by_source_id'])
print('  example: ' + qs['by_source_id'][:160] + ' ...'); print('  n10:     ' + qs['n10_count'])
# incompatible consumer terms
for name, terms, expect_ok in [('no consumer terms', {}, True), ('hst_1111_real4c_kpm', {'hst_1111_real4c_kpm': 'v3real4c'}, False),
                               ('residual k_pm tied to v3real4c', {'kpm_residual': 'v3real4c'}, False), ('residual k_pm tied to v3j2cand', {'kpm_residual': 'v3j2cand'}, True)]:
    try:
        V.assert_compatible(m, terms); ok = True
    except V.ModelError:
        ok = False
    check(f'consumer terms: {name} -> {"accepted" if expect_ok else "refused"}', ok == expect_ok)

# inputs
qf = M['quasar_flag']
check(f"quasar flag = Gaia-CRF3 only ({qf['source']}, {qf['table']}); other quasar lists are stars ({qf['status'][:40]}...)",
      qf['source'] == 'gaia_crf3' and qf['table'] == gi['tables']['quasar'] and gi['derived']['is_qso']['template'] == 'quasar_ids')
v_, st_ = M['version'], M['status']
check(f"release strings consistent: version {v_!r}, status {st_[:40]!r}...", ('STAGING' in st_) if v_.endswith('-staging') else (st_.startswith('FROZEN') and 'STAGING' not in st_.upper()))
check(f"quality rule = manifest quality_terms ({V.quality_rule(m)})", V.quality_rule(m) == M['quality_terms'])
n = 3
base = dict(ra=np.array([10., 20., 30.]), dec=np.array([-5., 5., 40.]), phot_g_mean_mag=np.array([12.0, 17.0, 19.5]),
            astrometric_params_solved=np.array([31, 95, 31]), ruwe=np.array([1.0, 1.1, np.nan]), ipd_frac_multi_peak=np.array([0., 2., 3.]),
            n10=np.array([3., 0., np.nan]), is_qso=np.array([False, False, True]), cov_pop=np.tile(np.diag([0.01, 0.01, 0.01]), (n, 1, 1)))
o = V.evaluate(m, base)
check('inputs: quasar row with NaN RUWE / n10 evaluates (RUWE, n10 star-only)', np.isfinite(o['cov']).all() and o['zp'][2] == 0 and o['dpmra'][2] == 0)
mods = [('missing column ruwe', lambda d: d.pop('ruwe')), ('NaN RUWE for a star', lambda d: d['ruwe'].__setitem__(0, np.nan)),
        ('NaN G', lambda d: d['phot_g_mean_mag'].__setitem__(1, np.nan)), ('sol 7', lambda d: d['astrometric_params_solved'].__setitem__(0, 7)),
        ('NaN n10 for a star', lambda d: d['n10'].__setitem__(1, np.nan)), ('NaN multi-peak for a star', lambda d: d['ipd_frac_multi_peak'].__setitem__(0, np.nan))]
if V.quality_rule(m)['multi_peak'] == 'shared':
    mods.append(('NaN multi-peak for a QUASAR (multi_peak shared)', lambda d: d['ipd_frac_multi_peak'].__setitem__(2, np.nan)))
for name, mod in mods:
    d = {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in base.items()}; mod(d)
    try:
        V.evaluate(m, d); refused = False
    except V.ModelError:
        refused = True
    check(f'inputs: {name} -> hard error', refused)

# 3b. edge / rule semantics on synthetic sources (independent of the test table)
c = m['params']; e5 = m['edges']['c5G_off_below_G']; eg = m['edges']['cgG_clamp_max_G']
Gs = np.array([9.0, 10.0, 12.0, 12.5, 12.7, 12.7499, 12.75, 13.0, 15.0, 20.4, 20.5, 20.75, 21.0, 21.5])
def ev(G, sol, n10=0.0, mp=0.0, ruwe=1.0, q=False):
    N = len(G)
    return V.evaluate(m, dict(ra=np.full(N, 50.), dec=np.full(N, 10.), phot_g_mean_mag=G, astrometric_params_solved=np.full(N, sol),
                              ruwe=np.full(N, ruwe), ipd_frac_multi_peak=np.full(N, mp), n10=np.full(N, n10), is_qso=np.full(N, q),
                              cov_pop=np.tile(np.diag([1.0, 1.0, 1.0]), (N, 1, 1))))['cov']
def pieces(G, sol, n10, S):
    """noise_cov with floor and short-range term zeroed: S = I, n10 = 0 -> cov[0,0] = k_pm^2;  S = 0 -> cov[0,0] = sigma_crowd_pm^2."""
    N = len(G)
    x = V._inputs(m, dict(ra=np.full(N, 50.), dec=np.full(N, 10.), phot_g_mean_mag=G, astrometric_params_solved=np.full(N, sol),
                          ruwe=np.ones(N), ipd_frac_multi_peak=np.zeros(N), n10=np.full(N, n10), is_qso=np.zeros(N, bool), cov_pop=np.tile(S, (N, 1, 1))))
    mz = dict(m); mz['params'] = dict(c, floor_pm=0.0, floor_plx=0.0, B_short_pop=np.zeros((3, 3)))
    return V.noise_cov(mz, x)[:, 0, 0]
logk = lambda G, sol: 0.5 * np.log(pieces(G, sol, 0.0, np.eye(3)))
d56 = logk(Gs, 31) - logk(Gs, 95)
below = Gs < e5
check(f'edge c5G: 5p G < {e5} has the 6p c5G value (log k_pm 5p - 6p = -k3 exactly; max dev {np.max(np.abs(d56[below] + c["k_pm"][3])):.1e})',
      np.allclose(d56[below], -c['k_pm'][3], rtol=0, atol=1e-12))
check(f'edge c5G: the spline still acts at G >= {e5} (log k_pm 5p - 6p != -k3)', np.all(np.abs(d56[~below] + c['k_pm'][3]) > 1e-4))
gg = np.array([19.0, 20.0, 20.4, 20.5, 20.75, 21.0, 21.5, 22.0])
dcr = np.log(np.sqrt(pieces(gg, 31, 10.0, np.zeros((3, 3)))) / (np.exp(c['crowd_pm'][0] + c['crowd_pm'][1] * (gg - c['G_ref'])) * np.log1p(1.0)))
hi = gg >= eg
check(f'edge cgG: crowding G-spline term constant for G >= {eg} (max dev {np.max(np.abs(dcr[hi] - dcr[hi][0])):.1e}) and varying below',
      np.allclose(dcr[hi], dcr[hi][0], rtol=0, atol=1e-12) and np.ptp(dcr[~hi]) > 1e-3)
qa = ev(np.array([19.0]), 31, mp=2.0, q=True); qb = ev(np.array([19.0]), 31, mp=5.0, q=True)
qc = ev(np.array([19.0]), 31, mp=2.0, q=True, ruwe=1.3); qd = ev(np.array([19.0]), 31, mp=2.0, q=True, n10=30.0)
if V.quality_rule(m)['multi_peak'] == 'shared':
    check('quasar: covariance depends on multi-peak (shared)', not np.allclose(qa, qb))
check('quasar: covariance independent of RUWE and n10 (star-only)', np.array_equal(qa, qc) and np.array_equal(qa, qd))

shutil.rmtree(WORK, ignore_errors=True)
print('ALL PASS' if not fails else f'{len(fails)} FAILURE(S): {fails}')
sys.exit(1 if fails else 0)
