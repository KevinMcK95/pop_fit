"""v3j2cand.py — standalone, strict reference implementation of the pop_fit Gaia DR3 systematics MODEL PACKAGE v3j2cand (model J2_CAND).
Code revision 1.1 (2026-11-20).  Implements package schema 1 (v3j2cand 1.0.0) and schema 2 (v3j2cand 1.1.x).
The package version and its release / freeze status are stated in the package's manifest.json ("version", "status"), never here.
Dependencies: numpy and the Python standard library only (json, hashlib, csv, os).  No pop_fit or bp3m imports.

CONTRACT (handoff §15.0)
  - load(package_dir) reads manifest.json and verifies the sha256 of every file it lists.
  - It REFUSES (hard error) an unknown schema_version, model term, JSON key, frame id, zero-point id or quality-term rule.  It never ignores a key.
    Every schema-2 key is REQUIRED (no defaults): a schema-2 file without one is refused, and a schema-1 file that carries one is refused.
  - It then runs self_test() on the package's test table, against the manifest tolerances.
  - Every constant comes from the package files: the parallax zero point, the CG&B21 + J2 frame, the term constants and edges, G_ref / G_bright,
    the n10 definition and the quality-term (quasar) rule.  Nothing DR-specific is hard-coded here: the only literals are the B-spline order
    (cubic) and the JSON key / id vocabulary this code implements.
  - Inputs: a missing required column, or a NaN / non-finite value where the model needs one, is a hard error.  Nothing is ever filled.

SCHEMA 2 (v3j2cand 1.1) = schema 1 + three explicit fields (the 1.1 changes; manifest "changes"):
  cand_pm.c5G.off_below_G   (number or null)  5p G spline OFF for 5p rows with G < off_below_G: their c5G basis row is 0, exactly as for a 6p row,
                                              so the c5G contribution there is the 6p value -mean.coef.  null = no edge (the 1.0.0 law).
  cand_pm.cgG.clamp_max_G   (number or null)  the G argument of the crowding-amplitude G spline is min(G, clamp_max_G) (constant above).
                                              null = no clamp (the 1.0.0 law).
  quality_terms             {multi_peak, ruwe, n10}: which rows the quality features enter with their real values (params JSON; must equal
                            manifest quality_terms):
                              multi_peak  'shared'     = stars AND quasars use their real ipd_frac_multi_peak (cand_pm.x_mp, cand_plx.x_mp);
                                          'stars_only' = quasar rows use ipd_frac_multi_peak := 0 (the 1.0.0 rule);
                              ruwe        'stars_only' = quasar rows use RUWE := 1 (k4 (RUWE - 1) and cand_pm.x_gr (G - 19)(RUWE - 1) are 0 + centring);
                              n10         'stars_only' = quasar rows use n10 := 0 (dens = 0: no crowding / k2 / short-range density terms).
  model_version             the law version the parameter file encodes (manifest version = model_version, optionally + '-staging').
  manifest quasar_flag      which sources are quasars (is_qso True) for this version: ONLY Gaia-CRF3 members (gaiadr3.agn_cross_id);
                            every other quasar list is evaluated as stars (open for a future version).
  manifest version / status must agree: 'X.Y.Z-staging' + a STAGING status, or 'X.Y.Z' + a FROZEN status (checked at load).
  Schema 1 (1.0.0): manifest quality_terms = 'stars_only' (= {multi_peak: stars_only, ruwe: stars_only, n10: stars_only}), no edges.

WHAT evaluate() RETURNS, per source (vectorised):
  dpmra, dpmdec   mas/yr to SUBTRACT from pmra, pmdec: the frame correction (frame id from the manifest; 0 for quasars);
  zp              mas to SUBTRACT from parallax, after L21 + qso_sys (stars; 0 for quasars);
  cov             (N, 3, 3) noise covariance, pop order (pmra, pmdec, parallax), in (mas/yr)^2 / mas^2:
                  N = D S D + diag(floor^2 + sigma_crowd^2) + a a^T o B_short d^2.
                  D = diag(k_pm, k_pm, k_plx) from the J2_CAND k-law.  The PM crowding amplitude is multiplied by the crowding-G spline.
  kernel_params(model): the correlated-kernel parameters exactly as the JSON defines them.  amplitude(): the per-source field amplitudes.

NOT COVERED (unchanged from real4c; BP3M's existing code):
  - L21, qso_sys, the 6p pseudocolour conditioning (upstream; the input covariance must be the conditioned one);
  - the mid / large field GP: conditioning on quasars, kriging, field modes.  The kernel is in kernel_params(); quasar conditioning noise =
    evaluate() on the quasar rows (is_qso True: the quality-term rule applies);
  - quality / domain cuts, heavy tails, membership.

INPUT COLUMNS: see manifest.json "inputs" (names, units, definitions, which rows need them) and "gaia_inputs" (WHAT TO DOWNLOAD: archive
tables, ADQL column names, the input-name mapping, derived inputs (n10, is_qso) with ADQL templates, an example query).
required_gaia_columns(model) and adql_template(model, kind) read that spec; check_download_spec() runs at load.
assert_compatible(model, {term: model_id}) refuses consumer-side terms listed in incompatible_consumer_terms or calibrated on another model.
quality_rule(model) returns the active quasar rule; a column is required (finite) for quasar rows only when its rule is 'shared'.

Run directly: python -I v3j2cand.py [package_dir]  ->  strict load + self-test; exit 1 on failure.
"""
import csv
import hashlib
import json
import os
import numpy as np

SCHEMA_VERSIONS = {'1', '2'}
MODEL_IDS = {'v3j2cand'}
TERMS = {'k_law.real4c6', 'floor', 'crowd.pm', 'crowd.plx', 'kernel.short', 'kernel.mid', 'kernel.large', 'zp.nodes',
         'cand_pm.x_mp', 'cand_pm.x_gr', 'cand_pm.c5G', 'cand_pm.cgG', 'cand_plx.x_mp', 'frame.cgb21j2'}
FRAME_IDS = {'cgb21j2'}
ZP_IDS = {'zp_nodes_after_L21_qso_sys'}
QUALITY_RULES_S1 = {'stars_only'}                                    # schema 1: one string for all quality features
QUALITY_FEATURES = {'multi_peak': {'shared', 'stars_only'}, 'ruwe': {'stars_only'}, 'n10': {'stars_only'}}   # schema 2: per feature
JSON_KEYS_S1 = {'B_large', 'B_mid', 'B_short', 'G_bright', 'G_ref', 'a6', 'beta_plx', 'beta_pm', 'bright_frame', 'cand_plx', 'cand_pm', 'crowd_plx',
                'crowd_pm', 'dens', 'floor_plx', 'floor_pm', 'gamma_short', 'k_plx', 'k_pm', 'kernel_forms', 'kernel_parametrisation', 'n10_definition',
                'n10_radius_arcsec', 'n10_sources', 'noise_terms', 'order', 'provenance', 'ruwe_term', 'theta_large_deg', 'theta_mid_deg',
                'theta_short_deg', 'zp', 'zp_nodes'}
JSON_KEYS = {'1': JSON_KEYS_S1, '2': JSON_KEYS_S1 | {'quality_terms', 'model_version'}}
CAND_PM_KEYS = {'c5G', 'cgG', 'gr_mean', 'mp_mean', 'mp_nan', 'name', 'source', 'x_gr', 'x_mp'}
CAND_PLX_KEYS = {'mp_mean', 'mp_nan', 'name', 'note', 'x_mp', 'x_mp_sd_folds'}
SPLINE_KEYS = {'1': {'c5G': {'coef', 'knots', 'mean'}, 'cgG': {'coef', 'knots', 'mean'}},
               '2': {'c5G': {'coef', 'knots', 'mean', 'off_below_G'}, 'cgG': {'coef', 'knots', 'mean', 'clamp_max_G'}}}
KERNEL_FORM_KEYS = {'short', 'mid', 'large', 'amplitude', 'k', 'crowd', 'zp'}   # descriptive strings of the forms implemented below
FRAME_KEYS = {'frame_id', 'supersedes_frame_id', 'definition', 'cgb21', 'j2', 'units', 'notes_superseding_json_strings'}
MANIFEST_KEYS_S1 = {'schema_version', 'model_id', 'data_release', 'created', 'status', 'terms', 'files', 'params_file', 'frame_file', 'test_table',
                    'frame', 'parallax_zp', 'quality_terms', 'quasar_rule', 'n10', 'inputs', 'outputs', 'tolerances', 'training_information',
                    'domain', 'dr3_dr4', 'open_items', 'not_covered', 'gaia_inputs', 'incompatible_consumer_terms', 'version', 'license', 'citation'}
MANIFEST_KEYS = {'1': MANIFEST_KEYS_S1, '2': MANIFEST_KEYS_S1 | {'supersedes', 'changes', 'quasar_flag'}}
MANIFEST_REQUIRED_S2 = {'supersedes', 'changes', 'quasar_flag'}
QUASAR_FLAG_KEYS = {'source', 'table', 'definition', 'other_quasar_lists', 'status', 'consumer_notes'}
QUASAR_FLAG_SOURCES = {'gaia_crf3'}               # the only quasar definition this code implements (gaiadr3.agn_cross_id)
SUPERSEDES_KEYS = {'version', 'manifest_sha256', 'params_sha256', 'reasons'}
# the input names evaluate() consumes (code vocabulary); the manifest's gaia_inputs must say how to obtain EACH of them (checked at load)
MODEL_INPUTS = {'ra', 'dec', 'phot_g_mean_mag', 'astrometric_params_solved', 'ruwe', 'ipd_frac_multi_peak', 'n10', 'is_qso',
                'pmra_error', 'pmdec_error', 'parallax_error', 'pmra_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr'}
GAIA_INPUT_KEYS = {'data_release', 'tables', 'model_inputs', 'model_columns', 'upstream_columns', 'derived', 'templates', 'example_query', 'notes'}
# fixed vocabulary of the JSON's descriptive strings this code implements (a different value = a different model: refuse)
JSON_STRINGS = {'dens': 'log(1 + n10/10)', 'order': 'plx, pmra, pmdec', 'n10_sources': 'all', 'ruwe_term': 'stars'}
PERM = [1, 2, 0]                                  # pop component j = JSON component PERM[j]


class ModelError(Exception):
    pass


def _refuse(cond, msg):
    if cond:
        raise ModelError(msg)


def _sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def _unknown(have, known, where):
    extra = set(have) - set(known)
    _refuse(bool(extra), f'{where}: unknown key(s) {sorted(extra)} - refusing (a key this code does not implement is never ignored)')


def _exact(have, known, where):
    _unknown(have, known, where)
    miss = set(known) - set(have)
    _refuse(bool(miss), f'{where}: missing required key(s) {sorted(miss)} - refusing (no defaults)')


def _num_or_null(v, where):
    _refuse(not (v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v))),
            f'{where} must be a finite number or null, got {v!r}')
    return None if v is None else float(v)


def _quality_rule(M, c, sv):
    """Active quality-term rule {multi_peak, ruwe, n10} -> 'shared' | 'stars_only'; schema 1 maps the single string."""
    if sv == '1':
        _refuse(not isinstance(M['quality_terms'], str) or M['quality_terms'] not in QUALITY_RULES_S1,
                f"unknown quality-term rule {M['quality_terms']!r} (schema 1)")
        return {k: 'stars_only' for k in QUALITY_FEATURES}
    for where, q in (('manifest quality_terms', M['quality_terms']), ('params quality_terms', c['quality_terms'])):
        _refuse(not isinstance(q, dict), f'{where} must be a mapping {sorted(QUALITY_FEATURES)} (schema 2)')
        _exact(q, QUALITY_FEATURES, where)
        for k, v in q.items():
            _refuse(v not in QUALITY_FEATURES[k], f'{where}.{k} = {v!r}: this code implements {sorted(QUALITY_FEATURES[k])} only')
    _refuse(M['quality_terms'] != c['quality_terms'], f"quality_terms differ between the manifest ({M['quality_terms']}) and the parameters "
                                                      f"({c['quality_terms']})")
    _refuse(c['ruwe_term'] == 'stars' and c['quality_terms']['ruwe'] != 'stars_only', "ruwe_term 'stars' contradicts quality_terms.ruwe")
    return dict(c['quality_terms'])


def load(package_dir, self_test=True):
    """Strict package load: manifest, sha256 of every listed file, vocabulary checks, then the self-test.  Returns the model dict."""
    P = os.path.abspath(package_dir)
    M = json.load(open(os.path.join(P, 'manifest.json')))
    sv = str(M.get('schema_version'))
    _refuse(sv not in SCHEMA_VERSIONS, f"unknown schema_version {M.get('schema_version')!r}")
    _unknown(M, MANIFEST_KEYS[sv], 'manifest.json')
    _refuse(M.get('model_id') not in MODEL_IDS, f"unknown model_id {M.get('model_id')!r}")
    _refuse(set(M['terms']) != TERMS, f"model terms differ from the implemented set: unknown {sorted(set(M['terms']) - TERMS)}, "
                                      f"missing {sorted(TERMS - set(M['terms']))}")
    _refuse(M['frame']['id'] not in FRAME_IDS, f"unknown frame id {M['frame']['id']!r}")
    _refuse(M['parallax_zp']['id'] not in ZP_IDS, f"unknown parallax zero-point id {M['parallax_zp']['id']!r}")
    for f, h in M['files'].items():
        fp = os.path.join(P, f)
        _refuse(not os.path.isfile(fp), f'package file missing: {f}')
        _refuse(_sha(fp) != h, f'sha256 mismatch: {f}')
    for f in (M['params_file'], M['frame_file'], M['test_table']):
        _refuse(f not in M['files'], f'{f} is not covered by the manifest checksums')
    c = json.load(open(os.path.join(P, M['params_file'])))
    _exact(c, JSON_KEYS[sv], M['params_file'])
    _exact(c['cand_pm'], CAND_PM_KEYS, 'cand_pm'); _exact(c['cand_plx'], CAND_PLX_KEYS, 'cand_plx')
    for s in ('c5G', 'cgG'):
        _exact(c['cand_pm'][s], SPLINE_KEYS[sv][s], f'cand_pm.{s}')
    _unknown(c['kernel_forms'], KERNEL_FORM_KEYS, 'kernel_forms')
    for k, v in JSON_STRINGS.items():
        _refuse(c[k] != v, f'{k} = {c[k]!r}: this code implements {v!r} only')
    _refuse(len(c['k_pm']) != 6 or len(c['k_plx']) != 6, 'k-law must have 6 coefficients (real4c base)')
    _refuse(float(c['n10_radius_arcsec']) != float(M['n10']['radius_arcsec']), 'n10 radius differs between the manifest and the parameters')
    edges = dict(c5G_off_below_G=None, cgG_clamp_max_G=None)
    if sv == '2':
        edges = dict(c5G_off_below_G=_num_or_null(c['cand_pm']['c5G']['off_below_G'], 'cand_pm.c5G.off_below_G'),
                     cgG_clamp_max_G=_num_or_null(c['cand_pm']['cgG']['clamp_max_G'], 'cand_pm.cgG.clamp_max_G'))
        _refuse(not isinstance(c['model_version'], str) or str(M['version']).split('-')[0] != c['model_version'],
                f"manifest version {M['version']!r} does not match the parameter file's model_version {c['model_version']!r}")
        miss = MANIFEST_REQUIRED_S2 - set(M)
        _refuse(bool(miss), f'manifest.json: missing required key(s) {sorted(miss)} (schema 2)')
        _exact(M['supersedes'], SUPERSEDES_KEYS, 'manifest supersedes')
        _exact(M['quasar_flag'], QUASAR_FLAG_KEYS, 'manifest quasar_flag')
        _refuse(M['quasar_flag']['source'] not in QUASAR_FLAG_SOURCES, f"unknown quasar_flag source {M['quasar_flag']['source']!r}")
        _refuse(M['quasar_flag']['table'] != M['gaia_inputs']['tables']['quasar'], 'quasar_flag table differs from gaia_inputs.tables.quasar')
        _check_release_strings(M)
    quality = _quality_rule(M, c, sv)
    fr = json.load(open(os.path.join(P, M['frame_file'])))
    _unknown(fr, FRAME_KEYS, M['frame_file'])
    _refuse(fr['frame_id'] != M['frame']['id'], 'frame file id differs from the manifest frame id')
    check_download_spec(M)
    for k in ('B_short', 'B_mid', 'B_large'):
        c[k + '_pop'] = np.asarray(c[k], float)[np.ix_(PERM, PERM)]
    m = dict(params=c, frame=fr, manifest=M, dir=P, schema=sv, quality=quality, edges=edges)
    if self_test:
        ok, err = _self_test(m)
        _refuse(not ok, f'self-test FAILED against {M["test_table"]}: {err}')
        m['self_test'] = err
    return m


def _check_release_strings(M):
    """Schema 2: version and status must agree - a release version (X.Y.Z) must have a FROZEN status with no staging text; a
    '-staging' version must say STAGING (the 1.0.0 manifest kept a stale 'STAGING - NOT FROZEN' status after its freeze)."""
    v, st = str(M['version']), str(M['status'])
    if v.endswith('-staging'):
        _refuse('STAGING' not in st, f'version {v} but the status does not say STAGING: {st[:80]!r}')
    else:
        _refuse(not st.startswith('FROZEN') or 'STAGING' in st.upper() or 'NOT FROZEN' in st.upper(),
                f'release version {v} needs a FROZEN status without staging text, got {st[:80]!r}')


def quality_rule(m):
    """The active quality-term (quasar) rule: {'multi_peak': 'shared'|'stars_only', 'ruwe': 'stars_only', 'n10': 'stars_only'}."""
    return dict(m['quality'])


# ---------------- download spec (all from the manifest) ----------------
def check_download_spec(M):
    """Every input evaluate() consumes must have a download / derivation recipe in manifest gaia_inputs; refuse otherwise."""
    gi = M.get('gaia_inputs')
    _refuse(gi is None, 'manifest has no gaia_inputs (download spec)')
    _unknown(gi, GAIA_INPUT_KEYS, 'gaia_inputs')
    _refuse(gi['data_release'] != M['data_release'], 'gaia_inputs data_release differs from the manifest data_release')
    mi = gi['model_inputs']
    _refuse(set(mi) != MODEL_INPUTS, f"gaia_inputs.model_inputs must cover exactly the model inputs: unknown {sorted(set(mi) - MODEL_INPUTS)}, "
                                     f"missing {sorted(MODEL_INPUTS - set(mi))}")
    for name, spec in mi.items():
        if spec['source'] == 'column':
            _refuse(spec['adql_column'] not in gi['model_columns'], f'{name}: column {spec["adql_column"]!r} not in gaia_inputs.model_columns')
            _refuse(spec['table'] not in gi['tables'], f'{name}: table {spec["table"]!r} not in gaia_inputs.tables')
        elif spec['source'] == 'derived':
            _refuse(spec['recipe'] not in gi['derived'], f'{name}: derived recipe {spec["recipe"]!r} missing')
            _refuse(gi['derived'][spec['recipe']]['template'] not in gi['templates'], f'{name}: ADQL template missing')
        else:
            _refuse(True, f'{name}: unknown input source {spec["source"]!r}')
    return True


def required_gaia_columns(m, upstream=False):
    """ADQL column names to download from the main table (manifest order); upstream=True adds the columns the surrounding pipeline needs."""
    gi = m['manifest']['gaia_inputs']
    cols = list(gi['model_columns'])
    if upstream:
        cols += [c for c in gi['upstream_columns']['columns'] if c not in cols]
    return cols


def adql_template(m, kind, **kw):
    """ADQL text of template `kind` (manifest gaia_inputs.templates), formatted with the manifest values (+ kw).  Kinds: see the manifest."""
    gi = m['manifest']['gaia_inputs']
    _refuse(kind not in gi['templates'], f'unknown ADQL template {kind!r}; known {sorted(gi["templates"])}')
    t = gi['templates'][kind]
    vals = dict(columns=', '.join('g.' + c for c in required_gaia_columns(m, kw.pop('upstream', False))),
                table=gi['tables']['main'], qso_table=gi['tables']['quasar'], radius_deg=repr(float(m['manifest']['n10']['radius_arcsec']) / 3600.0))
    vals.update(kw)
    return t.format(**vals)


def assert_compatible(m, consumer_terms):
    """consumer_terms: mapping {term_name: model_id it was calibrated on}.  Refuse terms the manifest lists as incompatible, and any term tied to another model_id."""
    bad = {t: mid for t, mid in consumer_terms.items()
           if t in m['manifest']['incompatible_consumer_terms'] or mid != m['manifest']['model_id']}
    _refuse(bool(bad), f'consumer terms incompatible with {m["manifest"]["model_id"]}: {bad} (double counting / other model_id; see manifest incompatible_consumer_terms)')
    return True


# ---------------- inputs ----------------
def _arr(data, k, n=None):
    _refuse(k not in data, f'missing required input column {k!r}')
    a = np.asarray(data[k])
    _refuse(n is not None and len(a) != n, f'input column {k!r} has length {len(a)} (expected {n})')
    return a


def _finite(a, name, mask=None):
    bad = ~np.isfinite(np.asarray(a, float))
    if mask is not None:
        bad &= mask
    _refuse(bool(bad.any()), f'input {name!r}: {int(bad.sum())} non-finite value(s) where the model needs one (never filled)')
    return np.asarray(a, float)


def _quality_input(m, data, k, name, n, q, qso_value):
    """Feature k for evaluation: real values for stars; for quasar rows real ('shared') or qso_value ('stars_only').  Finite where used."""
    if m['quality'][name] == 'shared':
        return _finite(_arr(data, k, n), k)
    return np.where(q, qso_value, _finite(_arr(data, k, n), k, ~q))


def _inputs(m, data):
    n = len(_arr(data, 'ra'))
    q = _arr(data, 'is_qso', n)
    _refuse(q.dtype != bool, "'is_qso' must be boolean")
    ra, dec = _finite(_arr(data, 'ra', n), 'ra'), _finite(_arr(data, 'dec', n), 'dec')
    G = _finite(_arr(data, 'phot_g_mean_mag', n), 'phot_g_mean_mag')
    sol = _arr(data, 'astrometric_params_solved', n).astype(int)
    _refuse(bool(np.any((sol != 31) & (sol != 95))), 'astrometric_params_solved must be 31 (5p) or 95 (6p)')
    ruwe = _quality_input(m, data, 'ruwe', 'ruwe', n, q, 1.0)                              # quasar rule (manifest quality_terms)
    mp = _quality_input(m, data, 'ipd_frac_multi_peak', 'multi_peak', n, q, 0.0)
    n10 = _quality_input(m, data, 'n10', 'n10', n, q, 0.0)
    if 'cov_pop' in data:
        S = np.asarray(data['cov_pop'], float)
        _refuse(S.shape != (n, 3, 3), "'cov_pop' must have shape (N, 3, 3)")
        _finite(S.reshape(n, 9), 'cov_pop')
    else:
        e = [_finite(_arr(data, k, n), k) for k in ('pmra_error', 'pmdec_error', 'parallax_error')]
        r = [_finite(_arr(data, k, n), k) for k in ('pmra_pmdec_corr', 'parallax_pmra_corr', 'parallax_pmdec_corr')]
        S = np.zeros((n, 3, 3)); S[:, [0, 1, 2], [0, 1, 2]] = np.column_stack(e) ** 2
        for (i, j), rr in zip(((0, 1), (0, 2), (1, 2)), r):
            S[:, i, j] = S[:, j, i] = rr * e[i] * e[j]
    return dict(ra=ra, dec=dec, G=G, sol=sol, ruwe=ruwe, mp=mp, n10=n10, q=q, S=S)


# ---------------- model pieces ----------------
def _bspline_basis(x, knots):
    """Cubic B-spline design matrix (numpy Cox-de Boor) on the clamped knot vector [k0]*3 + knots + [kend]*3; x clipped to [k0, kend - 1e-9]."""
    kn = np.asarray(knots, float); t = np.r_[[kn[0]] * 3, kn, [kn[-1]] * 3]
    x = np.clip(np.asarray(x, float), kn[0], kn[-1] - 1e-9)
    B = ((t[None, :-1] <= x[:, None]) & (x[:, None] < t[None, 1:])).astype(float)       # degree 0, len(t) - 1 columns
    for p in range(1, 4):
        nb = len(t) - 1 - p; Bn = np.zeros((len(x), nb))
        for i in range(nb):
            d1 = t[i + p] - t[i]; d2 = t[i + p + 1] - t[i + 1]
            if d1 > 0:
                Bn[:, i] += (x - t[i]) / d1 * B[:, i]
            if d2 > 0:
                Bn[:, i] += (t[i + p + 1] - x) / d2 * B[:, i + 1]
        B = Bn
    return B


def _spin_to_pm(ra, dec, w):
    a = np.radians(ra); d = np.radians(dec)
    dra = -np.sin(d) * np.cos(a) * w[:, 0] - np.sin(d) * np.sin(a) * w[:, 1] + np.cos(d) * w[:, 2]
    dde = np.sin(a) * w[:, 0] - np.cos(a) * w[:, 1]
    return dra / 1e3, dde / 1e3


def frame_delta(m, ra, dec, G, q):
    """(dpmra, dpmdec) mas/yr to SUBTRACT; CG&B21 + J2 spins from the frame file; 0 for quasars."""
    fr = m['frame']; g = np.asarray(G, float); w = np.zeros((len(g), 3))
    for gmin, gmax, wx, wy, wz in fr['cgb21']['rows']:
        s = (g >= gmin) & (g < gmax); w[s] = (wx, wy, wz)
    da, dd = _spin_to_pm(ra, dec, w)
    j = fr['j2']; e0, e1 = float(j['g_extra_max']), float(j['g_ramp_max'])
    wj = (g < e0)[:, None] * np.asarray(j['omega_extra'], float)[None] + \
        (((g >= e0) & (g < e1)) * np.clip((e1 - g) / (e1 - e0), 0, 1))[:, None] * np.asarray(j['omega_ramp'], float)[None]
    ja, jd = _spin_to_pm(ra, dec, wj)
    return np.where(q, 0.0, da + ja), np.where(q, 0.0, dd + jd)


def amplitude(m, G, sol):
    """(N, 3) field amplitudes a_c = exp(beta_c (G - G_ref)) x a6 [6p], pop order."""
    c = m['params']; g = np.asarray(G, float) - c['G_ref']
    a = np.stack([np.exp(c['beta_pm'] * g), np.exp(c['beta_pm'] * g), np.exp(c['beta_plx'] * g)], 1)
    return a * np.where(np.asarray(sol) == 95, c['a6'], 1.0)[:, None]


def _dens(n10):
    return np.log1p(np.asarray(n10, float) / 10.0)                    # JSON 'dens' = log(1 + n10/10) (checked at load)


def noise_cov(m, x):
    c = m['params']; G, sol, r, mp, S = x['G'], x['sol'], x['ruwe'], x['mp'], x['S']
    g = G - c['G_ref']; six = (sol == 95).astype(float); five = 1.0 - six; dens = _dens(x['n10'])
    lk = lambda v: v[0] + v[1] * g + v[2] * dens + v[3] * six + v[4] * (r - 1.0) + v[5] * np.minimum(G - c['G_bright'], 0.0)
    kpm, kplx = np.exp(lk(c['k_pm'])), np.exp(lk(c['k_plx']))
    cp = c['cand_pm']; xl = np.log1p(mp); e5, eg = m['edges']['c5G_off_below_G'], m['edges']['cgG_clamp_max_G']
    dlk = np.zeros(len(G)); dcr = np.zeros(len(G))
    dlk += cp['x_mp'] * (xl - cp['mp_mean'])
    dlk += cp['x_gr'] * (g * (r - 1.0) - cp['gr_mean'])
    on5 = five if e5 is None else five * (G >= e5)                  # 1.1 bright edge: 5p rows below off_below_G get the 6p (zero) basis row
    B = _bspline_basis(G, cp['c5G']['knots']) * on5[:, None]; dlk += (B - np.asarray(cp['c5G']['mean'])) @ np.asarray(cp['c5G']['coef'])
    gG = G if eg is None else np.minimum(G, eg)                      # 1.1 faint edge: crowding-G spline argument clamped
    B = _bspline_basis(gG, cp['cgG']['knots']); dcr += (B - np.asarray(cp['cgG']['mean'])) @ np.asarray(cp['cgG']['coef'])
    kpm = kpm * np.exp(dlk)
    cx = c['cand_plx']; kplx = kplx * np.exp(cx['x_mp'] * (xl - cx['mp_mean']))
    D = np.stack([kpm, kpm, kplx], 1)
    out = S * D[:, :, None] * D[:, None, :]
    cr = lambda v: np.exp(v[0] + v[1] * g) * dens
    var = np.stack([c['floor_pm']**2 + (cr(c['crowd_pm']) * np.exp(dcr))**2, c['floor_pm']**2 + (cr(c['crowd_pm']) * np.exp(dcr))**2,
                    c['floor_plx']**2 + cr(c['crowd_plx'])**2], 1)
    out = out + np.einsum('ni,ij->nij', var, np.eye(3))
    a = amplitude(m, G, sol); d2 = np.exp(2 * c['gamma_short'] * dens)
    return out + np.einsum('ni,nj->nij', a, a) * c['B_short_pop'][None] * d2[:, None, None]


def zp_star(m, G, q):
    c = m['params']
    return np.where(q, 0.0, np.interp(G, c['zp_nodes'], c['zp']))


def evaluate(m, data):
    """data: mapping of input columns (manifest 'inputs'; either cov_pop or the six DR3 error / correlation columns).  Returns a dict of outputs."""
    x = _inputs(m, data)
    dra, dde = frame_delta(m, x['ra'], x['dec'], x['G'], x['q'])
    return dict(dpmra=dra, dpmdec=dde, zp=zp_star(m, x['G'], x['q']), cov=noise_cov(m, x))


def kernel_params(m):
    c = m['params']
    out = {k: c[k] for k in ('B_short', 'B_mid', 'B_large', 'theta_short_deg', 'theta_mid_deg', 'theta_large_deg', 'gamma_short', 'beta_plx',
                             'beta_pm', 'a6', 'G_ref', 'kernel_forms', 'kernel_parametrisation', 'order')}
    out.update({k + '_pop': c[k + '_pop'] for k in ('B_short', 'B_mid', 'B_large')}); out['pop_order'] = 'pmra, pmdec, plx'
    return out


# ---------------- self-test ----------------
UNIQ = [(0, 0, 'pmra_pmra'), (1, 1, 'pmdec_pmdec'), (2, 2, 'plx_plx'), (0, 1, 'pmra_pmdec'), (0, 2, 'pmra_plx'), (1, 2, 'pmdec_plx')]


def _self_test(m):
    M = m['manifest']; tol = M['tolerances']
    with open(os.path.join(m['dir'], M['test_table'])) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) if r[k] != '' else np.nan for r in rows])
    n = len(rows); S = np.zeros((n, 3, 3))
    for i, j, nm in UNIQ:
        S[:, i, j] = S[:, j, i] = col(f'S_{nm}')
    data = {'ra': col('ra'), 'dec': col('dec'), 'phot_g_mean_mag': col('G'), 'astrometric_params_solved': col('sol').astype(int),
            'ruwe': col('ruwe'), 'ipd_frac_multi_peak': col('ipd_frac_multi_peak'), 'n10': col('n10'),
            'is_qso': np.array([r['is_qso'] in ('True', 'true', '1') for r in rows]), 'cov_pop': S}
    o = evaluate(m, data)
    err = {f'cov_{nm}_rel': float(np.max(np.abs(o['cov'][:, i, j] - col(f'N_j2_{nm}')) / np.maximum(np.abs(col(f'N_j2_{nm}')), 1e-300)))
           for i, j, nm in UNIQ}
    err.update(dpmra_abs=float(np.max(np.abs(o['dpmra'] - col('dpmra_j2')))), dpmdec_abs=float(np.max(np.abs(o['dpmdec'] - col('dpmdec_j2')))),
               zp_abs=float(np.max(np.abs(o['zp'] - col('zp_star')))))
    ok = all(v <= tol['cov_rel'] for k, v in err.items() if k.startswith('cov_')) and \
        all(err[k] <= tol['offset_abs'] for k in ('dpmra_abs', 'dpmdec_abs', 'zp_abs'))
    return ok, err


def self_test(m):
    """Re-run the package test table against the manifest tolerances; raises ModelError on failure, returns the error summary."""
    ok, err = _self_test(m)
    _refuse(not ok, f'self-test FAILED: {err}')
    return err


if __name__ == '__main__':
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    try:
        mod = load(d)
    except ModelError as ex:
        print('LOAD REFUSED:', ex); sys.exit(1)
    for k, v in mod['self_test'].items():
        print(f'{k:22s} {v:.3e}')
    M_ = mod['manifest']
    print(f"PASS: {M_['model_id']} {M_['version']} ({M_['data_release']}, schema {mod['schema']}; quality terms {mod['quality']}; edges {mod['edges']}), "
          f"{len(M_['files'])} files verified")
