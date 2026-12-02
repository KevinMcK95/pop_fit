"""Data-release switch (dr4 branch).  fit.py --release sets RELEASE; the default 'dr3' leaves every code path exactly as
in tag dr3-v14p-portable (checked bit-for-bit by dr4_tools/regress_dr3.py).

--release dr4 (HANDOFF_CCA_DR4.md §4, settled 2026-12-01):
  * rows: main AGIS 6p solutions (astrometric_params = 95) from all_source_astrometry, local Flatiron mirror
    (dr4_local/gaia_dr4_local.py), cones sorted by source_id (row-order policy, user 12-01); dropped rows logged;
  * parallax: minus tentative_parallax_bias (replaces L21; §4.1);
  * 6p colour conditioning OFF (§4.3); delta_pm_6p is inert by construction (all rows 6p; fit.py pm6p_use);
  * quality cuts / QSO-query cuts: thresholds ONLY from the --dr4-cuts JSON the user approves after seeing the DR3
    rejection-fraction distributions (§4.4).  Any cut needed and not given = hard error (no DR3 number is reused
    silently: RUWE and AEN are redefined in DR4 and AEN_sig no longer exists);
  * high-purity QSO flag: gaia_crf4.in_crf4 ids (the DR4 analogue of the CRF3 agn_cross_id list), from
    $POPFIT_DATA/gaiadr4_crf4_in_crf4_source_ids.npy (built on day 0 from the mirror; hard error if absent).
"""
import json

RELEASE = 'dr3'
DR4_CUTS = None          # dict from --dr4-cuts

# keys the DR4 cuts JSON must provide when the corresponding cut runs
DR4_CUT_KEYS = {
    'ruwe_max': 'field-star RUWE cut (DR3: RUWE < 1.4); null = no RUWE cut (user 12-02: gof_al replaces RUWE in DR4)',
    'aen_column': 'column replacing astrometric_excess_noise_sig (e.g. astrometric_gof_al)',
    'aen_max': 'threshold on aen_column (reject value > aen_max)',
    'ipd_multi_max': 'ipd_frac_multi_peak threshold (DR3 5)',
    'galaxy_prob_max': 'classprob_dsc_combmod_galaxy threshold for stars (DR3 0.5)',
    'cstar_nsigma': 'C* cut in units of sigma_C*(G) (DR3 3)',
    'cstar_poly': 'DR4 C* colour trend: {"blue": [...], "mid": [...], "red": [...], "edges": [x1, x2]} (Riello+21 form, '
                  'recalibrated on DR4 quasars + stars; §4.4)',
    'cstar_sigma': 'sigma_C*(G) = a + b G^c as [a, b, c]',
    'qso_ruwe_max': 'QSO-candidate query RUWE cut (DR3 1.4); null = no RUWE cut',
    'qso_ipd_gof_max': 'QSO-candidate query ipd_gof_harmonic_amplitude cut (DR3 0.2)',
    'qso_gof_al_max': 'QSO-candidate astrometric_gof_al cut (user 12-02: 3, Lindegren+26 §6.3; same cut in DR3 pending)',
}


def is_dr4():
    return RELEASE == 'dr4'


def load_cuts(path):
    global DR4_CUTS
    with open(path) as fh:
        DR4_CUTS = json.load(fh)
    unknown = sorted(k for k in set(DR4_CUTS) - set(DR4_CUT_KEYS) if not k.startswith('_'))
    if unknown:
        raise SystemExit(f'--dr4-cuts {path}: unknown keys {unknown}')


def cut(key):
    if DR4_CUTS is None or key not in DR4_CUTS:
        raise SystemExit(f'--release dr4 needs the DR4 cut "{key}" ({DR4_CUT_KEYS[key]}) in the --dr4-cuts JSON. '
                         f'DR4 thresholds are fixed by the user after the rejection-fraction comparison (HANDOFF §4.4); '
                         f'no DR3 value is reused by default.')
    return DR4_CUTS[key]


def tag():
    """Cache-file prefix: 'gaia_dr3' (frozen name) or 'gaia_dr4'."""
    return f'gaia_{RELEASE}'
