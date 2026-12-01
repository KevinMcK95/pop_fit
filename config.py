import os
import numpy as np

# --- Data paths (portable build dr3-v14p-portable, 2026-12-01) ---
# Every external data file is resolved from the environment variable POPFIT_DATA (root of the unpacked data
# bundle popfit_data_dr3.tar.gz; DATA_MANIFEST.txt lists its files) when the name is first used
# (`from config import X` or config.X).  An unset POPFIT_DATA, or a missing file, is a hard error at that point;
# nothing falls back.  The files of the systematics models (QSO_SYS_PATH, MW_MDN_PATH; gaia_v3 / gp_sys /
# gaia_sys kernels) are NOT in the bundle: they resolve to $POPFIT_DATA/systematics_models/ and are checked
# where they are opened (their defaults can be overridden on the command line).
# Fields: any LVD key or name works (data.lvd_key_for); LVD_TRANSLATION below is only an alias table for
# legacy short names.


def popfit_data_path(rel, must_exist=True, env='POPFIT_DATA'):
    """Absolute path of *rel* inside the data bundle ($POPFIT_DATA).  Unset variable = hard error;
    must_exist: a missing file is a hard error too."""
    root = os.environ.get(env)
    if not root:
        raise RuntimeError(f'environment variable {env} is not set: it must point at the pop_fit data bundle root '
                           f'(needed for {rel}; see README_INSTALL.md)')
    path = os.path.join(os.path.abspath(os.path.expanduser(root)), rel)
    if must_exist and not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found (${env}/{rel}); no fallback - see DATA_MANIFEST.txt')
    return path


# name: (path relative to $POPFIT_DATA, file must exist when the name is resolved)
_DATA_FILES = {
    # Local Volume Database comb_all.csv: dwarfs + star clusters (superset of dwarf_all.csv)
    'LVD_CATALOG_PATH': ('lvd/comb_all.csv', True),
    # same file: neighbour search
    'LVD_COMB_PATH':    ('lvd/comb_all.csv', True),
    # Baumgardt et al. MW globular-cluster parameter table (people.smp.uq.edu.au/HolgerBaumgardt/globular/,
    # combined_table.txt, downloaded 2026-10-01): tidal radius r_t for the cluster background region.
    'BAUMGARDT_TABLE':  ('baumgardt/combined_table.txt', True),
    # MILLIQUAS FITS file (https://www.quasars.org/milliquas.htm); was next to this file in the frozen source.
    'MILLIQUAS_PATH':   ('milliquas.fits', True),
    # All-sky Gaia DR3 CRF3 source_ids (gaiadr3.agn_cross_id, 1.61M), int64 .npy; built once from the Heidelberg TAP.
    'CRF3_IDS_PATH':    ('gaiadr3_agn_cross_id_source_ids.npy', True),
    # QSO-calibrated all-sky systematics model (qso_sys.py; built by pop_fit_review/kernel/qsosys_build.py).  NOT shipped.
    'QSO_SYS_PATH':     ('systematics_models/qso_sys_model_dr3.npz', False),
    # sky-wide MW astrometry MDN (--mw-model mdn).  NOT shipped.
    'MW_MDN_PATH':      ('systematics_models/mw_mdn_sky_K8_H128.pkl', False),
}


def __getattr__(name):
    if name in _DATA_FILES:
        rel, must_exist = _DATA_FILES[name]
        return popfit_data_path(rel, must_exist=must_exist)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


CLUSTER_BG_RT_FACTOR   = 1.1   # cluster background region: r >= max(7 r_h, 1.1 r_t)
CLUSTER_CONE_RT_FACTOR = 1.3   # cluster cone radius: max(8 r_h, 1.3 r_t), capped at GAIA_MAX_RADIUS_DEG
# Legacy GaiaHub catalogue directory: imported by data.py but not used by any code path (the old fallback to it was
# removed before v14p).  Optional POPFIT_GAIA_CACHE, None when unset.
GAIA_DATA_PATH   = os.environ.get('POPFIT_GAIA_CACHE')

# --- Gaia systematic error budget (Vasiliev & Baumgardt 2021) ---
PARALLAX_SYS_ERR  = 0.011   # mas
PM_SYS_ERR        = 0.026   # mas/yr
GAIA_MEAN_INFLATE = 1.20    # mean error inflation factor
PM_TO_VEL_FACT    = 4.74    # km/s per (mas/yr * kpc)

N_CLUSTERS = 2           # dwarf galaxy, MW disk, MW halo (spatial model)
DEFAULT_BG_COMPONENTS = 5  # sklearn GMM components for pre-fit MW background

# Gaia download / background-selection geometry
GAIA_BG_RADIUS_FACTOR     = 8.0   # search radius = FACTOR × rhalf
GAIA_MIN_RADIUS_DEG       = 0.5   # minimum search radius (deg)
GAIA_MAX_RADIUS_DEG       = 4.0   # cap (deg); 2.0 until 2026-10-01 left Sextans (r_h 22.8') without a 7 r_h annulus.  Larger cones rely on --max-joint-sources thinning and the uniform-MW-density check
GAIA_BG_SPATIAL_THRESHOLD = 7.0   # r_ell > this (units of rhalf) → background
GAIA_BG_MIN_STARS         = 100   # fallback: lower threshold if fewer stars found
# Hard floor for that fallback: never call stars inside this r_ell (units of rhalf)
# "background", even if that leaves fewer than GAIA_BG_MIN_STARS.
GAIA_BG_MIN_THRESHOLD     = 4.0

# --- Main-catalogue quality cuts (applied only when the columns are present;
#     caches written before these columns were queried need --redownload) ---
QUALITY_CSTAR_NSIGMA   = 3.0   # |C*| < N sigma_C*(G), Riello+2021 eq. 6 and 18
QUALITY_AEN_SIG_MAX    = 2.0   # astrometric_excess_noise_sig
QUALITY_IPD_MULTI_MAX  = 5     # ipd_frac_multi_peak (per cent)
QUALITY_GALAXY_PROB_MAX = 0.5  # classprob_dsc_combmod_galaxy (NaN passes)

# --- MW background kinematic model ---
# 'gmm': sklearn GMM of the observed (error-convolved) PM+parallax distribution;
#        fixed covariances, independent of the error-model parameters.
# 'xd' : extreme-deconvolution GMM of the intrinsic distribution; in the GMM each
#        star's background covariance is V_k + k(G)^2 S_i + S_floor, so the error
#        model broadens the background and the dwarf alike.
DEFAULT_BG_MODEL    = 'xd'
DEFAULT_BG_MAG_BINS = 3      # >1 fits a separate background mixture per G quantile bin

# Photometric membership prior: sigma on LVD bulk-motion estimate
PRIOR_MEAN_UNCERT = 0.5  # mas/yr

# --- Field-name to LVD catalog key ---
LVD_TRANSLATION = {
    'Fornax_dSph':     'fornax_1',
    'Draco_dSph':      'draco_1',
    'Draco_II':        'draco_2',
    'Leo_I':           'leo_1',
    'Leo_II':          'leo_2',
    'Leo_IV':          'leo_4',
    'Leo_V':           'leo_5',
    'Leo_T':           'leo_t',
    'Leo_A':           'leo_a',
    'NGC_3109':        'ngc_3109',
    'NGC_300':         'ngc_0300',
    'NGC_55':          'ngc_0055',
    'NGC_6822':        'ngc_6822',
    'Sextans_A':       'sextans_a',
    'Sextans_B':       'sextans_b',
    'Bootes1':         'bootes_1',
    'Sag_DIG':         'sagittarius_dirr',
    'Sagittarius_dSph':'sagittarius_1',
    'Sculptor_dSph':   'sculptor_1',
    'segue_1':         'segue_1',
    'sextans_1':       'sextans_1',
    'Phoenix':         'phoenix_1',
    'Phoenix_II':      'phoenix_2',
    'IC1613':          'ic_1613',
    'WLM':             'wlm',
    'UGC4879':         'ugc_04879',
    'M33':             'm33',
    'Antlia_II':       'antlia_2',
    'Crater_II':       'crater_2',
    'Hydrus_I':        'hydrus_1',
    'Carina_II':       'carina_2',
    'Carina_III':      'carina_3',
    'Bootes_II':       'bootes_2',
    'Ursa_Minor':      'ursa_minor_1',
    'Carina':          'carina_1',
}

# Bright-star G-mag cutoff per field (stars brighter than this are excluded).
# None means no bright cut (uses -10000 internally).
GMAG_LIMITS = {
    'Fornax_dSph':      None,
    'Draco_dSph':       None,
    'Leo_I':            None,
    'NGC_3109':         None,
    'NGC_300':          None,
    'NGC_55':           None,
    'Sextans_A':        None,
    'Sextans_B':        None,
    'Bootes1':          None,
    'Sag_DIG':          None,
    'Sagittarius_dSph': None,
    'Sculptor_dSph':    None,
    'segue_1':          None,
    'sextans_1':        None,
}

# Fields that need explicit RA/Dec (not in Simbad or need overriding).
# search_radius in degrees.
PROP_DICT = {
    'Sag_DIG':         {'ra': 292.496,  'dec': -17.678,  'search_radius': 0.2},
    'Bootes1':         {'ra': 210.025,  'dec':  14.500,  'search_radius': None},
    'Sagittarius_dSph':{'ra': 283.829,  'dec': -30.545,  'search_radius': 0.5},
    'segue_1':         {'ra': 151.763,  'dec':  16.043,  'search_radius': None},
    'sextans_1':       {'ra': 153.275,  'dec':  -1.596,  'search_radius': None},
    'NGC_55':          {'ra':   3.723,  'dec': -39.197,  'search_radius': None},
    'NGC_300':         {'ra':  13.723,  'dec': -37.684,  'search_radius': None},
    'NGC_3109':        {'ra': None,     'dec': None,     'search_radius': None},
}

# Hard spatial cutoffs applied AFTER computing radec_offsets for certain crowded/large fields.
FIELD_SPATIAL_CUTOFFS = {
    # 'NGC_3109':         0.25,  # deg
    # 'Sextans_B':        0.15,
    # 'Sagittarius_dSph': 0.15,
}

# Sagittarius_dSph uses a custom centre instead of the LVD value.
SAGITTARIUS_RADEC_CENTER = np.array(
    [(18 + 55/60 + 19.5/3600) * 15, -(30 + 32/60 + 43/3600)]
)

# --- Joint (extended) likelihood (--likelihood joint) ---
JOINT_FLAG_P_QSO       = 0.90   # P(flagged as a QSO candidate | QSO): in_qso_candidates completeness
JOINT_FLAG_P_STAR_MQ   = 1e-4   # P(MILLIQUAS match | star): chance-coincidence rate
JOINT_LOGN_QSO_SIGMA   = 0.7    # prior width on ln N_qso around surface density × cone area
# Joint likelihood evaluated on at most this many sources (uniform random subset; training sets,
# count priors and memberships keep the full density).  50k keeps every classical dwarf in the
# DR3 sample at full density (Fornax 40k ≈ 2.5 h on 32 cores); crowded clusters/fields are thinned.
JOINT_MAX_SOURCES_DEFAULT = 50000
# Density TRAINING sets (member-region and background KDEs, CMD-conditional flag rates, 6-D XD MW
# background) use at most this many stars each (uniform random subset, the subtraction weights rescaled);
# the densities are still evaluated for every source.  Cones of 1.5-3e5 sources spent hours single-
# threaded in these fits (Crater II, NGC 6822, 2026-10-02).
TRAIN_MAX_SOURCES = int(os.environ.get("POP_FIT_TRAIN_MAX", 50000))   # env override for tests
# Member CMD training region (LAB_NOTEBOOK 2.28/2.29).  It is r_ell <= 2 catalogue r_h, PM-consistent, good mags.
# In crowded GC cores Gaia has few usable stars there, and a KDE of 5-30 stars is spiky, so faint members go to the
# MW class (N_dwarf/N_exp 0.22 vs 0.94).  When fewer than MEMBER_TRAIN_MIN stars lie inside 2 r_h, the radius
# grows along MEMBER_TRAIN_R_GRID (kept < bg_thresh / 2) to the first radius with >= MEMBER_TRAIN_MIN stars and an
# annulus-estimated purity >= MEMBER_TRAIN_MIN_PURITY.  If none qualifies, it takes the radius with the most net
# members at that purity, else stays at 2.  The background-subtraction area_ratio follows the radius.
# fit.py --member-train-min 0 restores the fixed 2 r_h.
MEMBER_TRAIN_MIN = 50
MEMBER_TRAIN_MIN_PURITY = 0.5
MEMBER_TRAIN_R_GRID = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
# dev_1123 W1 (GetGaia audit 11-23): faint-end coverage of the member CMD training set.  In dense GCs the 2 r_h
# set holds only the bright stars Gaia resolves in the crowded core (M3: 70 stars, G <= 20.18), so G 20.5-21 members
# got P ~ 0.  fit._member_train_radius also requires >= MEMBER_TRAIN_FAINT_MIN annulus-subtracted training stars in
# (G95 - 0.5, G95] (G95 = 95th-percentile G of the cone).  0 = off (pre-W1).
MEMBER_TRAIN_FAINT_MIN = 20
JOINT_HP_COMPLETENESS  = 0.82   # P(CRF3 ∪ MILLIQUAS | QSO in the quality-cut sample); fitted 0.80 NGC 300, 0.87 Boötes I
JOINT_LOGN_QSO_SIGMA_HP = 0.25  # prior width on ln N_qso when centred on the high-purity count
JOINT_LOGN_DWARF_SIGMA = 1.0    # prior width on ln N_dwarf around the annulus-subtracted excess
JOINT_LOGN_MW_SIGMA    = 1.0    # prior width on ln N_mw (the annulus pins it; kept weak)
JOINT_CMD_LOG_FLOOR    = -25.0  # floor on every class's log CMD density
