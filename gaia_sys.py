"""
Per-star correction of Gaia DR3 astrometric systematics with the recommended model (LAB_NOTEBOOK 2.22):

    corrected = Gaia value  −  [ L21 parallax zero point ]  −  qso_sys(ra, dec, G, sol, pseudocolour)  −  GP(ra, dec, G, sol)

  * L21     Lindegren+2021b parallax zero point (parallax only; optional, needs nu_eff / pseudocolour / ecl_lat / sol).
  * qso_sys all-sky QSO calibration (qso_sys.py): magnitude-dependent PM frame term relative to G = 20 (VSH l <= 3 per
            G bin and 5p/6p) + parallax (6p pseudocolour offset + SH l <= 3).  Deterministic.
  * GP      crf3g sky x magnitude Gaussian process with the v2 kernel (gaia_dr3_sys_kernel_crf3g_v2.json), conditioned
            on the individual CRF3 QSOs around the star (after drift, L21 and qso_sys): the local degree-scale field.
            Exact GP per HEALPix nside-16 tile of stars, QSOs within (tile radius + margin) of the tile centre.
Units: mas (parallax), mas/yr (PM).  All corrections are to be SUBTRACTED.  The secular-aberration drift
(~5 µas/yr) is NOT removed: corrected PMs are in the Gaia/QSO frame, like the raw catalogue.

Uncertainty: sig_* is the GP posterior s.d. per star.  It is CORRELATED between nearby stars (same QSOs): for any
average over many stars (e.g. a bulk PM) use group_covariance(), never sig/sqrt(N).  The qso_sys term is treated
as exact (its fit uncertainty is << the GP term).

Python:
    import sys; sys.path.insert(0, '/path/to/this/repository')
    from gaia_sys import GaiaSysModel
    m = GaiaSysModel()                                    # v2 kernel, default qso_sys + QSO file
    out = m.apply(gaia_df)                                # Gaia column names in, *_corr / *_sys_sig columns out
    c = m.correction(ra, dec, G, sol, pseudocolour)       # dict of arrays: d_pmra, d_pmdec, d_plx, sig_*, parts
    C = m.group_covariance(ra, dec, G, sol)               # (3, N, N) GP posterior covariance of the correction
CLI:
    python gaia_sys.py IN.csv OUT.csv [--no-l21] [--kernel PATH]
    python gaia_sys.py --build-qso                        # (re)build the compact QSO file from the CRF3 chunks
Inputs for apply(): ra, dec, pmra, pmdec, parallax, phot_g_mean_mag, astrometric_params_solved (31 = 5p, 95 = 6p),
pseudocolour (6p), and for L21 also nu_eff_used_in_astrometry and ecl_lat.
"""
import os, sys, glob, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gp_sys as GP, qso_sys as QS
from config import QSO_SYS_PATH, popfit_data_path

# portable build: systematics-model files under $POPFIT_DATA/systematics_models/ (NOT in the data bundle)
DATA = popfit_data_path('systematics_models', must_exist=False) + '/'
KERNEL_V2 = DATA + 'gaia_dr3_sys_kernel_crf3g_v2.json'
QSO_FILE = DATA + 'crf3_qso_resid_dr3.parquet'
CHUNKS = popfit_data_path('systematics_models/kernel_chunks', must_exist=False) + '/crf3_*.csv.gz'
DEG = np.pi / 180


def _vec(ra, dec):
    ra, dec = np.asarray(ra, float) * DEG, np.asarray(dec, float) * DEG
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def build_qso_file(out=QSO_FILE, chunks=CHUNKS):
    """Compact CRF3 QSO table: residuals r = (pmra - drift, pmdec - drift, parallax after L21), errors, and the
    qso_sys correction at each QSO.  Cuts: RUWE < 1.4, 5p/6p, G < 21, finite astrometry (no latitude cut here)."""
    import data as D
    from utils import secular_aberration_pm
    cols = ['source_id', 'ra', 'dec', 'b', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error', 'parallax', 'parallax_error',
            'phot_g_mean_mag', 'nu_eff_used_in_astrometry', 'pseudocolour', 'ecl_lat', 'astrometric_params_solved', 'ruwe']
    df = pd.concat([pd.read_csv(f, usecols=cols) for f in sorted(glob.glob(chunks))], ignore_index=True).drop_duplicates('source_id')
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df[(df.ruwe < 1.4) & df.astrometric_params_solved.isin([31, 95]) & (df.phot_g_mean_mag < 21)
            & np.isfinite(df.pmra) & np.isfinite(df.pmdec) & np.isfinite(df.parallax)].reset_index(drop=True)
    df = D.apply_parallax_zeropoint(df, gcol='phot_g_mean_mag', what='CRF3 QSOs')
    dr, dd = secular_aberration_pm(df.ra, df.dec)
    qs = QS.correction(QSO_SYS_PATH, df.ra.to_numpy(float), df.dec.to_numpy(float), df.phot_g_mean_mag.to_numpy(float),
                       df.astrometric_params_solved.to_numpy(), df.pseudocolour.to_numpy(float))
    out_df = pd.DataFrame(dict(source_id=df.source_id.to_numpy(np.int64), ra=df.ra, dec=df.dec, b=df.b, G=df.phot_g_mean_mag,
                               sol=df.astrometric_params_solved.astype(int),
                               r_pmra=df.pmra - np.asarray(dr, float), r_pmdec=df.pmdec - np.asarray(dd, float), r_plx=df.parallax,
                               e_pmra=df.pmra_error, e_pmdec=df.pmdec_error, e_plx=df.parallax_error,
                               qs_pmra=qs[:, 0], qs_pmdec=qs[:, 1], qs_plx=qs[:, 2]))
    out_df.to_parquet(out)
    print(f'wrote {out}: {len(out_df):,} CRF3 QSOs')
    return out


class GaiaSysModel:
    """qso_sys + crf3g GP (v2 kernel) systematics model; see the module docstring."""
    LABS = ('pmra', 'pmdec', 'plx')

    def __init__(self, kernel_path=KERNEL_V2, qso_sys_path=QSO_SYS_PATH, qso_file=QSO_FILE, min_qso_b=15.0,
                 margin_deg=2.0, tile_nside=16, noise_scale=1.2, clip_sigma=5.0, star_chunk=10000):
        import healpy as hp
        self.hp = hp
        GP.CRF3G_KERNEL_PATH = kernel_path
        self.comps = GP.crf3g_components()
        self.kernel_path, self.qso_sys_path = kernel_path, qso_sys_path
        self.tile_nside, self.star_chunk = tile_nside, star_chunk
        self.radius = np.degrees(hp.max_pixrad(tile_nside)) + margin_deg
        if not os.path.exists(qso_file):
            raise FileNotFoundError(f'{qso_file} missing: run  python gaia_sys.py --build-qso')
        q = pd.read_parquet(qso_file)
        q = q[np.abs(q.b) > min_qso_b].reset_index(drop=True)
        R = q[[f'r_{l}' for l in self.LABS]].to_numpy(float) - q[[f'qs_{l}' for l in self.LABS]].to_numpy(float)
        E = q[[f'e_{l}' for l in self.LABS]].to_numpy(float)
        G = q.G.to_numpy(float)
        V = E**2 + np.column_stack([np.sqrt(c['k'](0.0)) * c['h'](G) for c in self.comps])**2
        ok = np.all(R**2 / V < clip_sigma**2, axis=1)
        self.q_id = q.source_id.to_numpy(np.int64)[ok]
        self.q_vec, self.q_G, self.q_sol = _vec(q.ra[ok], q.dec[ok]), G[ok], q.sol.to_numpy()[ok]
        self.q_R, self.q_var = R[ok], noise_scale**2 * E[ok]**2

    # ---------------------------------------------------------------------------------------------------------------
    def _amp(self, c, G, sol):
        cp = self.comps[c]
        return np.where(np.asarray(sol) == 95, cp['a6'], 1.0) * cp['h'](G)

    def _condition(self, centre_vec, radius, exclude_ids=None):
        """QSOs within radius (deg) of a unit vector; returns indices and per-component (L, alpha)."""
        sel = np.flatnonzero(self.q_vec @ centre_vec > np.cos(radius * DEG))
        if exclude_ids is not None and len(exclude_ids):
            sel = sel[~np.isin(self.q_id[sel], exclude_ids)]
        th = np.degrees(np.arccos(np.clip(self.q_vec[sel] @ self.q_vec[sel].T, -1, 1)))
        G, sol = self.q_G[sel], self.q_sol[sel]
        fac = []
        for c, cp in enumerate(self.comps):
            a = self._amp(c, G, sol)
            K = cp['k'](th) * GP._rho(G, G, cp['L']) * np.outer(a, a)
            K[np.diag_indices_from(K)] += self.q_var[sel, c]
            L = np.linalg.cholesky(K)
            fac.append((L, np.linalg.solve(L.T, np.linalg.solve(L, self.q_R[sel, c]))))
        return sel, fac

    def _cross(self, c, sv, sG, ssol, sel):
        cp = self.comps[c]
        th = np.degrees(np.arccos(np.clip(sv @ self.q_vec[sel].T, -1, 1)))
        return cp['k'](th) * GP._rho(sG, self.q_G[sel], cp['L']) * np.outer(self._amp(c, sG, ssol), self._amp(c, self.q_G[sel], self.q_sol[sel]))

    def gp(self, ra, dec, G, sol, exclude_ids=None):
        """GP posterior mean and s.d. of the residual field (after qso_sys) at each star: (N, 3), (N, 3)."""
        hp = self.hp
        v = _vec(ra, dec); G = np.where(np.isfinite(G), np.asarray(G, float), 20.0); sol = np.asarray(sol)
        tile = hp.vec2pix(self.tile_nside, v[:, 0], v[:, 1], v[:, 2])
        mean = np.full((len(v), 3), np.nan); sd = np.full((len(v), 3), np.nan)
        for t in np.unique(tile):
            idx = np.flatnonzero(tile == t)
            sel, fac = self._condition(np.array(hp.pix2vec(self.tile_nside, t)), self.radius, exclude_ids)
            for k in range(0, len(idx), self.star_chunk):
                ii = idx[k:k + self.star_chunk]
                for c, cp in enumerate(self.comps):
                    Ks = self._cross(c, v[ii], G[ii], sol[ii], sel)
                    L, alpha = fac[c]
                    mean[ii, c] = Ks @ alpha
                    W = np.linalg.solve(L, Ks.T)
                    prior = cp['k'](0.0) * self._amp(c, G[ii], sol[ii])**2
                    sd[ii, c] = np.sqrt(np.maximum(prior - np.sum(W**2, 0), 0.0))
        return mean, sd

    def group_covariance(self, ra, dec, G, sol, exclude_ids=None):
        """(3, N, N) GP posterior covariance of the correction for a compact group of stars (conditioned once on the
        QSOs within the group's extent + margin of its centroid).  Use for averages over the group."""
        v = _vec(ra, dec); G = np.where(np.isfinite(G), np.asarray(G, float), 20.0); sol = np.asarray(sol)
        cen = v.mean(0); cen /= np.linalg.norm(cen)
        ext = np.degrees(np.arccos(np.clip(v @ cen, -1, 1))).max()
        sel, fac = self._condition(cen, ext + self.radius - np.degrees(self.hp.max_pixrad(self.tile_nside)), exclude_ids)
        th = np.degrees(np.arccos(np.clip(v @ v.T, -1, 1)))
        C = np.zeros((3, len(v), len(v)))
        for c, cp in enumerate(self.comps):
            a = self._amp(c, G, sol)
            Kss = cp['k'](th) * GP._rho(G, G, cp['L']) * np.outer(a, a)
            W = np.linalg.solve(fac[c][0], self._cross(c, v, G, sol, sel).T)
            C[c] = Kss - W.T @ W
        return C

    def correction(self, ra, dec, G, sol, pseudocolour=None, return_parts=True, exclude_ids=None):
        """Total correction to SUBTRACT (qso_sys + GP; no L21) and the GP s.d.; arrays of length N."""
        N = len(np.atleast_1d(ra))
        pc = np.full(N, np.nan) if pseudocolour is None else np.asarray(pseudocolour, float)
        qs = QS.correction(self.qso_sys_path, np.asarray(ra, float), np.asarray(dec, float), np.asarray(G, float), np.asarray(sol), pc)
        gm, gs = self.gp(ra, dec, G, sol, exclude_ids)
        out = {}
        for c, lab in enumerate(self.LABS):
            out[f'd_{lab}'] = qs[:, c] + gm[:, c]; out[f'sig_{lab}'] = gs[:, c]
            if return_parts:
                out[f'qso_sys_{lab}'] = qs[:, c]; out[f'gp_{lab}'] = gm[:, c]
        return out

    def apply(self, df, l21=True, exclude_ids=None):
        """Copy of a Gaia table with pmra_corr, pmdec_corr, parallax_corr (+ *_sys_sig and the parts)."""
        df = df.copy()
        sol = df['astrometric_params_solved'].to_numpy()
        plx = df['parallax'].to_numpy(float)
        if l21:
            import data as D
            t = D.apply_parallax_zeropoint(df.assign(parallax=np.zeros(len(df))), gcol='phot_g_mean_mag', what='stars')
            zp = -t['parallax'].to_numpy(float)                       # the zero point that apply_parallax_zeropoint subtracted
            df['l21_zp'] = zp; plx = plx - np.nan_to_num(zp)
        c = self.correction(df['ra'], df['dec'], df['phot_g_mean_mag'].to_numpy(float), sol,
                            df['pseudocolour'] if 'pseudocolour' in df else None, exclude_ids=exclude_ids)
        df['pmra_corr'] = df['pmra'].to_numpy(float) - c['d_pmra']
        df['pmdec_corr'] = df['pmdec'].to_numpy(float) - c['d_pmdec']
        df['parallax_corr'] = plx - c['d_plx']
        for lab, col in (('pmra', 'pmra'), ('pmdec', 'pmdec'), ('plx', 'parallax')):
            df[f'{col}_sys_sig'] = c[f'sig_{lab}']; df[f'{col}_qso_sys'] = c[f'qso_sys_{lab}']; df[f'{col}_gp'] = c[f'gp_{lab}']
        return df


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('inp', nargs='?'); ap.add_argument('out', nargs='?')
    ap.add_argument('--kernel', default=KERNEL_V2); ap.add_argument('--no-l21', action='store_true')
    ap.add_argument('--build-qso', action='store_true')
    a = ap.parse_args()
    if a.build_qso:
        build_qso_file(); sys.exit(0)
    t0 = time.time()
    d = pd.read_csv(a.inp)
    out = GaiaSysModel(kernel_path=a.kernel).apply(d, l21=not a.no_l21)
    out.to_csv(a.out, index=False)
    print(f'corrected {len(out):,} sources -> {a.out} ({time.time() - t0:.0f}s)')
