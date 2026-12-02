"""DR3 bit-exact regression test for the dr4 branch (HANDOFF_CCA_DR4.md: "--release dr3 must stay bit-identical").

Runs recipe A (RUN_RECIPES.md §2 A; seed 42) on Segue 1 with THIS checkout's fit.py, from the Gaia caches of a
baseline run made with the frozen tag dr3-v14p-portable on the SAME machine (same cache bytes -> same input row
order, see LAB_NOTEBOOK_CCA 12-01: bit-identical reruns on one machine), then compares exactly:
  * trace groups posterior, warmup_posterior, sample_stats: values (.equals; attrs carry created_at);
  * posterior_parameter_summaries.csv posterior_* columns;   * membership.csv.
The prior_* / prior group are unseeded (differ run to run in the frozen code too) and are not compared.

    python dr4_tools/regress_dr3.py --baseline RUN_DIR --workdir NEW_RUN_DIR [--field segue_1] [-- extra fit.py args]

RUN_DIR / NEW_RUN_DIR hold gal_fitting_results/<field>/.  Exit 0 = identical.  ~20 min on 1 CPU.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import pandas as pd

RECIPE_A = ['--qso-correction', '--sampler', 'nutpie', '--draws', '1000', '--tune', '1000', '--chains', '4',
            '--spatial-draws', '1000', '--spatial-tune', '500', '--n-member-samples', '1000', '--fix-spatial', 'free',
            '--seed', '42', '--qso-sys', 'off', '--bright-frame-correction', 'none', '--cstar-as-missing-colour',
            '--mw-tail', '1e-3', '--perspective', '--qso-gaiaonly-budget', '--mw-flag-rate', 'residual',
            '--bg-annulus-tail', '10']


def compare(d1, d2, field):
    import xarray as xr
    a, b = os.path.join(d1, 'gal_fitting_results', field), os.path.join(d2, 'gal_fitting_results', field)
    ok = True
    for g in ['posterior', 'warmup_posterior', 'sample_stats']:
        t1 = xr.open_dataset(os.path.join(a, f'{field}_trace.nc'), group=g, engine='h5netcdf')
        t2 = xr.open_dataset(os.path.join(b, f'{field}_trace.nc'), group=g, engine='h5netcdf')
        eq = bool(t1.equals(t2)); ok &= eq
        print(f'trace {g:17s} identical: {eq}')
    s1 = pd.read_csv(os.path.join(a, 'posterior_parameter_summaries.csv'))
    s2 = pd.read_csv(os.path.join(b, 'posterior_parameter_summaries.csv'))
    pc = ['parameter'] + [c for c in s1.columns if c.startswith('posterior_')]
    eq = s1[pc].equals(s2[pc]); ok &= eq
    print(f'posterior summary  identical: {eq}')
    eq = pd.read_csv(os.path.join(a, 'membership.csv')).equals(pd.read_csv(os.path.join(b, 'membership.csv')))
    ok &= eq
    print(f'membership.csv     identical: {eq}')
    return ok


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index('--') + 1:] if '--' in argv else []
    argv = argv[:argv.index('--')] if '--' in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--baseline', required=True); ap.add_argument('--workdir', required=True)
    ap.add_argument('--field', default='segue_1'); ap.add_argument('--compare-only', action='store_true')
    a = ap.parse_args(argv)
    if not a.compare_only:
        src = os.path.join(a.baseline, 'gal_fitting_results', a.field)
        caches = sorted(glob.glob(os.path.join(src, '*.csv.gz')))
        if not caches:
            raise SystemExit(f'no Gaia caches in {src}')
        dst = os.path.join(a.workdir, 'gal_fitting_results', a.field)
        if os.path.exists(os.path.join(dst, 'membership.csv')):
            raise SystemExit(f'{dst} already has results; use a fresh --workdir or --compare-only')
        os.makedirs(dst, exist_ok=True)
        for c in caches:
            shutil.copy2(c, dst)
        fit = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fit.py')
        cmd = [sys.executable, fit, a.field] + RECIPE_A + extra
        print('running:', ' '.join(cmd), flush=True)
        with open(os.path.join(a.workdir, 'regress_run.log'), 'w') as fh:
            r = subprocess.run(cmd, cwd=a.workdir, stdout=fh, stderr=subprocess.STDOUT)
        if r.returncode:
            raise SystemExit(f'fit.py failed (rc {r.returncode}); see {a.workdir}/regress_run.log')
    ok = compare(a.baseline, a.workdir, a.field)
    print('DR3 REGRESSION', 'PASS (bit-identical)' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
