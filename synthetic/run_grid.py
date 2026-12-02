"""
Generate a grid of synthetic dwarfs in a blank Gaia field and run fit.py on each.

    python run_grid.py --base DIR --blank BLANK.csv.gz --iso ISO.csv --qso-cache QSO.csv.gz \
        --n-target 10 100 --dist 65 --seeds 0 1 2 --configs joint_free joint_prior --parallel 4

Layout:  DIR/N{n}_d{dist}_s{seed}/field/           catalog, priors, truth, meta
         DIR/N{n}_d{dist}_s{seed}/{config}/        fit.py run directory (run.log, outputs)
Existing finished runs (membership.csv present) are skipped, so the grid can be resumed.
"""
import os, sys, json, shutil, argparse, subprocess, itertools, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
FIT = os.path.join(os.path.dirname(HERE), 'fit.py')
sys.path.insert(0, HERE)
from make_field import make_field

COMMON = ['--qso-correction', '--sampler', 'nutpie', '--draws', '750', '--tune', '750',
          '--chains', '4', '--spatial-draws', '750', '--spatial-tune', '400',
          '--n-member-samples', '500']
NEW = ['--bg-model', 'xd', '--bg-mag-bins', '3', '--cmd-member', 'bgsub']
CONFIGS = {
    'joint_free':        NEW + ['--likelihood', 'joint', '--fix-spatial', 'free'],
    'joint_prior':       NEW + ['--likelihood', 'joint', '--fix-spatial', 'prior'],
    'joint_cmdoff':      NEW + ['--likelihood', 'joint', '--fix-spatial', 'free', '--cmd-off'],
    'cond_new_prior':    NEW + ['--likelihood', 'conditional', '--fix-spatial', 'prior'],
    'cond_legacy_free':  ['--likelihood', 'conditional', '--fix-spatial', 'free'],
    # empirical GC template as the member CMD (needs --template-csv)
    'joint_tpl_free':    ['--bg-model', 'xd', '--bg-mag-bins', '3', '--cmd-member', 'template',
                          '--likelihood', 'joint', '--fix-spatial', 'free'],
    'joint_tpl_prior':   ['--bg-model', 'xd', '--bg-mag-bins', '3', '--cmd-member', 'template',
                          '--likelihood', 'joint', '--fix-spatial', 'prior'],
    # 6-D joint astrometry+photometry MW background
    'joint6_prior':      ['--bg-model', 'xd', '--bg-mag-bins', '3', '--cmd-member', 'bgsub',
                          '--likelihood', 'joint', '--fix-spatial', 'prior', '--bg-joint-cmd'],
    'joint6_tpl_prior':  ['--bg-model', 'xd', '--bg-mag-bins', '3', '--cmd-member', 'template',
                          '--likelihood', 'joint', '--fix-spatial', 'prior', '--bg-joint-cmd'],
    'joint6_tpl_free':   ['--bg-model', 'xd', '--bg-mag-bins', '3', '--cmd-member', 'template',
                          '--likelihood', 'joint', '--fix-spatial', 'free', '--bg-joint-cmd'],
}
TEMPLATE_CSV = None
FIELD = 'Synth'
# The pymc_env interpreter, called directly (conda run parses abbreviated options itself).
PYTHON = os.environ.get('POP_FIT_PYTHON', sys.executable)
QSO_NAME = 'gaia_dr3_qso_5.0deg_G21.0.csv.gz'


import queue
_SLOTS = queue.Queue()


def run_one(run_dir, field_dir, cfg, qso_cache):
    if os.path.exists(os.path.join(run_dir, 'gal_fitting_results', FIELD, 'membership.csv')):
        return run_dir, 'skipped'
    res = os.path.join(run_dir, 'gal_fitting_results', FIELD)
    os.makedirs(res, exist_ok=True)
    shutil.copy(qso_cache, os.path.join(res, QSO_NAME))
    slot = _SLOTS.get()                     # a disjoint core range per concurrent run
    cmd = (slot + [PYTHON, '-u', FIT, FIELD,
            '--gaia-csv', os.path.join(field_dir, 'catalog.csv.gz'),
            '--priors-json', os.path.join(field_dir, 'priors.json')] + COMMON + CONFIGS[cfg]
           + (['--template-csv', TEMPLATE_CSV] if 'template' in CONFIGS[cfg] else []))
    t0 = time.time()
    try:
        with open(os.path.join(run_dir, 'run.log'), 'w') as log:
            rc = subprocess.call(cmd, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
    finally:
        _SLOTS.put(slot)
    return run_dir, f'exit {rc} in {time.time() - t0:.0f}s'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', required=True)
    ap.add_argument('--blank', required=True)
    ap.add_argument('--iso', required=True)
    ap.add_argument('--qso-cache', required=True)
    ap.add_argument('--n-target', type=float, nargs='+', required=True)
    ap.add_argument('--dist', type=float, nargs='+', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--configs', nargs='+', default=['joint_free'], choices=list(CONFIGS))
    ap.add_argument('--rh', type=float, default=6.0)
    ap.add_argument('--template-csv', default=None, help='for the joint_tpl_* configs')
    ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--cores-per-run', type=int, default=8,
                    help='Each run is pinned (taskset) to its own block of this many cores: XLA '
                         'sizes its CPU thread pool to the affinity mask, so without pinning every '
                         'run spreads over the whole machine (0 disables pinning)')
    ap.add_argument('--core-offset', type=int, default=64,
                    help='First core of the first block')
    a = ap.parse_args()
    # runs execute inside their own directories: make every path absolute
    a.base, a.blank, a.iso, a.qso_cache = map(os.path.abspath, (a.base, a.blank, a.iso, a.qso_cache))
    global TEMPLATE_CSV
    TEMPLATE_CSV = os.path.abspath(a.template_csv) if a.template_csv else None
    jobs = []
    for n, d, s in itertools.product(a.n_target, a.dist, a.seeds):
        tag = f'N{int(n)}_d{int(d)}_s{s}'
        field_dir = os.path.join(a.base, tag, 'field')
        if not os.path.exists(os.path.join(field_dir, 'meta.json')):
            m = make_field(a.blank, a.iso, field_dir, n, d, rh_arcmin=a.rh,
                           seed=1000 * s + int(n) + int(d))
            print(f'{time.strftime("%H:%M:%S")} generated {tag}: {m["n_injected"]} members', flush=True)
        for cfg in a.configs:
            jobs.append((os.path.join(a.base, tag, cfg), field_dir, cfg, a.qso_cache))
    for k in range(a.parallel):
        lo = a.core_offset + k * a.cores_per_run
        _SLOTS.put(['taskset', '-c', f'{lo}-{lo + a.cores_per_run - 1}'] if a.cores_per_run > 0 else [])
    print(f'{time.strftime("%H:%M:%S")} {len(jobs)} runs, {a.parallel} at a time', flush=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        for i, (rd, st) in enumerate(ex.map(lambda j: run_one(*j), jobs), 1):
            print(f'{time.strftime("%H:%M:%S")} [{i}/{len(jobs)}] {os.path.relpath(rd, a.base)}: {st}', flush=True)


if __name__ == '__main__':
    main()
