"""DR4 target cones from the tables readable on 12-02 morning: all_source_astrometry + photometry + flags (no ap_class /
gaia_source: permissions).  Fit-identical centres / radii.  -> <target>_local3.parquet + .log.json"""
import json, os, sys
import pyarrow.parquet as pq
sys.path.insert(0, os.path.expanduser('~/home/pop_fit_work/local_dr4'))
import gaia_dr4_local as G
T = {'sculptor': (15.0183, -33.7186, 1.4893), 'ngc_0300': (13.7229167, -37.68444444, 0.6667), 'leo_1': (152.1146, 12.3059, 0.5)}
for t, (ra, dec, r) in T.items():
    tab, log = G.cone_joined(ra, dec, r, spec=('all_source_astrometry', 'all_source_photometry', 'all_source_flags'))
    pq.write_table(tab, f'{t}_local3.parquet', compression='zstd')
    json.dump(log, open(f'{t}_local3.log.json', 'w'), indent=1, default=str)
    print(t, tab.num_rows, log.get('astrometric_params_counts'), flush=True)
