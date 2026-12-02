"""Day-0: build $POPFIT_DATA/gaiadr4_crf4_in_crf4_source_ids.npy (int64, sorted, unique) = gaia_crf4 rows with
in_crf4 = true, read from the local DR4 mirror (GAIA_DR4_ROOT or ~/gaia/dr4).  The DR4 analogue of
gaiadr3_agn_cross_id_source_ids.npy (high-purity QSO flag; data.crf3_flags under --release dr4).

    POPFIT_DATA=... python dr4_tools/build_crf4_ids.py [--out PATH]
"""
import argparse
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dr4_local'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gaia_dr4_local as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.out is None:
        from config import popfit_data_path
        a.out = popfit_data_path('gaiadr4_crf4_in_crf4_source_ids.npy', must_exist=False)
    G.require_columns('gaia_crf4', ['source_id', 'in_crf4'])
    files = G.files_in_regions('gaia_crf4', G.regions('gaia_crf4'))
    t = pa.concat_tables([pq.read_table(f, columns=['source_id', 'in_crf4']) for f in files])
    n_all = t.num_rows
    sid = t.filter(t['in_crf4'])['source_id'].to_numpy()
    if sid.dtype != np.int64 or len(np.unique(sid)) != len(sid):
        raise SystemExit('gaia_crf4 in_crf4 ids fail integrity (int64, unique)')
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists; refusing to overwrite')
    np.save(a.out, np.sort(sid))
    print(f'gaia_crf4: {n_all:,} rows, in_crf4 {len(sid):,} -> {a.out}')


if __name__ == '__main__':
    main()
