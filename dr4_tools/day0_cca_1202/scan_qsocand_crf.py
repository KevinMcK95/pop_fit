"""All-sky scan of the local DR4 qso_candidates table -> dr4/qso_candidates_flags.parquet (source_id, gaia_crf_source
+ the Gaia-internal purity columns).  gaia_crf4 itself is unreadable on the mirror (12-02); gaia_crf_source is the
CRF4 membership flag (Gaia Collaboration 2026 Content & Properties §9.5)."""
import os, sys, time
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
sys.path.insert(0, os.path.expanduser('~/home/pop_fit_work/local_dr4'))
import gaia_dr4_local as G
COLS = ['source_id', 'gaia_crf_source', 'classprob_dsc_combmod_quasar', 'classprob_dsc_combmod_galaxy',
        'classlabel_dsc_joint', 'vari_best_class_name', 'fractional_variability_g', 'host_galaxy_flag',
        'host_galaxy_detected', 'source_selection_flags', 'redshift_qsoc']
G.require_columns('qso_candidates', COLS)
regs = G.regions('qso_candidates'); t0 = time.time(); parts = []
for i, r in enumerate(regs):
    for f in G.files_in_regions('qso_candidates', [r]):
        parts.append(pq.read_table(f, columns=COLS))
    if (i + 1) % 300 == 0:
        print(i + 1, len(regs), f'{time.time() - t0:.0f}s', flush=True)
t = pa.concat_tables(parts).sort_by('source_id')
pq.write_table(t, 'dr4/qso_candidates_flags.parquet', compression='zstd')
n = t.num_rows; ncrf = pc.sum(t['gaia_crf_source']).as_py()
print(f'rows {n:,} (paper: 5,370,820); gaia_crf_source true {ncrf:,} (CRF4 paper: 2,827,696); unique ids {pc.count_distinct(t["source_id"]).as_py():,}')
