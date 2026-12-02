"""DR4 VOParquet layout helpers (Flatiron mirror, /mnt/ceph/users/gaia/dr4): cone -> file list by region partition.

Layout (from ~/gaia/scripts/demos/dr4_parquet_layout_demo.py):  <Table>/data/region=<cell>/sector_*/<...>.parquet
<cell> = nested HEALPix cell: first char 0-B = base pixel, one digit 0-3 per further level; depth adapts to density.
A region overlaps a cone cell iff one name is a prefix of the other.

    files, regions = files_for_cone(table_data_dir, ra, dec, r_deg)

Hard errors: no region directories, a cone cell that no region covers (a hole in the mirror), or a selected region
with no parquet files.  Only the top-level `region=*` names are listed (one directory read) and then only inside the
selected regions -- no crawl.  NOT YET RUN ON DR4 (written 12-01 from the demo; check on day 0).
"""
import glob
import os

import numpy as np

BASE = '0123456789AB'


def cell_name(level, pix):
    name = BASE[pix >> (2 * level)]
    for k in range(level - 1, -1, -1):
        name += str((pix >> (2 * k)) & 3)
    return name


def cone_cells(ra, dec, r_deg, level=None):
    import healpy as hp
    if level is None:   # cells about the cone size, at least level 6 so that small cones prune well
        level = int(np.clip(np.floor(np.log2(58.6 / max(r_deg, 1e-3))), 6, 12))
    pix = hp.query_disc(2 ** level, hp.ang2vec(ra, dec, lonlat=True), np.radians(r_deg),
                        nest=True, inclusive=True, fact=16)
    return [cell_name(level, int(p)) for p in pix]


def list_regions(table_data_dir):
    regs = [d[len('region='):] for d in os.listdir(table_data_dir) if d.startswith('region=')]
    if not regs:
        raise RuntimeError(f'no region=* partitions in {table_data_dir}')
    return regs


def regions_for_cells(regions, cells):
    import bisect
    rs = set(regions); srt = sorted(rs)
    sel, uncovered = set(), []
    for c in cells:
        hit = {c[:n] for n in range(1, len(c) + 1) if c[:n] in rs}          # the cell or an ancestor region
        i = bisect.bisect_left(srt, c)                                      # deeper regions: names starting with c
        while i < len(srt) and srt[i].startswith(c):
            hit.add(srt[i]); i += 1
        if not hit:
            uncovered.append(c)
        sel |= hit
    if uncovered:
        raise RuntimeError(f'cone cells not covered by any region partition: {uncovered[:10]}')
    return sorted(sel)


def files_for_cone(table_data_dir, ra, dec, r_deg):
    regs = regions_for_cells(list_regions(table_data_dir), cone_cells(ra, dec, r_deg))
    files = []
    for r in regs:
        f = sorted(glob.glob(os.path.join(table_data_dir, f'region={r}', '*', '*.parquet')))
        if not f:
            raise RuntimeError(f'region={r} has no parquet files')
        files += f
    return files, regs


def _selftest():
    """Synthetic region tree (adaptive depth) -> cone selection must equal brute force at level 12."""
    import tempfile
    import healpy as hp
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        # adaptive tree: depth 2 everywhere, refined to depth 8 in cells near the test cones (as in dense fields)
        cones = [(15.0183, -33.7186, 1.49), (151.763, 16.043, 0.5), (13.72, -37.68, 0.667),
                 (0.1, 89.9, 0.3), (359.95, -10, 2.0), (266.4, -28.9, 0.05)]
        hot = set()
        for ra, dec, rr in cones:   # level-8 cells within 1.5 r of each cone, and all their ancestors
            for p in hp.query_disc(256, hp.ang2vec(ra, dec, lonlat=True), np.radians(1.5 * rr), nest=True,
                                   inclusive=True):
                nm = cell_name(8, int(p)); hot |= {nm[:n] for n in range(1, 10)}
        regions = []

        def split(name, depth):
            if depth >= 8 or (depth >= 2 and name not in hot) or (depth >= 3 and rng.random() < 0.1):
                regions.append(name); return
            for k in range(4):
                split(name + str(k), depth + 1)
        for b in BASE:
            split(b, 0)
        print(f'  synthetic tree: {len(regions):,} regions, depth {min(map(len, regions)) - 1}-{max(map(len, regions)) - 1}')
        for r in regions:
            os.makedirs(os.path.join(d, f'region={r}', 'sector_001'))
            open(os.path.join(d, f'region={r}', 'sector_001', f'x_{r}.parquet'), 'w').close()
        for ra, dec, rr in cones:
            files, sel = files_for_cone(d, ra, dec, rr)
            pix12 = hp.query_disc(4096, hp.ang2vec(ra, dec, lonlat=True), np.radians(rr), nest=True, inclusive=True)
            rs = set(regions)
            need = {nm[:n] for p in pix12 for nm in [cell_name(12, int(p))] for n in range(1, 14) if nm[:n] in rs}
            assert need <= set(sel), (ra, dec, sorted(need - set(sel))[:5])
            print(f'  cone ({ra}, {dec}, {rr}): {len(sel)} regions selected, {len(need)} strictly needed -- OK')
    print('dr4_layout self-test PASSED')


if __name__ == '__main__':
    _selftest()
