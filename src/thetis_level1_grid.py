"""
Thetis profiles on a regular depth grid.

Reads the Level1 files of the Thetis profiler (one file per cast and instrument)
and writes all variables on a depth grid of 1-50 m at 0.1 m, one column per
cast, in files of 10 days:

    <level2>/L2_THETIS_L1GRID_<start>_<end>.nc

Samples flagged in <variable>_qual are left out. The time of a cast is the time
of its first CTD sample.

Run with the first and last day to process:

    python -m src.thetis_level1_grid 2022-03-21 2023-01-10
"""
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.site import load_config

DEPTH = np.arange(1, 50.1, 0.1)    # m

# Level1 folder of each instrument and the variables read from it
INSTRUMENTS = {
    'CTD': ['cond', 'temp', 'sal', 'cond20'],
    'DO': ['do', 'dosat'],
    'PAR': ['par'],
    'TRIP1': ['bb440', 'bb532', 'bb630'],
    'TRIP2': ['bb700', 'chla', 'cdom'],
    'ACS': ['a700', 'b700', 'c700', 'aLH676', 'Sk', 'a412', 'a443', 'a490', 'a510', 'a555', 'a670'],
}
# wavelengths (nm) at which the AC-S absorption is kept
ACS_BANDS = {'a412': 412, 'a443': 443, 'a490': 490, 'a510': 510, 'a555': 555, 'a670': 670}


def to_grid(depth, values):
    """Interpolate one cast linearly onto the depth grid."""
    out = np.full(DEPTH.shape, np.nan)
    inside = (DEPTH >= depth.min()) & (DEPTH <= depth.max())
    order = np.argsort(depth, kind='stable')
    sd = depth[order]
    x = DEPTH[inside]
    lo = np.searchsorted(sd, sd[np.searchsorted(sd, x, 'right') - 1], 'left')
    hi = np.searchsorted(sd, x, 'left')
    y0, y1 = values[order[lo]], values[order[hi]]
    with np.errstate(invalid='ignore', divide='ignore'):
        out[inside] = y0 + (x - sd[lo]) * (y1 - y0) / (sd[hi] - sd[lo])
    return out


def read_cast(path, inst):
    """Start time and gridded variables of one Level1 file."""
    d = xr.open_dataset(path)
    data = {}
    for var in INSTRUMENTS[inst]:
        if var in ACS_BANDS:
            w = np.argmin(np.abs(d['wavelength'].values - ACS_BANDS[var]))
            v, q = d['a'].values[:, w], d['a_qual'].values[:, w]
        else:
            v, q = d[var].values, d[var + '_qual'].values
        data[var] = to_grid(d['depth'].values.astype(float), np.where(q > 0, np.nan, v))
    t0 = pd.Timestamp(d['time'].values.ravel()[0])
    d.close()
    return t0, data


def window_start(t):
    """Start of the 10-day file window that contains time t."""
    start = datetime(2018, 1, 1)
    while start < t - timedelta(days=10):
        start += timedelta(days=10)
    return start


def main(t_start, t_end):
    """Grid all casts between the two dates and write the 10-day files."""
    config = load_config()
    l1_dir, l2_dir = Path(config['data']['level1']), Path(config['data']['level2'])
    t_start, t_end = pd.Timestamp(t_start), pd.Timestamp(t_end)

    casts = defaultdict(dict)
    for inst in INSTRUMENTS:
        for f in sorted((l1_dir / inst).glob(f'L1_THETIS_{inst}_*.nc')):
            m = re.match(rf'L1_THETIS_{inst}_(\d+)_(\d{{8}})_\d{{6}}\.nc', f.name)
            if m and t_start <= pd.Timestamp(m.group(2)) <= t_end:
                casts[m.group(1)][inst] = f

    windows = defaultdict(list)
    for files in casts.values():
        t_cast, col = None, {}
        for inst in INSTRUMENTS:          # CTD first: its start time is the cast time
            if inst in files:
                t0, data = read_cast(files[inst], inst)
                t_cast = t_cast or t0
                col.update(data)
        windows[window_start(t_cast)].append((t_cast, col))

    variables = [v for vs in INSTRUMENTS.values() for v in vs]
    for start, cols in sorted(windows.items()):
        cols.sort(key=lambda c: c[0])
        empty = np.full(DEPTH.shape, np.nan)
        ds = xr.Dataset({v: (('depth', 'time'), np.column_stack([c.get(v, empty) for _, c in cols]))
                         for v in variables},
                        coords={'depth': DEPTH, 'time': [t for t, _ in cols]})
        out = l2_dir / f'L2_THETIS_L1GRID_{start:%Y%m%d}_{start + timedelta(days=10):%Y%m%d}.nc'
        ds.to_netcdf(out, encoding={'time': {'units': 'seconds since 1970-01-01 00:00:00', 'dtype': 'float64'}})
        print(f'{out.name}: {len(cols)} casts')


if __name__ == '__main__':
    main(*sys.argv[1:3])
