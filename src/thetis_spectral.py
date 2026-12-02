"""
Thetis radiometer spectra on a regular depth and wavelength grid.

Reads the Level1 files of the two radiometers (OCR1: downwelling irradiance E_d,
OCR2: upwelling radiance L_u; one file per cast) and writes the spectra on a
grid of 1-50 m at 0.1 m and 306-900 nm at 1 nm, in files of 10 days:

    <level2>/L2_THETIS_SPECTRAL_<start>_<end>.nc

Samples flagged in <variable>_qual are left out. The time of a cast is its
median sample time.

Run with the first and last day to process:

    python -m src.thetis_spectral 2022-03-21 2023-01-10
"""
import re
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from src.site import load_config
from src.thetis_level1_grid import DEPTH, window_start

WAVELENGTH = np.arange(306.0, 901.0)    # nm

# Level1 folder of each radiometer: variable, name of its time axis, unit
RADIOMETERS = {'OCR1': ('Ed', 'time_ocr', 'uW cm-2 nm-1'),
               'OCR2': ('Lu', 'time_ocr2', 'uW cm-2 nm-1 sr-1')}


def read_cast(path, var):
    """Time (s since 1970) and gridded spectra of one Level1 file."""
    nc = netCDF4.Dataset(path)
    depth = np.asarray(nc['depth'][:], dtype=float)
    wavelength = np.asarray(nc['wavelength'][:], dtype=float)
    spectra = np.asarray(nc[var][:], dtype=float)
    spectra[np.asarray(nc[var + '_qual'][:], dtype=float) > 0] = np.nan
    time = np.floor(np.nanmedian(np.asarray(nc['time'][:], dtype=float)))
    nc.close()

    order = np.argsort(depth)
    depth, spectra = depth[order], spectra[order]

    in_depth = (DEPTH >= depth.min()) & (DEPTH <= depth.max())
    on_depth = np.full((len(DEPTH), len(wavelength)), np.nan)
    for j in range(len(wavelength)):
        on_depth[in_depth, j] = np.interp(DEPTH[in_depth], depth, spectra[:, j])

    in_wl = (WAVELENGTH >= wavelength.min()) & (WAVELENGTH <= wavelength.max())
    out = np.full((len(DEPTH), len(WAVELENGTH)), np.nan)
    for i in range(len(DEPTH)):
        out[i, in_wl] = np.interp(WAVELENGTH[in_wl], wavelength, on_depth[i])
    return time, out


def write_window(path, casts):
    """Write the casts of one 10-day window to a file."""
    nc = netCDF4.Dataset(path, 'w')
    for name, values, unit in [('depth', DEPTH, 'm'), ('wavelength_ocr', WAVELENGTH, 'nm')]:
        nc.createDimension(name, len(values))
        v = nc.createVariable(name, 'f8', (name,))
        v[:], v.units = values, unit
    for inst, (var, time_name, unit) in RADIOMETERS.items():
        if casts[inst]:
            casts[inst].sort(key=lambda c: c[0])
            nc.createDimension(time_name, len(casts[inst]))
            t = nc.createVariable(time_name, 'f8', (time_name,))
            t[:], t.units = [c[0] for c in casts[inst]], 'seconds since 1970-01-01'
            v = nc.createVariable(var, 'f4', ('depth', 'wavelength_ocr', time_name), zlib=True)
            v[:], v.units = np.stack([c[1] for c in casts[inst]], axis=-1), unit
    nc.close()


def main(t_start, t_end):
    """Grid all casts between the two dates and write the 10-day files."""
    config = load_config()
    l1_dir, l2_dir = Path(config['data']['level1']), Path(config['data']['level2'])
    t_start, t_end = pd.Timestamp(t_start), pd.Timestamp(t_end)

    windows = defaultdict(lambda: defaultdict(list))
    for inst, (var, _, _) in RADIOMETERS.items():
        for f in sorted((l1_dir / inst).glob(f'L1_THETIS_{inst}_*.nc')):
            m = re.match(rf'L1_THETIS_{inst}_\d+_(\d{{8}})_(\d{{6}})\.nc', f.name)
            if m and t_start <= pd.Timestamp(m.group(1)) <= t_end:
                start = window_start(pd.Timestamp(m.group(1) + m.group(2)).to_pydatetime())
                windows[start][inst].append(read_cast(f, var))

    for start, casts in sorted(windows.items()):
        out = l2_dir / f'L2_THETIS_SPECTRAL_{start:%Y%m%d}_{start + timedelta(days=10):%Y%m%d}.nc'
        write_window(out, casts)
        print(f'{out.name}: {len(casts["OCR1"])} E_d casts, {len(casts["OCR2"])} L_u casts')


if __name__ == '__main__':
    main(*sys.argv[1:3])
