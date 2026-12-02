"""
Surface IOPs from the Thetis radiometer profiles (Section 2.5): Ed and Lu
averaged over 1-2 m, smoothed over wavelength, inverted with QAA and OC3, and
combined into daily means on the hourly grid.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import netCDF4
from scipy.signal import savgol_filter

from src.analysis.rrs_inversion import invert_profile

WL_MIN, WL_MAX = 400.0, 700.0
SAVGOL_WINDOW, SAVGOL_ORDER = 5, 3    # Savitzky-Golay over five bands, third order
SURFACE_DEPTH_RANGE = (1.0, 2.0)      # m
ED0_490_THRESHOLD = 5.0               # uW cm-2 nm-1, darker profiles are skipped
IOP_COLUMNS = ['aph_443', 'adg_443', 'bbp_443', 'bbp_s', 'chla_oc3']


def surface_spectra(nc_path, t_start, t_end, tolerance_s):
    """Yield (time, wavelengths, Ed, Lu, Ed(z) profile, depth) for each daytime
    radiometer profile in one spectral L2 file: Ed and Lu matched in time,
    averaged over 1-2 m and smoothed over wavelength."""
    nc = netCDF4.Dataset(str(nc_path))
    if 'Ed' not in nc.variables or 'Lu' not in nc.variables:   # some files lack radiometer data
        nc.close()
        return
    wl_full = np.array(nc.variables['wavelength_ocr'][:])
    ed_full = np.array(nc.variables['Ed'][:])        # (depth, wavelength, time)
    lu_full = np.array(nc.variables['Lu'][:])
    depth = np.array(nc.variables['depth'][:])
    t_ed = np.array(nc.variables['time_ocr'][:])
    t_lu = np.array(nc.variables['time_ocr2'][:]) if 'time_ocr2' in nc.variables else t_ed
    nc.close()

    keep = (wl_full >= WL_MIN) & (wl_full <= WL_MAX)
    wl, ed, lu = wl_full[keep], ed_full[:, keep, :], lu_full[:, keep, :]
    surface = (depth >= SURFACE_DEPTH_RANGE[0]) & (depth <= SURFACE_DEPTH_RANGE[1])
    i490 = int(np.argmin(np.abs(wl - 490.0)))
    for i_ed, t1 in enumerate(t_ed):
        t = datetime.utcfromtimestamp(float(t1))
        i_lu = int(np.argmin(np.abs(t_lu - t1)))
        if t < t_start or t > t_end or abs(float(t_lu[i_lu] - t1)) > tolerance_s:
            continue
        ed_s = np.nanmean(ed[surface, :, i_ed], axis=0)
        lu_s = np.nanmean(lu[surface, :, i_lu], axis=0)
        for spec in (ed_s, lu_s):
            ok = np.isfinite(spec)
            if ok.sum() >= SAVGOL_WINDOW:
                spec[ok] = savgol_filter(spec[ok], SAVGOL_WINDOW, SAVGOL_ORDER)
        if not np.isfinite(ed_s[i490]) or ed_s[i490] < ED0_490_THRESHOLD:
            continue
        if (np.isfinite(ed_s) & np.isfinite(lu_s) & (ed_s > 0)).sum() < 100:
            continue
        yield t, wl, ed_s, lu_s, ed[:, :, i_ed], depth


def compute_profile_iops(spectral_l2_paths, t_start, t_end):
    """QAA IOPs and OC3 chl-a for every accepted profile, indexed by time.
    Profiles with negative a_phi(443) or a_dg(443) are dropped."""
    rows = []
    for path in spectral_l2_paths:
        for t, wl, ed_s, lu_s, _, _ in surface_spectra(Path(path), t_start, t_end, tolerance_s=300.0):
            result = invert_profile(wl, ed_s, lu_s)
            if result is not None:
                rows.append({'time': pd.Timestamp(t), **result._asdict()})
    df = pd.DataFrame(rows).set_index('time').sort_index()
    return df[(df['aph_443'] >= 0) & (df['adg_443'] >= 0)]


def iops_to_hourly_grid(iops_df, hourly_index, is_day_hourly):
    """Daily means of the daytime profiles, assigned to every hour of that day."""
    is_day = pd.Series(is_day_hourly.astype(bool), index=hourly_index)
    daytime = iops_df.index.round('1h').map(lambda t: bool(is_day.get(t, False)))
    daily = iops_df.loc[daytime.values, IOP_COLUMNS].resample('1D').mean()
    out = daily.reindex(pd.to_datetime(hourly_index.floor('1D')))
    out.index = hourly_index
    return out
