"""
Light attenuation from the Thetis PAR profiles (Section 2.4).

For each daytime profile the euphotic depth is read from the profile and the
diffuse attenuation coefficient Kd is fitted to ln(PAR) against depth. The
pipeline averages Kd per day and builds the hourly PAR field from it.
"""

import numpy as np
import pandas as pd

from src.analysis.optical_properties import compute_kd


def z_euphotic(depth, par, surf):
    """Depth where PAR falls to 1 % of the surface value (linear between
    samples); NaN if it never does."""
    thr = 0.01 * surf
    below = np.where(np.isfinite(par) & (par <= thr))[0]
    if len(below) == 0:
        return np.nan
    k = below[0]
    if k == 0:
        return depth[0]
    p0, p1, d0, d1 = par[k - 1], par[k], depth[k - 1], depth[k]
    if not np.isfinite(p0) or p1 == p0:
        return d1
    return d0 + (thr - p0) * (d1 - d0) / (p1 - p0)


def kd_from_thetis(thetis_ds, t_start, t_end):
    """Kd for each daytime PAR profile (near-surface PAR above 10 umol m-2 s-1),
    fitted from 1 m to the euphotic depth (20 m where that is undefined or
    shallower than 5 m); fits with r2 < 0.8 are rejected. Returns times and Kd."""
    depth = thetis_ds['depth']
    times = pd.DatetimeIndex(thetis_ds['time'])
    sel = (times >= pd.Timestamp(t_start)) & (times <= pd.Timestamp(t_end))
    out_t, out_kd = [], []
    for t, par in zip(times[sel], thetis_ds['par'][:, sel].T):
        surface_par = np.nanmax(par[depth < 5], initial=0)
        if surface_par < 10:
            continue
        zeu = z_euphotic(depth, par, surface_par)
        fit = compute_kd(depth, par, depth_range=(1, zeu if np.isfinite(zeu) and zeu >= 5 else 20.0))
        if fit.kd > 0 and fit.r_squared >= 0.8:
            out_t.append(t)
            out_kd.append(fit.kd)
    return np.array(out_t, dtype='datetime64[ns]'), np.array(out_kd)


def interpolate_kd(kd_times, kd_values, target_times):
    """Linear interpolation in time; the first and last value are held beyond
    the ends."""
    kd_times = np.asarray(kd_times, dtype='datetime64[ns]')
    t0 = kd_times[0]
    return np.interp((np.asarray(target_times, dtype='datetime64[ns]') - t0).astype(float),
                     (kd_times - t0).astype(float), np.asarray(kd_values, dtype=float))
