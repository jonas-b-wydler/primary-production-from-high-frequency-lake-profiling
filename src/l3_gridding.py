"""
Profiles onto the common grid of 1 h and 0.5 m (Section 2.3).

merge_profilers averages the casts of both profilers onto the hourly grid, and
interp_sequential fills gaps in time and depth, leaving gaps longer than 48 h
open.
"""
import warnings

import numpy as np
import pandas as pd


def merge_profilers(ds_list, target_depths, delta_t_hours, t_start, t_end, do_corrections):
    """Average several profilers onto the depth-time grid. Casts within half a
    time step of a grid hour are averaged per source, binned to the target
    depths, and the sources averaged where they overlap. do_corrections is an
    oxygen offset per source (mg/L). Also returns 'source_count', the number of
    sources per cell."""
    target_depths = np.asarray(target_depths, dtype=float)
    n_target = len(target_depths)
    half_dz = (target_depths[1] - target_depths[0]) / 2
    t_start, t_end = pd.Timestamp(t_start), pd.Timestamp(t_end)

    # Build regular time grid
    delta_t = np.timedelta64(int(delta_t_hours * 3600), 's')
    time_grid = pd.DatetimeIndex(np.arange(
        np.datetime64(t_start), np.datetime64(t_end) + delta_t, delta_t))
    n_time = len(time_grid)
    half_dt_us = int(delta_t_hours / 2 * 3600 * 1e6)

    all_vars = set()
    for ds in ds_list:
        for k, v in ds.items():
            if k not in ('time', 'depth', 'mld', 'thermocline') and hasattr(v, 'ndim') and v.ndim == 2:
                all_vars.add(k)
    all_vars = sorted(all_vars)

    var_sum = {v: np.zeros((n_target, n_time)) for v in all_vars}
    var_count = {v: np.zeros((n_target, n_time)) for v in all_vars}

    time_grid_us = time_grid.astype('datetime64[us]').astype('int64')

    for ds_idx, ds in enumerate(ds_list):
        src_time = pd.DatetimeIndex(ds['time'])
        src_depth = np.asarray(ds['depth'], dtype=float)
        src_time_us = src_time.astype('datetime64[us]').astype('int64')

        do_offset = do_corrections[ds_idx]
        for t_idx in range(n_time):
            t_center = time_grid_us[t_idx]
            tmask = ((src_time_us >= t_center - half_dt_us) &
                     (src_time_us <= t_center + half_dt_us))
            sel = np.where(tmask)[0]
            if len(sel) == 0:
                continue

            for v in all_vars:
                if v not in ds:
                    continue
                if len(sel) == 1:
                    src_col = ds[v][:, sel[0]].astype(float)
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)
                        src_col = np.nanmean(ds[v][:, sel].astype(float), axis=1)

                if v == 'do' and do_offset != 0:
                    valid = np.isfinite(src_col)
                    src_col[valid] += do_offset

                for d_idx in range(n_target):
                    d_center = target_depths[d_idx]
                    dmask = ((src_depth >= d_center - half_dz) &
                             (src_depth < d_center + half_dz))
                    vals = src_col[dmask]
                    vals = vals[np.isfinite(vals)]
                    if len(vals) > 0:
                        var_sum[v][d_idx, t_idx] += np.mean(vals)
                        var_count[v][d_idx, t_idx] += 1

    result = {'time': time_grid, 'depth': target_depths}
    for v in all_vars:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            avg = var_sum[v] / var_count[v]
        avg[var_count[v] == 0] = np.nan
        result[v] = avg

    sc = np.zeros((n_target, n_time))
    for v in all_vars:
        sc = np.maximum(sc, var_count[v])
    result['source_count'] = sc

    return result


def interp_sequential(ds, max_gap_hours, surface_fill_m):
    """Gap filling of Section 2.3: (1) linear interpolation in time at each
    depth, not across gaps longer than max_gap_hours; (2) linear interpolation
    in depth; (3) the shallowest value carried to the surface if it lies within
    surface_fill_m."""
    time_vals = ds['time']
    depth_vals = ds['depth']
    n_depth = len(depth_vals)
    n_time = len(time_vals)

    var_names = [k for k in ds if k not in ('time', 'depth', 'source_count')
                 and hasattr(ds[k], 'ndim') and ds[k].ndim == 2]
    result = {'time': time_vals, 'depth': depth_vals}
    for k in ds:
        if k not in ('time', 'depth') and k not in var_names:
            result[k] = ds[k]

    max_gap_steps = int(max_gap_hours / ((time_vals[1] - time_vals[0]) / np.timedelta64(1, 'h')))

    t_idx = np.arange(n_time, dtype=float)
    d_idx = np.arange(n_depth, dtype=float)

    for v in var_names:
        data = ds[v].copy()
        for di in range(n_depth):
            row = data[di, :]
            valid = np.isfinite(row)
            if valid.sum() < 2:
                continue
            interped = np.interp(t_idx, t_idx[valid], row[valid],
                                 left=np.nan, right=np.nan)
            interped[mask_large_gaps(valid, max_gap_steps)] = np.nan
            data[di, :] = interped

        for ti in range(n_time):
            col = data[:, ti]
            valid = np.isfinite(col)
            if valid.sum() < 2:
                continue
            interped = np.interp(d_idx, d_idx[valid], col[valid],
                                 left=np.nan, right=np.nan)
            first = int(np.argmax(valid))
            if first > 0 and depth_vals[first] <= surface_fill_m:
                interped[:first] = interped[first]
            data[:, ti] = interped

        result[v] = data

    return result


def mask_large_gaps(valid, max_gap_steps):
    """True inside runs of missing values longer than max_gap_steps, and in a
    trailing run of missing values."""
    n = len(valid)
    mask = np.zeros(n, dtype=bool)
    if valid.sum() == 0:
        return ~valid

    in_gap = False
    gap_start = 0
    for i in range(n):
        if not valid[i]:
            if not in_gap:
                gap_start = i
                in_gap = True
        else:
            if in_gap:
                gap_len = i - gap_start
                if gap_len > max_gap_steps:
                    mask[gap_start:i] = True
                in_gap = False
    if in_gap:
        mask[gap_start:n] = True

    return mask
