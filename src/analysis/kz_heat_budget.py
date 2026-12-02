"""Vertical diffusivity Kz from the heat budget, following Fernandez Castro
et al. (2021): temperature smoothed in time with a Gaussian filter, heat content
below each depth weighted by the lake hypsography (Datalakes metadata of the
LeXPLORE thermistor chain), minus the shortwave heating, gives the turbulent
heat flux; Kz = -turbulent heat flux / (rho cp dT/dz). Daily values, no
river inflow.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from src.analysis.water_properties import density, heat_capacity


def load_hypsometry(depth_grid):
    """Lake area (m2) at each depth of the grid."""
    hyps = pd.read_csv(Path(__file__).parents[2] / 'data' / 'lake_geneva_hypsography.csv')
    area = np.interp(depth_grid, hyps['Depth'].values, hyps['Area'].values,
                     left=hyps['Area'].values[0], right=hyps['Area'].values[-1])
    return area


def gaussian_smooth(data, dt_step, window_days):
    """Smooth the series at each depth in time with a Gaussian-weighted running
    mean over a window of 30 days, to keep only changes slower than a few weeks.
    Missing values are interpolated for the smoothing and set to missing again
    afterwards."""
    sigma_days = 0.5 * window_days / np.sqrt(2)
    sigma_steps = sigma_days * 86400 / dt_step
    smoothed = np.full_like(data, np.nan)
    for j in range(data.shape[0]):
        row = data[j, :]
        valid = np.isfinite(row)
        if valid.sum() < 10:
            continue
        filled = row.copy()
        filled[~valid] = np.interp(
            np.where(~valid)[0], np.where(valid)[0], row[valid])
        smoothed[j, :] = gaussian_filter1d(filled, sigma_steps)
        smoothed[j, ~valid] = np.nan
    return smoothed


def compute_kz_heat_budget(temp, depth, time_seconds, qsw, hfturb0, kd,
                           smooth_window=30, kz_max=1e-3):
    """Daily Kz (m2 s-1) at each depth from the heat budget of the water below it.

    temp is the hourly temperature (depth, time), qsw and hfturb0 the shortwave
    and the turbulent surface heat flux (W m-2, positive out of the lake) and kd
    the attenuation of PAR (m-1). Returns Kz and the turbulent heat flux as
    (depth, day), and the centre of each day in seconds.
    """
    n_depth, n_time = temp.shape
    dz = depth[1] - depth[0]
    dt_step = time_seconds[1] - time_seconds[0]
    steps_per_day = int(86400 / dt_step)

    area = load_hypsometry(depth)
    area_ratio = area / area[0]

    sT = gaussian_smooth(temp, dt_step, smooth_window)

    n_days = n_time // steps_per_day
    kz = np.full((n_depth, n_days), np.nan)
    turb_hf = np.full((n_depth, n_days), np.nan)
    day_centers = np.full(n_days, np.nan)

    for di in range(1, n_days - 1):
        i_prev = (di - 1) * steps_per_day + steps_per_day // 2
        i_curr = di * steps_per_day + steps_per_day // 2
        i_next = (di + 1) * steps_per_day + steps_per_day // 2
        if i_next >= n_time:
            break

        day_centers[di] = time_seconds[i_curr]

        t_prev = sT[:, i_prev]
        t_curr = sT[:, i_curr]
        t_next = sT[:, i_next]

        if (np.sum(np.isfinite(t_prev)) < 10 or
                np.sum(np.isfinite(t_curr)) < 10 or
                np.sum(np.isfinite(t_next)) < 10):
            continue

        rho_curr = density(t_curr)
        cp_curr = heat_capacity(t_curr)

        rho_p = density(t_prev); cp_p = heat_capacity(t_prev)
        rho_n = density(t_next); cp_n = heat_capacity(t_next)

        hc_prev = np.full(n_depth, np.nan)
        hc_next = np.full(n_depth, np.nan)
        for j in range(n_depth):
            sl_p = rho_p[j:] * cp_p[j:] * t_prev[j:] * area_ratio[j:] * dz
            sl_n = rho_n[j:] * cp_n[j:] * t_next[j:] * area_ratio[j:] * dz
            if np.any(np.isnan(sl_p)) or np.any(np.isnan(sl_n)):
                continue
            hc_prev[j] = np.sum(sl_p)
            hc_next[j] = np.sum(sl_n)

        dt_centered = time_seconds[i_next] - time_seconds[i_prev]
        dHdt = (hc_next - hc_prev) / dt_centered

        i0 = di * steps_per_day
        i1 = i0 + steps_per_day
        int_rad = np.zeros(n_depth)
        int_hturb0 = 0.0
        n_valid = 0
        for ti in range(i0, min(i1, n_time)):
            if not (np.isfinite(qsw[ti]) and np.isfinite(hfturb0[ti])
                    and np.isfinite(kd[ti])):
                continue
            kd_val = abs(kd[ti])
            int_rad += qsw[ti] * np.exp(-kd_val * depth) * area_ratio * dt_step   # qsw < 0 into the lake
            int_hturb0 += hfturb0[ti] * dt_step
            n_valid += 1

        if n_valid < steps_per_day * 0.5:
            continue

        int_rad /= 86400.0
        int_hturb0 /= 86400.0

        turb_hf_col = -dHdt - int_rad
        turb_hf_col[0] += int_hturb0

        dTdz = np.full(n_depth, np.nan)
        valid = np.isfinite(t_curr)
        if valid.sum() < 4:
            continue
        dTdz[1:-1] = (t_curr[:-2] - t_curr[2:]) / (2 * dz)
        dTdz[0] = (t_curr[0] - t_curr[1]) / dz
        dTdz[-1] = (t_curr[-2] - t_curr[-1]) / dz

        kz_col = -turb_hf_col / (dTdz * rho_curr * cp_curr)
        kz_col[kz_col < 1.4e-7] = 1.4e-7
        kz_col[kz_col > kz_max] = np.nan

        kz[:, di] = kz_col
        turb_hf[:, di] = turb_hf_col

    return kz, turb_hf, day_centers
