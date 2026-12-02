"""
Readers for the instruments on the platform. Each returns the files of a period
as arrays.

    Thetis profiler        load_thetis            gridded casts (src/thetis_level1_grid.py)
    Idronaut profiler      load_idronaut          temperature and oxygen
    Thermistor chain       load_temperature_chain temperature
    Meteorological station load_meteo             wind speed and solar irradiance
    Surface fluxes         load_heatflux_hourly   friction velocity, buoyancy and heat fluxes
"""
import re
from datetime import datetime
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd


def find_l2_files_for_range(l2_dir, t_start, t_end):
    """Date ranges (YYYYMMDD_YYYYMMDD) of the Thetis grid files (src/thetis_level1_grid.py) overlapping the period."""
    t_start = datetime.strptime(t_start, '%Y-%m-%d')
    t_end = datetime.strptime(t_end, '%Y-%m-%d')
    matches = []
    for f in sorted(Path(l2_dir).glob('L2_THETIS_L1GRID_*.nc')):
        m = re.match(r'L2_THETIS_L1GRID_(\d{8})_(\d{8})\.nc', f.name)
        if m:
            f_start = datetime.strptime(m.group(1), '%Y%m%d')
            f_end = datetime.strptime(m.group(2), '%Y%m%d')
            if f_start < t_end and f_end > t_start:
                matches.append(f'{m.group(1)}_{m.group(2)}')
    return matches


def load_l2_files(paths):
    """Read L2 profile files and join them in time (sorted, duplicates removed).
    Returns 'time', 'depth' and every (depth, time) variable; variables missing
    in a file are filled with NaN."""
    time_chunks = []
    file_vars = []
    depth = None

    for p in paths:
        nc = netCDF4.Dataset(str(p), 'r')

        time_var = nc.variables['time']
        times_dt = netCDF4.num2date(time_var[:], time_var.units,
                                     only_use_cftime_datetimes=False,
                                     only_use_python_datetimes=True)
        times = pd.DatetimeIndex(times_dt)

        if depth is None:
            depth = np.array(nc.variables['depth'][:], dtype=float)

        this_file = {}
        for vname in nc.variables:
            if vname in ('time', 'depth'):
                continue
            var = nc.variables[vname]
            if var.ndim == 2 and var.dimensions == ('depth', 'time'):
                this_file[vname] = np.array(var[:], dtype=float)

        nc.close()
        time_chunks.append(times)
        file_vars.append(this_file)

    all_varnames = set()
    for fv in file_vars:
        all_varnames.update(fv.keys())

    n_depth = len(depth)
    time_all = time_chunks[0].append(time_chunks[1:]) if len(time_chunks) > 1 else time_chunks[0]
    data_all = {}
    for vname in all_varnames:
        chunks = []
        for i, fv in enumerate(file_vars):
            if vname in fv:
                chunks.append(fv[vname])
            else:
                chunks.append(np.full((n_depth, len(time_chunks[i])), np.nan))
        data_all[vname] = np.hstack(chunks)

    sort_idx = np.argsort(time_all)
    time_all = time_all[sort_idx]
    for vname in data_all:
        data_all[vname] = data_all[vname][:, sort_idx]

    _, unique_idx = np.unique(time_all, return_index=True)
    time_all = time_all[unique_idx]
    for vname in data_all:
        data_all[vname] = data_all[vname][:, unique_idx]

    # Keep the line height only where the AC-S absorption next to it (670 and
    # 700 nm) passed the quality flags.
    if 'aLH676' in data_all and 'a670' in data_all and 'a700' in data_all:
        no_spectrum = np.isnan(data_all['a670']) & np.isnan(data_all['a700'])
        data_all['aLH676'][no_spectrum] = np.nan

    result = {'time': time_all, 'depth': depth}
    result.update(data_all)
    return result


def load_thetis(config, t_start, t_end):
    """Thetis L2 profiles (CTD, oxygen, PAR, AC-S, ECO) for the period."""
    l2_dir = Path(config['data']['level2'])
    ds = load_l2_files([l2_dir / f'L2_THETIS_L1GRID_{r}.nc'
                        for r in find_l2_files_for_range(l2_dir, t_start, t_end)])
    t_all = pd.DatetimeIndex(ds['time'])
    mask = (t_all >= pd.Timestamp(t_start)) & (t_all <= pd.Timestamp(t_end))
    ds['time'] = t_all[mask]
    for k in list(ds):
        if k not in ('time', 'depth') and np.ndim(ds[k]) == 2:
            ds[k] = ds[k][:, mask]
    print(f'  Thetis: {mask.sum()} profiles')
    return ds


def monthly_files(data_dir, pattern, t_start, t_end):
    """Monthly Datalakes files (date in the 4th name field) overlapping the period."""
    out = []
    for f in sorted(Path(data_dir).glob(pattern)):
        start = pd.Timestamp(f.stem.split('_')[3])
        if start + pd.DateOffset(months=1) + pd.Timedelta(days=5) >= t_start and start <= t_end:
            out.append(f)
    return out


def read_time(nc):
    """Time axis of an open NetCDF file as a DatetimeIndex."""
    t = nc.variables['time']
    return pd.DatetimeIndex(netCDF4.num2date(t[:], t.units, only_use_cftime_datetimes=False,
                                             only_use_python_datetimes=True))


def load_idronaut(t_start, t_end, data_dir):
    """Idronaut profiles: 'time', 'depth', 'temp' (degC) and 'do' (mg/L), each
    (depth, time). The instrument reports oxygen in ppm (mg/kg); it is converted
    to mg/L with the water density from pylake at salinity 0.2."""
    import pylake
    t_start, t_end = pd.Timestamp(t_start), pd.Timestamp(t_end)
    times, do, temp, depth = [], [], [], None
    for f in monthly_files(data_dir, 'L2_LexploreIdronaut_*_*_000000.nc', t_start, t_end):
        nc = netCDF4.Dataset(str(f))
        times.append(read_time(nc))
        depth = np.array(nc.variables['depth'][:], dtype=float)
        do.append(np.array(nc.variables['OPTOppm'][:], dtype=float))
        temp.append(np.array(nc.variables['Temp'][:], dtype=float))
        nc.close()
    time = times[0].append(times[1:])
    do, temp = np.concatenate(do, axis=1), np.concatenate(temp, axis=1)
    _, keep = np.unique(time, return_index=True)
    keep = keep[(time[keep] >= t_start) & (time[keep] <= t_end)]
    rho = pylake.water_density(temp[:, keep], 0.2)
    return {'time': time[keep], 'depth': depth, 'temp': temp[:, keep],
            'do': do[:, keep] * np.where(np.isfinite(rho), rho / 1000.0, 1.0)}


def load_temperature_chain(t_start, t_end, data_dir):
    """Thermistor-chain temperature: 'time', 'depth' and 'temp' (depth, time)."""
    t_start, t_end = pd.Timestamp(t_start), pd.Timestamp(t_end)
    times, temps, depth = [], [], None
    for f in monthly_files(data_dir, 'L2_LexploreTemperatureChain_v1_*_000000.nc', t_start, t_end):
        nc = netCDF4.Dataset(str(f))
        times.append(read_time(nc))
        depth = np.array(nc.variables['depth'][:], dtype=float)
        temps.append(np.array(nc.variables['temp'][:], dtype=float))
        nc.close()
    time = times[0].append(times[1:])
    temp = np.concatenate(temps, axis=1)
    _, keep = np.unique(time, return_index=True)
    keep = keep[(time[keep] >= t_start) & (time[keep] <= t_end)]
    return {'time': time[keep], 'depth': depth, 'temp': temp[:, keep]}


# The wind is measured 5 m above the lake; scaled to 10 m with a neutral
# logarithmic profile, ln(10/z0) / ln(5/z0) with z0 = 0.0002 m.
WIND_HEIGHT_CORRECTION = 1.068


def read_var(nc, name):
    """Variable with values flagged in <name>_qual set to NaN."""
    vals = np.array(nc.variables[name][:], dtype=float)
    vals[np.array(nc.variables[name + '_qual'][:]) != 0] = np.nan
    return vals


def load_meteo(t_start, t_end, data_dir):
    """'time', 'wind_speed' (10 m, m/s) and 'solar_radiation' (W m-2) from the
    weekly station files overlapping the period."""
    t_start, t_end = pd.Timestamp(t_start), pd.Timestamp(t_end)
    times, wind, solar = [], [], []
    for f in sorted(Path(data_dir).glob('L1_Meteostation_*_000000.nc')):
        start = pd.Timestamp(f.stem.split('_')[2])
        if not (start + pd.Timedelta(days=7) >= t_start and start <= t_end):
            continue
        nc = netCDF4.Dataset(str(f))
        t = nc.variables['time']
        times.append(pd.DatetimeIndex(netCDF4.num2date(
            t[:], t.units, only_use_cftime_datetimes=False, only_use_python_datetimes=True)))
        wind.append(read_var(nc, 'WS') * WIND_HEIGHT_CORRECTION)
        solar.append(read_var(nc, 'Slrw'))
        nc.close()
    time = times[0].append(times[1:])
    wind, solar = np.concatenate(wind), np.concatenate(solar)
    _, keep = np.unique(time, return_index=True)
    keep = keep[(time[keep] >= t_start) & (time[keep] <= t_end)]
    return {'time': time[keep], 'wind_speed': wind[keep], 'solar_radiation': solar[keep]}


def load_heatflux_hourly(config, t_start, t_end, time_grid):
    """Surface-flux product from Datalakes (friction velocity, buoyancy flux,
    shortwave and turbulent heat flux, 10 m wind components) on the hourly grid."""
    hf_dir = Path(config['heatflux'])
    t_start, t_end = pd.Timestamp(t_start), pd.Timestamp(t_end)

    # one file per month, named L3_Lexplore_Heatflux_YYYYMMDD_*.nc
    files = [f for f in sorted(hf_dir.glob('L3_Lexplore_Heatflux_*.nc'))
             if t_start - pd.DateOffset(months=1) <= pd.Timestamp(f.stem.split('_')[3]) <= t_end]
    names = {'ustar': 'ustar', 'jb': 'JB', 'u': 'u', 'v': 'v',
             'qsw': 'sHFluxes_Qsw', 'hfturb0': 'sHFturb0'}

    frames = []
    for f in files:
        nc = netCDF4.Dataset(str(f), 'r')
        t_var = nc.variables['time']
        times = pd.DatetimeIndex(netCDF4.num2date(
            t_var[:], t_var.units,
            only_use_cftime_datetimes=False, only_use_python_datetimes=True))
        frames.append(pd.DataFrame(
            {k: np.array(nc.variables[v][:], dtype=float) for k, v in names.items()},
            index=times))
        nc.close()

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep='first')].loc[t_start:t_end]
    df = df.resample('1h').mean().reindex(time_grid, method='nearest',
                                          tolerance=pd.Timedelta('1h'))
    print(f'  Heat flux: {np.isfinite(df["jb"].values).sum()}/{len(time_grid)} hours with data')
    return {k: df[k].values.astype(float) for k in names}
