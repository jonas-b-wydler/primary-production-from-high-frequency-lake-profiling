#!/usr/bin/env python3
"""
Analysis pipeline for 2022: Thetis and Idronaut profiles, CAFE NPP and the
oxygen-budget NEP.

The first run merges all instruments onto a grid of 1 h and 0.5 m and saves it
in data/. Later runs read that file.

    python -m src.pipeline_2022 --analysis    # CAFE NPP and O2 budget
    python -m src.pipeline_2022 --validation  # CAFE spectral inputs vs measured optics

The figures are drawn by src/manuscript_figs.py from the --analysis output.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import netCDF4

from src.site import load_config, day_length, solar_zenith
from src.readers import (load_thetis, load_idronaut, load_temperature_chain, load_meteo,
                         load_heatflux_hourly)
from src.l3_gridding import merge_profilers, interp_sequential, mask_large_gaps
from src.analysis.par_reconstruction import kd_from_thetis, interpolate_kd
from src.analysis.cafe import cafe_npp, modelled_kd_par
from src.analysis.optical_properties import (
    aphi_spectra_from_alh676_profile,
    chl_from_alh676,
    aphi_spectrum_silsbe,
)
from src.analysis.iop_timeseries import compute_profile_iops, iops_to_hourly_grid, IOP_COLUMNS


# Data are loaded for April-December; all season means are for May-September,
# when the surface layer is stratified.
T_START = '2022-04-01'
T_END = '2022-12-31'
ANALYSIS_START = '2022-05-01'
ANALYSIS_END = '2022-09-30'

MAX_DEPTH = 50
DELTA_T_HOURS = 1
TARGET_DEPTHS = np.arange(0.5, MAX_DEPTH + 0.5, 0.5)
MAX_GAP_HOURS = 48         # gaps longer than this are not interpolated
SURFACE_FILL_M = 2.0       # shallowest value is carried to the surface if within this depth
MIN_DAY_COVERAGE = 0.8     # fraction of daylight hours a day needs for a daily NPP total

# Background IOPs for the depth-resolved estimate: CDOM absorption from the 2022
# filtered-water samples, particulate backscattering from the ECO 440 nm channel
# (April-September, 1-10 m), spectral slope 1.
ACS_ADG_443 = 0.12
ACS_BBP_443 = 0.0117
ACS_BBP_S = 1.0

# Reflectance-based estimate: light field from CAFE's modelled Kd (True) or from
# the measured Kd (False, sensitivity test in Section 4.1).
QAA_OWN_LIGHT_FIELD = True

PHI_MAX_RANGE = (0.018, 0.06)   # phi_max at high and low light (mol C (mol photons)-1)
THETIS_DO_OFFSET = 0.9          # Thetis oxygen reads 0.9 mg/L below the Idronaut
ROUGHNESS_THRESH = 1.0          # mg/L/m, oxygen profiles noisier than this are removed
ROUGHNESS_DEPTH = 30            # m, depth range for the roughness test
SOLAR_DAY_THRESHOLD = 10.0      # W/m2, night below this

PAR_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    'par_water', ['#0b1d3a', '#1f6f9e', '#a9dceb', '#ffe14d'])

# The merged grid is written to this file in data/ on the first run. Delete it
# to rebuild the grid after changing the loading or gridding.
CACHE_FILE = 'L3_merged_2022.nc'
FETCH_LUT_FILE = Path(__file__).resolve().parents[1] / 'data' / 'fetch_lut_lexplore.csv'

SOLAR_TO_PAR = 0.45 * 4.57    # PAR fraction of shortwave x energy-to-photon conversion
SURFACE_REFLECTANCE = 0.95    # 5 % lost at the surface


def load_meteo_hourly(config, t_start, t_end, time_grid):
    """Solar irradiance and 10 m wind on the hourly grid, and the day/night flag."""
    meteo = load_meteo(t_start, t_end, data_dir=config['meteo'])
    df = (pd.DataFrame({'solar': meteo['solar_radiation'], 'wind': meteo['wind_speed']},
                       index=meteo['time'])
          .resample('1h').mean().reindex(time_grid, method='nearest', tolerance=pd.Timedelta('1h')))
    solar = df['solar'].values.astype(float)
    return {'solar': solar, 'wind': df['wind'].values.astype(float),
            'is_day': solar > SOLAR_DAY_THRESHOLD}


def load_idronaut_data(config, t_start, t_end):
    """Idronaut profiles (temperature, oxygen) for the period."""
    ds = load_idronaut(t_start, t_end, data_dir=config['idronaut'])
    print(f'  Idronaut: {len(ds["time"])} profiles')
    return ds


def fetch_from_wind(u, v):
    """Upwind fetch (km) from the 10 m wind components (u eastward, v northward),
    looked up in the fetch-by-direction table from compute_fetch_lut.py."""
    lut = np.loadtxt(FETCH_LUT_FILE, delimiter=',', skiprows=1)[:, 1]
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    wfrom = np.degrees(np.arctan2(-u, -v)) % 360.0
    fetch = np.full(u.shape, np.nan)
    ok = np.isfinite(wfrom)
    fetch[ok] = lut[np.round(wfrom[ok]).astype(int) % 360]
    return fetch


def oxygen_saturation(temperature, salinity=0.0, altitude=372.0):
    """Air-equilibrium oxygen (mg/L), Garcia & Gordon (1992) combined fit,
    corrected for the barometric pressure at the lake altitude (Appendix D)."""
    mgL_mlL = 1.42905
    mmHg_mb = 0.750061683
    mmHg_inHg = 25.3970886
    standard_pressure_sea_level = 29.92126
    standard_temperature_sea_level = 288.15
    g = 9.81
    air_molar_mass = 0.0289644
    universal_gas_constant = 8.31447

    baro = (1.0 / mmHg_mb) * mmHg_inHg * standard_pressure_sea_level * np.exp(
        (-g * air_molar_mass * altitude) / (
            universal_gas_constant * standard_temperature_sea_level))
    u = 10 ** (8.10765 - 1750.286 / (235 + temperature))
    press_corr = (baro * mmHg_mb - u) / (760 - u)

    Ts = np.log((298.15 - temperature) / (273.15 + temperature))
    lnC = (2.00907 + 3.22014 * Ts + 4.0501 * Ts**2 + 4.94457 * Ts**3
           - 0.256847 * Ts**4 + 3.88767 * Ts**5
           - salinity * (0.00624523 + 0.00737614 * Ts + 0.010341 * Ts**2
                         + 0.00817083 * Ts**3)
           - 4.88682e-07 * salinity**2)
    return np.exp(lnC) * mgL_mlL * press_corr


def qc_do_roughness(ds, depth_limit=ROUGHNESS_DEPTH,
                    threshold=ROUGHNESS_THRESH):
    """Remove oxygen profiles whose mean |dO/dz| over the top `depth_limit` m
    exceeds `threshold`. Returns the number and a list of (time, roughness)."""
    depth = ds['depth']
    do = ds['do']
    time = ds['time']
    dmask = depth <= depth_limit
    depth_qc = depth[dmask]
    do_qc = do[dmask, :]

    flagged = []
    for j in range(do_qc.shape[1]):
        col = do_qc[:, j]
        valid = np.isfinite(col)
        if valid.sum() < 3:
            continue
        dz = np.diff(depth_qc[valid])
        ddo = np.abs(np.diff(col[valid]))
        dz[dz == 0] = 0.1
        roughness = np.mean(ddo / dz)
        if roughness > threshold:
            ds['do'][:, j] = np.nan
            flagged.append((time[j], roughness))

    return len(flagged), flagged


def build_merged(config, data_dir):
    """Load all instruments, merge them onto the hourly grid and cache the result."""
    cache_path = data_dir / CACHE_FILE
    if cache_path.exists():
        print('Loading cached merged grid...')
        return load_merged(cache_path)

    print('Loading data...')
    ds_thetis = load_thetis(config, T_START, T_END)
    ds_idronaut = load_idronaut_data(config, T_START, T_END)

    n_thetis, _ = qc_do_roughness(ds_thetis)
    n_idronaut, _ = qc_do_roughness(ds_idronaut)
    print(f'  Roughness QC: removed {n_thetis} Thetis, {n_idronaut} Idronaut profiles')

    # oxygen saturation on the raw profiles, with the Thetis offset applied
    ds_thetis['dosat'] = ((ds_thetis['do'] + THETIS_DO_OFFSET)
                          / oxygen_saturation(ds_thetis['temp'], salinity=0.2)) * 100.0
    ds_idronaut['dosat'] = (ds_idronaut['do']
                            / oxygen_saturation(ds_idronaut['temp'], salinity=0.2)) * 100.0

    # light attenuation from each daytime Thetis PAR profile
    kd_times, kd_values = kd_from_thetis(
        {'time': ds_thetis['time'], 'depth': ds_thetis['depth'], 'par': ds_thetis['par']},
        T_START, T_END)
    print(f'  Kd: {len(kd_values)} daytime fits, median {np.median(kd_values):.3f} m-1')

    print('Merging profilers onto the grid...')
    ds_merged = merge_profilers(
        [ds_thetis, ds_idronaut],
        target_depths=TARGET_DEPTHS,
        delta_t_hours=DELTA_T_HOURS,
        t_start=T_START, t_end=T_END,
        do_corrections=[THETIS_DO_OFFSET, 0.0],
    )
    grid_times = pd.DatetimeIndex(ds_merged['time'])

    # Thermistor chain: fills the 0.5 and 1.0 m temperature cells, only in hours
    # with a profiler cast and only where the profilers have no data (Section 2.3).
    # Hourly means are centred on the full hour, like the profiler casts.
    print('Loading thermistor chain...')
    ch = load_temperature_chain(T_START, T_END, data_dir=config['mooring']['temperature_chain'])
    keep = ch['depth'] >= 0.5
    hourly = (pd.DataFrame(ch['temp'][keep, :].T, index=pd.DatetimeIndex(ch['time']))
              .resample('1h', offset='30min').mean())
    hourly.index = hourly.index + pd.Timedelta('30min')
    chain_depth = ch['depth'][keep]

    half_dz = (TARGET_DEPTHS[1] - TARGET_DEPTHS[0]) / 2
    near = np.where(TARGET_DEPTHS <= 1.0)[0]
    chain_grid = np.full((len(TARGET_DEPTHS), len(hourly)), np.nan)
    for di in near:
        in_cell = (chain_depth >= TARGET_DEPTHS[di] - half_dz) & (chain_depth < TARGET_DEPTHS[di] + half_dz)
        chain_grid[di] = np.nanmean(hourly.values[:, in_cell], axis=1)
    chain_grid = pd.DataFrame(chain_grid.T, index=hourly.index).reindex(grid_times).values.T

    profiler_hour = ds_merged['source_count'].sum(axis=0) > 0
    fill = np.zeros_like(ds_merged['temp'], dtype=bool)
    fill[near] = (profiler_hour & ~np.isfinite(ds_merged['temp'][near])
                  & np.isfinite(chain_grid[near]))
    ds_merged['temp'] = np.where(fill, chain_grid, ds_merged['temp'])
    print(f'  Chain: filled {int(fill.sum())} cells at 0.5-1 m')

    # Kd: daily mean placed at midday, interpolated to hourly, same gap rule as the other variables
    kd_daily = pd.Series(kd_values, index=pd.DatetimeIndex(kd_times)).resample('1D').mean().dropna()
    kd_hourly = interpolate_kd((kd_daily.index + pd.Timedelta(hours=12)).values, kd_daily.values,
                               grid_times.values)
    has_kd = np.isin(grid_times.normalize(), kd_daily.index.normalize())
    kd_hourly[mask_large_gaps(has_kd, MAX_GAP_HOURS)] = np.nan
    ds_merged['kd'] = kd_hourly

    print('Loading meteo and surface fluxes...')
    meteo = load_meteo_hourly(config, T_START, T_END, grid_times)
    for k in ('solar', 'wind', 'is_day'):
        ds_merged[k] = meteo[k]
    hf = load_heatflux_hourly(config, T_START, T_END, grid_times)
    for k in ('ustar', 'jb', 'qsw', 'hfturb0'):
        ds_merged[k] = hf[k]
    ds_merged['fetch'] = fetch_from_wind(hf['u'], hf['v'])

    # QAA inversion of the near-surface reflectance (Section 2.5)
    print('Running QAA on the spectral profiles...')
    spectral_paths = sorted(Path(config['data']['level2']).glob('L2_THETIS_SPECTRAL_*.nc'))
    iops_df = compute_profile_iops(spectral_paths,
                                   t_start=pd.Timestamp(T_START).to_pydatetime(),
                                   t_end=pd.Timestamp(T_END).to_pydatetime())
    print(f'  QAA: {len(iops_df)} profiles')
    iops_hourly = iops_to_hourly_grid(iops_df, grid_times, is_day_hourly=ds_merged['is_day'])
    for col in IOP_COLUMNS:
        ds_merged[col] = iops_hourly[col].values

    save_merged(ds_merged, cache_path)
    return ds_merged


def save_merged(ds, path):
    """Write the merged grid to a NetCDF file."""
    nc = netCDF4.Dataset(str(path), 'w', format='NETCDF4')
    n_depth = len(ds['depth'])
    n_time = len(ds['time'])
    nc.createDimension('depth', n_depth)
    nc.createDimension('time', n_time)

    t_var = nc.createVariable('time', 'f8', ('time',))
    t_var.units = 'hours since 2000-01-01'
    epoch = np.datetime64('2000-01-01')
    t_var[:] = (ds['time'].values.astype('datetime64[us]') - epoch) / np.timedelta64(1, 'h')

    d_var = nc.createVariable('depth', 'f4', ('depth',))
    d_var[:] = ds['depth']

    for k, v in ds.items():
        if k in ('time', 'depth'):
            continue
        if hasattr(v, 'ndim') and v.ndim == 2:
            var = nc.createVariable(k, 'f4', ('depth', 'time'),
                                    zlib=True, complevel=4)
            var[:] = v
        elif hasattr(v, 'ndim') and v.ndim == 1 and len(v) == n_time:
            if v.dtype == bool:
                var = nc.createVariable(k, 'i1', ('time',), zlib=True)
                var[:] = v.astype('int8')
                var.is_boolean = 1
            else:
                var = nc.createVariable(k, 'f4', ('time',), zlib=True)
                var[:] = v

    nc.close()
    print(f'  Saved cache: {path}')


def load_merged(path):
    """Read the merged grid written by save_merged."""
    nc = netCDF4.Dataset(str(path), 'r')
    epoch = np.datetime64('2000-01-01')
    hours = np.array(nc.variables['time'][:], dtype='float64')
    time = pd.DatetimeIndex(epoch + (hours * 3600 * 1e6).astype('timedelta64[us]'))
    depth = np.array(nc.variables['depth'][:], dtype=float)

    ds = {'time': time, 'depth': depth}
    for vname in nc.variables:
        if vname in ('time', 'depth'):
            continue
        var = nc.variables[vname]
        if getattr(var, 'is_boolean', 0):
            ds[vname] = np.array(var[:], dtype=bool)
        else:
            ds[vname] = np.array(var[:], dtype=float)
    nc.close()
    print(f'  Loaded cache: {path} ({len(depth)} depths x {len(time)} times)')
    return ds


def complete_columns(depth, temp_field):
    """Fill holes in each temperature column and carry the shallowest value to
    the surface, as pylake needs complete profiles."""
    T = temp_field.copy()
    for j in range(T.shape[1]):
        ok = np.isfinite(T[:, j])
        if ok.sum() >= 2:
            T[:, j] = np.interp(depth, depth[ok], T[ok, j], left=T[ok, j][0], right=np.nan)
    return T


def compute_layers_from_grid(depth, temp_field):
    """Mixed-layer depth and top of the hypolimnion for each hourly column of
    the gridded temperature (pylake, Lake Analyzer definitions, Section 2.4)."""
    import pylake

    depth = np.asarray(depth, dtype=float)
    temp_field = np.asarray(temp_field, dtype=float)

    T = complete_columns(depth, temp_field)
    mld = np.asarray(pylake.mixed_layer(T, depth, s=0.2), dtype=float).copy()
    _epi, hypo = pylake.metalimnion(
        T, depth, slope=0.25, slope_calc='relative',
        seasonal=False, mixed_cutoff=1, smooth=True, s=0.2)
    z_hypo = np.asarray(hypo, dtype=float).copy()

    # columns with few measurements give meaningless depths
    enough = np.isfinite(temp_field).sum(axis=0) >= 10
    mld[~enough] = np.nan
    z_hypo[~enough] = np.nan
    return mld, z_hypo


def reconstruct_par(ds):
    """Hourly PAR(z, t) from surface solar irradiance and the daily measured Kd."""
    kd_hourly = ds['kd']
    par_surface = ds['solar'] * SOLAR_TO_PAR * SURFACE_REFLECTANCE
    par_surface[~ds['is_day']] = 0.0
    par_grid = par_surface[None, :] * np.exp(-kd_hourly[None, :] * np.asarray(ds['depth'])[:, None])
    return par_grid, kd_hourly


def prepare_dataset(config, data_dir):
    """Merged grid, interpolated, with reconstructed PAR and layer depths.
    Returns the dataset and (time, mld, z_hypo, z_eu) for the figures."""
    ds_merged = build_merged(config, data_dir)

    print(f'Interpolating (max gap {MAX_GAP_HOURS} h)...')
    par_measured = ds_merged.pop('par')
    ds = interp_sequential(ds_merged, max_gap_hours=MAX_GAP_HOURS,
                           surface_fill_m=SURFACE_FILL_M)
    ds['par_measured'] = par_measured

    # same gap rule for the surface reflectance series
    for col in IOP_COLUMNS:
        v = np.asarray(ds[col], dtype=float)
        valid = np.isfinite(v)
        idx = np.arange(len(v))
        v = np.interp(idx, idx[valid], v[valid], left=np.nan, right=np.nan)
        v[mask_large_gaps(valid, MAX_GAP_HOURS)] = np.nan
        ds[col] = v

    ds['par'], ds['kd'] = reconstruct_par(ds)

    # Layer depths from the gridded temperature (including the chain cells) and
    # the euphotic depth (1 % of surface PAR), all smoothed over 24 h.
    time = pd.DatetimeIndex(ds['time'])
    mld, z_hypo = compute_layers_from_grid(ds['depth'], ds['temp'])
    with np.errstate(divide='ignore'):
        z_eu = np.log(100) / ds['kd']

    def smooth_24h(x):
        return pd.Series(x, index=time).rolling('24h', center=True, min_periods=6).mean().values

    ds['mld'], ds['z_hypo'], ds['z_eu'] = smooth_24h(mld), smooth_24h(z_hypo), smooth_24h(z_eu)

    # Near-surface temperature, salinity (1-2 m) and solar zenith for CAFE's
    # modelled Kd; 10 degC and 0.2 g/kg where no profile is available.
    depth = np.asarray(ds['depth'])
    surface = (depth >= 1.0) & (depth <= 2.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        tsurf = np.nanmean(ds['temp'][surface], axis=0)
        ssurf = np.nanmean(ds['sal'][surface], axis=0)
    ds['temp_surf'] = np.where(np.isfinite(tsurf), tsurf, 10.0)
    ds['sal_surf'] = np.where(np.isfinite(ssurf), ssurf, 0.2)
    ds['solzen'] = solar_zenith(ds['time'])

    # chl-a from the AC-S line height (Fig. 2)
    ds['chla_acs'] = chl_from_alh676(np.asarray(ds['aLH676']))

    return ds, (time, ds['mld'], ds['z_hypo'], ds['z_eu'])


def run_cafe(ds, cafe_mld='z_hypo', phi_max_range=PHI_MAX_RANGE,
             surface_spectrum=None, apply_dcm=True):
    """Hourly CAFE NPP (mg C m-3 h-1) for both absorption sources, with the CAFE
    quantum yield and with photoinhibition (Section 2.6).

    cafe_mld        layer used as CAFE's mixing depth (top of the hypolimnion)
    phi_max_range   phi_max at high and low light
    surface_spectrum  measured surface spectrum shape; None uses the ASTM-G173
                    reference as in CAFE (Appendix H)
    apply_dcm       deep-chlorophyll correction for the reflectance-based estimate
    """
    depth = np.asarray(ds['depth'])
    time = ds['time']
    shape = (len(depth), len(time))
    pp = {k: np.full(shape, np.nan) for k in
          ('pp_cafe_acs', 'pp_lee_acs', 'pp_cafe_qaa', 'pp_lee_qaa')}

    # mean surface PAR during daylight of each day (mol photons m-2 h-1), for E_K
    par_surface = np.where(ds['is_day'], ds['solar'] * SOLAR_TO_PAR * SURFACE_REFLECTANCE, 0.0)
    daily_mean = pd.Series(par_surface).groupby(pd.DatetimeIndex(time).floor('D')).transform('mean')
    par_mean = daily_mean.values * 0.0036 * 24 / np.array([day_length(t) for t in time])

    for ti in range(len(time)):
        par_col = ds['par'][:, ti]
        kd = ds['kd'][ti]
        # skip night and hours without a light profile
        if not np.isfinite(kd) or np.nanmax(par_col[depth < 5], initial=0) < 10:
            continue

        mld = ds[cafe_mld][ti] if np.isfinite(ds[cafe_mld][ti]) else depth[-1]
        zeu = ds['z_eu'][ti] if np.isfinite(ds['z_eu'][ti]) else depth[-1]
        common = dict(day_length=day_length(time[ti]), par_mean=float(par_mean[ti]), mld=float(mld),
                      solzen=float(ds['solzen'][ti]), temp_water=float(ds['temp_surf'][ti]),
                      sal=float(ds['sal_surf'][ti]), phi_max_range=phi_max_range,
                      par_fraction=surface_spectrum)

        # Depth-resolved estimate: AC-S absorption profile, measured light field
        alh = ds['aLH676'][:, ti]
        if np.isfinite(alh).sum() >= 5:
            aphi = aphi_spectra_from_alh676_profile(alh)
            args = dict(common, z_eu=float(zeu), adg_443=ACS_ADG_443, bbp_443=ACS_BBP_443,
                        bbp_s=ACS_BBP_S, kd_par_measured=float(kd))
            pp['pp_cafe_acs'][:, ti] = cafe_npp(depth, par_col, aphi, **args) * 3600
            pp['pp_lee_acs'][:, ti] = cafe_npp(depth, par_col, aphi, quantum_yield='lee',
                                                  **args) * 3600

        # Reflectance-based estimate: surface QAA absorption at all depths and
        # the light field from CAFE's modelled Kd
        iop = {k: ds[k][ti] for k in IOP_COLUMNS}
        if all(np.isfinite(v) for v in iop.values()) and iop['chla_oc3'] > 0:
            aphi = np.tile(aphi_spectrum_silsbe(iop['aph_443'], iop['chla_oc3']), (len(depth), 1))
            kd_mod, _ = modelled_kd_par(aphi, depth, float(zeu), iop['adg_443'], iop['bbp_443'],
                                        iop['bbp_s'], common['sal'], common['temp_water'],
                                        common['solzen'])
            if QAA_OWN_LIGHT_FIELD:
                par0 = par_col[0] * np.exp(kd * depth[0])   # surface value of the measured field
                par_qaa = par0 * np.exp(-kd_mod * depth)
                zeu_qaa = np.log(100) / kd_mod
            else:
                par_qaa, zeu_qaa = par_col, zeu
            args = dict(common, z_eu=float(zeu_qaa), adg_443=iop['adg_443'],
                        bbp_443=iop['bbp_443'], bbp_s=iop['bbp_s'],
                        apply_dcm_enhancement=apply_dcm)
            pp['pp_cafe_qaa'][:, ti] = cafe_npp(depth, par_qaa, aphi, **args) * 3600
            pp['pp_lee_qaa'][:, ti] = cafe_npp(depth, par_qaa, aphi, quantum_yield='lee',
                                                  **args) * 3600

    print(f'  CAFE: {np.isfinite(pp["pp_cafe_acs"]).any(axis=0).sum()} hours depth-resolved, '
          f'{np.isfinite(pp["pp_cafe_qaa"]).any(axis=0).sum()} hours reflectance-based')
    return pp


def integrate_pp_column(col, depths, z_lim):
    """Integrate one NPP profile from the surface to z_lim (trapezoid rule, the
    shallowest value carried up to 0 m). NaN if the column is empty."""
    m = depths <= z_lim
    good = np.isfinite(col[m])
    if not good.any():
        return np.nan
    z, c = depths[m][good], col[m][good]
    if z[0] > 0:
        z, c = np.concatenate(([0.0], z)), np.concatenate(([c[0]], c))
    if len(z) < 2:
        return np.nan
    return float(np.sum(np.diff(z) * (c[:-1] + c[1:]) / 2))


def daily_areal(pp, ds, boundary, daylight_per_day):
    """Daily NPP (mg C m-2 d-1) integrated to `boundary`; days covering less
    than MIN_DAY_COVERAGE of their daylight hours are dropped."""
    depth = np.asarray(ds['depth'])
    time = pd.DatetimeIndex(ds['time'])
    hourly = np.array([integrate_pp_column(pp[:, ti], depth,
                                           boundary[ti] if np.isfinite(boundary[ti]) else depth[-1])
                       for ti in range(len(time))])
    s = pd.Series(hourly, index=time)
    daily = s.resample('1D').sum()
    daily[s.resample('1D').count() / daylight_per_day < MIN_DAY_COVERAGE] = np.nan
    return daily


def compute_z_box(ds, boundary):
    """Lower boundary of the oxygen-budget box: the top of the hypolimnion, or
    the thermocline or mixed-layer depth (Appendix A), all smoothed over 24 h."""
    if boundary == 'hypolimnion':
        z_box = np.asarray(ds['z_hypo'], dtype=float)
    elif boundary == 'mld':
        z_box = np.asarray(ds['mld'], dtype=float)
    elif boundary == 'thermocline':
        import pylake
        depth = np.asarray(ds['depth'], dtype=float)
        temp = np.asarray(ds['temp'], dtype=float)
        thermo, _ = pylake.thermocline(complete_columns(depth, temp), depth, s=0.2)
        z_box = np.asarray(thermo, dtype=float)
        z_box[np.isfinite(temp).sum(axis=0) < 10] = np.nan
        z_box = pd.Series(z_box, index=pd.DatetimeIndex(ds['time'])).rolling(
            '24h', center=True, min_periods=6).mean().values
    z_box = z_box.copy()
    z_box[z_box < 1] = np.nan
    return z_box


def run_o2_budget(ds, boundary='hypolimnion'):
    """Daily oxygen budget of the surface box (Section 2.7).

    Returns the budget terms for Soloviev gas transfer (see daily_nep) plus
    'by_model', the budgets for each of the five gas-transfer models."""
    import pylake
    from src.analysis.gas_exchange import (k600_soloviev, k600_cole_caraco,
                                          k600_vachon_prairie, k600_vachon_prairie_fetch,
                                          k600_soloviev_waves)
    from src.analysis.kz_heat_budget import compute_kz_heat_budget
    from src.analysis.oxygen_budget import daily_nep

    time = pd.DatetimeIndex(ds['time'])
    depth = np.asarray(ds['depth'])
    do_grid, temp_grid = ds['do'], ds['temp']
    z_box = compute_z_box(ds, boundary)

    # box-mean oxygen, oxygen in the top 2 m (drives the gas flux) and the
    # shallowest temperature (saturation and Schmidt number)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        do_epi = np.array([np.nanmean(do_grid[depth <= zb, ti]) if np.isfinite(zb) else np.nan
                           for ti, zb in enumerate(z_box)])
        do_surf = np.nanmean(do_grid[depth <= 2.0], axis=0)
    temp_surf = np.full(len(time), np.nan)
    for ti, zb in enumerate(z_box):
        col = temp_grid[depth <= (max(zb, 3.0) if np.isfinite(zb) else 3.0), ti]
        if np.isfinite(col).any():
            temp_surf[ti] = col[np.isfinite(col)][0]
    do_sat = oxygen_saturation(temp_surf, salinity=0.2)

    # gas-transfer velocities k600 (cm/h)
    k600 = {
        'Soloviev': k600_soloviev(temp_surf, ds['jb'], ds['ustar']),
        'Cole': k600_cole_caraco(ds['wind']),
        'Vachon&Prairie-area': k600_vachon_prairie(ds['wind']),
        'Vachon&Prairie-fetch': k600_vachon_prairie_fetch(ds['wind'], ds['fetch']),
        'Wave-enhanced': k600_soloviev_waves(ds['wind'], temp_surf, ds['jb'],
                                             ds['ustar'], ds['fetch']),
    }
    print('  Gas exchange (k600, cm/h): '
          + ', '.join(f'{m} {np.nanmean(k):.2f}' for m, k in k600.items()))

    # diffusion across the box bottom with the heat-budget Kz, molecular
    # diffusivity where the heat budget is undefined
    time_seconds = (time - time[0]).total_seconds().values.astype(float)
    kz_daily, _, kz_day_centres = compute_kz_heat_budget(
        temp_grid, depth, time_seconds, ds['qsw'], ds['hfturb0'], ds['kd'])
    kz_days = np.where(np.isfinite(kz_day_centres))[0]
    dz = depth[1] - depth[0]
    f_diff = np.full(len(time), np.nan)
    molecular = np.zeros(len(time), dtype=bool)
    for ti, zb in enumerate(z_box):
        if not np.isfinite(zb):
            continue
        di = np.argmin(np.abs(depth - zb))
        if di < 1 or di >= len(depth) - 1:
            continue
        dodz = (do_grid[di + 1, ti] - do_grid[di - 1, ti]) / (2 * dz)
        kz = kz_daily[di, kz_days[np.argmin(np.abs(kz_day_centres[kz_days] - time_seconds[ti]))]]
        if not np.isfinite(kz):
            kz, molecular[ti] = 1.4e-7, True
        f_diff[ti] = kz * dodz / zb * 86400
    season = (time >= ANALYSIS_START) & (time < pd.Timestamp(ANALYSIS_END) + pd.Timedelta(days=1))
    ok = season & np.isfinite(f_diff)
    print(f'  Diffusion [May-Sep]: {int((molecular & ok).sum())}/{int(ok.sum())} '
          f'steps with molecular diffusivity')

    budgets = {m: daily_nep(do_epi, do_sat, pylake.k600_2_kGAS(k * 24 / 100, temp_surf, gas='O2'),
                            z_box, f_diff, time, do_surf=do_surf)
               for m, k in k600.items()}
    budget = budgets['Soloviev']
    budget['by_model'] = budgets
    return budget


def season_stats(label, daily):
    """Print the May-September mean, median and range of a daily series."""
    win = daily.dropna().loc[ANALYSIS_START:ANALYSIS_END]
    print(f'  {label}: {len(win)} days [May-Sep], mean={win.mean():.0f}, '
          f'median={win.median():.0f}, range={win.min():.0f}-{win.max():.0f} mg C/m²/day')


def run_analysis(config, output_dir, data_dir):
    """CAFE NPP for three phi_max values and the oxygen budget for three box
    boundaries. Prints the season means (Table 3, Appendix A) and writes the
    daily series and the phi_max = 0.06 fields used by manuscript_figs.py."""
    from src.analysis.oxygen_budget import nep_to_carbon_areal, PQ_NET

    ds, _ = prepare_dataset(config, data_dir)
    out_dir = output_dir / 'depth_time'
    out_dir.mkdir(parents=True, exist_ok=True)
    time = pd.DatetimeIndex(ds['time'])
    daylight_per_day = pd.Series(ds['is_day'].astype(int), index=time).resample('1D').sum().replace(0, np.nan)

    series = {}   # daily series for the comparison figure
    for phi in ('0.03', '0.06', '0.08'):
        print(f'Running CAFE, phi_max = {phi}...')
        pp = run_cafe(ds, phi_max_range=(0.018, float(phi)))
        if phi == '0.06':
            np.savez_compressed(out_dir / 'pp_depth_time_phi006.npz',
                                time=np.array(time, dtype='datetime64[ns]'),
                                depth=ds['depth'], z_hypo=ds['z_hypo'], z_eu=ds['z_eu'], **pp)
        for src, key in (('ACS', 'pp_cafe_acs'), ('QAA', 'pp_cafe_qaa')):
            daily = daily_areal(pp[key], ds, ds['z_hypo'], daylight_per_day)
            series[f'CAFE {src} φ={phi}'] = daily
            season_stats(f'{src} φ={phi}', daily)
            season_stats(f'{src} φ={phi} [zeu]', daily_areal(pp[key], ds, ds['z_eu'], daylight_per_day))
        for src, key in (('ACS', 'pp_lee_acs'), ('QAA', 'pp_lee_qaa')):
            season_stats(f'Lee ({src}) φ={phi}', daily_areal(pp[key], ds, ds['z_hypo'], daylight_per_day))

    print('Running O₂ budget...')
    t0, t1 = pd.Timestamp(ANALYSIS_START), pd.Timestamp(ANALYSIS_END)
    for boundary in ('hypolimnion', 'thermocline', 'mld'):
        print(f'\n  --- {boundary} ---')
        b = run_o2_budget(ds, boundary=boundary)

        # monthly budget terms in mmol O2 m-2 d-1 (Soloviev)
        areal = lambda x: (x * b['z_box'] * 1000 / 32).loc[t0:t1]
        terms = pd.DataFrame({'NEP': areal(b['NEP']), 'F_gas': areal(b['gas']),
                              'F_diff': areal(b['diff']), 'z_box': b['z_box'].loc[t0:t1]})
        print(f'  {"Month":>5} {"NEP":>8} {"F_gas":>8} {"F_diff":>8} {"z_box":>8}')
        rows = list(terms.groupby(terms.index.month).mean().iterrows()) + [('Mean', terms.mean())]
        for m, r in rows:
            label = m if m == 'Mean' else pd.Timestamp(2022, m, 1).strftime('%b')
            print(f'  {label:>5} {r["NEP"]:8.1f} {r["F_gas"]:8.1f} {r["F_diff"]:8.1f} {r["z_box"]:8.1f}')

        # NEP in carbon units for each gas-transfer model
        for model, bm in b['by_model'].items():
            nep_c = pd.Series(nep_to_carbon_areal(bm['NEP'].values, bm['z_box'].values),
                              index=bm['NEP'].index)
            if boundary == 'hypolimnion':
                series[f'O₂ NEP {model} ({boundary})'] = nep_c
            win = nep_c.loc[ANALYSIS_START:ANALYSIS_END].dropna()
            print(f'  Carbon [{boundary}, {model}] (q={PQ_NET:.3f}): NEP '
                  f'{win.mean():.0f} mg C/m²/day  [May-Sep, n={len(win)}]')

    pd.DataFrame(series).to_csv(out_dir / 'pp_comparison_series.csv')
    print(f'  Saved series: {out_dir / "pp_comparison_series.csv"}')
    print('Analysis done.')


def run_validation(config, output_dir, data_dir):
    """CAFE's spectral inputs against the measured optics (Appendix H, Fig. H1),
    AC-S versus fluorometer chl-a (Appendix C) and measured versus reconstructed
    PAR (Section 2.4)."""
    from src.analysis import validation as val

    out_dir = output_dir / 'validation'
    out_dir.mkdir(parents=True, exist_ok=True)
    ds, _ = prepare_dataset(config, data_dir)
    time = pd.DatetimeIndex(ds['time'])

    print('Reading the spectral profiles (QAA inversion and measured Kd)...')
    profiles = list(val.iter_spectral_profiles(Path(config['data']['level2']), 2022))
    print(f'  {len(profiles)} profiles')

    _, kd_v = kd_from_thetis(load_thetis(config, ANALYSIS_START, ANALYSIS_END),
                             ANALYSIS_START, ANALYSIS_END)

    def acs_aphi(t):
        """AC-S phytoplankton absorption at the nearest hour, median of the top 10 m."""
        alh = ds['aLH676'][:, np.argmin(np.abs(time - pd.Timestamp(t)))]
        if np.isfinite(alh).sum() < 5:
            return None
        spec = aphi_spectra_from_alh676_profile(alh)
        return np.nanmedian(spec[np.asarray(ds['depth']) <= 10.0], axis=0)

    kd = val.compare_kd(profiles, acs_aphi, (ACS_ADG_443, ACS_BBP_443, ACS_BBP_S),
                        broadband=float(np.median(kd_v)))
    scf = val.compare_scf(profiles)
    spec = val.surface_spectrum(profiles)
    val.spectral_panel_figure(kd, scf, spec, out_dir / 'val_spectral_panel.png')

    meas_over_mod = np.nanmedian(kd['meas'], 0) / np.nanmedian(kd['refl'], 0)
    print('  Kd measured/modelled: ' + ', '.join(f'{w:.0f} nm {r:.2f}'
                                                 for w, r in zip(kd['wl'], meas_over_mod)))
    scf_diff = 100 * (np.nanmedian(scf['meas'], 0) / np.nanmedian(scf['mod'], 0) - 1)
    print(f'  SCF with measured Kd: {scf_diff[val.SCF_DEPTHS <= 5].max():+.1f} % (top 5 m max), '
          f'{scf_diff[-1]:+.1f} % at 20 m')

    flu = val.chl_acs_vs_fluorometer_night(ds)
    print(f'  AC-S vs fluorometer chl-a at night: r = {flu["r"]:.2f} (n = {flu["n"]})')
    par = val.par_reconstruction_agreement(ds)
    print(f'  PAR measured/reconstructed, May-September: median {par["ratio_median"]:.2f}; euphotic depth '
          f'{par["zeu_meas"]:.1f} m measured, {par["zeu_recon"]:.1f} m reconstructed')

    # NPP with the measured instead of the ASTM-G173 surface spectrum
    daylight_per_day = pd.Series(ds['is_day'].astype(int), index=time).resample('1D').sum().replace(0, np.nan)
    default = run_cafe(ds)
    measured = run_cafe(ds, surface_spectrum=spec['measured_spectrum'])
    for key, label in (('pp_cafe_acs', 'depth-resolved'), ('pp_cafe_qaa', 'reflectance-based')):
        d, m = (daily_areal(r[key], ds, ds['z_hypo'], daylight_per_day)
                .loc[ANALYSIS_START:ANALYSIS_END].mean() for r in (default, measured))
        print(f'  NPP with measured surface spectrum, {label}: {d:.0f} -> {m:.0f} '
              f'({100 * (m / d - 1):+.1f} %)')
    print('Validation done.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analysis pipeline for 2022.')
    parser.add_argument('--analysis', action='store_true',
                        help='Run PP models and O₂ budget.')
    parser.add_argument('--validation', action='store_true',
                        help='Validate CAFE assumptions vs measured optics '
                             '(Kd, SCF, surface spectrum).')
    args = parser.parse_args()

    config = load_config()
    data_dir = Path(__file__).parent.parent / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir = Path(__file__).parent.parent / 'results' / 'figures' / '2022_combined'
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.analysis:
        run_analysis(config, output_dir, data_dir)
    elif args.validation:
        run_validation(config, output_dir, data_dir)
    else:
        parser.print_help()
