"""
All manuscript figures except Fig. H1. Reads the saved grid and the output of
`python -m src.pipeline_2022 --analysis`; nothing is computed again.

Run after the pipeline:

    python -m src.manuscript_figs

Fig. H1 is drawn by `python -m src.pipeline_2022 --validation`, because it
needs the profile-by-profile spectra that only that run computes.

Main text: Fig. 1 fig_physical, Fig. 2 fig_optics, Fig. 3 fig_npp_daily,
Fig. 4 fig_o2_budget, Fig. 5 fig_comparison.
Appendix: B1 fig_solar, B2 fig_par_reconstructed, B3 fig_par_scatter,
C1 fig_alh676, C2 fig_chla_fluorometer, E1 gas_fetch_windrose,
F1 fig_npp_daily_qaa, F2 fig_npp_week,
G1 fig_npp_lee_daily, G2 fig_npp_lee_daily_qaa.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import netCDF4

import src.pipeline_2022 as pl

ROOT = Path(__file__).resolve().parents[1]
DT = ROOT / 'results/figures/2022_combined/depth_time'
OUT = ROOT / 'results/figures/2022_combined/manuscript'
OUT.mkdir(parents=True, exist_ok=True)
DPI = 300
T0, T1 = pd.Timestamp(pl.T_START), pd.Timestamp(pl.T_END)

plt.rcParams.update({'font.size': 11, 'axes.labelsize': 11, 'xtick.labelsize': 10,
                     'ytick.labelsize': 10, 'legend.fontsize': 9})


def insert_gap_columns(time, data):
    """NaN columns at gaps > 24 h so pcolormesh does not smear across them."""
    time = pd.DatetimeIndex(time)
    gaps = np.where(np.diff(time) / np.timedelta64(1, 'h') > 24)[0]
    if len(gaps) == 0:
        return time, data
    t, d = list(time), list(data.T)
    nan = np.full(data.shape[0], np.nan)
    for off, g in enumerate(gaps):
        i = g + 1 + 2 * off
        t[i:i] = [t[i - 1] + pd.Timedelta(seconds=10), t[i] - pd.Timedelta(seconds=10)]
        d[i:i] = [nan, nan]
    return pd.DatetimeIndex(t), np.array(d).T


A0, A1 = pd.Timestamp(pl.ANALYSIS_START), pd.Timestamp(pl.ANALYSIS_END)


NPP_CMAP = 'YlOrBr'  # NPP fields; green (YlGn) is reserved for chl-a


def pct_limits(data, time=None, lo=2, hi=98):
    """Colour limits from the May-September values."""
    v = np.asarray(data, dtype=float)
    if time is not None:
        t = pd.DatetimeIndex(time)
        v = v[:, (t >= A0) & (t <= A1 + pd.Timedelta(days=1))]
    v = v[np.isfinite(v)]
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def daily_midday(time, data, noon_utc=11.5, window=(9, 14)):
    """One profile per day: the column with data closest to solar noon (grid is UTC)."""
    t = pd.DatetimeIndex(time)
    data = np.asarray(data, dtype=float)
    hour = t.hour + t.minute / 60
    has_data = np.isfinite(data).any(axis=0) & (hour >= window[0]) & (hour <= window[1])
    days, cols = [], []
    for day in np.unique(t.normalize()):
        idx = np.where((t.normalize() == day) & has_data)[0]
        if len(idx):
            days.append(day + pd.Timedelta(hours=12))
            cols.append(idx[np.argmin(np.abs(hour[idx] - noon_utc))])
    return pd.DatetimeIndex(days), data[:, cols]


def panel(ax, time, depth, data, layers, cbar_label, cmap, vmin, vmax, xlim,
          legend=False, log=False):
    """One depth-time panel with colour bar, the top of the hypolimnion and the euphotic depth."""
    t, d = insert_gap_columns(time, np.asarray(data, dtype=float))
    ax.set_facecolor('lightgrey')
    if log:
        norm = matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax, clip=False)
        im = ax.pcolormesh(t, depth, np.where(d > 0, d, np.nan), shading='auto', cmap=cmap, norm=norm)
    else:
        im = ax.pcolormesh(t, depth, d, shading='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    cb = ax.figure.colorbar(im, ax=ax, pad=0.012, fraction=0.04, extend='both')
    cb.set_label(cbar_label)
    t_l, _, z_hypo, z_eu = layers
    ax.plot(t_l, z_hypo, color='black', lw=1.0, label='Top of hypolimnion')
    ax.plot(t_l, z_eu, label='Euphotic depth', **ZEU_STYLE)
    if legend:
        ax.legend(loc='lower right', framealpha=0.85)
    ax.set_ylim(depth[-1], depth[0])
    ax.set_xlim(*xlim)
    ax.set_ylabel('Depth (m)')


def label_panels(axes):
    """Panel letters (a), (b), ... in the upper left corner."""
    for lab, ax in zip('abcdefgh', axes):
        ax.text(0.005, 0.97, f'({lab})', transform=ax.transAxes, va='top',
                fontweight='bold', bbox=dict(facecolor='white', alpha=0.7, lw=0, pad=1.5))


# colour-blind-safe series colours (Okabe-Ito); the euphotic depth is white with a
# black outline so that it reads on every colour map
C_DR, C_RB, C_NEP, C_SHL2 = '#0072B2', '#56B4E9', '#D55E00', '#000000'
ZEU_STYLE = dict(color='white', lw=0.9,
                 path_effects=[pe.Stroke(linewidth=1.7, foreground='black'), pe.Normal()])


def month_axis(ax):
    """Month names as tick labels."""
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))


def stacked(specs, time, depth, layers, fname, xlim=(T0, T1), log=False):
    """Figure of depth-time panels stacked on a common time axis, one per entry of specs."""
    fig, axes = plt.subplots(len(specs), 1, figsize=(9, 2.3 * len(specs)),
                             sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for k, (ax, (data, label, cmap, vmin, vmax)) in enumerate(zip(axes, specs)):
        panel(ax, time, depth, data, layers, label, cmap, vmin, vmax, xlim, legend=(k == 0), log=log)
    if len(axes) > 1:
        label_panels(axes)
    month_axis(axes[-1])
    fig.savefig(OUT / fname, dpi=DPI)
    plt.close(fig)
    print(f'Saved: {OUT / fname}')


def npp_daily_mean(time, pp, min_hours=6):
    """Daytime-mean NPP per depth and day; days with < min_hours valid hours stay NaN."""
    df = pd.DataFrame(np.asarray(pp).T, index=pd.DatetimeIndex(time))
    daily = df.resample('1D').mean()
    n = df.notna().any(axis=1).resample('1D').sum()
    daily[n < min_hours] = np.nan
    return daily.index + pd.Timedelta(hours=12), daily.values.T


def week_figure(time, depth, pp, z_hypo, z_eu, w0, vmax, fname):
    """Appendix F2: hourly NPP for the week starting at w0."""
    time = pd.DatetimeIndex(time)
    w0 = pd.Timestamp(w0); w1 = w0 + pd.Timedelta(days=7)
    sel = (time >= w0) & (time < w1)
    t = time[sel]
    fig, ax = plt.subplots(figsize=(9, 3.2), constrained_layout=True)
    ax.set_facecolor('lightgrey')
    im = ax.pcolormesh(t, depth, pp[:, sel], shading='auto', cmap=NPP_CMAP, vmin=0, vmax=vmax)
    cb = fig.colorbar(im, ax=ax, pad=0.012, fraction=0.04)
    cb.set_label('NPP (mg C m⁻³ h⁻¹)')
    for arr, style, label in [(z_hypo[sel], dict(color='black', lw=1.0), 'Top of hypolimnion'),
                              (z_eu[sel], ZEU_STYLE, 'Euphotic depth')]:
        ok = np.isfinite(arr)
        ax.plot(t[ok], arr[ok], label=label, **style)
    ax.set_ylim(depth[-1], depth[0])
    ax.set_xlim(w0, w1)
    ax.set_ylabel('Depth (m)')
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.legend(loc='lower right', framealpha=0.85)
    fig.savefig(OUT / fname, dpi=DPI)
    plt.close(fig)
    print(f'Saved: {OUT / fname}')


def solar_figure(ds):
    """Appendix B1: hourly solar irradiance with the day/night threshold."""
    fig, ax = plt.subplots(figsize=(9, 2.6), constrained_layout=True)
    t = pd.DatetimeIndex(ds['time'])
    ax.fill_between(t, 0, np.asarray(ds['solar'], dtype=float), color='#f2a93b', lw=0)
    ax.axhline(pl.SOLAR_DAY_THRESHOLD, color='#c0392b', lw=0.9, ls='--',
               label=f'Night threshold ({pl.SOLAR_DAY_THRESHOLD:.0f} W m⁻²)')
    ax.set_ylabel('Solar irradiance (W m⁻²)')
    ax.set_ylim(0, None)
    ax.set_xlim(T0, T1)
    month_axis(ax)
    ax.legend(loc='upper right', framealpha=0.85)
    fig.savefig(OUT / 'fig_solar.png', dpi=DPI)
    plt.close(fig)
    print(f'Saved: {OUT / "fig_solar.png"}')


def comparison_figure():
    """Fig. 5: NPP (both estimates, phi_max band), O2 NEP (gas-model band) and the SHL2 incubations."""
    from src.site import day_length
    import matplotlib.transforms as mtransforms
    SMOOTH_D = 21
    ser = pd.read_csv(DT / 'pp_comparison_series.csv', index_col=0, parse_dates=True)

    def smooth(x, start, end):
        x = x.reindex(pd.date_range(start, end, freq='1D'))
        return x.rolling(SMOOTH_D, center=True, min_periods=SMOOTH_D // 2).mean().where(x.notna())

    def band(ax, lo, hi, mid, color, style, label, start, end):
        lo, hi = smooth(lo, start, end), smooth(hi, start, end)
        ax.fill_between(lo.index, lo.values, hi.values, facecolor=color, alpha=0.13, lw=0, zorder=1)
        for edge in (lo, hi):
            ax.plot(edge, color=color, lw=0.7, alpha=0.55, zorder=2)
        ax.plot(smooth(mid, start, end), color=color, lw=2.2, linestyle=style, label=label, zorder=3)

    # SHL2 incubations from the OLA database (not included, see README): one
    # third of the day length, scaled to daily totals with 2.22 (Soomets et al., 2019)
    shl2_file = ROOT / 'data/validation/pp_slh2_2000_2023.csv'
    pts = pd.Series(dtype=float)
    if shl2_file.exists():
        shl2 = pd.read_csv(shl2_file)
        shl2['date'] = pd.to_datetime(shl2['date'], format='%d.%m.%Y')
        shl2 = shl2[shl2['date'].dt.year == 2022]
        pts = pd.Series({d: np.trapezoid(g.sort_values('depth')['pp_hourly_depth_resolved'],
                                         g.sort_values('depth')['depth']) * day_length(d) * 2.22 / 3
                         for d, g in shl2.groupby('date')}).loc[T0:T1]

    fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    for src, colr, name in [('ACS', C_DR, 'depth-resolved'), ('QAA', C_RB, 'reflectance-based')]:
        band(ax, ser[f'CAFE {src} φ=0.03'], ser[f'CAFE {src} φ=0.08'], ser[f'CAFE {src} φ=0.06'],
             colr, '-', f'CAFE NPP, {name}', T0, T1)
    nep = ser[[c for c in ser.columns if c.startswith('O₂ NEP')]]
    band(ax, nep.min(axis=1), nep.max(axis=1), ser['O₂ NEP Soloviev (hypolimnion)'],
         C_NEP, '--', 'O₂ NEP', A0, A1)
    if len(pts):
        ax.scatter(pts.index, pts.values, color=C_SHL2, s=55, zorder=5, edgecolor='white',
                   linewidth=1.2, marker='D', label=f'¹³C PP, SHL2 (n = {len(pts)})')
    ax.axhline(0, color='#52514e', lw=0.8)
    ax.set_ylabel('Daily production (mg C m⁻² d⁻¹)')
    ax.set_xlim(T0, T1)
    tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([A0, A0, A1, A1], [1.00, 1.03, 1.03, 1.00], color='#52514e', lw=1.0,
            transform=tr, clip_on=False)
    ax.text(A0 + (A1 - A0) / 2, 1.04, 'O₂-budget period', transform=tr, ha='center',
            va='bottom', color='#52514e', fontsize=10)
    month_axis(ax)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False,
              columnspacing=1.5)
    ax.grid(axis='y', color='#d9d8d4', lw=0.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    fig.savefig(OUT / 'fig_comparison.png', dpi=DPI)
    plt.close(fig)
    print(f'Saved: {OUT / "fig_comparison.png"}')


def o2_budget_figure(ds):
    """Fig. 4: (a) box-mean, surface and saturation oxygen; (b) NEP with its budget terms."""
    b = pl.run_o2_budget(ds, boundary='hypolimnion')
    z = b['z_box']
    areal = lambda x: (x * z * 1000 / 32).reindex(pd.date_range(A0, A1, freq='1D'))
    def sm(x, w=14):
        return x.rolling(w, center=True, min_periods=w // 2).mean().where(x.notna())
    day = lambda x: x.reindex(pd.date_range(A0, A1, freq='1D'))
    nep, stor, gas, diff = areal(b['NEP']), areal(b['dDO_dt']), areal(b['gas']), areal(b['diff'])

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, constrained_layout=True)
    ax = axes[0]
    ax.plot(day(b['do_epi']), color='#0072B2', lw=1.3, label='Box mean')
    ax.plot(day(b['do_surf']), color='#E69F00', lw=1.3, label='Top 2 m')
    ax.plot(day(b['do_sat']), color='#52514e', lw=1.1, ls='--', label='Saturation')
    ax.set_ylabel('Dissolved O₂ (mg L⁻¹)')
    ax.legend(loc='upper right', ncol=3, frameon=False)
    ax = axes[1]
    ax.axhline(0, color='#52514e', lw=0.6)
    # Sign convention of Section 2.7 (dO/dt = F_atm + F_diff + NEP): positive adds O2 to the box.
    ax.plot(sm(nep), color=C_NEP, lw=2.0, label='NEP')
    ax.plot(sm(stor), color='black', lw=1.1, label='Storage, dO/dt')
    ax.plot(sm(gas), color=C_DR, lw=1.3, label='Air–water exchange, F$_{atm}$')
    ax.plot(sm(diff), color=C_RB, lw=1.1, label='Diffusion, F$_{diff}$')
    ax.set_ylabel('Budget terms\n(mmol O₂ m⁻² d⁻¹)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    label_panels(axes)
    ax.set_xlim(A0, A1)
    month_axis(ax)
    fig.savefig(OUT / 'fig_o2_budget.png', dpi=DPI)
    plt.close(fig)
    print(f'Saved: {OUT / "fig_o2_budget.png"}')


def par_scatter_figure(ds, depth):
    """Appendix B3: measured against reconstructed PAR, daytime pairs above 1 umol m-2 s-1."""
    meas = np.asarray(ds['par_measured'], dtype=float)
    rec = np.asarray(ds['par'], dtype=float)
    ok = np.asarray(ds['is_day'], dtype=bool)[None, :] & (meas > 1) & (rec > 1)
    z = np.broadcast_to(np.asarray(depth)[:, None], meas.shape)[ok]
    m, r = meas[ok], rec[ok]
    print(f'PAR scatter: n={m.size}, median measured/reconstructed={np.median(m / r):.2f}')
    order = np.random.default_rng(0).permutation(m.size)
    fig, ax = plt.subplots(figsize=(5, 4.2), constrained_layout=True)
    sc = ax.scatter(r[order], m[order], c=z[order], s=2, cmap='viridis_r', alpha=0.5,
                    rasterized=True)
    ax.plot([1, 3000], [1, 3000], 'k-', lw=1)
    ax.set(xscale='log', yscale='log', xlim=(1, 3000), ylim=(1, 3000), aspect='equal',
           xlabel='Reconstructed PAR (µmol m⁻² s⁻¹)', ylabel='Measured PAR (µmol m⁻² s⁻¹)')
    fig.colorbar(sc, ax=ax, label='Depth (m)')
    fig.savefig(OUT / 'fig_par_scatter.png', dpi=DPI)
    plt.close(fig)
    print(f'Saved: {OUT / "fig_par_scatter.png"}')


def wind_direction_speed():
    """Wind-from direction (deg) and speed (m/s), May-September 2022."""
    U, V, T = [], [], []
    for f in sorted(Path(pl.load_config()["heatflux"]).glob("L3_Lexplore_Heatflux_2022*.nc")):
        nc = netCDF4.Dataset(str(f))
        t = nc.variables["time"]
        T.append(pd.DatetimeIndex(netCDF4.num2date(t[:], t.units, only_use_cftime_datetimes=False,
                                                   only_use_python_datetimes=True)))
        U.append(np.asarray(nc.variables["u"][:], float))
        V.append(np.asarray(nc.variables["v"][:], float))
        nc.close()
    u, v, tt = np.concatenate(U), np.concatenate(V), pd.DatetimeIndex(np.concatenate(T))
    m = (tt >= "2022-05-01") & (tt < "2022-10-01") & np.isfinite(u) & np.isfinite(v)
    u, v = u[m], v[m]
    return np.degrees(np.arctan2(-u, -v)) % 360.0, np.hypot(u, v)


def fetch_windrose_figure():
    """Appendix E1: (a) wind rose for May-September, (b) upwind fetch to the shore
    by wind direction (table from compute_fetch_lut.py)."""
    wfrom, ws = wind_direction_speed()
    LUT = np.loadtxt(pl.FETCH_LUT_FILE, delimiter=',', skiprows=1)[:, 1]
    out = DT / 'gas_fetch_windrose.png'
    nb = 16
    edges = np.linspace(0, 360, nb + 1)
    width = np.deg2rad(360 / nb)
    centers = np.deg2rad((edges[:-1] + edges[1:]) / 2)

    spd_bins = [0, 2, 4, 6, np.inf]
    spd_lab = ["0–2", "2–4", "4–6", ">6"]
    colors = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]

    fig = plt.figure(figsize=(10, 5))
    plt.rcParams.update({"xtick.labelsize": 11, "ytick.labelsize": 10})

    # (a) wind rose
    ax = fig.add_subplot(121, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    bottom = np.zeros(nb)
    for lo, hi, c, lab in zip(spd_bins[:-1], spd_bins[1:], colors, spd_lab):
        sel = (ws >= lo) & (ws < hi)
        cnt, _ = np.histogram(wfrom[sel] % 360, bins=edges)
        frac = 100 * cnt / len(wfrom)
        ax.bar(centers, frac, width=width, bottom=bottom, color=c,
               edgecolor="white", linewidth=0.3, label=f"{lab} m s⁻¹")
        bottom += frac
    ax.set_title("(a) Wind rose (wind-from, May–Sep 2022)", fontsize=12, pad=14)
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    ax.set_rlabel_position(292.5)
    ax.set_yticks([4, 8, 12])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=10, ncol=4,
              title="wind speed", title_fontsize=10, columnspacing=1.0, handlelength=1.5)

    # (b) fetch by wind direction
    ax2 = fig.add_subplot(122, projection="polar")
    ax2.set_theta_zero_location("N")
    ax2.set_theta_direction(-1)
    th = np.deg2rad(np.arange(360))
    ax2.plot(th, LUT, color="#08519c", lw=1.6)
    ax2.fill(th, LUT, color="#6baed6", alpha=0.25)
    short = LUT < 2.0
    ax2.scatter(th[short], LUT[short], s=10, color="#cb181d", zorder=5,
                label="short fetch (<2 km)")
    ax2.set_title("(b) Upwind fetch to shore (km)",
                  fontsize=12, pad=14)
    ax2.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    ax2.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    ax2.set_rlabel_position(135)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), fontsize=10)

    fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f'Saved: {out}')

    # numbers quoted in Appendix E and Section 4.3
    fe = LUT[np.round(wfrom).astype(int) % 360]
    print(f"  short-fetch (<2 km) fraction: {(fe < 2).mean()*100:.0f}%")
    ne = (wfrom >= 22.5) & (wfrom < 67.5)
    print(f"  NE (Bise) sector: {ne.mean()*100:.0f}% of hours, mean fetch "
          f"{np.nanmean(LUT[np.round(wfrom[ne]).astype(int) % 360]):.2f} km")


def main():
    """Draw all figures listed in the header."""
    ds, layers = pl.prepare_dataset(pl.load_config(), ROOT / 'data')
    time, depth = ds['time'], np.asarray(ds['depth'])

    stacked([
        (ds['temp'], 'Temperature (°C)', 'RdYlBu_r', *pct_limits(ds['temp'], time)),
        (ds['do'], 'Dissolved O₂ (mg L⁻¹)', 'viridis', *pct_limits(ds['do'], time)),
        (ds['dosat'], 'O₂ saturation (%)', 'RdBu_r', 80, 120),
    ], time, depth, layers, 'fig_physical.png')

    stacked([
        (ds['chla_acs'], 'chl-a, AC-S (µg L⁻¹)', 'YlGn', 0, pct_limits(ds['chla_acs'], time)[1]),
    ], time, depth, layers, 'fig_optics.png')
    stacked([
        (ds['aLH676'], r'$a_\mathrm{LH}(676)$ (m⁻¹)', 'YlGn', 0, pct_limits(ds['aLH676'], time)[1]),
    ], time, depth, layers, 'fig_alh676.png')

    npz = np.load(DT / 'pp_depth_time_phi006.npz')
    assert (pd.DatetimeIndex(npz['time']) == pd.DatetimeIndex(time)).all()
    t_d, acs_d = npp_daily_mean(time, npz['pp_cafe_acs'])
    _, qaa_d = npp_daily_mean(time, npz['pp_cafe_qaa'])
    vmax = max(pct_limits(acs_d, t_d)[1], pct_limits(qaa_d, t_d)[1])
    stacked([
        (acs_d, 'NPP, depth-resolved\n(mg C m⁻³ h⁻¹)', NPP_CMAP, 0, vmax),
    ], t_d, depth, layers, 'fig_npp_daily.png')
    stacked([
        (qaa_d, 'NPP, reflectance-based\n(mg C m⁻³ h⁻¹)', NPP_CMAP, 0, vmax),
    ], t_d, depth, layers, 'fig_npp_daily_qaa.png')

    week_figure(time, depth, npz['pp_cafe_acs'], npz['z_hypo'], npz['z_eu'], '2022-05-06',
                pct_limits(npz['pp_cafe_acs'], time)[1], 'fig_npp_week.png')

    # Appendix figures in the same style as the main figures
    solar_figure(ds)
    t_pr, par_rec = daily_midday(time, ds['par'])
    stacked([(par_rec, 'Reconstructed\nmidday PAR\n(µmol photons m⁻² s⁻¹)', pl.PAR_CMAP, 1, 2000)],
            t_pr, depth, layers, 'fig_par_reconstructed.png', log=True)
    par_scatter_figure(ds, depth)
    stacked([(ds['chla'], 'chl-a, fluorometer (µg L⁻¹)', 'YlGn', 0, pct_limits(ds['chla'], time)[1])],
            time, depth, layers, 'fig_chla_fluorometer.png')
    _, lee_acs_d = npp_daily_mean(time, npz['pp_lee_acs'])
    _, lee_qaa_d = npp_daily_mean(time, npz['pp_lee_qaa'])
    stacked([(lee_acs_d, 'NPP with photoinhibition\n(mg C m⁻³ h⁻¹)', NPP_CMAP, 0, vmax)],
            t_d, depth, layers, 'fig_npp_lee_daily.png')
    stacked([(lee_qaa_d, 'NPP with photoinhibition\n(mg C m⁻³ h⁻¹)', NPP_CMAP, 0, vmax)],
            t_d, depth, layers, 'fig_npp_lee_daily_qaa.png')

    o2_budget_figure(ds)
    comparison_figure()
    fetch_windrose_figure()


if __name__ == '__main__':
    main()
