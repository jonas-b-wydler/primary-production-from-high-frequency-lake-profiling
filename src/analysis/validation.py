"""CAFE's modelled spectral inputs compared with the measured Thetis optics
(Appendix H), plus two consistency checks used in the text: AC-S versus
fluorometer chl-a at night (Appendix C) and measured versus reconstructed PAR
(Section 2.4).

The per-profile QAA inversion and spectral Kd fit are done once in
iter_spectral_profiles; the comparisons all use that list of profiles.
"""

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.analysis.optical_properties import (
    compute_kd_spectral, kd_lee2005, aphi_spectrum_silsbe, chl_from_alh676)
from src.analysis.cafe import spectral_iops, compute_scf, WV, PAR_FRACTION
from src.analysis.rrs_inversion import invert_profile, QAA_WL
from src.site import solar_zenith
from src.analysis import iop_timeseries as iop

SEASON_MONTHS = (5, 6, 7, 8, 9)
KD_FIT = (2.0, 12.0)      # m, depth range of the measured spectral Kd fit
TOL = 600.0               # s, maximum time difference between Ed and Lu
Z0 = 1.5                  # m, centre of the 1-2 m surface layer, extrapolated to 0 m
SCF_DEPTHS = np.arange(0.5, 20.5, 0.5)


def iter_spectral_profiles(l2_dir, year=2022, months=SEASON_MONTHS):
    """Accepted daytime radiometer profiles of the season, each as a dict with
    the surface spectra, the Ed(z) profile, the QAA result and the measured
    spectral Kd at the wavelengths with a good fit (r2 > 0.9)."""
    t0, t1 = datetime(year, months[0], 1), datetime(year, months[-1], 28, 23, 59)
    for fp in sorted(Path(l2_dir).glob('L2_THETIS_SPECTRAL_*.nc')):
        if not any(f'_{year}{m:02d}' in fp.name for m in months):
            continue
        for t, wl, ed_s, lu_s, ed_col, depth in iop.surface_spectra(fp, t0, t1, tolerance_s=TOL):
            result = invert_profile(wl, ed_s, lu_s)
            if result is None:
                continue
            kdres = compute_kd_spectral(depth, ed_col, wl, depth_range=KD_FIT)
            wls = np.array(sorted(kdres))
            kv = np.array([kdres[w].kd for w in wls])
            good = np.isfinite(kv) & (kv > 0) & (np.array([kdres[w].r_squared for w in wls]) > 0.9)
            if good.sum() < 5:
                continue
            yield {'t': t, 'sza': float(solar_zenith(pd.DatetimeIndex([t]))[0]), 'wl': wl,
                   'ed_s': ed_s, 'result': result, 'kd_wls': wls[good], 'kd_vals': kv[good]}


def cafe_iops(result):
    """Phytoplankton absorption, total absorption and backscattering (31 bands)
    as CAFE builds them from the QAA retrieval."""
    aphi = aphi_spectrum_silsbe(float(result.aph_443), float(result.chla_oc3))
    a31, bb31 = spectral_iops(aphi, float(result.adg_443),
                              float(result.bbp_443), float(result.bbp_s), 0.2, 10.0)
    return aphi, a31, bb31


def compare_kd(profiles, acs_aphi, acs_iops, broadband):
    """Measured spectral Kd against CAFE's modelled Kd (Lee et al., 2005) for
    both estimates. acs_aphi(t) gives the AC-S phytoplankton absorption at time
    t, acs_iops the fixed CDOM and backscattering of the depth-resolved estimate."""
    meas, refl, depth_res = [], [], []
    for p in profiles:
        meas.append(np.interp(QAA_WL, p['kd_wls'], p['kd_vals'], left=np.nan, right=np.nan))
        _, a31, bb31 = cafe_iops(p['result'])
        refl.append(np.interp(QAA_WL, WV, kd_lee2005(a31, bb31, p['sza'])))
        aphi = acs_aphi(p['t'])
        if aphi is None:
            depth_res.append(np.full(len(QAA_WL), np.nan))
        else:
            a31, bb31 = spectral_iops(aphi, *acs_iops, 0.2, 10.0)
            depth_res.append(np.interp(QAA_WL, WV, kd_lee2005(a31, bb31, p['sza'])))
    return {'wl': QAA_WL, 'meas': np.array(meas), 'refl': np.array(refl),
            'depth_res': np.array(depth_res), 'broadband': broadband}


def compare_scf(profiles):
    """Spectral correction factor SCF(z) with the measured and the modelled Kd
    (same phytoplankton absorption)."""
    mod, meas = [], []
    for p in profiles:
        aphi, a31, bb31 = cafe_iops(p['result'])
        kd_meas = np.interp(WV, p['kd_wls'], p['kd_vals'])
        mod.append(compute_scf(kd_lee2005(a31, bb31, p['sza']), aphi, SCF_DEPTHS))
        meas.append(compute_scf(kd_meas, aphi, SCF_DEPTHS))
    return {'mod': np.array(mod), 'meas': np.array(meas)}


def surface_spectrum(profiles):
    """Measured surface irradiance spectrum (Ed at 1-2 m extrapolated to 0 m with
    the measured Kd) against the ASTM-G173 shape used by CAFE. Returns the
    normalised spectra and the median measured shape, scaled like PAR_FRACTION
    so it can be passed to run_cafe(surface_spectrum=...)."""
    shapes = []
    for p in profiles:
        ed0 = np.interp(WV, p['wl'], p['ed_s']) * np.exp(np.interp(WV, p['kd_wls'], p['kd_vals']) * Z0)
        if np.all(np.isfinite(ed0)) and np.all(ed0 > 0):
            shapes.append(ed0 / np.trapezoid(ed0, WV))
    shapes = np.array(shapes)
    median = np.nanmedian(shapes, 0)
    return {'shapes': shapes, 'default': PAR_FRACTION / np.trapezoid(PAR_FRACTION, WV),
            'measured_spectrum': median * PAR_FRACTION.sum() / median.sum()}


def spectral_panel_figure(kd_res, scf_res, spec_res, out_path):
    """Fig. H1: (a) spectral Kd, (b) SCF(z), (c) surface spectrum."""
    k, c, sp = kd_res, scf_res, spec_res
    med = lambda a: np.nanmedian(a, 0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)

    ax = axes[0]
    ax.fill_between(k['wl'], np.nanpercentile(k['meas'], 25, 0),
                    np.nanpercentile(k['meas'], 75, 0), color='k', alpha=.12)
    ax.plot(k['wl'], med(k['meas']), 'o-', color='k', label='Measured')
    ax.plot(k['wl'], med(k['depth_res']), 'v-', color='#0072B2', label='Modelled, depth-resolved')
    ax.plot(k['wl'], med(k['refl']), '^-', color='#56B4E9', label='Modelled, reflectance-based')
    ax.axhline(k['broadband'], color='#52514e', ls=':', lw=1.5, label='Measured PAR $K_d$')
    ax.set_xlabel('Wavelength (nm)'); ax.set_ylabel('$K_d$ (m⁻¹)')
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    z = SCF_DEPTHS
    for arr, col, lab in [(c['meas'], 'k', 'Measured $K_d$'),
                          (c['mod'], '#56B4E9', 'Modelled $K_d$')]:
        ax.fill_betweenx(z, np.nanpercentile(arr, 25, 0), np.nanpercentile(arr, 75, 0),
                         color=col, alpha=.12)
        ax.plot(med(arr), z, '-', color=col, label=lab)
    ax.set_ylim(20, 0); ax.set_xlabel('SCF'); ax.set_ylabel('Depth (m)')
    ax.legend(frameon=False, fontsize=9, loc='lower left')

    ax = axes[2]
    ax.fill_between(WV, np.nanpercentile(sp['shapes'], 25, 0),
                    np.nanpercentile(sp['shapes'], 75, 0), color='k', alpha=.12)
    ax.plot(WV, med(sp['shapes']), '-', color='k', lw=1.8, label='Measured')
    ax.plot(WV, sp['default'], '--', color='#D55E00', lw=1.8, label='ASTM-G173 (CAFE default)')
    ax.set_xlabel('Wavelength (nm)'); ax.set_ylabel('Normalised spectral fraction')
    ax.legend(frameon=False, fontsize=9)

    for ax, lab in zip(axes, 'abc'):
        ax.text(0.02, 0.98, f'({lab})', transform=ax.transAxes, ha='left', va='top',
                fontweight='bold')
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def chl_acs_vs_fluorometer_night(ds, months=SEASON_MONTHS):
    """Correlation of AC-S and fluorometer chl-a at night, when the fluorescence
    is not quenched (Appendix C)."""
    time = pd.DatetimeIndex(ds['time'])
    night = (~np.asarray(ds['is_day'], dtype=bool)) & np.isin(time.month, months)
    chl_acs = chl_from_alh676(np.asarray(ds['aLH676'], dtype=float))
    flu = np.asarray(ds['chla'], dtype=float)
    keep = night[None, :] & (chl_acs > 0) & (flu > 0)
    return {'n': int(keep.sum()), 'r': float(np.corrcoef(chl_acs[keep], flu[keep])[0, 1])}


def par_reconstruction_agreement(ds, months=SEASON_MONTHS):
    """Measured against reconstructed PAR in daylight (Section 2.4): median
    ratio, and median euphotic depth from the measured profiles and from z_eu."""
    time = pd.DatetimeIndex(ds['time'])
    depth = np.asarray(ds['depth'], dtype=float)
    seas = np.isin(time.month, months)
    is_day = np.asarray(ds['is_day'], dtype=bool)
    meas = np.asarray(ds['par_measured'], dtype=float)   # (depth, time)
    recon = np.asarray(ds['par'], dtype=float)           # (depth, time)

    day = is_day & seas
    keep = day[None, :] & np.isfinite(meas) & np.isfinite(recon) \
        & (meas > 1) & (recon > 1)
    ratio_median = float(np.median(meas[keep] / recon[keep]))

    zeu_recon = float(np.nanmedian(np.asarray(ds['z_eu'], dtype=float)[seas]))
    zeu_meas = []
    for ti in np.where(day)[0]:
        col = meas[:, ti]
        good = np.isfinite(col) & (col > 0)
        if good.sum() < 10:
            continue
        surface = col[good][0]
        below = np.where(good & (col < 0.01 * surface))[0]
        if below.size:
            zeu_meas.append(depth[below[0]])

    return {'n': int(keep.sum()), 'ratio_median': ratio_median,
            'zeu_meas': float(np.median(zeu_meas)) if zeu_meas else float('nan'),
            'zeu_recon': zeu_recon, 'n_profiles': len(zeu_meas)}
