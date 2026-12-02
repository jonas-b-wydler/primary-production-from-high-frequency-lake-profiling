"""
Light attenuation and phytoplankton absorption.

Kd fits to irradiance profiles, the Kd model of Lee et al. (2005) and the
Kd(490) to Kd(PAR) conversion of Morel et al. (2007), and phytoplankton
absorption spectra a_phi = A Chl^(1-B) with the coefficients of Staehr &
Markager (2004), on the 31-band grid of the CAFE model (400-700 nm).
"""

from collections import namedtuple

import numpy as np
from scipy import stats
from scipy.interpolate import interp1d

KdResult = namedtuple('KdResult', 'kd r_squared')


def compute_kd(depth, irradiance, depth_range=None, min_points=5):
    """Kd (m-1) and r2 from a linear fit of ln(E) against depth."""
    depth, irradiance = np.asarray(depth), np.asarray(irradiance)
    valid = (irradiance > 0) & np.isfinite(irradiance) & np.isfinite(depth)
    if depth_range is not None:
        valid &= (depth >= depth_range[0]) & (depth <= depth_range[1])
    if valid.sum() < min_points:
        return KdResult(np.nan, np.nan)
    fit = stats.linregress(depth[valid], np.log(irradiance[valid]))
    return KdResult(-fit.slope, fit.rvalue ** 2)


def compute_kd_spectral(depth, ed_spectra, wavelengths, depth_range=None):
    """Kd fit for each wavelength of an Ed(depth, wavelength) profile."""
    return {wl: compute_kd(depth, ed_spectra[:, i], depth_range)
            for i, wl in enumerate(wavelengths)}


def kd_lee2005(a, bb, solzen):
    """Spectral Kd (m-1) from total absorption and backscattering and the
    solar zenith angle in degrees (Lee et al., 2005, Eq. 11)."""
    return (1.0 + 0.005 * solzen) * a + 4.18 * (1.0 - 0.52 * np.exp(-10.8 * a)) * bb


def kd_par_morel2007(kd_490):
    """Kd(PAR) from Kd(490) (Morel et al., 2007)."""
    return 0.0665 + 0.874 * kd_490 - 0.00121 / kd_490


# Coefficients A and B of Staehr & Markager (2004, Table 3) at 4 nm steps,
# for a_phi(wavelength) = A Chl^(1-B)
SM_WAVELENGTH = np.array([
    400, 404, 408, 412, 416, 420, 424, 428, 432, 436, 440, 444, 448, 452, 456,
    460, 464, 468, 472, 476, 480, 484, 488, 492, 496, 500, 504, 508, 512, 516,
    520, 524, 528, 532, 536, 540, 544, 548, 552, 556, 560, 564, 568, 572, 576, 580,
    584, 588, 592, 596, 600, 604, 608, 612, 616, 620, 624, 628, 632, 636, 640,
    644, 648, 652, 656, 660, 664, 668, 672, 676, 680, 684, 688, 692, 696, 700
])
SM_A = np.array([
    0.033, 0.035, 0.037, 0.04, 0.043, 0.045, 0.047, 0.049, 0.051, 0.052, 0.053,
    0.053, 0.052, 0.05, 0.049, 0.048, 0.047, 0.046, 0.045, 0.044, 0.042, 0.04,
    0.038, 0.036, 0.034, 0.031, 0.029, 0.026, 0.024, 0.021, 0.019, 0.018, 0.016,
    0.015, 0.014, 0.013, 0.012, 0.011, 0.011, 0.01, 0.009, 0.008, 0.008, 0.008, 0.007,
    0.007, 0.008, 0.008, 0.008, 0.008, 0.008, 0.008, 0.008, 0.008, 0.008, 0.009,
    0.009, 0.009, 0.01, 0.01, 0.01, 0.011, 0.011, 0.012, 0.013, 0.014, 0.017,
    0.02, 0.023, 0.024, 0.023, 0.02, 0.015, 0.011, 0.007, 0.005
])
SM_B = np.array([
    0.233, 0.238, 0.243, 0.248, 0.253, 0.259, 0.265, 0.271, 0.275, 0.278, 0.281,
    0.285, 0.29, 0.295, 0.298, 0.299, 0.297, 0.297, 0.299, 0.304, 0.307, 0.308,
    0.303, 0.292, 0.276, 0.258, 0.24, 0.223, 0.206, 0.189, 0.172, 0.157, 0.143,
    0.132, 0.12, 0.111, 0.105, 0.101, 0.099, 0.099, 0.103, 0.11, 0.116, 0.119, 0.124,
    0.134, 0.147, 0.157, 0.167, 0.176, 0.184, 0.189, 0.185, 0.173, 0.164, 0.164,
    0.17, 0.176, 0.182, 0.187, 0.193, 0.2, 0.208, 0.215, 0.22, 0.219, 0.214,
    0.205, 0.192, 0.177, 0.159, 0.14, 0.123, 0.114, 0.12, 0.137
])

WV_STD = np.arange(400, 710, 10)
A_STD = interp1d(SM_WAVELENGTH, SM_A, kind='cubic', fill_value='extrapolate')(WV_STD)
B_STD = interp1d(SM_WAVELENGTH, SM_B, kind='cubic', fill_value='extrapolate')(WV_STD)
A676 = float(interp1d(SM_WAVELENGTH, SM_A, kind='cubic')(676.0))
B676 = float(interp1d(SM_WAVELENGTH, SM_B, kind='cubic')(676.0))


def chl_from_alh676(alh676):
    """Chl-a (mg m-3) from the AC-S line height, taken as a_phi(676)."""
    alh = np.asarray(alh676, dtype=float)
    with np.errstate(invalid='ignore'):
        chl = (alh / A676) ** (1.0 / (1.0 - B676))
    return np.where(np.isfinite(alh) & (alh > 0), chl, np.nan)


def aphi_spectra_from_alh676_profile(alh676_profile):
    """a_phi spectrum (n_depth, 31) from a profile of the AC-S line height."""
    chl = chl_from_alh676(alh676_profile)
    return A_STD[None, :] * chl[:, None] ** (1.0 - B_STD[None, :])


def aphi_spectrum_silsbe(aph_443, chl):
    """a_phi spectrum (31,) from a_phi(443) and chl-a, as in CAFE: the
    coefficient spectrum for this chl-a, scaled to match a_phi(443)."""
    if not (np.isfinite(aph_443) and np.isfinite(chl) and chl > 0 and aph_443 > 0):
        return np.full(len(WV_STD), np.nan)
    E = 1.0 - B_STD
    a443 = float(np.interp(443.0, WV_STD, A_STD))
    e443 = float(np.interp(443.0, WV_STD, E))
    return aph_443 * A_STD * chl ** E / (a443 * chl ** e443)
