"""
Net primary production with the CAFE model (Silsbe et al., 2016) for one hourly
profile (Section 2.6). Reimplemented in Python following the R code of
Silsbe et al. (2016), https://github.com/gsilsbe/CAFE.

Input is the PAR profile and the phytoplankton absorption at 31 wavelengths
(400-700 nm). The spectral composition of the light at each depth follows from
the Kd of Lee et al. (2005), and the absorbed light is converted to carbon with
the CAFE quantum yield or with the photoinhibition form of Lee et al. (1996).
The light saturation E_K follows from the mean surface PAR during daylight of
each day.

Units: PAR in umol photons m-2 s-1; E_K, KPUR and E in mol photons m-2 h-1;
NPP in mg C m-3 s-1.
"""

import numpy as np

from src.analysis.optical_properties import kd_lee2005, kd_par_morel2007


# The 31 wavelengths of the model (nm)
WV = np.arange(400, 710, 10, dtype=float)

# Pope & Fry (1997) pure water absorption (m-1)
AW = np.array([
    0.00663, 0.00473, 0.00454, 0.00495, 0.00635, 0.00922, 0.00979, 0.0106,
    0.0127,  0.015,   0.0204,  0.0325,  0.0409,  0.0434,  0.0474,  0.0565,
    0.0619,  0.0695,  0.0896,  0.1351,  0.2224,  0.2644,  0.2755,  0.2916,
    0.3108,  0.34,    0.41,    0.439,   0.465,   0.516,   0.624,
])

# ASTM G173 solar spectrum weights for PAR (fraction per 10 nm band)
PAR_FRACTION = np.array([
    0.00227, 0.00218, 0.00239, 0.00189, 0.00297, 0.00348, 0.00345, 0.00344,
    0.00373, 0.00377, 0.00362, 0.00364, 0.00360, 0.00367, 0.00354, 0.00368,
    0.00354, 0.00357, 0.00363, 0.00332, 0.00358, 0.00357, 0.00359, 0.00340,
    0.00350, 0.00332, 0.00342, 0.00347, 0.00342, 0.00290, 0.00314,
])


def trap_w(f):
    """Trapezoidal integration over wavelength (10 nm spacing, 31 points)."""
    return 0.5 * np.sum(10.0 * (f[1:] + f[:-1]))


def rinw(wl, Tc, S):
    """Refractive index of seawater (Quan & Fry, 1995).

    Returns (nsw, dnswds) for scalar wavelength wl (nm).
    """
    n_air = 1.0 + (
        5792105.0 / (238.0185 - 1.0 / (wl / 1e3) ** 2)
        + 167917.0 / (57.362 - 1.0 / (wl / 1e3) ** 2)
    ) / 1e8

    nsw = (
        1.31405
        + (1.779e-4 + (-1.05e-6 + 1.6e-8 * Tc) * Tc) * S
        - 2.02e-6 * Tc ** 2
        + (15.868 + 0.01155 * S - 0.00423 * Tc) / wl
        - 4382.0 / wl ** 2
        + 1.1455e6 / wl ** 3
    )
    nsw *= n_air

    dnswds = (1.779e-4 + (-1.05e-6 + 1.6e-8 * Tc) * Tc + 0.01155 / wl) * n_air
    return nsw, dnswds


def isocomp(Tc, S):
    """Isothermal compressibility of seawater (Pa-1)."""
    kw = (
        19652.21 + 148.4206 * Tc - 2.327105 * Tc ** 2
        + 1.360477e-2 * Tc ** 3 - 5.155288e-5 * Tc ** 4
    )
    a0 = 54.6746 - 0.603459 * Tc + 1.09987e-2 * Tc ** 2 - 6.167e-5 * Tc ** 3
    b0 = 7.944e-2 + 1.6483e-2 * Tc - 5.3009e-4 * Tc ** 2
    Ks = kw + a0 * S + b0 * S ** 1.5
    return 1.0 / Ks * 1e-5


def density_sw(Tc, S):
    """Density of seawater (kg m-3) (UNESCO, 1981)."""
    rho_w = (
        999.842594
        + 6.793952e-2 * Tc
        - 9.09529e-3 * Tc ** 2
        + 1.001685e-4 * Tc ** 3
        - 1.120083e-6 * Tc ** 4
        + 6.536332e-9 * Tc ** 5
    )
    return (
        rho_w
        + (8.24493e-1 - 4.0899e-3 * Tc + 7.6438e-5 * Tc ** 2
           - 8.2467e-7 * Tc ** 3 + 5.3875e-9 * Tc ** 4) * S
        + (-5.72466e-3 + 1.0227e-4 * Tc - 1.6546e-6 * Tc ** 2) * S ** 1.5
        + 4.8314e-4 * S ** 2
    )


def dlnasw_ds(Tc, S):
    """Partial derivative of ln(water activity) w.r.t. salinity."""
    return (
        (-5.58651e-4 + 2.40452e-7 * Tc - 3.12165e-9 * Tc ** 2
         + 2.40808e-11 * Tc ** 3)
        + 1.5 * (1.79613e-5 - 9.9422e-8 * Tc + 2.08919e-9 * Tc ** 2
                  - 1.39872e-11 * Tc ** 3) * S ** 0.5
        + 2.0 * (-2.31065e-6 - 1.37674e-9 * Tc
                  - 1.93316e-11 * Tc ** 2) * S
    )


def pmh(n):
    """Density derivative of the refractive index (Proutiere et al., 1992)."""
    n2 = n ** 2
    return (n2 - 1.0) * (1.0 + 2.0 / 3.0 * (n2 + 2.0) * (n / 3.0 - 1.0 / (3.0 * n)) ** 2)


def bbw_zhh2009(wl, S, Tc, delta=0.039):
    """Pure-water backscattering (m-1) at wavelength wl (nm), salinity S and
    temperature Tc (degC), after Zhang et al. (2009); delta is the
    depolarisation ratio. rinw, isocomp, density_sw, dlnasw_ds and pmh are the
    parts of their model."""
    Na = 6.0221417930e23
    Kbz = 1.3806503e-23
    Tk = Tc + 273.15
    M0 = 18e-3

    nsw, dnds = rinw(wl, Tc, S)
    IsoC = isocomp(Tc, S)
    rho = density_sw(Tc, S)
    dlnaw = dlnasw_ds(Tc, S)
    dfri = pmh(nsw)

    wl_m = wl * 1e-9
    beta_df = (
        np.pi ** 2 / 2.0 * wl_m ** (-4) * Kbz * Tk * IsoC
        * dfri ** 2 * (6.0 + 6.0 * delta) / (6.0 - 7.0 * delta)
    )

    flu_con = S * M0 * dnds ** 2 / rho / (-dlnaw) / Na
    beta_cf = (
        2.0 * np.pi ** 2 * wl_m ** (-4) * nsw ** 2
        * flu_con * (6.0 + 6.0 * delta) / (6.0 - 7.0 * delta)
    )

    beta90 = beta_df + beta_cf
    bsw = 8.0 * np.pi / 3.0 * beta90 * (2.0 + delta) / (1.0 + delta)
    return bsw / 2.0  # backscattering = total scattering / 2


def bbw_spectrum(S, Tc, delta=0.039):
    """Pure-water backscattering at all 31 CAFE wavelengths (m-1)."""
    return np.array([bbw_zhh2009(w, S, Tc, delta) for w in WV])


def spectral_iops(aphi_spectrum, adg_443, bbp_443, bbp_s, sal, temp):
    """Total absorption and backscattering at the 31 wavelengths (m-1): pure
    water, phytoplankton, CDOM/detritus (exponential slope 0.018 nm-1) and
    particles (power law with slope bbp_s)."""
    adg = adg_443 * np.exp(-0.018 * (WV - 443))
    a_total = AW + aphi_spectrum + adg

    bbw = bbw_spectrum(sal, temp)
    bbp = bbp_443 * (443.0 / WV) ** bbp_s
    bb_total = bbw + bbp

    return a_total, bb_total


def compute_scf(kd_spectral, aphi_spectrum, depth, par_fraction=None):
    """Spectral correction factor SCF(z) of CAFE: absorption weighted by the
    irradiance spectrum at depth z, relative to the mean absorption, divided by
    1.3. aphi_spectrum is (31,) or (n_depth, 31); par_fraction is the surface
    spectrum shape (default ASTM-G173)."""
    pf = PAR_FRACTION if par_fraction is None else par_fraction
    scf = np.empty(len(depth))
    aphi_1d = aphi_spectrum.ndim == 1

    for i, z in enumerate(depth):
        e_z = pf * np.exp(-kd_spectral * z)
        aphi_z = aphi_spectrum if aphi_1d else aphi_spectrum[i]

        if np.any(np.isnan(aphi_z)):
            scf[i] = np.nan
            continue

        total_e = trap_w(e_z)
        mean_aphi = np.mean(aphi_z)
        denom = total_e * mean_aphi
        if denom > 0:
            scf[i] = trap_w(e_z * aphi_z) / denom / 1.3
        else:
            scf[i] = 1.0

    return scf


def aphi_effective(kd_spectral, aphi_spectrum, depth, par_fraction=None):
    """Phytoplankton absorption averaged over wavelength, weighted by the
    irradiance spectrum at each depth (m-1)."""
    pf = PAR_FRACTION if par_fraction is None else par_fraction
    aphi_eff = np.empty(len(depth))
    aphi_1d = aphi_spectrum.ndim == 1

    for i, z in enumerate(depth):
        e_z = pf * np.exp(-kd_spectral * z)
        aphi_z = aphi_spectrum if aphi_1d else aphi_spectrum[i]

        if np.any(np.isnan(aphi_z)):
            aphi_eff[i] = np.nan
            continue

        total_e = trap_w(e_z)
        if total_e > 0:
            aphi_eff[i] = trap_w(e_z * aphi_z) / total_e
        else:
            aphi_eff[i] = np.mean(aphi_z)

    return aphi_eff


def dcm_aphi_enhancement(aphi_spectra, e_k_profile, mld, depth):
    """Deep-chlorophyll correction of CAFE (Silsbe et al., 2016, Eq. 18): below
    the mixing depth, a_phi is multiplied by 1 + 0.15 E_K(surface) / E_K(z)."""
    enhanced = aphi_spectra.copy()
    below_mld = depth > mld

    if not np.any(below_mld):
        return enhanced

    e_k_surface = e_k_profile[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        factor = 1.0 + e_k_surface / e_k_profile * 0.15
    factor[~below_mld] = 1.0
    factor = np.maximum(factor, 1.0)

    enhanced = enhanced * factor[:, np.newaxis]
    return enhanced


def compute_eu(par_surface, aphi_spectrum, a_total, kd_spectral, z_max,
               par_fraction=None):
    """Eu correction of CAFE: photons absorbed by phytoplankton in the whole
    column from energy conservation, divided by the photons absorbed when the
    surface irradiance is attenuated with Kd alone (accounts for upwelling light
    and longer path lengths; Silsbe et al., 2016)."""
    pf = PAR_FRACTION if par_fraction is None else par_fraction
    absorbed = par_surface * trap_w(pf * aphi_spectrum / a_total)

    n_z = 201
    z_grid = np.linspace(0, z_max, n_z)
    ap_z = np.empty(n_z)
    for j, z in enumerate(z_grid):
        e_spec = par_surface * pf * np.exp(-kd_spectral * z)
        ap_z[j] = trap_w(e_spec * aphi_spectrum)
    modeled_ap = np.trapezoid(ap_z, z_grid)

    if modeled_ap > 0:
        return absorbed / modeled_ap
    return 1.0


# Limits of E_K and of the light below the mixing depth, as in CAFE, per hour
E_K_MIN = 10 * 0.0036     # mol m-2 h-1 (10 umol m-2 s-1)
E_K_MAX = 150 * 0.0036    # mol m-2 h-1 (150 umol m-2 s-1)
LIGHT_MIN = 0.1 / 24      # mol m-2 h-1 (0.1 mol m-2 d-1)


def compute_e_k_surface(par_mean, kd_par, mld, z_eu):
    """E_K of the surface layer and whether the water column is stratified
    (mixing depth shallower than the euphotic depth); Silsbe et al. (2016),
    Eqs. 13 and 14."""
    e_k = 19 * np.exp(0.038 * par_mean ** 0.45 / kd_par)          # Eq. 13, umol m-2 s-1
    stratified = mld < z_eu
    if stratified:
        i_ml = par_mean * np.exp(-0.5 * kd_par * mld)             # median mixed-layer light
        e_k = e_k * (1 + np.exp(-0.15 * par_mean)) / (1 + np.exp(-3 * i_ml))   # Eq. 14
    return e_k * 0.0036, stratified


def compute_e_k_profile(depth, e_k_surface, mld, par_mean, kd_par):
    """E_K at each depth: the surface value in the mixed layer, decreasing
    linearly with the daylight-mean light below it down to E_K_MIN (Silsbe et
    al., 2016, Eq. 17)."""
    e_k = np.full_like(depth, e_k_surface, dtype=float)
    light = par_mean * np.exp(-kd_par * depth)
    light_mld = par_mean * np.exp(-kd_par * mld)
    below = depth > mld
    if below.any() and light_mld > LIGHT_MIN:
        e_k[below] = np.maximum(
            E_K_MIN + (e_k_surface - E_K_MIN) * (light[below] - LIGHT_MIN) / (light_mld - LIGHT_MIN),
            E_K_MIN)
    return e_k


def compute_phi_max(e_k, phi_max_range):
    """phi_max decreasing linearly with E_K, from the low-light value at
    E_K_MIN to the high-light value at E_K_MAX; phi_max_range = (high-light, low-light)."""
    phi_low, phi_high = phi_max_range
    slope = (phi_high - phi_low) / (E_K_MIN - E_K_MAX)
    return np.clip(phi_high + slope * (e_k - E_K_MIN), phi_low, phi_high)


def representative_aphi(aphi_spectra, depth, z_eu):
    """Median phytoplankton absorption spectrum of the upper water column
    (above max(10 m, z_eu/2)), used to build the spectral IOPs and Kd."""
    valid = ~np.isnan(aphi_spectra[:, 0])
    upper = valid & (depth < max(10, z_eu / 2))
    return np.nanmedian(aphi_spectra[upper if upper.any() else valid], axis=0)


def modelled_kd_par(aphi_spectra, depth, z_eu, adg_443, bbp_443, bbp_s,
                    sal, temp_water, solzen):
    """CAFE's Kd(PAR) from the IOPs alone: Lee et al. (2005) Kd(490), converted
    with Morel et al. (2007). Returns (Kd(PAR), Kd(490)). Used to build the
    light field of the reflectance-based estimate."""
    a_total, bb_total = spectral_iops(representative_aphi(aphi_spectra, depth, z_eu),
                                      adg_443, bbp_443, bbp_s, sal, temp_water)
    kd_490 = float(kd_lee2005(a_total, bb_total, solzen)[9])
    return kd_par_morel2007(kd_490), kd_490


def cafe_npp(depth, par, aphi_spectra, day_length, par_mean, mld, z_eu, adg_443, bbp_443,
                bbp_s, sal, temp_water, solzen, phi_max_range,
                quantum_yield='cafe', apply_dcm_enhancement=False,
                par_fraction=None, kd_par_measured=None):
    """NPP profile (mg C m-3 s-1) for one hour.

    par           PAR profile (umol photons m-2 s-1)
    aphi_spectra  phytoplankton absorption, shape (n_depth, 31)
    par_mean      mean surface PAR during daylight of that day (mol photons m-2 h-1)
    mld, z_eu     CAFE mixing depth and euphotic depth (m)
    kd_par_measured  measured Kd(PAR) for E_K; if None, Kd(PAR) follows from the
                  modelled Kd(490) as in CAFE
    quantum_yield 'cafe' (tanh light response) or 'lee' (with photoinhibition)
    """
    depth = np.asarray(depth, dtype=float)
    par = np.asarray(par, dtype=float)
    par_surface = np.nanmax(par[depth < 2])

    aphi_repr = representative_aphi(aphi_spectra, depth, z_eu)
    a_total, bb_total = spectral_iops(aphi_repr, adg_443, bbp_443, bbp_s, sal, temp_water)
    kd_spec = kd_lee2005(a_total, bb_total, solzen)

    # E_K from the daylight-mean light and the mixing depth
    kd_par = kd_par_measured if kd_par_measured is not None else kd_par_morel2007(float(kd_spec[9]))
    e_k_surface, stratified = compute_e_k_surface(par_mean, kd_par, mld, z_eu)
    e_k = compute_e_k_profile(depth, e_k_surface, mld, par_mean, kd_par)

    if apply_dcm_enhancement and stratified:
        aphi_spectra = dcm_aphi_enhancement(aphi_spectra, e_k, mld, depth)
        a_enh, _ = spectral_iops(representative_aphi(aphi_spectra, depth, z_eu),
                                 adg_443, bbp_443, bbp_s, sal, temp_water)
        kd_spec = kd_lee2005(a_enh, bb_total, solzen)

    phi_max = compute_phi_max(e_k, phi_max_range)
    kpur = e_k / np.maximum(compute_scf(kd_spec, aphi_spectra, depth, par_fraction), 0.1)
    a_eff = aphi_effective(kd_spec, aphi_spectra, depth, par_fraction)
    eu = compute_eu(par_surface, aphi_repr, a_total, kd_spec,
                    z_max=max(z_eu * 1.5, depth.max()), par_fraction=par_fraction)

    ap = par * 1e-6 * eu * a_eff     # absorbed photons, mol m-3 s-1
    with np.errstate(divide='ignore', invalid='ignore'):
        if quantum_yield == 'cafe':
            # As in the CAFE code, E is expressed on a time axis scaled to the
            # day length, which divides it by day_length / 24.
            E = par * eu * 0.0036 * day_length / 24.0
            pp = 12000.0 * phi_max * ap * np.tanh(kpur / E)
        else:
            E = np.maximum(par * eu * 0.0036, 1e-6)
            pp = 12000.0 * phi_max * 0.4 * np.exp(-0.24 * E) / (0.4 + E) * ap
    return np.where(np.isnan(par) | np.isnan(a_eff), np.nan, pp)


# References
#
# ASTM International: Tables for Reference Solar Spectral Irradiances: Direct Normal and
#   Hemispherical on 37° Tilted Surface, ASTM G173-03 (reapproved 2020),
#   https://doi.org/10.1520/g0173-03r20.
#
# Lee, Z. P., Carder, K. L., Marra, J., Steward, R. G., and Perry, M. J.: Estimating
#   primary production at depth from remote sensing, Appl. Opt., 35, 463-474,
#   https://doi.org/10.1364/AO.35.000463, 1996.
#
# Lee, Z.-P., Du, K.-P., and Arnone, R.: A model for the diffuse attenuation coefficient
#   of downwelling irradiance, J. Geophys. Res., 110, C02016,
#   https://doi.org/10.1029/2004JC002275, 2005.
#
# Morel, A., Huot, Y., Gentili, B., Werdell, P. J., Hooker, S. B., and Franz, B. A.:
#   Examining the consistency of products derived from various ocean color sensors in
#   open ocean (Case-1) waters in the perspective of a multi-sensor approach, Remote
#   Sens. Environ., 111, 69-88, https://doi.org/10.1016/j.rse.2007.03.012, 2007.
#
# Pope, R. M., and Fry, E. S.: Absorption spectrum (380-700 nm) of pure water. II.
#   Integrating cavity measurements, Appl. Opt., 36, 8710-8723,
#   https://doi.org/10.1364/AO.36.008710, 1997.
#
# Proutiere, A., Megnassan, E., and Hucteau, H.: Refractive index and density variations
#   in pure liquids: a new theoretical relation, J. Phys. Chem., 96, 3485-3489,
#   https://doi.org/10.1021/j100187a058, 1992.
#
# Quan, X., and Fry, E. S.: Empirical equation for the index of refraction of seawater,
#   Appl. Opt., 34, 3477-3480, https://doi.org/10.1364/AO.34.003477, 1995.
#
# Silsbe, G. M., Behrenfeld, M. J., Halsey, K. H., Milligan, A. J., and Westberry, T.
#   K.: The CAFE model: A net production model for global ocean phytoplankton, Glob.
#   Biogeochem. Cycles, 30, 1756-1777, https://doi.org/10.1002/2016GB005521, 2016.
#
# UNESCO: Background papers and supporting data on the International Equation of State
#   of Seawater 1980, UNESCO Technical Papers in Marine Science, 38, 1981.
#
# Zhang, X., Hu, L., and He, M.-X.: Scattering by pure seawater: Effect of salinity,
#   Opt. Express, 17, 5698-5710, https://doi.org/10.1364/OE.17.005698, 2009.
