"""
Gas-transfer velocities k600 (cm/h) for the oxygen budget (Section 2.7):
Cole & Caraco (1998), Vachon & Prairie (2013, lake area and fetch), the
surface-renewal model of Soloviev et al. (2007) driven by the measured friction
velocity and buoyancy flux, and its wave-enhanced version (Perolo et al., 2021).
"""

import numpy as np

from .water_properties import density, kinematic_viscosity

RHO_AIR = 1.225        # kg m-3
NU_AIR = 1.5e-5        # kinematic viscosity of air, m2 s-1
VON_KARMAN = 0.41
KAPPA_SD21 = 0.40      # von Karman constant as used by Soloviev et al. (2007)


def k600_soloviev(water_temp, buoyancy_flux, ustar, eta=0.29):
    """k600 (cm/h) of the surface-renewal model of Soloviev et al. (2007),
    Eq. (16) of the paper: turbulence from the friction velocity ustar (m/s)
    and, during cooling, from the surface buoyancy flux (W/kg, positive for
    cooling)."""
    nu = kinematic_viscosity(np.asarray(water_temp))
    u_star = np.asarray(ustar)
    eps_shear = u_star ** 3 / (VON_KARMAN * 114 * nu / np.maximum(u_star, 1e-10))
    eps = np.maximum(eps_shear + np.maximum(np.asarray(buoyancy_flux), 0.0), 1e-12)
    return eta * (eps * nu) ** 0.25 * 600 ** (-0.5) * 100 * 3600


def k600_soloviev_waves(wind_speed, water_temp, buoyancy_flux, ustar, fetch_km,
                        c_T=0.6, alpha_w=100.0):
    """k600 (cm/h) of the wave-enhanced model: as k600_soloviev, with added
    turbulence from breaking waves (Soloviev et al., 2007; Perolo et al., 2021).
    The wave height follows from the wind speed and the upwind fetch (km). The
    constants c_T and alpha_w are those of Soloviev et al. (2007). The bubble
    term of the full model is left out."""
    U10 = np.asarray(wind_speed, dtype=float)
    T = np.asarray(water_temp, dtype=float)
    jb = np.asarray(buoyancy_flux, dtype=float)
    us = np.asarray(ustar, dtype=float)
    fetch_km = np.asarray(fetch_km, dtype=float)

    nu = kinematic_viscosity(T)
    rho = density(T)
    us = np.maximum(us, 1e-6)
    ustar_a = us * np.sqrt(rho / RHO_AIR)          # air-side friction velocity

    # Significant wave height (Perolo et al., 2021, Eq. 3)
    Hs = 1.6e-3 * U10 * np.sqrt(np.clip(fetch_km, 0, None) * 1000.0 / 9.81)
    Hs = np.maximum(Hs, 1e-6)

    # Peak speed of the waves, as used by Perolo et al. (2021), and wave age
    Cp = (9.81 * Hs)**(2/3) / ustar_a**(1/3)
    A_w = Cp / ustar_a

    # Keulegan number and its critical value (Soloviev et al., 2007, Eqs. 1.15, 1.16)
    Ke = us**3 / (9.81 * nu)
    Ke_cr = (NU_AIR / nu) * (RHO_AIR / rho)**1.5 * 1e3 / A_w
    r = Ke / Ke_cr
    phi = 1.0 / (1.0 + r)

    # Dissipation from shear, convection and waves (Perolo et al., 2021, Eqs. 11, 12)
    eps_u = us**4 / (KAPPA_SD21 * 114.0 * nu) * phi**2
    eps_c = np.maximum(jb, 0.0)                    # cooling only
    eps_w = (alpha_w * np.sqrt(3.0 / (16.6 * 0.2))
             * r**1.5 / (1.0 + r)**1.5
             * us * 9.81 / (0.062 * KAPPA_SD21 * c_T * (2 * np.pi * A_w)**1.5)
             * (RHO_AIR / rho))
    eps_w = np.where(np.isfinite(eps_w), eps_w, 0.0)

    eps = np.maximum(eps_u + eps_c + eps_w, 1e-12)
    k600 = 0.29 * (nu * eps)**0.25 * 600**(-0.5)       # m/s

    return k600 * 100 * 3600


def k600_vachon_prairie(wind_speed, lake_area_km2=580.03):
    """Vachon & Prairie (2013), lake-area model: 2.51 + 1.48 U10 + 0.39 U10 log10(A)."""
    U10 = np.asarray(wind_speed, dtype=float)
    return 2.51 + 1.48 * U10 + 0.39 * U10 * np.log10(lake_area_km2)


def k600_vachon_prairie_fetch(wind_speed, fetch_km, fetch_floor_km=0.2):
    """Vachon & Prairie (2013), fetch model: 2.13 + 2.18 U10 + 0.82 U10 log10(F),
    with the upwind fetch F (km) from the wind direction."""
    U10 = np.asarray(wind_speed, dtype=float)
    fetch = np.clip(np.asarray(fetch_km, dtype=float), fetch_floor_km, None)
    return np.clip(2.13 + 2.18 * U10 + 0.82 * U10 * np.log10(fetch), 0.0, None)


def k600_cole_caraco(wind_speed):
    """Cole & Caraco (1998): 2.07 + 0.215 U10^1.7."""
    return 2.07 + 0.215 * np.asarray(wind_speed) ** 1.7


# References
#
# Cole, J. J., and Caraco, N. F.: Atmospheric exchange of carbon dioxide in a low-wind
#   oligotrophic lake measured by the addition of SF₆, Limnol. Oceanogr., 43, 647-656,
#   https://doi.org/10.4319/lo.1998.43.4.0647, 1998.
#
# Perolo, P., Fernández Castro, B., Escoffier, N., Lambert, T., Bouffard, D., and Perga,
#   M.-E.: Accounting for surface waves improves gas flux estimation at high wind speed
#   in a large lake, Earth Syst. Dynam., 12, 1169-1189,
#   https://doi.org/10.5194/esd-12-1169-2021, 2021.
#
# Soloviev, A., Donelan, M., Graber, H., Haus, B., and Schlüssel, P.: An approach to
#   estimation of near-surface turbulence and CO₂ transfer velocity from remote sensing
#   data, J. Mar. Syst., 66, 182-194, https://doi.org/10.1016/j.jmarsys.2006.03.023,
#   2007.
#
# Vachon, D., and Prairie, Y. T.: The ecosystem size and shape dependence of gas
#   transfer velocity versus wind speed relationships in lakes, Can. J. Fish. Aquat.
#   Sci., 70, 1757-1764, https://doi.org/10.1139/cjfas-2013-0241, 2013.
