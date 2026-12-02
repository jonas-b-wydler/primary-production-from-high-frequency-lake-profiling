"""
Density, heat capacity and kinematic viscosity of lake water as functions of
temperature (degC), at a salinity of 0.2 g kg-1 (Section 2.4).
"""
import numpy as np
import pylake
import seawater
from iapws._iapws import _Viscosity

SALINITY = 0.2     # g kg-1


def density(temperature):
    """Density (kg m-3), Chen and Millero (1986), from pylake."""
    return pylake.water_density(np.asarray(temperature, dtype=float), SALINITY)


def heat_capacity(temperature):
    """Specific heat capacity (J kg-1 K-1), Fofonoff and Millard (1983), from
    the seawater package."""
    return seawater.cp(SALINITY, np.asarray(temperature, dtype=float), 0)


def kinematic_viscosity(temperature):
    """Kinematic viscosity (m2 s-1): viscosity of pure water (IAPWS, 2008), from
    the iapws package, divided by the density."""
    T = np.asarray(temperature, dtype=float)
    rho = density(T)
    return np.vectorize(_Viscosity)(rho, T + 273.15) / rho


# References
#
# Chen, C.-T. A., and Millero, F. J.: Precise thermodynamic properties for natural
#   waters covering only the limnological range, Limnol. Oceanogr., 31, 657-662,
#   https://doi.org/10.4319/lo.1986.31.3.0657, 1986.
#
# Fofonoff, P., and Millard, R. C. Jr.: Algorithms for computation of fundamental
#   properties of seawater, UNESCO Technical Papers in Marine Science, 44, 53 pp.,
#   https://unesdoc.unesco.org/ark:/48223/pf0000059832_eng, 1983.
#
# IAPWS: Release on the IAPWS Formulation 2008 for the Viscosity of Ordinary Water
#   Substance, http://www.iapws.org/relguide/viscosity.html, 2008.
