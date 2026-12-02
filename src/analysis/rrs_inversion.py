"""
QAA inversion and OC3 chl-a for the Thetis radiometer (Section 2.5), ported
from SenCast (https://gitlab.com/eawag-rs/sencast). The radiometer measures
below the surface, so Lu/Ed is used directly as the below-surface reflectance
and the above-to-below-water conversion of SenCast is skipped.
"""

from collections import namedtuple

import numpy as np

# Sentinel-3 OLCI bands and pure-water absorption at these bands (as in SenCast)
QAA_WL = np.array([412.5, 442.5, 490.0, 510.0, 560.0, 620.0, 665.0, 681.25])
QAA_AW = np.array([0.00452, 0.00696, 0.0150, 0.0325, 0.0619, 0.2755, 0.429, 0.448])
# Pure-water backscattering: half the total scattering of pure water (Morel, 1974,
# Table 4), interpolated to the band centres
MOREL_WL = np.arange(350.0, 601.0, 25.0)
MOREL_BW = np.array([103.5, 76.8, 58.1, 44.7, 34.9, 27.6, 22.2, 17.9, 14.9, 12.5, 10.9]) * 1e-4
MOREL_SLOPE = np.log(MOREL_BW[-1] / MOREL_BW[0]) / np.log(MOREL_WL[-1] / MOREL_WL[0])
QAA_BW = 0.5 * np.where(QAA_WL <= 600,
                        np.exp(np.interp(np.log(QAA_WL), np.log(MOREL_WL), np.log(MOREL_BW))),
                        MOREL_BW[-1] * (QAA_WL / 600) ** MOREL_SLOPE)
G0, G1 = 0.08945, 0.1247            # rrs-u relation
IREF, I443, I412 = 4, 1, 0          # 560, 442.5 and 412.5 nm

# OC3 coefficients refitted for lakes in SenCast (fourth order, 560 nm reference)
OC3_COEFFS = np.array([0.4960541484773382, -2.2511498967428705, 1.5193, -0.7702, -0.4291])

QAAResult = namedtuple('QAAResult', 'aph_443 adg_443 bbp_443 bbp_s chla_oc3')


def qaa_v5(rrs):
    """QAA on below-surface reflectance at QAA_WL. Returns a_phi(443),
    a_dg(443), b_bp(443) and the b_bp spectral slope."""
    u = (-G0 + np.sqrt(G0 ** 2 + 4.0 * G1 * rrs)) / (2.0 * G1)

    # absorption and particle backscattering at the reference band
    chi = np.log10((rrs[1] + rrs[2]) / (rrs[IREF] + 5.0 * rrs[6] / rrs[2] * rrs[6]))
    a_ref = QAA_AW[IREF] + 10.0 ** (-1.146 - 1.366 * chi - 0.469 * chi ** 2)
    bbp_ref = u[IREF] * a_ref / (1.0 - u[IREF]) - QAA_BW[IREF]

    ratio = rrs[I443] / rrs[IREF]
    Y = 2.0 * (1.0 - 1.2 * np.exp(-0.9 * ratio))
    bbp = bbp_ref * (QAA_WL[IREF] / QAA_WL) ** Y
    a = (1.0 - u) * (QAA_BW + bbp) / u

    # split the non-water absorption into CDOM/detritus and phytoplankton
    zeta = 0.74 + 0.2 / (0.8 + ratio)
    s = 0.015 + 0.002 / (0.6 + ratio)
    xi = np.exp(s * (442.5 - 412.5))
    adg_443 = ((a[I412] - zeta * a[I443]) - (QAA_AW[I412] - zeta * QAA_AW[I443])) / (xi - zeta)
    aph = a - QAA_AW - adg_443 * np.exp(-s * (QAA_WL - 442.5))
    return float(aph[I443]), float(adg_443), float(bbp[I443]), float(Y)


def oc3_chla(rrs):
    """OC3 chl-a (mg m-3). The band ratio is the same for below- and
    above-water reflectance, so the below-water values can be used."""
    num, den = max(rrs[I443], rrs[2]), rrs[IREF]
    if num <= 0 or den <= 0:
        return float('nan')
    x = np.log10(num / den)
    return float(10.0 ** np.polyval(OC3_COEFFS[::-1], x))


def invert_profile(wl_ocr, ed, lu):
    """QAA and OC3 for one surface spectrum (Ed, Lu at the radiometer
    wavelengths). None if the spectrum does not cover all QAA bands."""
    valid = np.isfinite(ed) & np.isfinite(lu) & (ed > 0)
    rrs = np.interp(QAA_WL, wl_ocr[valid], (lu / ed)[valid], left=np.nan, right=np.nan)
    if not np.all(np.isfinite(rrs)):
        return None
    return QAAResult(*qaa_v5(rrs), oc3_chla(rrs))
