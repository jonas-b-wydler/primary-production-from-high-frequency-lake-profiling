"""
Daily oxygen budget of the surface box and conversion of NEP to carbon
(Section 2.7).

NEP is the residual of the change in box-mean oxygen, the air-water exchange
and the diffusive flux across the lower boundary. The hourly inputs are
prepared in pipeline_2022.run_o2_budget.
"""

import numpy as np
import pandas as pd

MAX_STORAGE_GAP_DAYS = 2.0    # storage changes across longer gaps are dropped
PQ_NET = 138.0 / 106.0        # photosynthetic quotient (Redfield, 1958), as in Fernandez Castro et al. (2021)


def daily_nep(do_epi, do_sat, k_gas, z_box, f_diff, time, do_surf):
    """Daily NEP (mg O2 L-1 d-1) as the residual of the budget,
    NEP = dO/dt - F_atm - F_diff, from hourly inputs averaged to days.

    do_epi  box-mean oxygen (storage term), do_surf oxygen in the top 2 m and
    do_sat the saturation (gas term), k_gas gas-transfer velocity (m/d), z_box
    box depth (m), f_diff diffusive flux into the box (mg L-1 d-1).
    Hours where any of the gas-term inputs is missing are left out.
    Returns daily series 'NEP', 'dDO_dt', 'gas', 'diff', 'do_epi', 'do_surf',
    'do_sat', 'z_box' and the dates 'time'."""
    valid = (np.isfinite(do_epi) & np.isfinite(do_surf) & np.isfinite(do_sat)
             & np.isfinite(k_gas) & np.isfinite(z_box))
    df = pd.DataFrame({'do_epi': do_epi, 'do_surf': do_surf, 'do_sat': do_sat,
                       'k_gas': k_gas, 'z_box': z_box, 'f_diff': f_diff},
                      index=pd.DatetimeIndex(time))
    df.loc[~valid] = np.nan
    daily = df.resample('1D').mean().dropna(subset=['do_epi'])

    # storage change divided by the actual spacing of the remaining days
    dt_days = daily.index.to_series().diff().dt.total_seconds() / 86400.0
    dDO_dt = daily['do_epi'].diff() / dt_days
    dDO_dt[dt_days > MAX_STORAGE_GAP_DAYS] = np.nan
    gas = (daily['do_sat'] - daily['do_surf']) * daily['k_gas'] / daily['z_box']
    return {'time': daily.index, 'NEP': dDO_dt - gas - daily['f_diff'], 'dDO_dt': dDO_dt,
            'gas': gas, 'diff': daily['f_diff'], 'do_epi': daily['do_epi'],
            'do_surf': daily['do_surf'], 'do_sat': daily['do_sat'], 'z_box': daily['z_box']}


def nep_to_carbon_areal(nep_mgL, z_box, pq=PQ_NET):
    """NEP in mg C m-2 d-1 from mg O2 L-1 d-1 and the box depth (m):
    NEP x 12/32 / PQ x z_box x 1000."""
    return np.asarray(nep_mgL) * (12.0 / 32.0) / pq * np.asarray(z_box) * 1000.0
