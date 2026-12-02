"""
The platform and the local settings: position of LeXPLORE, astronomical day
length and solar zenith angle at that position, and the data folders from
config/paths.yaml.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LAKE_LATITUDE = 46.500228   # LeXPLORE platform (lexplore.info)
LAKE_LONGITUDE = 6.660835


def day_length(date, latitude=LAKE_LATITUDE):
    """Approximate astronomical day length (hours) for a given latitude."""
    doy = pd.Timestamp(date).timetuple().tm_yday
    decl = 23.45 * np.sin(np.radians(360 / 365 * (doy - 81)))
    ha = np.arccos(-np.tan(np.radians(latitude)) * np.tan(np.radians(decl)))
    return 2 * np.degrees(ha) / 15


def solar_zenith(times, latitude=LAKE_LATITUDE, longitude=LAKE_LONGITUDE):
    """Solar zenith angle (degrees) for UTC times, from the declination and hour
    angle (equation of time neglected). Values above 90 at night."""
    t = pd.DatetimeIndex(np.atleast_1d(times))
    doy = t.dayofyear.to_numpy().astype(float)
    decl = np.radians(23.45 * np.sin(np.radians(360.0 / 365.0 * (doy - 81))))
    hours = t.hour + t.minute / 60.0 + t.second / 3600.0   # UTC
    lst = hours + longitude / 15.0                         # local solar time (h)
    H = np.radians(15.0 * (lst - 12.0))                    # hour angle
    latr = np.radians(latitude)
    cosz = (np.sin(latr) * np.sin(decl)
            + np.cos(latr) * np.cos(decl) * np.cos(H))
    return np.degrees(np.arccos(np.clip(cosz, -1.0, 1.0)))


def load_config():
    """Data paths from config/paths.yaml (see paths.yaml.example)."""
    with open(Path(__file__).parent.parent / "config" / "paths.yaml") as f:
        return yaml.safe_load(f)
