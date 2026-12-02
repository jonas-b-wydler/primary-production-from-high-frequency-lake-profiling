"""Fetch-by-direction table for LeXPLORE (data/fetch_lut_lexplore.csv).

For each wind-from direction (0-359 deg) a ray is cast from the platform to the
Lake Geneva shoreline; its length is the upwind fetch in km. The table is
included in data/, so this script is only needed to recompute it.

The shoreline is not included. It is the polygon of Lake Geneva (Hylak_id 1261)
in HydroLAKES v1.0 (Messager et al., 2016,
https://www.hydrosheds.org/products/hydrolakes), saved as
data/lake_geneva_hydrolakes.geojson. The script needs geopandas and shapely,
which the rest of the code does not.

    python -m src.compute_fetch_lut
"""
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from pathlib import Path

# platform position (46°30'0.819" N, 6°39'39.007" E, lexplore.info)
LEXPLORE_LON, LEXPLORE_LAT = 6.660835, 46.500228
UTM31N = 32631  # metric CRS for Lake Geneva
MAX_RAY_M = 60000  # longest possible fetch on the lake (~lake length)

REPO = Path(__file__).resolve().parents[1]
POLY = REPO / "data" / "lake_geneva_hydrolakes.geojson"
OUT = REPO / "data" / "fetch_lut_lexplore.csv"


def main():
    """Compute the fetch for each direction and save the table."""
    gdf = gpd.read_file(POLY).to_crs(UTM31N)
    boundary = gdf.geometry.iloc[0].boundary
    P = gpd.GeoSeries([Point(LEXPLORE_LON, LEXPLORE_LAT)],
                      crs=4326).to_crs(UTM31N).iloc[0]

    def fetch_km(bearing):
        th = np.deg2rad(bearing)
        far = Point(P.x + np.sin(th) * MAX_RAY_M, P.y + np.cos(th) * MAX_RAY_M)
        inter = LineString([P, far]).intersection(boundary)
        if inter.is_empty:
            return np.nan
        pts = [inter] if inter.geom_type == "Point" else list(inter.geoms)
        return min(P.distance(pt) for pt in pts if pt.geom_type == "Point") / 1000.0

    lut = np.array([fetch_km(b) for b in range(360)])
    pd.DataFrame({"direction_deg": np.arange(360), "fetch_km": lut}).to_csv(OUT, index=False)
    print(f"saved {OUT}")
    print(f"  fetch min {np.nanmin(lut):.2f} / max {np.nanmax(lut):.2f} km")
    for b, lab in [(0, "N"), (45, "NE"), (90, "E"), (135, "SE"),
                   (180, "S"), (225, "SW"), (270, "W"), (315, "NW")]:
        print(f"  {lab:2s} ({b:3d}°): {lut[b]:6.2f} km")


if __name__ == "__main__":
    main()
