# Primary production from high-frequency lake profiling: bio-optical and oxygen-based estimates

Code for the manuscript by J. Wydler, C. Minaudo, B. Fernández Castro, A. Damm and D. Odermatt.

It computes two estimates of primary production at the LéXPLORE platform (Lake Geneva) for 2022:

- net primary production (NPP) with the CAFE bio-optical model, once from depth-resolved
  absorption profiles (AC-S) and once from near-surface reflectance (QAA inversion),
- net ecosystem production (NEP) from a dissolved-oxygen budget of the surface layer,
  with five gas-transfer parameterisations.

## Data

The data are not part of this repository.

- The instrument data are in the public repositories of the LéXPLORE platform. Clone each
  one and run its `scripts/download_remote_data.py`, which fills its `data` folder:

      Thetis profiler         https://github.com/LeXPLORE-Platform/thetis-multi-instrument-profiler
      Idronaut profiler       https://github.com/LeXPLORE-Platform/idronaut-automatic-profiler
      Thermistor chain        https://github.com/LeXPLORE-Platform/thermister-chain
      Meteorological station  https://github.com/LeXPLORE-Platform/Meteostation
      Surface fluxes          https://github.com/LeXPLORE-Platform/fluxes

  The same data can be viewed and downloaded on Datalakes (https://www.datalakes-eawag.ch/).
  `config/paths.yaml` points to the `data` folders of these five repositories.
- The ¹³C incubations at SHL2 shown in Fig. 5 come from the Observatory on Lakes (OLA,
  https://si-ola.inrae.fr) and may not be redistributed. Request them from OLA and save the
  file as `data/validation/pp_slh2_2000_2023.csv`. Without it, Fig. 5 is drawn without the
  incubations.

Included in `data/`: the upwind fetch table for LéXPLORE and the lake hypsography from
the metadata of the LéXPLORE thermistor chain on Datalakes. The fetch table was computed
with `src/compute_fetch_lut.py` from the Lake Geneva shoreline in HydroLAKES v1.0
(Messager et al., 2016; https://www.hydrosheds.org/products/hydrolakes, lake
Hylak_id 1261). To recompute it, save that polygon as
`data/lake_geneva_hydrolakes.geojson`.

## Setup

    conda env create -f environment.yml
    conda activate lexplore-pp-o2
    cp config/paths.yaml.example config/paths.yaml    # then enter your data folders

## Running

All commands are run from the repository root.

    python -m src.thetis_level1_grid 2022-03-21 2023-01-10   # Thetis grid from the Level1 casts
    python -m src.thetis_spectral 2022-03-21 2023-01-10      # radiometer spectra from the Level1 casts
    python -m src.pipeline_2022 --analysis                    # CAFE NPP and O2 budget (Tables 3, 4, A1)
    python -m src.pipeline_2022 --validation                  # CAFE spectral inputs vs measured optics (Fig. G1)
    python -m src.manuscript_figs                             # all figures except Fig. G1

The first pipeline run merges all instruments onto a 1 h x 0.5 m grid and saves it as
`data/L3_merged_2022.nc`. Later runs read this file. Delete it to rebuild the grid.
The season means of Tables 3, 4 and A1 are printed. Figures and the daily series are
written to `results/`.

The first two steps put the individual Thetis casts on a regular grid:
`src/thetis_level1_grid.py` the profiles of all sensors on a depth grid, and
`src/thetis_spectral.py` the radiometer spectra (downwelling irradiance and upwelling
radiance) on a depth and wavelength grid.

## Layout

    src/thetis_level1_grid.py   Thetis depth grid from the Level1 casts
    src/thetis_spectral.py      Thetis radiometer spectra from the Level1 casts
    src/site.py                 platform position, sun geometry, data folders
    src/readers.py              readers for all instruments
    src/l3_gridding.py          merging onto the hourly grid, gap filling
    src/pipeline_2022.py        runs the analysis: light field, CAFE NPP, O2 budget
    src/analysis/               PAR attenuation, phytoplankton absorption, QAA inversion,
                                CAFE model, O2 budget with gas-transfer models and
                                heat-budget Kz, spectral validation
    src/manuscript_figs.py      figures
    src/compute_fetch_lut.py    recomputes the fetch table (not needed for a run)
    config/                     data folders (paths.yaml.example)
    data/                       fetch table, lake hypsography

## Code this builds on

- CAFE was reimplemented in Python following the R code of G. Silsbe (Silsbe et al., 2016),
  https://github.com/gsilsbe/CAFE.
- The QAA inversion and the OC3 chl-a algorithm were ported from SenCast,
  https://gitlab.com/eawag-rs/sencast.
- Layer boundaries are computed with pylake by H. Cruz,
  https://github.com/eawag-surface-waters-research/pylake.
- The oxygen budget and the heat-budget diffusivity build on code by B. Fernández Castro,
  and the processing of the Thetis optical data on code by C. Minaudo
  (Minaudo et al., 2021, https://doi.org/10.1021/acs.est.1c02585).
