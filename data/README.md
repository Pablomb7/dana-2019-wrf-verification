# Data (not included)

The data are too large to version and belong to their providers. To re-run the scripts:

| Data | Source | Path in `config.yaml` |
|---|---|---|
| WRF output, two experiments (`wrfout_d01_*`, `wrfout_d02_*`) | Produced by running WRF v4 with the set-up in the README | `exp_001`, `exp_002` |
| ERA5 initial and boundary conditions | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/) | (used to run WRF) |
| High-resolution sea-surface temperature (5 km) | Used for EXP_002 | (used to run WRF) |
| AEMET ROCIO daily precipitation grid, 2019 | [AEMET](https://www.aemet.es/) | `rocio_file` |
| AEMET station daily precipitation, 11–13 Sep 2019 | [AEMET OpenData](https://opendata.aemet.es/) | `stations_dir` |
