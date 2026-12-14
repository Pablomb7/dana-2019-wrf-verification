# Forecasting extreme rainfall: the September 2019 DANA in south-east Spain

[![CI](https://github.com/Pablomb7/dana-2019-wrf-verification/actions/workflows/ci.yml/badge.svg)](https://github.com/Pablomb7/dana-2019-wrf-verification/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Final-year project, BSc in Physics, University of Alicante (2025–2026). Author: Pablo Micó Blesa.

📄 **[Read the full thesis (PDF, 63 pages, in Spanish)](reports/TFG_Pablo_Mico_Blesa.pdf)**

![Accumulated precipitation and wind, both experiments](reports/animations/Fig1_precip_viento_comparativa.gif)

## The question

Between 11 and 13 September 2019 a cut-off low (DANA) hit the Vega Baja del Segura (Alicante)
and the Campo de Cartagena (Murcia). Between the evening of the 12th and the morning of the
13th, towns such as Orihuela, Redován and Jacarilla received more than 200 mm in a few hours,
with flash floods and major damage. Flood warnings depend on how well a weather model
places and sizes this kind of rainfall.

The Mediterranean Sea feeds these storms with moisture, so the project tested one concrete
change to a forecasting set-up: **does a high-resolution (5 km) sea-surface temperature field
improve the rainfall forecast compared with the standard field?**

## What I did

1. **Simulation.** Ran the WRF mesoscale model with two nested domains (9 km and 3 km),
   forced by ERA5, in two experiments that differ only in the sea-surface temperature:
   - `EXP_001` — standard SST (**baseline**)
   - `EXP_002` — high-resolution 5 km SST
2. **Verification against observations**, in Python:
   - point verification at AEMET stations (bias, MAE, RMSE);
   - grid-to-grid verification against AEMET's ROCIO precipitation grid, continuous and
     categorical (POD, FAR, CSI, FBI, TSS at 1, 5, 10, 20 and 50 mm);
   - object-based spatial verification with a simplified SAL method;
   - a paired t-test to check that the differences between experiments are not chance.
3. **Diagnosis** of why the forecasts differ: latent heat flux, precipitable water, 850 hPa
   humidity, 500 hPa geopotential and the track of the low.

## Results vs the baseline

![MAE by day](reports/figures/mae_by_day.png)

| Day | MAE baseline (mm) | MAE 5 km SST (mm) | Change | p-value |
|---|---|---|---|---|
| 11 Sep | 16.97 | 17.34 | +2.2 % | 0.045 |
| 12 Sep (peak) | 38.34 | 36.50 | −4.8 % | 0.002 |
| 13 Sep | 36.19 | 31.30 | **−13.5 %** | < 0.001 |

- On the peak day the station **bias fell from −11.2 mm to −0.7 mm**: the baseline
  under-forecast the rain, the new set-up got the amount almost right.
- On 13 Sep both experiments over-forecast heavy rain, but the 5 km SST produced fewer false
  heavy-rain events: frequency bias at 50 mm fell from 5.31 to 4.13.
- Correlation with the observed grid for the whole episode rose from 0.33 to 0.37, and the SAL
  diagram placed `EXP_002` closer to the optimum in structure and amplitude, with a smaller
  location error on the peak day.
- The improvement is not universal: on 11 Sep the baseline was slightly better.

**Why it matters:** the change costs only a better input field, yet gives a statistically
significant reduction of rainfall error on the two days that produced the floods. For an
early-warning service, that is more reliable guidance on how much rain will fall and where.

![Difference in accumulated precipitation, EXP_002 − EXP_001](reports/animations/Fig4_diferencia_precip_acum.gif)

## Repository structure

```text
dana-2019-wrf-verification/
├── src/dana_verif/          # reusable, tested code
│   ├── config.py            # data paths from config.yaml or environment variables
│   ├── wrf_io.py            # find WRF files by time, accumulate RAINC + RAINNC, nearest grid point
│   └── metrics.py           # continuous and categorical scores, simplified SAL, paired t-test
├── scripts/                 # the 25 analysis scripts of the thesis
├── tests/                   # pytest suite (also checks no script has a hard-coded path)
├── reports/
│   ├── TFG_Pablo_Mico_Blesa.pdf  # the full thesis (Spanish)
│   ├── figures/             # result figures (+ the script that draws them)
│   └── animations/          # 14 animations of the simulations (see its README)
├── data/README.md           # where to get the data (not versioned)
└── config.example.yaml
```

### Scripts

| Stage | Scripts |
|---|---|
| Point verification | `verif_estaciones.py`, `preci_estaciones.py`, `scatter_plot.py`, `verif_p_value.py` |
| Grid verification | `verif_rejilla.py`, `verif_rejilla_indices.py`, `todos_indices.py`, `verif_graf.py`, `verif_pacum_ambos_metodos.py`, `rejilla_obs.py` |
| Spatial (SAL) | `verif_SAL.py` |
| Rainfall fields | `preci_todas.py`, `preci_4_acum.py`, `dif_preci.py`, `diag_vom.py` (Hovmöller) |
| Physical diagnosis | `SST.py`, `calor_latente.py`, `dif_agua_preci.py`, `dif_temp.py`, `dif_presion_500hPa.py`, `mov_DANA.py` (track of the low) |
| Domain and experiment comparison | `comparacion.py`, `comp_2.py`, `comp_mallas.py`, `comp_mallas_variables.py` |

The scripts were written during the thesis. For this repository their hard-coded local paths
were replaced by `config.yaml`, and the scoring logic they share was extracted into
`src/dana_verif` with tests. The simplified SAL is documented as such: its location term uses
only the distance between centres of mass, and its structure term merges all objects.

## Running it

```bash
git clone https://github.com/Pablomb7/dana-2019-wrf-verification.git
cd dana-2019-wrf-verification
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # package and tests
pytest --cov=dana_verif

pip install -e ".[wrf]"          # extra libraries for the analysis scripts
cp config.example.yaml config.yaml   # then point it at your data (see data/README.md)
python scripts/verif_estaciones.py
```

## Tools

Python (NumPy, SciPy, pandas, xarray, netCDF4, wrf-python, Matplotlib, Basemap), WRF v4,
ERA5, NetCDF, Linux.

## License

Code under MIT. Author: [Pablo Micó Blesa](https://www.linkedin.com/in/pablo-mico-blesa/) ·
[portfolio](https://pablomb7.github.io).
