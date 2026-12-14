# -*- coding: utf-8 -*-
"""
Created on Fri May 22 11:25:19 2026

@author: Pablo
"""

"""
Gráfico de Dispersión (Scatter Plot) Celda por Celda
Compara WRF (Predicción) vs AEMET (Observación) para cada día y el total.
"""

import os
import glob
import re
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, to_np
from scipy.interpolate import griddata
from scipy.stats import linregress
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==========================================
# 1. CONFIGURACIÓN Y RUTAS
# ==========================================
ruta_exp = str(cfg.EXP_002)
nombre_exp = "EXP_002"
ruta_aemet = str(cfg.ROCIO_FILE)
dominio = "d02"

lon_min, lon_max = -3.0, 2.0
lat_min, lat_max = 36.0, 39.5

dias = [
    ("2019-09-11 00:00:00", "2019-09-12 00:00:00", "11 Sep"),
    ("2019-09-12 00:00:00", "2019-09-13 00:00:00", "12 Sep"),
    ("2019-09-13 00:00:00", "2019-09-14 00:00:00", "13 Sep")
]

# ==========================================
# 2. PREPARACIÓN DE DATOS (AEMET y WRF)
# ==========================================
print("Cargando y recortando la rejilla de AEMET...")
ds_aemet = xr.open_dataset(ruta_aemet).set_coords(['lat', 'lon']).squeeze('height', drop=True)
mascara = (ds_aemet.lon >= lon_min) & (ds_aemet.lon <= lon_max) & (ds_aemet.lat >= lat_min) & (ds_aemet.lat <= lat_max)
ds_recortado = ds_aemet.where(mascara, drop=True)

glon_aemet = ds_recortado.lon.values
glat_aemet = ds_recortado.lat.values

def obtener_archivos(ruta, dom):
    archivos = glob.glob(os.path.join(ruta, f"wrfout_{dom}*"))
    archivos.sort()
    tiempos = []
    for f in archivos:
        match = re.search(r'(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})', f)
        if match: tiempos.append(f"{match.group(1)} {match.group(2)}:{match.group(3)}:{match.group(4)}")
    return archivos, tiempos

def obtener_precip_acum(archivo_path):
    nc = Dataset(archivo_path, 'r')
    precip = getvar(nc, "RAINC") + getvar(nc, "RAINNC")
    nc.close()
    return to_np(precip)

archivos_wrf, tiempos_wrf = obtener_archivos(ruta_exp, dominio)
nc0 = Dataset(archivos_wrf[0], 'r')
lats_wrf, lons_wrf = to_np(latlon_coords(getvar(nc0, "slp"))[0]), to_np(latlon_coords(getvar(nc0, "slp"))[1])
nc0.close()
puntos_wrf = np.c_[lons_wrf.ravel(), lats_wrf.ravel()]

# ==========================================
# 3. EXTRACCIÓN Y CÁLCULO DE VECTORES
# ==========================================
datos_scatter = {}
obs_total = np.zeros_like(glon_aemet)
mod_total = np.zeros_like(glon_aemet)

for start, end, label in dias:
    print(f"Procesando {label}...")
    idx_s, idx_e = tiempos_wrf.index(start), tiempos_wrf.index(end)
    
    # WRF Interpolado
    precip_wrf = obtener_precip_acum(archivos_wrf[idx_e]) - obtener_precip_acum(archivos_wrf[idx_s])
    mod_regridded = griddata(puntos_wrf, precip_wrf.ravel(), (glon_aemet, glat_aemet), method='linear', fill_value=0)
    
    # AEMET Real
    fecha_str = start.split(" ")[0]
    obs = ds_recortado['precipitation'].sel(time=fecha_str).squeeze().compute().values
    
    # Acumular para el total
    obs_total += np.nan_to_num(obs)
    mod_total += np.nan_to_num(mod_regridded)
    
    # Guardar datos diarios limpios (Ignorar mar y lluvias < 0.1 mm para no saturar el gráfico)
    mascara_valida = (~np.isnan(obs)) & ((obs > 0.1) | (mod_regridded > 0.1))
    datos_scatter[label] = {
        'obs': obs[mascara_valida],
        'mod': mod_regridded[mascara_valida]
    }

# Datos para el Acumulado Total
mascara_total = (~np.isnan(obs)) & ((obs_total > 0.1) | (mod_total > 0.1))
datos_scatter["Total Episodio"] = {
    'obs': obs_total[mascara_total],
    'mod': mod_total[mascara_total]
}

# ==========================================
# 4. GENERACIÓN DE LOS SCATTER PLOTS (2x2)
# ==========================================
print("\nGenerando panel de gráficos de dispersión...")
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.patch.set_facecolor('white')
axes = axes.flatten()

paneles = ["11 Sep", "12 Sep", "13 Sep", "Total Episodio"]

for i, panel in enumerate(paneles):
    ax = axes[i]
    x = datos_scatter[panel]['obs']
    y = datos_scatter[panel]['mod']
    
    # Dibujar puntos
    ax.scatter(x, y, alpha=0.4, edgecolors='black', linewidth=0.5, color='#4c72b0', s=30)
    
    # Límites dinámicos para que el gráfico sea cuadrado
    max_val = max(np.max(x), np.max(y))
    limite = max_val + (max_val * 0.05)
    
    # Línea de Perfección (y = x)
    ax.plot([0, limite], [0, limite], 'r--', linewidth=2, label='Predicción Perfecta (y=x)')
    
    # Línea de Tendencia (Regresión Lineal)
    if len(x) > 1:
        slope, intercept, r_value, _, _ = linregress(x, y)
        x_fit = np.array([0, limite])
        y_fit = slope * x_fit + intercept
        ax.plot(x_fit, y_fit, color='#c44e52', linewidth=2.5, 
                label=f'Tendencia Real (r={r_value:.2f})')

    # Estética
    ax.set_title(f"Dispersión Celda por Celda: {panel}", fontweight='bold', fontsize=12)
    ax.set_xlabel("Observaciones AEMET (mm)", fontweight='bold')
    ax.set_ylabel(f"Predicciones {nombre_exp} (mm)", fontweight='bold')
    
    ax.set_xlim(0, limite)
    ax.set_ylim(0, limite)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper left')

plt.tight_layout(pad=3.0)
fig.suptitle(f'Verificación Espacial Punto a Punto - {nombre_exp}', fontsize=16, fontweight='bold', y=1.02)
nombre_archivo = f'Scatter_Plot_{nombre_exp}.png'
plt.savefig(nombre_archivo, dpi=200, bbox_inches='tight')
plt.close()

print(f"¡Terminado! Imagen guardada '{nombre_archivo}'.")