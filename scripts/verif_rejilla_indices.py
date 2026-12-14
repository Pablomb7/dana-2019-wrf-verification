# -*- coding: utf-8 -*-
"""
Created on Mon May 18 11:17:40 2026

@author: Pablo
"""


"""
Verificación Espacial Continua "Grid-to-Grid" (WRF vs Rejilla AEMET)
Calcula BIAS, MAE y RMSE para todo el dominio espacial.
"""

import os
import glob
import re
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, to_np
from scipy.interpolate import griddata
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==========================================
# 1. CONFIGURACIÓN Y RUTAS
# ==========================================
# Cambiar la ruta a EXP_002 para evaluar el otro experimento
ruta_exp = str(cfg.EXP_002)
nombre_exp = "EXP_002"
ruta_aemet = str(cfg.ROCIO_FILE)
dominio = "d02"

lon_min, lon_max = -3.0, 2.0
lat_min, lat_max = 36.0, 39.5

dias = [
    ("2019-09-11 00:00:00", "2019-09-12 00:00:00", "2019-09-11"),
    ("2019-09-12 00:00:00", "2019-09-13 00:00:00", "2019-09-12"),
    ("2019-09-13 00:00:00", "2019-09-14 00:00:00", "2019-09-13")
]

# ==========================================
# 2. CARGA DE LA REJILLA DE AEMET
# ==========================================
print("Cargando y recortando la rejilla de AEMET...")
ds_aemet = xr.open_dataset(ruta_aemet).set_coords(['lat', 'lon']).squeeze('height', drop=True)
mascara = (ds_aemet.lon >= lon_min) & (ds_aemet.lon <= lon_max) & (ds_aemet.lat >= lat_min) & (ds_aemet.lat <= lat_max)
ds_recortado = ds_aemet.where(mascara, drop=True)

glon_aemet = ds_recortado.lon.values
glat_aemet = ds_recortado.lat.values

# ==========================================
# 3. EXTRACCIÓN DE COORDENADAS WRF
# ==========================================
def obtener_archivos(ruta, dom):
    archivos = glob.glob(os.path.join(ruta, f"wrfout_{dom}*"))
    archivos.sort()
    tiempos = []
    for f in archivos:
        match = re.search(r'(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})', f)
        if match:
            tiempos.append(f"{match.group(1)} {match.group(2)}:{match.group(3)}:{match.group(4)}")
    return archivos, tiempos

def obtener_precip_acum(archivo_path):
    nc = Dataset(archivo_path, 'r')
    precip = getvar(nc, "RAINC") + getvar(nc, "RAINNC")
    nc.close()
    return to_np(precip)

print("Obteniendo coordenadas del modelo WRF...")
archivos_wrf, tiempos_wrf = obtener_archivos(ruta_exp, dominio)
nc0 = Dataset(archivos_wrf[0], 'r')
lats_wrf, lons_wrf = to_np(latlon_coords(getvar(nc0, "slp"))[0]), to_np(latlon_coords(getvar(nc0, "slp"))[1])
nc0.close()

puntos_wrf = np.c_[lons_wrf.ravel(), lats_wrf.ravel()]

# ==========================================
# 4. CÁLCULO ESTADÍSTICO CONTINUO (BIAS, MAE, RMSE)
# ==========================================
resultados = []

for start, end, fecha_str in dias:
    print(f"\nProcesando el día {fecha_str}...")
    
    idx_start, idx_end = tiempos_wrf.index(start), tiempos_wrf.index(end)
    precip_wrf = obtener_precip_acum(archivos_wrf[idx_end]) - obtener_precip_acum(archivos_wrf[idx_start])
    
    print("  -> Interpolando WRF a la resolución de AEMET...")
    wrf_regridded = griddata(puntos_wrf, precip_wrf.ravel(), (glon_aemet, glat_aemet), method='linear', fill_value=0)
    
    precip_aemet = ds_recortado['precipitation'].sel(time=fecha_str).squeeze().compute().values
    
    # IMPORTANTE: Filtramos el mar (NaN) para evaluar solo tierra firme
    mascara_valida = ~np.isnan(precip_aemet)
    obs = precip_aemet[mascara_valida]
    mod = wrf_regridded[mascara_valida]
    
    # Fórmulas estadísticas aplicadas a los miles de píxeles de golpe
    bias = np.mean(mod - obs)
    mae = np.mean(np.abs(mod - obs))
    rmse = np.sqrt(np.mean((mod - obs)**2))
    
    resultados.append({
        "Día": fecha_str[-2:],
        "Píxeles Evaluados": len(obs), # Extra para saber cuánta área estamos cubriendo
        "BIAS (mm)": round(bias, 2),
        "MAE (mm)": round(mae, 2),
        "RMSE (mm)": round(rmse, 2)
    })

df_res = pd.DataFrame(resultados)

# ==========================================
# 5. GENERACIÓN DE LA TABLA Y GRÁFICA VISUAL
# ==========================================
print("\nGenerando panel visual continuo...")
fig = plt.figure(figsize=(10, 8))
fig.patch.set_facecolor('white')

ax_table = plt.subplot2grid((3, 1), (0, 0))
ax_bar = plt.subplot2grid((3, 1), (1, 0), rowspan=2)

# --- DIBUJAR LA TABLA ---
ax_table.axis('off')
ax_table.set_title(f"Tabla de Verificación Espacial (Rejilla): {nombre_exp} vs AEMET", fontweight='bold', fontsize=14)

# Mostramos solo las columnas clave para no saturar la tabla visual
df_tabla = df_res[["Día", "BIAS (mm)", "MAE (mm)", "RMSE (mm)"]]
tabla = ax_table.table(cellText=df_tabla.values, colLabels=df_tabla.columns, cellLoc='center', loc='center')
tabla.auto_set_font_size(False)
tabla.set_fontsize(12)
tabla.scale(1, 1.8)

for (row, col), cell in tabla.get_celld().items():
    if row == 0:
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4c72b0')

# --- DIBUJAR LAS BARRAS ---
x = np.arange(len(df_res["Día"]))
width = 0.25

rects1 = ax_bar.bar(x - width, df_res["BIAS (mm)"], width, label='BIAS (Error Medio)', color='#55a868')
rects2 = ax_bar.bar(x, df_res["MAE (mm)"], width, label='MAE (Error Absoluto)', color='#c44e52')
rects3 = ax_bar.bar(x + width, df_res["RMSE (mm)"], width, label='RMSE', color='#8172b2')

ax_bar.set_ylabel('Milímetros (mm)', fontweight='bold')
ax_bar.set_title(f'Evolución de Errores del Modelo por Día (Análisis Global Grid-to-Grid)', fontweight='bold', fontsize=12)
ax_bar.set_xticks(x)
ax_bar.set_xticklabels([f"Día {d}" for d in df_res["Día"]])
ax_bar.legend()

ax_bar.axhline(0, color='black', linewidth=1)
ax_bar.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
nombre_archivo = f"Verificacion_Rejilla_Continua_{nombre_exp}.png"
plt.savefig(nombre_archivo, dpi=200, bbox_inches='tight')
plt.close()

print(f"\n¡Terminado! Revisa la imagen '{nombre_archivo}'.")