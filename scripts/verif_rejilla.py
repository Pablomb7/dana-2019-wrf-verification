# -*- coding: utf-8 -*-
"""
Created on Thu May 14 16:14:43 2026

@author: Pablo
"""

"""
Verificación Espacial "Grid-to-Grid" (WRF vs Rejilla AEMET)
Calcula métricas categóricas (POD, FAR, CSI) mediante interpolación espacial.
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
ruta_exp1 = str(cfg.EXP_001)
ruta_aemet = str(cfg.ROCIO_FILE)
dominio = "d02"

# Límites geográficos para recortar el mapa (el sureste peninsular)
lon_min, lon_max = -3.0, 2.0
lat_min, lat_max = 36.0, 39.5

# Umbral de precipitación a evaluar (ej. > 50 mm se considera lluvia extrema)
umbral_precip = 1.0 

dias = [
    ("2019-09-11 00:00:00", "2019-09-12 00:00:00", "2019-09-11"),
    ("2019-09-12 00:00:00", "2019-09-13 00:00:00", "2019-09-12"),
    ("2019-09-13 00:00:00", "2019-09-14 00:00:00", "2019-09-13")
]

# ==========================================
# 2. CARGA DE DATOS DE AEMET (LA REFERENCIA)
# ==========================================
print("Cargando y recortando la rejilla de AEMET...")
ds_aemet = xr.open_dataset(ruta_aemet).set_coords(['lat', 'lon']).squeeze('height', drop=True)
mascara = (ds_aemet.lon >= lon_min) & (ds_aemet.lon <= lon_max) & (ds_aemet.lat >= lat_min) & (ds_aemet.lat <= lat_max)
ds_recortado = ds_aemet.where(mascara, drop=True)

#Como AEMET usa polo rotado, lon y lat ya son 2D. 
# No hace falta usar np.meshgrid. Los tomamos directamente.
glon_aemet = ds_recortado.lon.values
glat_aemet = ds_recortado.lat.values

# ==========================================
# 3. FUNCIONES DE EXTRACCIÓN WRF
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
archivos_wrf, tiempos_wrf = obtener_archivos(ruta_exp1, dominio)
nc0 = Dataset(archivos_wrf[0], 'r')
lats_wrf, lons_wrf = to_np(latlon_coords(getvar(nc0, "slp"))[0]), to_np(latlon_coords(getvar(nc0, "slp"))[1])
nc0.close()

# Puntos originales del WRF para la interpolación
puntos_wrf = np.c_[lons_wrf.ravel(), lats_wrf.ravel()]

# ==========================================
# 4. CÁLCULO ESTADÍSTICO (INTERPOLACIÓN Y MATRICES)
# ==========================================
resultados = []

for start, end, fecha_str in dias:
    print(f"\nProcesando el día {fecha_str}...")
    
    # 1. Obtener matriz WRF
    try:
        idx_start, idx_end = tiempos_wrf.index(start), tiempos_wrf.index(end)
    except ValueError:
        print(f"Error: Fechas no encontradas para {fecha_str}")
        continue
        
    precip_wrf = obtener_precip_acum(archivos_wrf[idx_end]) - obtener_precip_acum(archivos_wrf[idx_start])
    
    # 2. Interpolar WRF sobre la malla de AEMET (Regridding)
    print("  -> Interpolando WRF a la resolución de AEMET...")
    wrf_regridded = griddata(puntos_wrf, precip_wrf.ravel(), (glon_aemet, glat_aemet), method='linear', fill_value=0)
    
    # 3. Obtener matriz AEMET real
    precip_aemet = ds_recortado['precipitation'].sel(time=fecha_str).squeeze().compute().values
    
    # 4. Limpiar datos (Ignorar el mar donde AEMET tiene NaN)
    mascara_valida = ~np.isnan(precip_aemet)
    obs = precip_aemet[mascara_valida]
    mod = wrf_regridded[mascara_valida]
    
    # 5. CÁLCULO DE CATEGORÍAS (Umbral: > 50 mm)
    hits = np.sum((obs >= umbral_precip) & (mod >= umbral_precip))         # Aciertos
    misses = np.sum((obs >= umbral_precip) & (mod < umbral_precip))        # Fallos (Llovió pero el modelo no lo vio)
    false_alarms = np.sum((obs < umbral_precip) & (mod >= umbral_precip))  # Falsas alarmas (El modelo inventó lluvia)
    
    # Fórmulas de verificación
    pod = hits / (hits + misses) if (hits + misses) > 0 else 0.0
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else 0.0
    csi = hits / (hits + false_alarms + misses) if (hits + false_alarms + misses) > 0 else 0.0
    
    resultados.append({
        "Día": fecha_str[-2:],
        "Hits": int(hits),
        "Misses": int(misses),
        "False Alarms": int(false_alarms),
        "POD (Acierto)": round(pod, 3),
        "FAR (Falsa Alarma)": round(far, 3),
        "CSI (Threat Score)": round(csi, 3)
    })

df_res = pd.DataFrame(resultados)

# ==========================================
# 5. GENERACIÓN DEL PANEL VISUAL
# ==========================================
print("\nGenerando gráficas categóricas...")
fig = plt.figure(figsize=(10, 8))
fig.patch.set_facecolor('white')

ax_table = plt.subplot2grid((3, 1), (0, 0))
ax_bar = plt.subplot2grid((3, 1), (1, 0), rowspan=2)

# --- TABLA ---
ax_table.axis('off')
ax_table.set_title(f"Verificación Espacial Rejilla (Umbral > {umbral_precip} mm)", fontweight='bold', fontsize=14)

# Mostramos solo las métricas finales en la tabla para que quede limpia
df_tabla = df_res[["Día", "POD (Acierto)", "FAR (Falsa Alarma)", "CSI (Threat Score)"]]
tabla = ax_table.table(cellText=df_tabla.values, colLabels=df_tabla.columns, cellLoc='center', loc='center')
tabla.auto_set_font_size(False)
tabla.set_fontsize(12)
tabla.scale(1, 1.8)

for (row, col), cell in tabla.get_celld().items():
    if row == 0:
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4c72b0')

# --- BARRAS ---
x = np.arange(len(df_res["Día"]))
width = 0.25

rects1 = ax_bar.bar(x - width, df_res["POD (Acierto)"], width, label='POD (Más alto es mejor, máx 1)', color='#55a868')
rects2 = ax_bar.bar(x, df_res["FAR (Falsa Alarma)"], width, label='FAR (Más bajo es mejor, min 0)', color='#c44e52')
rects3 = ax_bar.bar(x + width, df_res["CSI (Threat Score)"], width, label='CSI (Nota final, máx 1)', color='#8172b2')

ax_bar.set_ylabel('Índice (0 a 1)', fontweight='bold')
ax_bar.set_title(f'Rendimiento Espacial del Modelo (Lluvia > {umbral_precip} mm)', fontweight='bold', fontsize=12)
ax_bar.set_xticks(x)
ax_bar.set_xticklabels([f"Día {d}" for d in df_res["Día"]])
ax_bar.set_ylim(0, 1.05)
ax_bar.legend()
ax_bar.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig(f"Verificacion_Rejilla_EXP001_{int(umbral_precip)}mm.png", dpi=200, bbox_inches='tight')
plt.close()

print(f"\n¡Terminado! Revisa la imagen 'Verificacion_Rejilla_EXP001_{int(umbral_precip)}mm.png'.")