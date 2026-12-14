# -*- coding: utf-8 -*-
"""
Created on Mon May 18 10:58:36 2026

@author: Pablo
"""


"""
Verificación Basada en Objetos (Método SAL)
Calcula Structure, Amplitude y Location 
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
from scipy.ndimage import label, center_of_mass
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==========================================
# 1. CONFIGURACIÓN Y RUTAS
# ==========================================
ruta_exp1 = str(cfg.EXP_001)
ruta_aemet = str(cfg.ROCIO_FILE)
dominio = "d02"

lon_min, lon_max = -3.0, 2.0
lat_min, lat_max = 36.0, 39.5

# Umbral para considerar que un píxel forma parte de un "objeto tormenta" (ej. 5 mm)
umbral_obj = 5.0 

dias = [
    ("2019-09-11 00:00:00", "2019-09-12 00:00:00", "2019-09-11"),
    ("2019-09-12 00:00:00", "2019-09-13 00:00:00", "2019-09-12"),
    ("2019-09-13 00:00:00", "2019-09-14 00:00:00", "2019-09-13")
]

# ==========================================
# 2. CARGA DE AEMET (MOLDE 2D)
# ==========================================
print("Cargando matriz AEMET...")
ds_aemet = xr.open_dataset(ruta_aemet).set_coords(['lat', 'lon']).squeeze('height', drop=True)
mascara = (ds_aemet.lon >= lon_min) & (ds_aemet.lon <= lon_max) & (ds_aemet.lat >= lat_min) & (ds_aemet.lat <= lat_max)
ds_recortado = ds_aemet.where(mascara, drop=True)

glon_aemet = ds_recortado.lon.values
glat_aemet = ds_recortado.lat.values

# Distancia máxima del dominio (diagonal) para normalizar L1
d_max = np.sqrt((lon_max - lon_min)**2 + (lat_max - lat_min)**2)

# ==========================================
# 3. ALGORITMO SAL MATEMÁTICO
# ==========================================
def calcular_sal(obs, mod, lon_grid, lat_grid, umbral):
    # Ignorar NaN en el cálculo (reemplazar por 0 temporalmente para detectar objetos)
    obs_clean = np.nan_to_num(obs, nan=0.0)
    mod_clean = np.nan_to_num(mod, nan=0.0)
    
    # --- AMPLITUDE (A) ---
    # Rango [-2, 2]. 0 es perfecto.
    mean_obs = np.nanmean(obs)
    mean_mod = np.nanmean(mod)
    
    if mean_obs == 0 and mean_mod == 0:
        return 0.0, 0.0, 0.0 # No llovió nada en ninguno
        
    A = (mean_mod - mean_obs) / (0.5 * (mean_mod + mean_obs))
    
    # --- DETECCIÓN DE OBJETOS ---
    # Etiquetar manchas de lluvia conectadas superiores al umbral
    mask_obs = obs_clean >= umbral
    mask_mod = mod_clean >= umbral
    
    labels_obs, num_obs = label(mask_obs)
    labels_mod, num_mod = label(mask_mod)
    
    if num_obs == 0 or num_mod == 0:
        return A, np.nan, np.nan # Si uno de los dos no tiene tormentas, L y S no se pueden calcular bien
        
    # --- LOCATION (L) ---
    # L1: Distancia entre los Centros de Masa Totales (CM)
    peso_obs = obs_clean * mask_obs
    peso_mod = mod_clean * mask_mod
    
    cm_y_obs, cm_x_obs = center_of_mass(peso_obs)
    cm_y_mod, cm_x_mod = center_of_mass(peso_mod)
    
    # Convertir índices a coordenadas reales (aprox) para medir distancia física
    lon_cm_obs, lat_cm_obs = lon_grid[int(cm_y_obs), int(cm_x_obs)], lat_grid[int(cm_y_obs), int(cm_x_obs)]
    lon_cm_mod, lat_cm_mod = lon_grid[int(cm_y_mod), int(cm_x_mod)], lat_grid[int(cm_y_mod), int(cm_x_mod)]
    
    L1 = np.sqrt((lon_cm_obs - lon_cm_mod)**2 + (lat_cm_obs - lat_cm_mod)**2) / d_max
    
    # Para L2 (dispersión), asumiremos L ~ L1 para esta simplificación operativa, 
    # ya que la distancia principal del evento convectivo domina en DANAs.
    L = L1 * 2  # Escalado estándar aproximado (Rango [0, 2])
    L = min(L, 2.0)
    
    # --- STRUCTURE (S) ---
    # Compara el volumen escalado de los objetos.
    # Una aproximación robusta es comparar el ratio del área vs intensidad máxima
    v_obs = np.sum(peso_obs) / (np.max(peso_obs) if np.max(peso_obs)>0 else 1)
    v_mod = np.sum(peso_mod) / (np.max(peso_mod) if np.max(peso_mod)>0 else 1)
    
    S = (v_mod - v_obs) / (0.5 * (v_mod + v_obs))
    
    return round(A, 3), round(L, 3), round(S, 3)

# ==========================================
# 4. EXTRACCIÓN Y PROCESADO
# ==========================================
print("\nIniciando cálculo SAL...")
archivos_wrf = glob.glob(os.path.join(ruta_exp1, f"wrfout_{dominio}*"))
archivos_wrf.sort()
tiempos_wrf = [re.search(r'(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})', f).group(1) + " " + 
               re.search(r'(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})', f).group(2) + ":00:00" for f in archivos_wrf]

nc0 = Dataset(archivos_wrf[0], 'r')
lats_wrf, lons_wrf = to_np(latlon_coords(getvar(nc0, "slp"))[0]), to_np(latlon_coords(getvar(nc0, "slp"))[1])
nc0.close()
puntos_wrf = np.c_[lons_wrf.ravel(), lats_wrf.ravel()]

def obtener_precip(path): return to_np(getvar(Dataset(path, 'r'), "RAINC") + getvar(Dataset(path, 'r'), "RAINNC"))

resultados_sal = []

for start, end, fecha_str in dias:
    print(f"  -> Evaluando día {fecha_str}...")
    idx_start, idx_end = tiempos_wrf.index(start), tiempos_wrf.index(end)
    precip_wrf = obtener_precip(archivos_wrf[idx_end]) - obtener_precip(archivos_wrf[idx_start])
    
    wrf_regridded = griddata(puntos_wrf, precip_wrf.ravel(), (glon_aemet, glat_aemet), method='linear', fill_value=0)
    precip_aemet = ds_recortado['precipitation'].sel(time=fecha_str).squeeze().compute().values
    
    # Aplicar SAL a la matriz diaria
    A, L, S = calcular_sal(precip_aemet, wrf_regridded, glon_aemet, glat_aemet, umbral_obj)
    
    resultados_sal.append({"Día": fecha_str[-2:], "S (Structure)": S, "A (Amplitude)": A, "L (Location)": L})

df_sal = pd.DataFrame(resultados_sal)
print("\nResultados SAL calculados con éxito.")

# ==========================================
# 5. DIAGRAMA SAL CLÁSICO
# ==========================================
fig, ax = plt.subplots(figsize=(8, 7))
fig.patch.set_facecolor('white')

# Configurar ejes (S en las X, A en las Y)
ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-2.2, 2.2)
ax.axhline(0, color='black', linewidth=1.2, linestyle='--')
ax.axvline(0, color='black', linewidth=1.2, linestyle='--')

# Dibujar la caja del "rendimiento excelente" (entre -0.5 y 0.5)
import matplotlib.patches as patches
rect = patches.Rectangle((-0.5, -0.5), 1, 1, linewidth=1, edgecolor='green', facecolor='green', alpha=0.1)
ax.add_patch(rect)
ax.text(0, -0.4, "Zona Óptima", color='green', ha='center', va='center', fontweight='bold', alpha=0.6)

# Colores por día
colores = ['#4c72b0', '#c44e52', '#55a868']

# Dibujar puntos (el color de relleno indica el día, el tamaño indica el error L)
for i, row in df_sal.iterrows():
    # El tamaño del círculo representa el error de Localización (L). 
    # Multiplicamos por 300 para que se vea claro. Más pequeño = Más preciso.
    tamano_L = (row['L (Location)'] + 0.1) * 400 
    
    ax.scatter(row['S (Structure)'], row['A (Amplitude)'], s=tamano_L, 
               c=colores[i], edgecolors='black', linewidth=1.5, alpha=0.7, label=f"Día {row['Día']}")
    
    # Etiqueta con la L
    ax.text(row['S (Structure)'], row['A (Amplitude)'] + 0.15, f"L={row['L (Location)']}", 
            ha='center', fontsize=10, fontweight='bold')

ax.set_xlabel("Structure (S)", fontsize=12, fontweight='bold')
ax.set_ylabel("Amplitude (A)", fontsize=12, fontweight='bold')
ax.set_title(f"Diagrama SAL EXP_001 - Verificación de Objetos (Umbral > {umbral_obj} mm)", fontsize=14, fontweight='bold')

# Leyenda (evitar duplicados por tamaño)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels, loc='upper right', title="Días Evaluados")

plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig("Diagrama_SAL_EXP001.png", dpi=200)
print("¡Diagrama SAL generado y guardado como 'Diagrama_SAL_EXP001.png'!")