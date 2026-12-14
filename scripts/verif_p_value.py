# -*- coding: utf-8 -*-
"""
Created on Tue May 19 23:23:28 2026

@author: Pablo
"""

"""
Análisis de Significancia Estadística (p-value)
Test T de Student emparejado comparando los Errores Absolutos de EXP_001 y EXP_002
"""

import os
import glob
import re
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, to_np
from scipy.interpolate import griddata
import scipy.stats as stats
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==========================================
# 1. CONFIGURACIÓN Y RUTAS
# ==========================================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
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
# 3. FUNCIONES DE EXTRACCIÓN
# ==========================================
def obtener_tiempos_y_coords(ruta):
    archivos = glob.glob(os.path.join(ruta, f"wrfout_{dominio}*"))
    archivos.sort()
    tiempos = []
    for f in archivos:
        match = re.search(r'(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})', f)
        if match: tiempos.append(f"{match.group(1)} {match.group(2)}:{match.group(3)}:{match.group(4)}")
        
    nc0 = Dataset(archivos[0], 'r')
    lats, lons = to_np(latlon_coords(getvar(nc0, "slp"))[0]), to_np(latlon_coords(getvar(nc0, "slp"))[1])
    nc0.close()
    return archivos, tiempos, np.c_[lons.ravel(), lats.ravel()]

def obtener_precip_acum(archivo_path):
    nc = Dataset(archivo_path, 'r')
    precip = getvar(nc, "RAINC") + getvar(nc, "RAINNC")
    nc.close()
    return to_np(precip)

# Cargar configuraciones de ambos experimentos
archivos_exp1, tiempos_exp1, puntos_exp1 = obtener_tiempos_y_coords(ruta_exp1)
archivos_exp2, tiempos_exp2, puntos_exp2 = obtener_tiempos_y_coords(ruta_exp2)

# ==========================================
# 4. CÁLCULO DE ERRORES Y TEST ESTADÍSTICO
# ==========================================
print("\nIniciando test de significancia estadística (p-value)...")
resultados = []

for start, end, fecha_str in dias:
    print(f"\nProcesando el día {fecha_str}...")
    
    # Extraer y calcular precipitación diaria EXP_001
    idx_s1, idx_e1 = tiempos_exp1.index(start), tiempos_exp1.index(end)
    precip_exp1 = obtener_precip_acum(archivos_exp1[idx_e1]) - obtener_precip_acum(archivos_exp1[idx_s1])
    mod1_regridded = griddata(puntos_exp1, precip_exp1.ravel(), (glon_aemet, glat_aemet), method='linear', fill_value=0)
    
    # Extraer y calcular precipitación diaria EXP_002
    idx_s2, idx_e2 = tiempos_exp2.index(start), tiempos_exp2.index(end)
    precip_exp2 = obtener_precip_acum(archivos_exp2[idx_e2]) - obtener_precip_acum(archivos_exp2[idx_s2])
    mod2_regridded = griddata(puntos_exp2, precip_exp2.ravel(), (glon_aemet, glat_aemet), method='linear', fill_value=0)
    
    # Observación real AEMET
    obs = ds_recortado['precipitation'].sel(time=fecha_str).squeeze().compute().values
    
    # Filtrar píxeles válidos (quitar el mar)
    mascara_valida = ~np.isnan(obs)
    obs_valida = obs[mascara_valida]
    mod1_valido = mod1_regridded[mascara_valida]
    mod2_valido = mod2_regridded[mascara_valida]
    
    # CALCULAR EL ERROR ABSOLUTO DE CADA MODELO
    error_abs_exp1 = np.abs(mod1_valido - obs_valida)
    error_abs_exp2 = np.abs(mod2_valido - obs_valida)
    
    # TEST ESTADÍSTICO: T-test para muestras emparejadas
    t_stat, p_value = stats.ttest_rel(error_abs_exp1, error_abs_exp2)
    
    # Determinar ganador (quién tiene menor error medio ese día)
    mae_exp1 = np.mean(error_abs_exp1)
    mae_exp2 = np.mean(error_abs_exp2)
    
    if p_value < 0.05:
        significativo = "SÍ"
        mejor_exp = "EXP_001" if mae_exp1 < mae_exp2 else "EXP_002"
    else:
        significativo = "NO"
        mejor_exp = "Empate técnico"
        
    resultados.append({
        "Día": fecha_str[-2:],
        "MAE EXP_001": round(mae_exp1, 3),
        "MAE EXP_002": round(mae_exp2, 3),
        "p-valor": format(p_value, ".4e"), # Formato científico para números muy pequeños
        "¿Es Significativo? (p < 0.05)": significativo,
        "Mejor Modelo": mejor_exp
    })

# ==========================================
# 5. MOSTRAR RESULTADOS
# ==========================================
df_resultados = pd.DataFrame(resultados)
print("\n" + "="*80)
print(" RESULTADOS DEL TEST DE SIGNIFICANCIA ESTADÍSTICA (EXP_001 vs EXP_002) ")
print("="*80)
print(df_resultados.to_string(index=False))
print("="*80)

# Guardar la tabla en un CSV para incluirla en el TFG
df_resultados.to_csv("Significancia_Pvalue_TFG.csv", index=False, sep=';', encoding='utf-8-sig')
print("\nLos datos se han guardado en 'Significancia_Pvalue_TFG.csv' ")