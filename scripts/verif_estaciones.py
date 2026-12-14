# -*- coding: utf-8 -*-
"""
Created on Thu May 14 16:03:34 2026

@author: Pablo
"""

"""
Verificación estadística Punto a Punto (Estaciones vs WRF)
Calcula BIAS, MAE y RMSE por día y genera gráficas y tablas visuales.
"""

import os
import json
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, to_np
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==========================================
# 1. CONFIGURACIÓN Y RUTAS
# ==========================================
ruta_exp1 = str(cfg.EXP_002)
ruta_estaciones = str(cfg.STATIONS_DIR)
dominio = "d02"

dias = [
    ("2019-09-11 00:00:00", "2019-09-12 00:00:00", "2019-09-11"),
    ("2019-09-12 00:00:00", "2019-09-13 00:00:00", "2019-09-12"),
    ("2019-09-13 00:00:00", "2019-09-14 00:00:00", "2019-09-13")
]

coordenadas_estaciones = {
    "7228":  {"lat": 37.9515, "lon": -1.2312}, "8025":  {"lat": 38.3729, "lon": -0.4907},
    "6325O": {"lat": 36.8439, "lon": -2.3700}, "6307X": {"lat": 36.9922, "lon": -2.8931},
    "7244X": {"lat": 38.0856, "lon": -0.9465}, "8057C": {"lat": 38.8415, "lon": -0.1187},
    "7031":  {"lat": 37.7750, "lon": -0.8122}, "6302A": {"lat": 37.1425, "lon": -2.7772},
    "6364X": {"lat": 37.3886, "lon": -2.1494}, "6340X": {"lat": 37.1840, "lon": -1.8170},
    "7080X": {"lat": 38.1886, "lon": -1.8916}, "8059C": {"lat": 38.7054, "lon": -0.4743},
    "5047E": {"lat": 37.4833, "lon": -2.7667}
}

# ==========================================
# 2. FUNCIONES DE EXTRACCIÓN (WRF Y OBS)
# ==========================================
def obtener_archivos(ruta, dominio):
    archivos = glob.glob(os.path.join(ruta, f"wrfout_{dominio}*"))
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

def precip_en_punto_wrf(ruta, fecha_inicio, fecha_fin, lats_2d, lons_2d):
    archivos_list, tiempos = obtener_archivos(ruta, dominio)
    try:
        idx_start = tiempos.index(fecha_inicio)
        idx_end = tiempos.index(fecha_fin)
    except ValueError:
        return None
    
    p_start = obtener_precip_acum(archivos_list[idx_start])
    p_end = obtener_precip_acum(archivos_list[idx_end])
    precip_acum = p_end - p_start
    
    valores_wrf = {}
    for id_est, coord in coordenadas_estaciones.items():
        dist = (lons_2d - coord["lon"])**2 + (lats_2d - coord["lat"])**2
        iy, ix = np.unravel_index(np.argmin(dist), dist.shape)
        valores_wrf[id_est] = precip_acum[iy, ix]
    return valores_wrf

def obtener_obs_estaciones(fecha_objetivo):
    valores_obs = {}
    for fichero in os.listdir(ruta_estaciones):
        if not fichero.endswith(".txt"): continue
        ruta_fichero = os.path.join(ruta_estaciones, fichero)
        
        try:
            with open(ruta_fichero, 'r', encoding='utf-8-sig') as f: datos = json.load(f)
        except:
            try:
                with open(ruta_fichero, 'r', encoding='latin1') as f: datos = json.load(f)
            except: continue
                
        indicativo = None
        for dia in datos:
            if indicativo is None and 'indicativo' in dia:
                indicativo = dia['indicativo'].strip()
            
            if dia.get('fecha') == fecha_objetivo and indicativo in coordenadas_estaciones:
                val = str(dia.get('prec', '0')).replace(',', '.')
                if val == 'Ip': val = '0.1'
                elif val == '' or val.lower() == 'acum': val = '0'
                try: valores_obs[indicativo] = float(val)
                except: pass
    return valores_obs

# ==========================================
# 3. CÁLCULO ESTADÍSTICO
# ==========================================
print("Obteniendo coordenadas del dominio WRF...")
archivos, _ = obtener_archivos(ruta_exp1, dominio)
nc0 = Dataset(archivos[0], 'r')
lats_d02, lons_d02 = to_np(latlon_coords(getvar(nc0, "slp"))[0]), to_np(latlon_coords(getvar(nc0, "slp"))[1])
nc0.close()

resultados = []

for start, end, fecha_str in dias:
    print(f"Calculando estadísticas para el {fecha_str}...")
    wrf_vals = precip_en_punto_wrf(ruta_exp1, start, end, lats_d02, lons_d02)
    obs_vals = obtener_obs_estaciones(fecha_str)
    
    if wrf_vals is None or not obs_vals:
        continue
        
    # Emparejar datos (solo si tenemos ambos)
    pares_wrf = []
    pares_obs = []
    for id_est in obs_vals.keys():
        if id_est in wrf_vals:
            pares_wrf.append(wrf_vals[id_est])
            pares_obs.append(obs_vals[id_est])
            
    wrf_arr = np.array(pares_wrf)
    obs_arr = np.array(pares_obs)
    
    # Fórmulas estadísticas
    bias = np.mean(wrf_arr - obs_arr)
    mae = np.mean(np.abs(wrf_arr - obs_arr))
    rmse = np.sqrt(np.mean((wrf_arr - obs_arr)**2))
    
    resultados.append({
        "Día": fecha_str[-2:], # Solo el día (11, 12, 13)
        "BIAS (mm)": round(bias, 2),
        "MAE (mm)": round(mae, 2),
        "RMSE (mm)": round(rmse, 2)
    })

# Convertir a DataFrame de Pandas
df_res = pd.DataFrame(resultados)

# ==========================================
# 4. GENERACIÓN DE LA TABLA Y GRÁFICA VISUAL
# ==========================================
print("Generando panel visual...")
fig = plt.figure(figsize=(10, 8))
fig.patch.set_facecolor('white')

# Crear espacio para la tabla arriba (GridSpec)
ax_table = plt.subplot2grid((3, 1), (0, 0))
ax_bar = plt.subplot2grid((3, 1), (1, 0), rowspan=2)

# --- DIBUJAR LA TABLA ---
ax_table.axis('off')
ax_table.set_title("Tabla de Verificación: EXP_002 vs Observaciones Reales", fontweight='bold', fontsize=14)
tabla = ax_table.table(cellText=df_res.values, colLabels=df_res.columns, cellLoc='center', loc='center')
tabla.auto_set_font_size(False)
tabla.set_fontsize(12)
tabla.scale(1, 1.8)

# Colorear la cabecera de la tabla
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
ax_bar.set_title('Evolución de los Errores del Modelo por Día', fontweight='bold', fontsize=12)
ax_bar.set_xticks(x)
ax_bar.set_xticklabels([f"Día {d}" for d in df_res["Día"]])
ax_bar.legend()

# Añadir una línea horizontal en 0 para ver el BIAS negativo/positivo
ax_bar.axhline(0, color='black', linewidth=1)
ax_bar.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig("Verificacion_Estaciones_EXP002.png", dpi=200, bbox_inches='tight')
plt.close()

print("\n¡Terminado! Revisa la imagen 'Verificacion_Estaciones_EXP002.png'.")