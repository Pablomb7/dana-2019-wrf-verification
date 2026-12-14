# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 19:58:55 2026

@author: Pablo
"""


"""
Comparativa d01 vs d02 en EXP_001 para Orihuela.
Evolución temporal de distintas variables.
"""

import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, interplevel, latlon_coords, to_np
from datetime import datetime
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_002)
dominio_grueso = "d01"
dominio_fino = "d02"
punto = "Orihuela"
lon_target = -0.95
lat_target = 37.98

start_date = "2019-09-11 00:00:00"
end_date   = "2019-09-15 00:00:00"
step_hours = 1  #paso horario

# ==================== FUNCIONES AUXILIARES ====================
def obtener_archivos(ruta, dominio):
    os.chdir(ruta)
    archivos = glob.glob(f"wrfout_{dominio}*")
    if not archivos:
        archivos = glob.glob(f"wrfout_{dominio}.*")
    if not archivos:
        archivos = glob.glob(f"*{dominio}*")
    archivos = [f for f in archivos if os.path.isfile(f)]
    archivos.sort()
    if not archivos:
        return None, None
    tiempos = []
    for f in archivos:
        match = re.search(r'(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})', f)
        if match:
            fecha = match.group(1)
            hora = match.group(2)
            minutos = match.group(3)
            segundos = match.group(4)
            tiempos.append(f"{fecha} {hora}:{minutos}:{segundos}")
            continue
        match = re.search(r'(\d{4}-\d{2}-\d{2})[_.](\d{2})[_.](\d{2})[_.](\d{2})', f)
        if match:
            fecha = match.group(1)
            hora = match.group(2)
            minutos = match.group(3)
            segundos = match.group(4)
            tiempos.append(f"{fecha} {hora}:{minutos}:{segundos}")
            continue
        tiempos.append(f)
    return archivos, tiempos

def filtrar_y_submuestrear(archivos, tiempos, start_str, end_str, step_h):
    start_idx = None
    end_idx = None
    for i, t in enumerate(tiempos):
        if t >= start_str and start_idx is None:
            start_idx = i
        if t > end_str and end_idx is None:
            end_idx = i - 1
            break
    if start_idx is None:
        start_idx = 0
    if end_idx is None:
        end_idx = len(archivos) - 1
    indices = list(range(start_idx, end_idx + 1, step_h))
    return [archivos[i] for i in indices], [tiempos[i] for i in indices]

def extraer_punto(archivo_path, var_name, lon_target, lat_target):
    """Extrae el valor de una variable en el punto más cercano a (lon, lat)"""
    nc = Dataset(archivo_path, 'r')
    try:
        if var_name == "precip_acum":
            rainc = getvar(nc, "RAINC")
            rainnc = getvar(nc, "RAINNC")
            data = rainc + rainnc
        elif var_name == "precip_horaria":
            # No se usa directamente, se calcula después
            rainc = getvar(nc, "RAINC")
            rainnc = getvar(nc, "RAINNC")
            data = rainc + rainnc
        elif var_name == "rh":
            qv = getvar(nc, "QVAPOR")
            tk = getvar(nc, "tk")
            p = getvar(nc, "pressure")
            p_pa = p * 100
            nivel = 15
            qv_n = qv[nivel, :, :]
            tk_n = tk[nivel, :, :]
            p_n = p_pa[nivel, :, :]
            tc_n = tk_n - 273.15
            es = 611.2 * np.exp(17.67 * tc_n / (tc_n + 243.5))
            e = qv_n * p_n / (0.622 + qv_n)
            rh = (e / es) * 100
            rh = np.clip(rh, 0, 100)
            data = rh
        elif var_name == "pwat":
            data = getvar(nc, "pw")
        elif var_name == "sh":
            data = getvar(nc, "HFX")
        elif var_name == "T2":
            data = getvar(nc, "T2") - 273.15
        elif var_name == "wind":
            u = getvar(nc, "U10")
            v = getvar(nc, "V10")
            data = np.sqrt(u**2 + v**2)
        else:
            data = None
        if data is None:
            return np.nan
        # Obtener coordenadas
        lats, lons = latlon_coords(data)
        lats = to_np(lats)
        lons = to_np(lons)
        # Encontrar punto más cercano
        dist = (lons - lon_target)**2 + (lats - lat_target)**2
        iy, ix = np.unravel_index(np.argmin(dist), dist.shape)
        valor = to_np(data[iy, ix])
    except Exception as e:
        print(f"Error en {archivo_path} con {var_name}: {e}")
        valor = np.nan
    nc.close()
    return valor

def serie_temporal(ruta, dominio, archivos, tiempos, var_name, lon, lat):
    valores = []
    for arch in archivos:
        path = os.path.join(ruta, arch)
        v = extraer_punto(path, var_name, lon, lat)
        valores.append(v)
    return np.array(valores)

# ==================== PREPARACIÓN DE DATOS ====================
print("Cargando archivos...")
archivos_d01_all, tiempos_d01_all = obtener_archivos(ruta_exp1, dominio_grueso)
archivos_d02_all, tiempos_d02_all = obtener_archivos(ruta_exp1, dominio_fino)

if archivos_d01_all is None or archivos_d02_all is None:
    print("Error: no se encontraron archivos")
    sys.exit()

archivos_d01, tiempos_d01 = filtrar_y_submuestrear(archivos_d01_all, tiempos_d01_all, start_date, end_date, step_hours)
archivos_d02, tiempos_d02 = filtrar_y_submuestrear(archivos_d02_all, tiempos_d02_all, start_date, end_date, step_hours)

# Convertir tiempos a datetime para graficar
times_dt = [datetime.strptime(t, "%Y-%m-%d %H:%M:%S") for t in tiempos_d01]

# ==================== EXTRACCIÓN DE SERIES ====================
print("Extrayendo series...")
# Precipitación acumulada (directa)
precip_acum_d01 = serie_temporal(ruta_exp1, dominio_grueso, archivos_d01, tiempos_d01, "precip_acum", lon_target, lat_target)
precip_acum_d02 = serie_temporal(ruta_exp1, dominio_fino, archivos_d02, tiempos_d02, "precip_acum", lon_target, lat_target)

# Precipitación horaria (diferencia entre acumulados)
precip_horaria_d01 = np.zeros_like(precip_acum_d01)
precip_horaria_d01[0] = precip_acum_d01[0]
for i in range(1, len(precip_acum_d01)):
    precip_horaria_d01[i] = max(precip_acum_d01[i] - precip_acum_d01[i-1], 0)
precip_horaria_d02 = np.zeros_like(precip_acum_d02)
precip_horaria_d02[0] = precip_acum_d02[0]
for i in range(1, len(precip_acum_d02)):
    precip_horaria_d02[i] = max(precip_acum_d02[i] - precip_acum_d02[i-1], 0)

# Humedad relativa
rh_d01 = serie_temporal(ruta_exp1, dominio_grueso, archivos_d01, tiempos_d01, "rh", lon_target, lat_target)
rh_d02 = serie_temporal(ruta_exp1, dominio_fino, archivos_d02, tiempos_d02, "rh", lon_target, lat_target)

# Agua precipitable
pwat_d01 = serie_temporal(ruta_exp1, dominio_grueso, archivos_d01, tiempos_d01, "pwat", lon_target, lat_target)
pwat_d02 = serie_temporal(ruta_exp1, dominio_fino, archivos_d02, tiempos_d02, "pwat", lon_target, lat_target)

# Calor sensible
sh_d01 = serie_temporal(ruta_exp1, dominio_grueso, archivos_d01, tiempos_d01, "sh", lon_target, lat_target)
sh_d02 = serie_temporal(ruta_exp1, dominio_fino, archivos_d02, tiempos_d02, "sh", lon_target, lat_target)

# Opcionales: temperatura 2m y viento (descomentar si se desea)
# t2_d01 = serie_temporal(ruta_exp1, dominio_grueso, archivos_d01, tiempos_d01, "T2", lon_target, lat_target)
# t2_d02 = serie_temporal(ruta_exp1, dominio_fino, archivos_d02, tiempos_d02, "T2", lon_target, lat_target)
# wind_d01 = serie_temporal(ruta_exp1, dominio_grueso, archivos_d01, tiempos_d01, "wind", lon_target, lat_target)
# wind_d02 = serie_temporal(ruta_exp1, dominio_fino, archivos_d02, tiempos_d02, "wind", lon_target, lat_target)

# ==================== GRÁFICAS ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f"Comparativa d01 (9 km) vs d02 (3 km) en {punto} (EXP_002)", fontsize=14)

# 1. Precipitación acumulada
ax = axes[0,0]
ax.plot(times_dt, precip_acum_d01, 'b-o', label='d01 (9 km)', markersize=4)
ax.plot(times_dt, precip_acum_d02, 'r-s', label='d02 (3 km)', markersize=4)
ax.set_ylabel('Precipitación acumulada (mm)')
ax.set_xlabel('Fecha')
ax.legend()
ax.grid(True)
ax.set_title('(a) Precipitación acumulada')

# 2. Humedad relativa
ax = axes[0,1]
ax.plot(times_dt, rh_d01, 'b-o', label='d01', markersize=4)
ax.plot(times_dt, rh_d02, 'r-s', label='d02', markersize=4)
ax.set_ylabel('Humedad relativa (%)')
ax.set_xlabel('Fecha')
ax.legend()
ax.grid(True)
ax.set_title('(b) Humedad relativa (nivel ~700 hPa)')

# 3. Agua precipitable
ax = axes[1,0]
ax.plot(times_dt, pwat_d01, 'b-o', label='d01', markersize=4)
ax.plot(times_dt, pwat_d02, 'r-s', label='d02', markersize=4)
ax.set_ylabel('Agua precipitable (mm)')
ax.set_xlabel('Fecha')
ax.legend()
ax.grid(True)
ax.set_title('(c) Agua precipitable')

# 4. Calor sensible
ax = axes[1,1]
ax.plot(times_dt, sh_d01, 'b-o', label='d01', markersize=4)
ax.plot(times_dt, sh_d02, 'r-s', label='d02', markersize=4)
ax.set_ylabel('Calor sensible (W/m²)')
ax.set_xlabel('Fecha')
ax.legend()
ax.grid(True)
ax.set_title('(d) Calor sensible')

plt.tight_layout()
plt.savefig("Orihuela_comparativa_d01_d02.png", dpi=150)
plt.show()
print(" Gráfica guardada: Orihuela_comparativa_d01_d02.png")