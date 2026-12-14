# -*- coding: utf-8 -*-
"""
Created on Mon May 25 16:28:50 2026

@author: Pablo
"""


"""
Diferencias de calor latente (LH) entre EXP_002 y EXP_001 (dominio d02).
Se calculan:
- Diferencia media (EXP_002 - EXP_001) durante el episodio.
- Diferencia total acumulada (suma de las diferencias instantáneas).
"""

import os
import glob
import re
import sys
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from mpl_toolkits.basemap import Basemap
from wrf import getvar, latlon_coords, to_np
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
dominio = "d02"
start_date = "2019-09-11 00:00:00"
end_date   = "2019-09-14 00:00:00"
step_hours = 1   # cada 3 horas (cambiar a 1 para resolución horaria)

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
        match = re.search(r'(\d{4}-\d{2}-\d{2})[_.](\d{2})-(\d{2})-(\d{2})', f)
        if match:
            fecha = match.group(1)
            hora = match.group(2)
            minutos = match.group(3)
            segundos = match.group(4)
            tiempos.append(f"{fecha} {hora}:{minutos}:{segundos}")
            continue
        tiempos.append(f)
    return archivos, tiempos

def filtrar_por_fecha(archivos, tiempos, start_str, end_str, step_h):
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

def leer_lh(archivo_path):
    """Lee el flujo de calor latente (LH) en W/m²."""
    nc = Dataset(archivo_path, 'r')
    lh = getvar(nc, "LH")   # ya en W/m²
    nc.close()
    return to_np(lh)

def get_basemap_fixed(ax, lats, lons):
    bm = Basemap(projection='cyl',
                 llcrnrlat=lats.min(), urcrnrlat=lats.max(),
                 llcrnrlon=lons.min(), urcrnrlon=lons.max(),
                 resolution='i', ax=ax)
    bm.drawcoastlines(linewidth=0.6)
    bm.drawcountries(linewidth=0.6)
    bm.drawstates(linewidth=0.4)
    return bm

# ==================== PROCESAMIENTO ====================
print("=" * 60)
print("DIFERENCIAS DE CALOR LATENTE (LH) ENTRE EXP_002 Y EXP_001 (d02)")
print("=" * 60)

# Obtener archivos y filtrar por fecha
archivos1_all, tiempos1_all = obtener_archivos(ruta_exp1, dominio)
archivos2_all, tiempos2_all = obtener_archivos(ruta_exp2, dominio)
if archivos1_all is None or archivos2_all is None:
    sys.exit("No se encontraron archivos")

archivos1, tiempos1 = filtrar_por_fecha(archivos1_all, tiempos1_all, start_date, end_date, step_hours)
archivos2, tiempos2 = filtrar_por_fecha(archivos2_all, tiempos2_all, start_date, end_date, step_hours)

n_frames = min(len(archivos1), len(archivos2))
archivos1 = archivos1[:n_frames]
archivos2 = archivos2[:n_frames]
print(f"Procesando {n_frames} instantes (cada {step_hours} horas)")

# Acumuladores
lh_acum1 = None
lh_acum2 = None
acum_diff = None   # suma de (lh2 - lh1)

for i in range(n_frames):
    path1 = os.path.join(ruta_exp1, archivos1[i])
    path2 = os.path.join(ruta_exp2, archivos2[i])
    lh1 = leer_lh(path1)
    lh2 = leer_lh(path2)
    
    if lh_acum1 is None:
        lh_acum1 = lh1.copy()
        lh_acum2 = lh2.copy()
        acum_diff = (lh2 - lh1).copy()
    else:
        lh_acum1 += lh1
        lh_acum2 += lh2
        acum_diff += (lh2 - lh1)
    
    print(f"  Procesado {i+1}/{n_frames}: {tiempos1[i]}")

# Medias
lh_mean1 = lh_acum1 / n_frames
lh_mean2 = lh_acum2 / n_frames
lh_mean_diff = lh_mean2 - lh_mean1

# Coordenadas del dominio (usar un archivo de EXP_001)
archivos_ref, _ = obtener_archivos(ruta_exp1, dominio)
nc_ref = Dataset(os.path.join(ruta_exp1, archivos_ref[0]), 'r')
slp_ref = getvar(nc_ref, "slp")
lats, lons = latlon_coords(slp_ref)
nc_ref.close()
lats = to_np(lats)
lons = to_np(lons)

# ==================== GRÁFICO: DIFERENCIA MEDIA ====================
fig1, ax1 = plt.subplots(1, 1, figsize=(10, 8))
fig1.suptitle("Diferencia media de calor latente (EXP_002 - EXP_001)", fontsize=14)

bm = get_basemap_fixed(ax1, lats, lons)
x, y = bm(lons, lats)
max_abs_mean = max(abs(np.nanmin(lh_mean_diff)), abs(np.nanmax(lh_mean_diff)))
levels_mean = np.linspace(-max_abs_mean, max_abs_mean, 21)
cf_mean = bm.contourf(x, y, lh_mean_diff, levels=levels_mean, cmap='RdBu_r', extend='both')
cbar_mean = plt.colorbar(cf_mean, ax=ax1, orientation='horizontal', pad=0.05, label='Diferencia media (W/m²)')


plt.tight_layout()
plt.savefig("diferencia_LH_media.png", dpi=150)
plt.close()
print("Guardado: diferencia_LH_media.png")

# ==================== GRÁFICO: DIFERENCIA ACUMULADA ====================
fig2, ax2 = plt.subplots(1, 1, figsize=(10, 8))
fig2.suptitle("Diferencia acumulada de calor latente (EXP_002 - EXP_001)", fontsize=14)

max_abs_acum = max(abs(np.nanmin(acum_diff)), abs(np.nanmax(acum_diff)))
levels_acum = np.linspace(-max_abs_acum, max_abs_acum, 21)
cf_acum = bm.contourf(x, y, acum_diff, levels=levels_acum, cmap='RdBu_r', extend='both')
cbar_acum = plt.colorbar(cf_acum, ax=ax2, orientation='horizontal', pad=0.05, label='Diferencia acumulada (W/m²·h)')


plt.tight_layout()
plt.savefig("diferencia_LH_acumulada.png", dpi=150)
plt.close()
print("Guardado: diferencia_LH_acumulada.png")

print("\nProceso completado.")