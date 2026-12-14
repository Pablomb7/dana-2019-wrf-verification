# -*- coding: utf-8 -*-
"""
Created on Mon May 25 14:54:51 2026

@author: Pablo
"""


"""
Comparación de la Temperatura Superficial del Mar (SST) entre EXP_001 y EXP_002
Dominio d02. Se calcula la media temporal de SST para cada experimento
y se representan en dos paneles (izquierdo: EXP_001, central: EXP_002).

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
step_hours = 1   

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

def leer_sst(archivo_path):
    """Lee la Temperatura Superficial del Mar (SST) en grados Celsius."""
    nc = Dataset(archivo_path, 'r')
    try:
        sst = getvar(nc, "SST")   # devuelve en K
        sst_c = sst - 273.15
    except:
        # Alternativa: usar 'SSTSK'
        sst = getvar(nc, "SSTSK")
        sst_c = sst - 273.15
    nc.close()
    return to_np(sst_c)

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
print("COMPARACIÓN DE SST ENTRE EXP_001 Y EXP_002 (d02)")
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

# Acumuladores para la media
sst_acum1 = None
sst_acum2 = None

for i in range(n_frames):
    path1 = os.path.join(ruta_exp1, archivos1[i])
    path2 = os.path.join(ruta_exp2, archivos2[i])
    sst1 = leer_sst(path1)
    sst2 = leer_sst(path2)
    
    if sst_acum1 is None:
        sst_acum1 = sst1.copy()
        sst_acum2 = sst2.copy()
    else:
        sst_acum1 += sst1
        sst_acum2 += sst2
    
    print(f"  Procesado {i+1}/{n_frames}: {tiempos1[i]}")

sst_mean1 = sst_acum1 / n_frames
sst_mean2 = sst_acum2 / n_frames

# Coordenadas del dominio
archivos_ref, _ = obtener_archivos(ruta_exp1, dominio)
nc_ref = Dataset(os.path.join(ruta_exp1, archivos_ref[0]), 'r')
slp_ref = getvar(nc_ref, "slp")
lats, lons = latlon_coords(slp_ref)
nc_ref.close()
lats = to_np(lats)
lons = to_np(lons)

# ==================== REPRESENTACIÓN ====================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Temperatura Superficial del Mar (SST) media (11-14 sept 2019) - d02", fontsize=14)

# Panel izquierdo: EXP_001
ax1 = axes[0]
bm1 = get_basemap_fixed(ax1, lats, lons)
x, y = bm1(lons, lats)
cf1 = bm1.contourf(x, y, sst_mean1, levels=np.linspace(20, 30, 21), cmap='RdYlBu_r', extend='both')
cbar1 = plt.colorbar(cf1, ax=ax1, orientation='horizontal', pad=0.05, label='°C')
ax1.set_title("EXP_001 (SST media)")

# Panel central: EXP_002
ax2 = axes[1]
bm2 = get_basemap_fixed(ax2, lats, lons)
cf2 = bm2.contourf(x, y, sst_mean2, levels=np.linspace(20, 30, 21), cmap='RdYlBu_r', extend='both')
cbar2 = plt.colorbar(cf2, ax=ax2, orientation='horizontal', pad=0.05, label='°C')
ax2.set_title("EXP_002 (SST media)")

plt.tight_layout()
plt.savefig("comparativa_SST_d02.png", dpi=150)
plt.show()
print("Figura guardada: comparativa_SST_d02.png")