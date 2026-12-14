# -*- coding: utf-8 -*-
"""
Created on Sat May 23 16:17:00 2026

@author: Pablo
"""

"""
Mapa de precipitación acumulada total (días 11, 12 y 13 de septiembre de 2019).
"""

import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, to_np
from mpl_toolkits.basemap import Basemap
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)

start_date = "2019-09-11 00:00:00"
end_date   = "2019-09-14 00:00:00"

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

def obtener_precip_acum_entre_fechas(ruta, dominio, start_str, end_str):
    archivos, tiempos = obtener_archivos(ruta, dominio)
    if archivos is None:
        return None, None, None, None, None
    idx_start = idx_end = None
    for i, t in enumerate(tiempos):
        if t == start_str:
            idx_start = i
        if t == end_str:
            idx_end = i
    if idx_start is None or idx_end is None:
        print(f"Fechas no encontradas para {dominio} en {ruta}")
        return None, None, None, None, None
    path_start = os.path.join(ruta, archivos[idx_start])
    path_end   = os.path.join(ruta, archivos[idx_end])
    nc = Dataset(path_start, 'r')
    p_start = getvar(nc, "RAINC") + getvar(nc, "RAINNC")
    lats, lons = latlon_coords(p_start)
    nc.close()
    nc = Dataset(path_end, 'r')
    p_end = getvar(nc, "RAINC") + getvar(nc, "RAINNC")
    nc.close()
    precip_total = to_np(p_end - p_start)
    lats = to_np(lats)
    lons = to_np(lons)
    max_val = np.nanmax(precip_total)
    idx_max = np.argmax(precip_total)
    lon_max = lons.flat[idx_max]
    lat_max = lats.flat[idx_max]
    return precip_total, lats, lons, lon_max, lat_max

def get_basemap_fixed(ax, lats, lons):
    bm = Basemap(projection='cyl',
                 llcrnrlat=lats.min(), urcrnrlat=lats.max(),
                 llcrnrlon=lons.min(), urcrnrlon=lons.max(),
                 resolution='i', ax=ax)
    bm.drawcoastlines(linewidth=0.6)
    bm.drawcountries(linewidth=0.6)
    bm.drawstates(linewidth=0.4)
    return bm

# ==================== PROCESAR TODOS LOS CASOS ====================
configs = [
    (ruta_exp1, "d01", "EXP_001 d01"),
    (ruta_exp1, "d02", "EXP_001 d02"),
    (ruta_exp2, "d01", "EXP_002 d01"),
    (ruta_exp2, "d02", "EXP_002 d02")
]

precip_data = {}
maximos = []
coords_max = {}
lats_dict = {}
lons_dict = {}

for ruta, dom, label in configs:
    print(f"Procesando {label}...")
    precip, lats, lons, lon_max, lat_max = obtener_precip_acum_entre_fechas(ruta, dom, start_date, end_date)
    if precip is None:
        continue
    precip_data[label] = precip
    lats_dict[label] = lats
    lons_dict[label] = lons
    coords_max[label] = (lon_max, lat_max)
    maximo = np.nanmax(precip)
    maximos.append(maximo)
    print(f"  Máx: {maximo:.1f} mm en ({lon_max:.2f}, {lat_max:.2f})")

vmax_global = max(maximos)
levels = np.linspace(0, vmax_global, 11)
print(f"\nMáximo global: {vmax_global:.1f} mm")

# ==================== CREAR FIGURA ====================
fig, axes = plt.subplots(2, 2, figsize=(14, 14))   
fig.suptitle("Precipitación acumulada total (11-13 septiembre 2019)", fontsize=16, y=0.98)

# Ajustar márgenes: hspace controla la separación vertical entre subplots
fig.subplots_adjust(hspace=0.2, wspace=0.08, bottom=0.12, top=0.92)

posiciones = {
    "EXP_001 d01": (0, 0),
    "EXP_001 d02": (0, 1),
    "EXP_002 d01": (1, 0),
    "EXP_002 d02": (1, 1)
}

cf_global = None

for label in precip_data.keys():
    i, j = posiciones[label]
    ax = axes[i, j]
    precip = precip_data[label]
    lats = lats_dict[label]
    lons = lons_dict[label]
    lon_max, lat_max = coords_max[label]
    
    bm = get_basemap_fixed(ax, lats, lons)
    x, y = bm(lons, lats)
    cf = bm.contourf(x, y, precip, levels=levels, cmap='Blues', extend='max')
    
    if i == 0 and j == 0:
        cf_global = cf
    
    x_max, y_max = bm(lon_max, lat_max)
    ax.plot(x_max, y_max, 'r*', markersize=12, markeredgecolor='black')
    ax.set_title(f"{label}\nMáx: {np.nanmax(precip):.1f} mm", fontsize=10)

# Crear un eje específico para la barra de colores (inferior, centrado)
cax = fig.add_axes([0.25, 0.05, 0.5, 0.02])  # [left, bottom, width, height]
cbar = fig.colorbar(cf_global, cax=cax, orientation='horizontal', label='Precipitación (mm)')
cbar.ax.xaxis.set_label_position('bottom')

# Leyenda de la estrella en el primer subplot
axes[0,0].plot([], [], 'r*', markersize=12, markeredgecolor='black', label='Máximo local')
axes[0,0].legend(loc='upper right', fontsize=8)

plt.savefig("precip_acumulada_total_11-13_sep_espaciado.png", dpi=150, bbox_inches='tight')
plt.show()
print("\nFigura guardada: precip_acumulada_total_11-13_sep_espaciado.png")