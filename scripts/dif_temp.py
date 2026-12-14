# -*- coding: utf-8 -*-
"""
Created on Sat May 23 15:28:54 2026

@author: Pablo
"""

"""
Diferencia total acumulada de temperatura (T2) entre EXP_002 y EXP_001.
Se calcula la suma horaria de (T2_exp002 - T2_exp001) para cada celda.
Opcionalmente se puede calcular la diferencia media.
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

def leer_temperatura(archivo_path):
    """Lee la temperatura a 2 m (T2) en grados Celsius."""
    nc = Dataset(archivo_path, 'r')
    t2 = getvar(nc, "T2") - 273.15
    nc.close()
    return to_np(t2)

# ==================== PROCESAMIENTO ====================
# Obtener archivos de EXP_001 y EXP_002
archivos1_all, tiempos1_all = obtener_archivos(ruta_exp1, dominio)
archivos2_all, tiempos2_all = obtener_archivos(ruta_exp2, dominio)
if archivos1_all is None or archivos2_all is None:
    sys.exit("No se encontraron archivos")

# Filtrar por período y paso temporal
archivos1, tiempos1 = filtrar_por_fecha(archivos1_all, tiempos1_all, start_date, end_date, step_hours)
archivos2, tiempos2 = filtrar_por_fecha(archivos2_all, tiempos2_all, start_date, end_date, step_hours)

# Asegurar igual número de frames
n_frames = min(len(archivos1), len(archivos2))
archivos1 = archivos1[:n_frames]
archivos2 = archivos2[:n_frames]
tiempos1 = tiempos1[:n_frames]
tiempos2 = tiempos2[:n_frames]
print(f"Procesando {n_frames} instantes (cada {step_hours} horas)")

# Acumulador de diferencias de temperatura (EXP_002 - EXP_001)
acum_diff = None
cont = 0

for i in range(n_frames):
    path1 = os.path.join(ruta_exp1, archivos1[i])
    path2 = os.path.join(ruta_exp2, archivos2[i])
    t1 = leer_temperatura(path1)
    t2 = leer_temperatura(path2)
    diff = t2 - t1    # diferencia instantánea (EXP_002 - EXP_001)
    
    if acum_diff is None:
        acum_diff = diff.copy()
    else:
        acum_diff += diff
    cont += 1
    print(f"  Procesado {i+1}/{n_frames}: {tiempos1[i]}")

# Calcular diferencia media
mean_diff = acum_diff / cont

# Obtener coordenadas del dominio (usando el primer archivo)
nc0 = Dataset(os.path.join(ruta_exp1, archivos1[0]), 'r')
slp0 = getvar(nc0, "slp")
lats, lons = latlon_coords(slp0)
nc0.close()
lats = to_np(lats); lons = to_np(lons)

# ==================== REPRESENTACIÓN ====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

def dibujar_mapa(ax, data, titulo, label, cmap='RdBu_r', vmin=None, vmax=None):
    bm = Basemap(projection='cyl',
                 llcrnrlat=lats.min(), urcrnrlat=lats.max(),
                 llcrnrlon=lons.min(), urcrnrlon=lons.max(),
                 resolution='i', ax=ax)
    bm.drawcoastlines(linewidth=0.6)
    bm.drawcountries(linewidth=0.6)
    bm.drawstates(linewidth=0.4)
    x, y = bm(lons, lats)
    if vmin is None:
        vmin = np.nanmin(data)
    if vmax is None:
        vmax = np.nanmax(data)
    max_abs = max(abs(vmin), abs(vmax))
    levels = np.linspace(-max_abs, max_abs, 21)
    cf = bm.contourf(x, y, data, levels=levels, cmap=cmap, extend='both')
    cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label=label)
    ax.set_title(titulo)
    return cf

# Diferencia total acumulada (suma horaria)
suma_titulo = f"Diferencia total acumulada (T2_EXP002 - T2_EXP001)\nSuma horaria ({cont} instantes, cada {step_hours}h)"
dibujar_mapa(ax1, acum_diff, suma_titulo, "Diferencia total (°C·h)")

# Diferencia media
media_titulo = f"Diferencia media (T2_EXP002 - T2_EXP001)"
dibujar_mapa(ax2, mean_diff, media_titulo, "Diferencia media (°C)")

plt.tight_layout()
plt.savefig("diferencia_temperatura_acumulada_EXP002-EXP001.png", dpi=150)
plt.show()
print("\nFigura guardada: diferencia_temperatura_acumulada_EXP002-EXP001.png")