# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 22:11:16 2026

@author: Pablo
"""

"""
Genera un GIF animado de la diferencia de geopotencial a 500 hPa
(EXP_002 - EXP_001) para el dominio d01.
"""

import os
import glob
import re
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.basemap import Basemap
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, to_np, interplevel
from datetime import datetime
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
dominio = "d01"
start_date = "2019-09-11 00:00:00"
end_date   = "2019-09-15 00:00:00"
step_hours = 3   

# Niveles de la diferencia (en metros)
max_diff = 60    # máximo esperado de diferencia (ajústalo según tus datos)
levels = np.linspace(-max_diff, max_diff, 21)
cmap = "RdBu_r"  # rojo: EXP_002 mayor, azul: EXP_001 mayor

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

def obtener_geopotencial_500(archivo_path):
    nc = Dataset(archivo_path, 'r')
    z = getvar(nc, "z")
    p = getvar(nc, "pressure")
    z_500 = interplevel(z, p, 500)
    lats, lons = latlon_coords(z_500)
    nc.close()
    return to_np(z_500), to_np(lats), to_np(lons)

# ==================== PROCESAR AMBOS EXPERIMENTOS ====================
print("Cargando archivos y tiempos...")
archivos1_all, tiempos1_all = obtener_archivos(ruta_exp1, dominio)
archivos2_all, tiempos2_all = obtener_archivos(ruta_exp2, dominio)

if archivos1_all is None or archivos2_all is None:
    print("Error: no se encontraron archivos.")
    sys.exit()

archivos1, tiempos1 = filtrar_por_fecha(archivos1_all, tiempos1_all, start_date, end_date, step_hours)
archivos2, tiempos2 = filtrar_por_fecha(archivos2_all, tiempos2_all, start_date, end_date, step_hours)

# Asegurar misma longitud
n_frames = min(len(archivos1), len(archivos2))
archivos1 = archivos1[:n_frames]
archivos2 = archivos2[:n_frames]
tiempos1 = tiempos1[:n_frames]
tiempos2 = tiempos2[:n_frames]
print(f"{n_frames} frames (cada {step_hours} horas)")

# Precalcular diferencias de geopotencial y guardar coordenadas 2D
diferencias = []
for i in range(n_frames):
    path1 = os.path.join(ruta_exp1, archivos1[i])
    path2 = os.path.join(ruta_exp2, archivos2[i])
    z1, lats, lons = obtener_geopotencial_500(path1)
    z2, _, _ = obtener_geopotencial_500(path2)
    diff = z2 - z1   # EXP_002 - EXP_001
    diferencias.append(diff)
    print(f"  {tiempos1[i]}: diferencia media = {np.mean(diff):.1f} m")

# Mantener las coordenadas 2D del primer archivo
lons_2d = lons
lats_2d = lats

# ==================== CREAR GIF ====================
print("Generando GIF animado...")
fig, ax = plt.subplots(figsize=(10, 8))

def draw_map(ax, data, titulo):
    bm = Basemap(projection='cyl',
                 llcrnrlat=lats_2d.min(), urcrnrlat=lats_2d.max(),
                 llcrnrlon=lons_2d.min(), urcrnrlon=lons_2d.max(),
                 resolution='i', ax=ax)
    bm.drawcoastlines(linewidth=0.8)
    bm.drawcountries(linewidth=0.8)
    bm.drawstates(linewidth=0.5)
    # Convertimos coordenadas 2D a proyección
    x, y = bm(lons_2d, lats_2d)
    cf = bm.contourf(x, y, data, levels=levels, cmap=cmap, extend='both')
    ax.set_title(titulo)
    return cf

# Primer frame para configurar colorbar
cf0 = draw_map(ax, diferencias[0], f"Diferencia geopotencial 500 hPa (EXP_002 - EXP_001)\n{tiempos1[0]} (UTC)")
cbar = plt.colorbar(cf0, ax=ax, orientation='horizontal', pad=0.05, label='Diferencia (m)')

def update(frame):
    ax.clear()
    cf = draw_map(ax, diferencias[frame], f"Diferencia geopotencial 500 hPa (EXP_002 - EXP_001)\n{tiempos1[frame]} (UTC)")
    cbar.update_normal(cf)
    return [cf]

anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=200, repeat=True)
anim.save("diferencia_geopotencial_500_d01.gif", writer='pillow', fps=2)
plt.close(fig)
print(" GIF guardado: diferencia_geopotencial_500_d01.gif")