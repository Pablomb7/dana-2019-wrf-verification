# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 22:19:02 2026

@author: Pablo
"""

"""
Genera un GIF animado de la diferencia de precipitación horaria
(EXP_002 - EXP_001) para el dominio d01.
La precipitación horaria se obtiene como RAINC+RAINNC acumulado menos el paso anterior.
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
from wrf import getvar, latlon_coords, to_np
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
dominio = "d01"
start_date = "2019-09-11 00:00:00"
end_date   = "2019-09-15 00:00:00"
step_hours = 3   # cada 3 horas

# Niveles de la diferencia de precipitación horaria (mm/h) - ajusta según tus datos
max_diff_precip = 20   # por ejemplo, ±20 mm/h (ajústalo)
levels = np.linspace(-max_diff_precip, max_diff_precip, 21)
cmap = "RdBu_r"  # rojo: EXP_002 llueve +, azul: EXP_001 llueve +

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

def obtener_precip_acum(archivo_path):
    nc = Dataset(archivo_path, 'r')
    rainc = getvar(nc, "RAINC")
    rainnc = getvar(nc, "RAINNC")
    precip = rainc + rainnc
    nc.close()
    return to_np(precip)

def obtener_precip_horaria_series(archivos, ruta):
    """Devuelve lista de arrays de precipitación horaria (diferencia entre acumulados consecutivos)
       El primer valor será None porque no se puede calcular."""
    acum_list = []
    for arch in archivos:
        path = os.path.join(ruta, arch)
        acum_list.append(obtener_precip_acum(path))
    horaria = []
    for i in range(1, len(acum_list)):
        diff = acum_list[i] - acum_list[i-1]
        diff = np.maximum(diff, 0)   # evitar negativos por redondeo
        horaria.append(diff)
    return horaria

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
n_frames_full = min(len(archivos1), len(archivos2))
archivos1 = archivos1[:n_frames_full]
archivos2 = archivos2[:n_frames_full]
tiempos1 = tiempos1[:n_frames_full]
tiempos2 = tiempos2[:n_frames_full]

# Precipitación horaria (resta entre acumulados consecutivos)
print("Calculando precipitación horaria para EXP_001...")
precip_horaria1 = obtener_precip_horaria_series(archivos1, ruta_exp1)
print("Calculando precipitación horaria para EXP_002...")
precip_horaria2 = obtener_precip_horaria_series(archivos2, ruta_exp2)

# Las listas horarias tienen un elemento menos que los archivos (al no tener el primer instante)
# Igualamos longitudes
n_frames = min(len(precip_horaria1), len(precip_horaria2))
precip_horaria1 = precip_horaria1[:n_frames]
precip_horaria2 = precip_horaria2[:n_frames]
# Los tiempos corresponden al instante final del intervalo, es decir, el segundo archivo en adelante
tiempos_horarios = tiempos1[1:n_frames+1]   # mismo para ambos experimentos
print(f"{n_frames} frames de precipitación horaria (cada {step_hours} horas)")

# Calcular diferencias (EXP_002 - EXP_001)
diferencias = []
for i in range(n_frames):
    diff = precip_horaria2[i] - precip_horaria1[i]
    diferencias.append(diff)
    print(f"  {tiempos_horarios[i]}: diferencia media = {np.mean(diff):.2f} mm/h")

# Obtener coordenadas del dominio (usando el primer archivo de EXP_001)
nc_sample = Dataset(os.path.join(ruta_exp1, archivos1[0]), 'r')
slp0 = getvar(nc_sample, "slp")
lats, lons = latlon_coords(slp0)
nc_sample.close()
lats = to_np(lats)
lons = to_np(lons)

# ==================== CREAR GIF ====================
print("Generando GIF animado...")
fig, ax = plt.subplots(figsize=(10, 8))

def draw_map(ax, data, titulo):
    bm = Basemap(projection='cyl',
                 llcrnrlat=lats.min(), urcrnrlat=lats.max(),
                 llcrnrlon=lons.min(), urcrnrlon=lons.max(),
                 resolution='i', ax=ax)
    bm.drawcoastlines(linewidth=0.8)
    bm.drawcountries(linewidth=0.8)
    bm.drawstates(linewidth=0.5)
    x, y = bm(lons, lats)
    cf = bm.contourf(x, y, data, levels=levels, cmap=cmap, extend='both')
    ax.set_title(titulo)
    return cf

# Primer frame para configurar colorbar
cf0 = draw_map(ax, diferencias[0], f"Diferencia precipitación horaria (EXP_002 - EXP_001)\n{tiempos_horarios[0]} (UTC)")
cbar = plt.colorbar(cf0, ax=ax, orientation='horizontal', pad=0.05, label='Diferencia (mm/h)')

def update(frame):
    ax.clear()
    cf = draw_map(ax, diferencias[frame], f"Diferencia precipitación horaria (EXP_002 - EXP_001)\n{tiempos_horarios[frame]} (UTC)")
    cbar.update_normal(cf)
    return [cf]

anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=200, repeat=True)
anim.save("diferencia_precipitacion_horaria_d01.gif", writer='pillow', fps=2)
plt.close(fig)
print(" GIF guardado: diferencia_precipitacion_horaria_d01.gif")