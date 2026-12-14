# -*- coding: utf-8 -*-
"""
Created on Mon May 25 10:52:43 2026

@author: Pablo
"""

"""
Diferencia de agua precipitable total (PWat) entre EXP_002 y EXP_001.
Se calcula la diferencia horaria sumada (acumulada) o la diferencia media,
y se representa mediante un mapa con escala simétrica.
"""

import os
import glob
import re
import sys
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from mpl_toolkits.basemap import Basemap
from wrf import getvar, latlon_coords, to_np, interplevel
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
dominio = "d02"          # o "d01"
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

def leer_pwat(archivo_path):
    """Lee el agua precipitable (PWat) en mm."""
    nc = Dataset(archivo_path, 'r')
    try:
        pwat = getvar(nc, "pw")   # ya en mm
    except:
        # Si no existe pw, calcularlo a partir de QVAPOR (más lento)
        qv = getvar(nc, "QVAPOR")
        p = getvar(nc, "pressure")
        # Integración vertical simple (aproximada)
        dp = p.diff(dim='bottom_top')   # diferencia de presión entre niveles
        pwat = (qv * dp / 9.81).sum(dim='bottom_top') / 100  # a mm
        pwat = to_np(pwat)
    nc.close()
    return to_np(pwat)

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
print("DIFERENCIA DE AGUA PRECIPITABLE (EXP_002 - EXP_001)")
print("=" * 60)

# Obtener archivos de ambos experimentos
archivos1_all, tiempos1_all = obtener_archivos(ruta_exp1, dominio)
archivos2_all, tiempos2_all = obtener_archivos(ruta_exp2, dominio)
if archivos1_all is None or archivos2_all is None:
    sys.exit("No se encontraron archivos")

# Filtrar por período y paso temporal
archivos1, tiempos1 = filtrar_por_fecha(archivos1_all, tiempos1_all, start_date, end_date, step_hours)
archivos2, tiempos2 = filtrar_por_fecha(archivos2_all, tiempos2_all, start_date, end_date, step_hours)

n_frames = min(len(archivos1), len(archivos2))
archivos1 = archivos1[:n_frames]
archivos2 = archivos2[:n_frames]
tiempos1 = tiempos1[:n_frames]
tiempos2 = tiempos2[:n_frames]
print(f"Procesando {n_frames} instantes (cada {step_hours} horas)")

# Acumular diferencias horarias o sumar directamente
# Aquí haremos la suma de las diferencias instantáneas (acumulado)
acum_diff = None
cont = 0

print("Leyendo agua precipitable...")
for i in range(n_frames):
    path1 = os.path.join(ruta_exp1, archivos1[i])
    path2 = os.path.join(ruta_exp2, archivos2[i])
    pwat1 = leer_pwat(path1)
    pwat2 = leer_pwat(path2)
    diff = pwat2 - pwat1   # EXP_002 - EXP_001
    
    if acum_diff is None:
        acum_diff = diff.copy()
    else:
        acum_diff += diff
    cont += 1
    print(f"  Procesado {i+1}/{n_frames}: {tiempos1[i]}")

# Diferencia media (opcional)
mean_diff = acum_diff / cont

# Obtener coordenadas del dominio (usando el primer archivo de EXP_001)
archivos_ref, _ = obtener_archivos(ruta_exp1, dominio)
nc_ref = Dataset(os.path.join(ruta_exp1, archivos_ref[0]), 'r')
slp_ref = getvar(nc_ref, "slp")
lats, lons = latlon_coords(slp_ref)
nc_ref.close()
lats = to_np(lats)
lons = to_np(lons)

# ==================== REPRESENTACIÓN ====================
fig, ax = plt.subplots(1, 1, figsize=(10, 8))
fig.suptitle("Diferencia acumulada de agua precipitable (EXP_002 - EXP_001)", fontsize=14)

# Obtener límites simétricos para la escala
max_abs_acum = np.nanmax(np.abs(acum_diff))
levels_acum = np.linspace(-max_abs_acum, max_abs_acum, 21)

# Dibujar mapa
bm = get_basemap_fixed(ax, lats, lons)
x, y = bm(lons, lats)
cf = bm.contourf(x, y, acum_diff, levels=levels_acum, cmap='RdBu_r', extend='both')

# Barra de colores
cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label=f'Diferencia acumulada (mm)')


plt.tight_layout()
plt.savefig("diferencia_pwat_acumulada.png", dpi=150)
plt.show()
print("\nFigura guardada: diferencia_pwat_acumulada.png")