# -*- coding: utf-8 -*-

"""
Diagrama de Hovmöller de precipitación horaria (promediado en latitud)
Compara EXP_001 y EXP_002 para d01 y d02.

"""

import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, to_np
from datetime import datetime
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
dominios = ["d01", "d02"]
start_date = "2019-09-11 00:00:00"
end_date   = "2019-09-15 00:00:00"
step_hours = 1   # resolución horaria

# Banda de latitud (centrada en Orihuela)
lat_min = 37.5
lat_max = 38.5

# ==================== FUNCIONES ====================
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

def leer_precipitacion_acum(archivo_path):
    nc = Dataset(archivo_path, 'r')
    rainc = getvar(nc, "RAINC")
    rainnc = getvar(nc, "RAINNC")
    data = rainc + rainnc
    nc.close()
    return to_np(data)

def obtener_matriz_hovmoller(ruta_exp, dominio):
    archivos_all, tiempos_all = obtener_archivos(ruta_exp, dominio)
    if archivos_all is None:
        return None, None, None
    archivos, tiempos = filtrar_por_fecha(archivos_all, tiempos_all, start_date, end_date, step_hours)
    if len(archivos) < 2:
        return None, None, None

    # Coordenadas
    nc0 = Dataset(os.path.join(ruta_exp, archivos[0]), 'r')
    slp0 = getvar(nc0, "slp")
    lats, lons = latlon_coords(slp0)
    lats = to_np(lats)
    lons = to_np(lons)
    nc0.close()
    # Extraer latitud y longitud 1D (para malla regular en proyección cilíndrica)
    if lons.ndim == 2:
        lons1d = lons[0, :]
    else:
        lons1d = lons
    if lats.ndim == 2:
        lats1d = lats[:, 0]
    else:
        lats1d = lats

    # Índices de latitud dentro de la banda
    idx_lat = np.where((lats1d >= lat_min) & (lats1d <= lat_max))[0]
    if len(idx_lat) == 0:
        print(f"  Sin puntos de latitud en la banda para {dominio}")
        return None, None, None

    # Leer acumulados
    precip_acum = []
    for arch in archivos:
        path = os.path.join(ruta_exp, arch)
        p = leer_precipitacion_acum(path)
        precip_acum.append(p)

    # Calcular horaria y promediar en latitud
    matriz = []
    for i in range(1, len(precip_acum)):
        diff = precip_acum[i] - precip_acum[i-1]
        diff = np.maximum(diff, 0)
        avg_lat = np.mean(diff[idx_lat, :], axis=0)   # vector de longitud
        matriz.append(avg_lat)
    matriz = np.array(matriz)   # (nt-1, nlon)
    tiempos_plot = tiempos[1:]   # tiempo asociado a cada diferencia (el instante final del intervalo)
    return matriz, lons1d, tiempos_plot

# ==================== GENERAR DIAGRAMAS ====================
# Configuración de la figura (2x2)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Diagrama de Hovmöller: Precipitación horaria (mm/h)\nPromediado en latitud 37.5°N - 38.5°N", fontsize=14)

configs = [
    (ruta_exp1, "d01", axes[0,0], "EXP_001 d01"),
    (ruta_exp1, "d02", axes[0,1], "EXP_001 d02"),
    (ruta_exp2, "d01", axes[1,0], "EXP_002 d01"),
    (ruta_exp2, "d02", axes[1,1], "EXP_002 d02")
]

# Primero recopilamos todas las matrices para fijar un vmax común
vmax_global = 0
todas_matrices = []
for ruta, dom, ax, titulo in configs:
    matriz, lons, tiempos_plot = obtener_matriz_hovmoller(ruta, dom)
    if matriz is not None:
        todas_matrices.append(matriz)
        vmax_global = max(vmax_global, np.nanmax(matriz))
    else:
        todas_matrices.append(None)

if vmax_global == 0:
    vmax_global = 1   # para evitar división por cero
levels = np.linspace(0, vmax_global, 21)

# Dibujar cada subplot
for idx, (ruta, dom, ax, titulo) in enumerate(configs):
    matriz, lons, tiempos_plot = obtener_matriz_hovmoller(ruta, dom)
    if matriz is None:
        ax.text(0.5, 0.5, "Datos no disponibles", ha='center', va='center', transform=ax.transAxes)
        ax.set_title(titulo)
        continue

    # Convertir tiempos a horas desde el inicio
    t0 = datetime.strptime(tiempos_plot[0], "%Y-%m-%d %H:%M:%S")
    horas = [(datetime.strptime(t, "%Y-%m-%d %H:%M:%S") - t0).total_seconds() / 3600 for t in tiempos_plot]

    # Crear malla para contourf
    X, Y = np.meshgrid(lons, horas)
    cf = ax.contourf(X, Y, matriz, levels=levels, cmap='Blues', extend='max')
    ax.set_ylabel('Horas desde ' + tiempos_plot[0].split()[1])
    ax.set_xlabel('Longitud (°E)')
    ax.set_title(titulo)
    ax.grid(True, linestyle=':', alpha=0.6)
    # Línea vertical de Orihuela
    ax.axvline(x=-0.95, color='red', linestyle='--', linewidth=1, label='Orihuela')
    if idx == 0:   # solo añadir leyenda en el primer subplot
        ax.legend(loc='upper right')

# Ajustar layout y guardar
plt.tight_layout()
# Añadir colorbar común en la parte inferior, más limpio
cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.02])   # [left, bottom, width, height]
cbar = fig.colorbar(cf, cax=cbar_ax, orientation='horizontal', label='Precipitación horaria (mm/h)')
plt.subplots_adjust(bottom=0.12)
plt.savefig("Hovmoller_precipitacion_comparativa.png", dpi=150)
plt.show()
print("✓ Diagrama guardado: Hovmoller_precipitacion_comparativa.png")