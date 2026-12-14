# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 20:53:36 2026

@author: Pablo
"""


"""
Precipitación acumulada + trayectoria DANA + viento (500 hPa) para d01.
GIF animado + último frame estático.
"""

import os
import glob
import re
import sys
import math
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

# Región para el mínimo de geopotencial
lon_min, lon_max = -10, 5
lat_min, lat_max = 35, 45

# Precipitación
levels_precip = np.linspace(0, 300, 21)
cmap_precip = "Blues"

# Configuración del viento (500 hPa)
nivel_viento = 500            # hPa
step_quiver = 10              # flecha cada 10 puntos (antes 20)
scale_quiver = 800            
width_quiver = 0.002          # más finas
color_quiver = 'black'
alpha_quiver = 0.5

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

def encontrar_minimo(z, lats, lons, lon_prev, lat_prev, lon_min, lon_max, lat_min, lat_max, radio=2.0):
    """
    Encuentra el mínimo más cercano al punto (lon_prev, lat_prev) dentro de una ventana de 'radio' grados.
    Si no hay puntos en esa ventana, busca en todo el dominio.
    """
    if not np.isnan(lon_prev):
        ventana_lon = (lons >= lon_prev - radio) & (lons <= lon_prev + radio)
        ventana_lat = (lats >= lat_prev - radio) & (lats <= lat_prev + radio)
        ventana = ventana_lon & ventana_lat
    else:
        ventana = np.ones_like(lons, dtype=bool)
    
    region = ventana & (lons >= lon_min) & (lons <= lon_max) & (lats >= lat_min) & (lats <= lat_max)
    if not np.any(region):
        # Si no hay puntos en la ventana, buscar en todo el dominio
        region = (lons >= lon_min) & (lons <= lon_max) & (lats >= lat_min) & (lats <= lat_max)
    if not np.any(region):
        return np.nan, np.nan
    
    z_masked = np.where(region, z, np.inf)
    iy, ix = np.unravel_index(np.argmin(z_masked), z.shape)
    return lons[iy, ix], lats[iy, ix]

def obtener_precip_acum(archivo_path):
    nc = Dataset(archivo_path, 'r')
    rainc = getvar(nc, "RAINC")
    rainnc = getvar(nc, "RAINNC")
    precip = rainc + rainnc
    nc.close()
    return to_np(precip)

def obtener_viento_nivel(archivo_path, nivel):
    nc = Dataset(archivo_path, 'r')
    u = getvar(nc, "ua")
    v = getvar(nc, "va")
    p = getvar(nc, "pressure")
    u_nivel = interplevel(u, p, nivel)
    v_nivel = interplevel(v, p, nivel)
    lats, lons = latlon_coords(u_nivel)
    nc.close()
    return to_np(u_nivel), to_np(v_nivel), to_np(lats), to_np(lons)

def generar_animacion_y_estatico(ruta_exp, nombre_exp):
    print(f"\n=== Procesando {nombre_exp} ===")
    archivos_all, tiempos_all = obtener_archivos(ruta_exp, dominio)
    if archivos_all is None:
        print("No se encontraron archivos.")
        return
    archivos, tiempos = filtrar_por_fecha(archivos_all, tiempos_all, start_date, end_date, step_hours)
    if len(archivos) < 2:
        print("No hay suficientes archivos en el período.")
        return

    # Precalcular precipitación, centros y viento
    precip_list = []
    centros = []      # lista de (lon, lat)
    viento_data = []  # lista de (u, v, lats, lons)
    
    for i, arch in enumerate(archivos):
        path = os.path.join(ruta_exp, arch)
        precip_list.append(obtener_precip_acum(path))
        z, lats, lons = obtener_geopotencial_500(path)
        
        # Usar el centro anterior para guiar la búsqueda (evita saltos)
        if i == 0:
            lon_c, lat_c = encontrar_minimo(z, lats, lons, np.nan, np.nan,
                                            lon_min, lon_max, lat_min, lat_max, radio=2.0)
        else:
            lon_prev, lat_prev = centros[-1]
            lon_c, lat_c = encontrar_minimo(z, lats, lons, lon_prev, lat_prev,
                                            lon_min, lon_max, lat_min, lat_max, radio=2.0)
        centros.append((lon_c, lat_c))
        
        u, v, lats_v, lons_v = obtener_viento_nivel(path, nivel_viento)
        viento_data.append((u, v, lats_v, lons_v))
        print(f"  {tiempos[i]}: centro = ({lon_c:.2f}, {lat_c:.2f})")
    
    # Filtrar saltos grandes: si la distancia entre centros consecutivos > 4°
    for i in range(1, len(centros)):
        if not np.isnan(centros[i][0]) and not np.isnan(centros[i-1][0]):
            lon0, lat0 = centros[i-1]
            lon1, lat1 = centros[i]
            dist = math.hypot(lon1 - lon0, lat1 - lat0)
            if dist > 4.0:
                print(f"  Salto detectado en {tiempos[i]}: {dist:.1f}° -> usando centro anterior")
                centros[i] = centros[i-1]
    
    # Coordenadas del dominio (usar el primer archivo)
    path0 = os.path.join(ruta_exp, archivos[0])
    z0, lats_dom, lons_dom = obtener_geopotencial_500(path0)

    # ========== ANIMACIÓN GIF ==========
    fig, ax = plt.subplots(figsize=(12, 8))

    def draw_base_map(ax):
        bm = Basemap(projection='cyl',
                     llcrnrlat=lats_dom.min(), urcrnrlat=lats_dom.max(),
                     llcrnrlon=lons_dom.min(), urcrnrlon=lons_dom.max(),
                     resolution='i', ax=ax)
        bm.drawcoastlines(linewidth=0.8)
        bm.drawcountries(linewidth=0.8)
        bm.drawstates(linewidth=0.5)
        return bm

    n_frames = len(archivos)

    def animate(i):
        ax.clear()
        bm = draw_base_map(ax)
        x_map, y_map = bm(lons_dom, lats_dom)
        # Precipitación acumulada
        precip = precip_list[i]
        cf = bm.contourf(x_map, y_map, precip, levels=levels_precip, cmap=cmap_precip, extend='max')
        # Viento (submuestreado)
        u, v, lats_v, lons_v = viento_data[i]
        u_sub = u[::step_quiver, ::step_quiver]
        v_sub = v[::step_quiver, ::step_quiver]
        lats_sub = lats_v[::step_quiver, ::step_quiver]
        lons_sub = lons_v[::step_quiver, ::step_quiver]
        x_q, y_q = bm(lons_sub, lats_sub)
        bm.quiver(x_q, y_q, u_sub, v_sub, scale=scale_quiver, width=width_quiver,
                  color=color_quiver, alpha=alpha_quiver, pivot='middle')
        # Trayectoria hasta el frame i
        puntos = []
        for j in range(i+1):
            lon_c, lat_c = centros[j]
            if not np.isnan(lon_c):
                puntos.append((lon_c, lat_c))
        if len(puntos) > 1:
            lons_traj, lats_traj = zip(*puntos)
            x_traj, y_traj = bm(lons_traj, lats_traj)
            ax.plot(x_traj, y_traj, 'r-', linewidth=2, label='Trayectoria DANA')
        # Posición actual
        if i < len(centros) and not np.isnan(centros[i][0]):
            x_curr, y_curr = bm(centros[i][0], centros[i][1])
            ax.plot(x_curr, y_curr, 'ro', markersize=8, label='Centro actual')
        ax.legend(loc='upper left', fontsize=8)
        ax.set_title(f"{nombre_exp} - {tiempos[i]} - Precipitación acumulada (mm)\nViento {nivel_viento} hPa (flechas)")
        return [cf]

    print("Generando GIF animado con viento...")
    anim = animation.FuncAnimation(fig, animate, frames=n_frames, interval=200, repeat=True)
    gif_filename = f"Precip_trayectoria_viento_{nombre_exp}.gif"
    anim.save(gif_filename, writer='pillow', fps=2)
    plt.close(fig)
    print(f"  Guardado: {gif_filename}")

    # ========== ÚLTIMO FRAME ESTÁTICO ==========
    print("Guardando último frame estático...")
    fig_last, ax_last = plt.subplots(figsize=(12, 8))
    bm_last = draw_base_map(ax_last)
    x_map_last, y_map_last = bm_last(lons_dom, lats_dom)
    precip_last = precip_list[-1]
    cf_last = bm_last.contourf(x_map_last, y_map_last, precip_last, levels=levels_precip, cmap=cmap_precip, extend='max')
    cbar = plt.colorbar(cf_last, ax=ax_last, orientation='horizontal', pad=0.05, label='Precipitación acumulada (mm)')
    
    """
    # Viento del último frame
    u_last, v_last, lats_v_last, lons_v_last = viento_data[-1]
    u_sub_last = u_last[::step_quiver, ::step_quiver]
    v_sub_last = v_last[::step_quiver, ::step_quiver]
    lats_sub_last = lats_v_last[::step_quiver, ::step_quiver]
    lons_sub_last = lons_v_last[::step_quiver, ::step_quiver]
    x_q_last, y_q_last = bm_last(lons_sub_last, lats_sub_last)
    bm_last.quiver(x_q_last, y_q_last, u_sub_last, v_sub_last, scale=scale_quiver,
                   width=width_quiver, color=color_quiver, alpha=alpha_quiver, pivot='middle')
    """
    # Trayectoria completa
    puntos_totales = []
    for j in range(len(centros)):
        lon_c, lat_c = centros[j]
        if not np.isnan(lon_c):
            puntos_totales.append((lon_c, lat_c))
    if len(puntos_totales) > 1:
        lons_traj_total, lats_traj_total = zip(*puntos_totales)
        x_traj_total, y_traj_total = bm_last(lons_traj_total, lats_traj_total)
        ax_last.plot(x_traj_total, y_traj_total, 'r-', linewidth=2, label='Trayectoria DANA')
    if not np.isnan(centros[-1][0]):
        x_end, y_end = bm_last(centros[-1][0], centros[-1][1])
        ax_last.plot(x_end, y_end, 'ro', markersize=8, label='Centro final')
    ax_last.legend(loc='upper left', fontsize=8)
    ax_last.set_title(f"{nombre_exp} - Precipitación acumulada total y trayectoria\nViento {nivel_viento} hPa (flechas) - {tiempos[-1]}")
    fig_last.savefig(f"Precip_trayectoria_viento_{nombre_exp}_final.png", dpi=150, bbox_inches='tight')
    plt.close(fig_last)
    print(f"  Guardado: Precip_trayectoria_viento_{nombre_exp}_final.png")

# ==================== EJECUCIÓN ====================
generar_animacion_y_estatico(ruta_exp1, "EXP_001")
generar_animacion_y_estatico(ruta_exp2, "EXP_002")
print("\nProceso completado.")