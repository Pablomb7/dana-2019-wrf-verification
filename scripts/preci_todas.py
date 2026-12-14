# -*- coding: utf-8 -*-
"""
Mapas de precipitación acumulada diaria (días 11, 12 y 13) y total del episodio
(11-13 de septiembre). 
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

def read_variable(archivo_path, var_name):
    """Lee una variable de un archivo WRF."""
    nc = Dataset(archivo_path, 'r')
    if var_name == "precip":
        rainc = getvar(nc, "RAINC")
        rainnc = getvar(nc, "RAINNC")
        data = rainc + rainnc
    else:
        data = None
    nc.close()
    return to_np(data)

def obtener_precip_entre_fechas(ruta, dominio, start_str, end_str):
    """Devuelve la precipitación acumulada entre dos fechas."""
    archivos, tiempos = obtener_archivos(ruta, dominio)
    if archivos is None:
        return None, None, None
    idx_start = idx_end = None
    for i, t in enumerate(tiempos):
        if t == start_str:
            idx_start = i
        if t == end_str:
            idx_end = i
    if idx_start is None or idx_end is None:
        print(f"Fechas no encontradas para {dominio} en {ruta}")
        return None, None, None
    path_start = os.path.join(ruta, archivos[idx_start])
    path_end = os.path.join(ruta, archivos[idx_end])
    p_start = read_variable(path_start, "precip")
    p_end = read_variable(path_end, "precip")
    if p_start is None or p_end is None:
        return None, None, None
    # Obtener coordenadas del primer archivo
    nc = Dataset(path_start, 'r')
    lats, lons = latlon_coords(getvar(nc, "slp"))
    nc.close()
    precip = p_end - p_start
    return to_np(precip), to_np(lats), to_np(lons)

def get_basemap_fixed(ax, lats, lons):
    bm = Basemap(projection='cyl',
                 llcrnrlat=lats.min(), urcrnrlat=lats.max(),
                 llcrnrlon=lons.min(), urcrnrlon=lons.max(),
                 resolution='i', ax=ax)
    bm.drawcoastlines(linewidth=0.6)
    bm.drawcountries(linewidth=0.6)
    bm.drawstates(linewidth=0.4)
    return bm

# ==================== OBTENER COORDENADAS DE d01 y d02 ====================
archivos_d01, _ = obtener_archivos(ruta_exp1, "d01")
nc_d01 = Dataset(os.path.join(ruta_exp1, archivos_d01[0]), 'r')
slp_d01 = getvar(nc_d01, "slp")
lats_d01, lons_d01 = latlon_coords(slp_d01)
nc_d01.close()
lats_d01 = to_np(lats_d01)
lons_d01 = to_np(lons_d01)

archivos_d02, _ = obtener_archivos(ruta_exp1, "d02")
nc_d02 = Dataset(os.path.join(ruta_exp1, archivos_d02[0]), 'r')
slp_d02 = getvar(nc_d02, "slp")
lats_d02, lons_d02 = latlon_coords(slp_d02)
nc_d02.close()
lats_d02 = to_np(lats_d02)
lons_d02 = to_np(lons_d02)

# ==================== CONFIGURACIÓN DE PERIODOS ====================
periodos = [
    ("2019-09-11 00:00:00", "2019-09-12 00:00:00", "11-09"),
    ("2019-09-12 00:00:00", "2019-09-13 00:00:00", "12-09"),
    ("2019-09-13 00:00:00", "2019-09-14 00:00:00", "13-09")
]

start_total = "2019-09-11 00:00:00"
end_total   = "2019-09-14 00:00:00"

configs_global = [(ruta_exp1, "d01"), (ruta_exp1, "d02"), (ruta_exp2, "d01"), (ruta_exp2, "d02")]

# ==================== CALCULAR MÁXIMO GLOBAL DEL EPISODIO ====================
print("\nCalculando máximo global del episodio (para TODAS las figuras)...")
vmax_global = 0

# Primero, calcular el máximo de los totales acumulados
for ruta, dom in configs_global:
    precip, _, _ = obtener_precip_entre_fechas(ruta, dom, start_total, end_total)
    if precip is not None:
        max_val = np.nanmax(precip)
        if max_val > vmax_global:
            vmax_global = max_val
        print(f"  Total {('EXP_001' if ruta == ruta_exp1 else 'EXP_002')} {dom}: {max_val:.1f} mm")

# También considerar los máximos diarios (por si superan al total, aunque no debería)
for start_str, end_str, _ in periodos:
    for ruta, dom in configs_global:
        precip, _, _ = obtener_precip_entre_fechas(ruta, dom, start_str, end_str)
        if precip is not None:
            max_val = np.nanmax(precip)
            if max_val > vmax_global:
                vmax_global = max_val

print(f"\nMáximo global del episodio (para escala común): {vmax_global:.1f} mm")
levels_comun = np.linspace(0, vmax_global, 11) if vmax_global > 0 else [0, 1]

# ==================== MAPAS DIARIOS (CON ESCALA COMÚN) ====================
for start_str, end_str, label in periodos:
    print(f"\n[Figura diaria] Generando mapa para período {label}")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(f"Precipitación acumulada diaria ({label})", fontsize=16)
    configs = [
        (ruta_exp1, "d01", axes[0,0], "EXP_001 d01"),
        (ruta_exp1, "d02", axes[0,1], "EXP_001 d02"),
        (ruta_exp2, "d01", axes[1,0], "EXP_002 d01"),
        (ruta_exp2, "d02", axes[1,1], "EXP_002 d02")
    ]
    for ruta, dom, ax, titulo in configs:
        precip, _, _ = obtener_precip_entre_fechas(ruta, dom, start_str, end_str)
        if precip is None:
            ax.text(0.5, 0.5, "Datos no disponibles", ha='center', transform=ax.transAxes)
            ax.set_title(titulo)
            continue
        lats_use, lons_use = (lats_d01, lons_d01) if dom == "d01" else (lats_d02, lons_d02)
        bm = get_basemap_fixed(ax, lats_use, lons_use)
        x, y = bm(lons_use, lats_use)
        cf = bm.contourf(x, y, precip, levels=levels_comun, cmap='Blues', extend='max')
        if (ruta, dom) == (ruta_exp1, "d01"):
            plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label='mm')
        ax.set_title(titulo)
    plt.tight_layout()
    plt.savefig(f"Fig_diaria_{label}.png", dpi=150)
    plt.close()
    print(f"  Guardado: Fig_diaria_{label}.png")

# ==================== MAPA TOTAL ACUMULADO (CON LA MISMA ESCALA COMÚN) ====================
print("\n[Figura total] Generando mapa para el acumulado del episodio")

# Almacenar datos para el mapa total
precip_total_data = {}
maximos_totales = {}
coords_max_totales = {}

print("\nPrecipitación total acumulada del episodio (11-13 septiembre):")
print("-" * 60)
for ruta, dom in configs_global:
    label = f"{'EXP_001' if ruta == ruta_exp1 else 'EXP_002'} {dom}"
    precip, lats, lons = obtener_precip_entre_fechas(ruta, dom, start_total, end_total)
    if precip is not None:
        precip_total_data[label] = precip
        max_val = np.nanmax(precip)
        idx_max = np.argmax(precip)
        lon_max = lons.flat[idx_max]
        lat_max = lats.flat[idx_max]
        maximos_totales[label] = max_val
        coords_max_totales[label] = (lon_max, lat_max)
        print(f"  {label}: Máximo = {max_val:.1f} mm en (lon={lon_max:.3f}, lat={lat_max:.3f})")
    else:
        print(f"  {label}: Datos no disponibles")
print("-" * 60)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle("Precipitación acumulada total (11-13 septiembre 2019)", fontsize=16)

configs_total = [
    (ruta_exp1, "d01", axes[0,0], "EXP_001 d01"),
    (ruta_exp1, "d02", axes[0,1], "EXP_001 d02"),
    (ruta_exp2, "d01", axes[1,0], "EXP_002 d01"),
    (ruta_exp2, "d02", axes[1,1], "EXP_002 d02")
]

for ruta, dom, ax, titulo in configs_total:
    label = f"{'EXP_001' if ruta == ruta_exp1 else 'EXP_002'} {dom}"
    if label in precip_total_data:
        precip = precip_total_data[label]
        lats_use, lons_use = (lats_d01, lons_d01) if dom == "d01" else (lats_d02, lons_d02)
        bm = get_basemap_fixed(ax, lats_use, lons_use)
        x, y = bm(lons_use, lats_use)
        # Usar la misma escala común que los mapas diarios
        cf = bm.contourf(x, y, precip, levels=levels_comun, cmap='Blues', extend='max')
        
        # Marcar el máximo con una estrella roja
        lon_max, lat_max = coords_max_totales[label]
        x_max, y_max = bm(lon_max, lat_max)
        ax.plot(x_max, y_max, 'r*', markersize=12, markeredgecolor='black')
        
        if (ruta, dom) == (ruta_exp1, "d01"):
            plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label='mm')
        ax.set_title(f"{titulo}\nMáx: {maximos_totales[label]:.1f} mm", fontsize=10)
    else:
        ax.text(0.5, 0.5, "Datos no disponibles", ha='center', transform=ax.transAxes)
        ax.set_title(titulo)

plt.tight_layout()
plt.savefig("Fig_total_acumulado.png", dpi=150)
plt.close()
print("\n  Guardado: Fig_total_acumulado.png")

print("\n¡Proceso completado!")