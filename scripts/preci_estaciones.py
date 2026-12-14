# -*- coding: utf-8 -*-
"""
Created on Thu May 14 11:19:34 2026

@author: Pablo
"""


"""
Genera mapas de precipitación acumulada diaria (días 11, 12, 13) y total
(11+12+13) para los experimentos EXP_001 y EXP_002 (dominio d02).
Sobre cada mapa se marcan las estaciones indicadas con el valor de precipitación.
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
dominio = "d02"

# Coordenadas de las estaciones (lat, lon) y su identificador
estaciones = {
    # Estaciones Originales
    "7228":  {"lat": 37.9515, "lon": -1.2312}, # Alcantarilla, Base Aérea
    "8025":  {"lat": 38.3729, "lon": -0.4907}, # Alicante
    "6325O": {"lat": 36.8439, "lon": -2.3700}, # Almería Aeropuerto
    "6307X": {"lat": 36.9922, "lon": -2.8931}, # Láujar de Andarax
    "7244X": {"lat": 38.0856, "lon": -0.9465}, # Orihuela
    "8057C": {"lat": 38.8415, "lon": -0.1187}, # Pego
    "7031":  {"lat": 37.7750, "lon": -0.8122}, # San Javier Aeropuerto
    
    # Nuevas estaciones (Almería)
    "6302A": {"lat": 37.1425, "lon": -2.7772}, # Abla
    "6364X": {"lat": 37.3886, "lon": -2.1494}, # Albox
    "6340X": {"lat": 37.1840, "lon": -1.8170}, # Garrucha
    
    # Nuevas estaciones (Murcia y Alicante)
    "7080X": {"lat": 38.1886, "lon": -1.8916}, # Moratalla
    "8059C": {"lat": 38.7054, "lon": -0.4743}, # Alcoy

    # Nueva estación (Granada)
    "5047E": {"lat": 37.4833, "lon": -2.7667}  # Baza
}

# Días a procesar: (fecha_inicio, fecha_fin, etiqueta)
dias = [
    ("2019-09-11 00:00:00", "2019-09-12 00:00:00", "11"),
    ("2019-09-12 00:00:00", "2019-09-13 00:00:00", "12"),
    ("2019-09-13 00:00:00", "2019-09-14 00:00:00", "13")
]
# Total acumulado de los tres días
total_label = "total"

# Niveles de color para la precipitación (mm)
levels = np.linspace(0, 200, 21)  # hasta 200 mm 
cmap = "Blues"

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

def obtener_precip_acum(archivo_path):
    nc = Dataset(archivo_path, 'r')
    rainc = getvar(nc, "RAINC")
    rainnc = getvar(nc, "RAINNC")
    precip = rainc + rainnc
    nc.close()
    return to_np(precip)

def encontrar_indice_mas_cercano(lats_2d, lons_2d, lon_target, lat_target):
    dist = (lons_2d - lon_target)**2 + (lats_2d - lat_target)**2
    iy, ix = np.unravel_index(np.argmin(dist), dist.shape)
    return iy, ix

def precip_en_punto(archivos, ruta, fecha_inicio, fecha_fin, lats_2d, lons_2d, estaciones):
    """
    Calcula la precipitación acumulada entre fecha_inicio y fecha_fin
    y devuelve un diccionario con los valores en las estaciones.
    """
    # Encontrar índices de los archivos de inicio y fin
    archivos_list, tiempos = obtener_archivos(ruta, dominio)
    if archivos_list is None:
        return None, None
    idx_start = None
    idx_end = None
    for i, t in enumerate(tiempos):
        if t == fecha_inicio:
            idx_start = i
        if t == fecha_fin:
            idx_end = i
    if idx_start is None or idx_end is None:
        print(f"  Fechas no encontradas: {fecha_inicio} - {fecha_fin}")
        return None, None
    # Precipitación al inicio y al final
    path_start = os.path.join(ruta, archivos_list[idx_start])
    path_end = os.path.join(ruta, archivos_list[idx_end])
    p_start = obtener_precip_acum(path_start)
    p_end = obtener_precip_acum(path_end)
    precip_acum = p_end - p_start
    # Valores en las estaciones
    valores = {}
    for id_est, coord in estaciones.items():
        iy, ix = encontrar_indice_mas_cercano(lats_2d, lons_2d, coord["lon"], coord["lat"])
        valores[id_est] = precip_acum[iy, ix]
    return precip_acum, valores

def get_lat_lon_domain(ruta, dominio):
    archivos, _ = obtener_archivos(ruta, dominio)
    if archivos is None:
        return None, None
    nc0 = Dataset(os.path.join(ruta, archivos[0]), 'r')
    slp0 = getvar(nc0, "slp")
    lats, lons = latlon_coords(slp0)
    nc0.close()
    return to_np(lats), to_np(lons)

def dibujar_mapa(ax, data, titulo, estaciones_valores, lats, lons):
    """Dibuja el mapa base, la precipitación y los puntos de estación."""
    bm = Basemap(projection='cyl',
                 llcrnrlat=lats.min(), urcrnrlat=lats.max(),
                 llcrnrlon=lons.min(), urcrnrlon=lons.max(),
                 resolution='i', ax=ax)
    bm.drawcoastlines(linewidth=0.6)
    bm.drawcountries(linewidth=0.6)
    bm.drawstates(linewidth=0.4)
    x, y = bm(lons, lats)
    cf = bm.contourf(x, y, data, levels=levels, cmap=cmap, extend='max')
    
    # Marcar estaciones y escribir valores exactos
    for id_est, val in estaciones_valores.items():
        lon_est = estaciones[id_est]["lon"]
        lat_est = estaciones[id_est]["lat"]
        xp, yp = bm(lon_est, lat_est)
        
        # Dibujar punto rojo
        ax.plot(xp, yp, 'ro', markersize=5, markeredgecolor='black', zorder=5)
        
        # Etiqueta con el valor exacto extraído de la rejilla 
        ax.annotate(f"{val:.1f}", 
                    xy=(xp, yp), 
                    xytext=(0, 6), # Desplazado 6 píxeles hacia arriba
                    textcoords="offset points",
                    color='black', fontsize=9, fontweight='bold', ha='center',
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.7, edgecolor='none'),
                    zorder=6)
        
    ax.set_title(titulo)
    return cf

# ==================== PROCESAMIENTO PRINCIPAL ====================
# Obtener coordenadas de la malla d02 (usar EXP_001)
lats_d02, lons_d02 = get_lat_lon_domain(ruta_exp1, dominio)
if lats_d02 is None:
    print("No se pudo obtener el dominio.")
    exit()

# Para cada experimento
for ruta, nombre_exp in [(ruta_exp1, "EXP_001"), (ruta_exp2, "EXP_002")]:
    print(f"\nProcesando {nombre_exp}...")
    # Diccionario para almacenar los resultados diarios (para el total)
    acum_diario = []
    
    # Procesar cada día individual
    for start, end, label in dias:
        print(f"  Día {label}: {start} - {end}")
        precip_field, valores = precip_en_punto([], ruta, start, end, lats_d02, lons_d02, estaciones)
        if precip_field is None:
            continue
        # Guardar el campo para luego acumular
        acum_diario.append(precip_field)
        # Crear figura
        fig, ax = plt.subplots(figsize=(8, 6))
        cf = dibujar_mapa(ax, precip_field, f"{nombre_exp} - Precipitación día {label} (mm)", valores, lats_d02, lons_d02)
        cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label='Precipitación (mm)')
        plt.tight_layout()
        filename = f"precip_diario_{nombre_exp}_d02_{label}.png"
        plt.savefig(filename, dpi=150)
        plt.close()
        print(f"    Guardado: {filename}")
    
    # Total acumulado de los tres días
    if len(acum_diario) == 3:
        total_field = acum_diario[0] + acum_diario[1] + acum_diario[2]
        # Recalcular valores en estaciones para el total
        # (podríamos sumar los valores diarios, pero es más exacto tomar la diferencia entre 11-00 y 14-00)
        # Usamos directamente los archivos de inicio y fin del total
        start_total = "2019-09-11 00:00:00"
        end_total   = "2019-09-14 00:00:00"
        _, valores_total = precip_en_punto([], ruta, start_total, end_total, lats_d02, lons_d02, estaciones)
        if valores_total is not None:
            fig, ax = plt.subplots(figsize=(8, 6))
            cf = dibujar_mapa(ax, total_field, f"{nombre_exp} - Precipitación total (días 11+12+13) [mm]", valores_total, lats_d02, lons_d02)
            cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label='Precipitación (mm)')
            plt.tight_layout()
            filename = f"precip_total_{nombre_exp}_d02.png"
            plt.savefig(filename, dpi=150)
            plt.close()
            print(f"  Guardado: {filename}")

print("\nProceso completado.")