# -*- coding: utf-8 -*-
"""
Genera mapas de precipitación diaria (días 11, 12 y 13) y total acumulado
(11-13 septiembre) a partir de la rejilla ROCIO de AEMET.
Los observatorios muestran la precipitación diaria en los mapas diarios
y la precipitación total acumulada en el mapa del episodio.
"""

import os
import json
import xarray as xr
import matplotlib.pyplot as plt
import geopandas as gpd
import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
import contextily as cx
from dana_verif import config as cfg  # data paths: see config.example.yaml


# 1. RUTAS Y CONFIGURACIÓN

ruta_base = str(cfg.AEMET_DIR)
ruta_estaciones = os.path.join(ruta_base, 'estaciones')
archivo_nc = os.path.join(ruta_base, 'sfcan20190101a20191231_rot_mask.nc')
archivo_geojson = os.path.join(ruta_base, 'spain-provinces.geojson')

lon_min, lon_max = -3.0, 2.0
lat_min, lat_max = 36.0, 39.5
fechas_dana = ['2019-09-11', '2019-09-12', '2019-09-13']


# 2. COORDENADAS DE LAS ESTACIONES

coordenadas_estaciones = {
    "7228":  {"lat": 37.9515, "lon": -1.2312}, # Alcantarilla
    "8025":  {"lat": 38.3729, "lon": -0.4907}, # Alicante
    "6325O": {"lat": 36.8439, "lon": -2.3700}, # Almería Aeropuerto
    "6307X": {"lat": 36.9922, "lon": -2.8931}, # Láujar de Andarax
    "7244X": {"lat": 38.0856, "lon": -0.9465}, # Orihuela
    "8057C": {"lat": 38.8415, "lon": -0.1187}, # Pego
    "7031":  {"lat": 37.7750, "lon": -0.8122}, # San Javier
    "6302A": {"lat": 37.1425, "lon": -2.7772}, # Abla
    "6364X": {"lat": 37.3886, "lon": -2.1494}, # Albox
    "6340X": {"lat": 37.1840, "lon": -1.8170}, # Garrucha
    "7080X": {"lat": 38.1886, "lon": -1.8916}, # Moratalla
    "8059C": {"lat": 38.7054, "lon": -0.4743}, # Alcoy
    #"5047E": {"lat": 37.4906, "lon": -2.7733}, # Baza
}

def obtener_datos_estaciones(directorio, fechas):
    """
    Devuelve la precipitación total acumulada para las fechas dadas (lista de strings YYYY-MM-DD).
    Para un solo día, devuelve la precipitación diaria.
    """
    puntos_estaciones = []
    for fichero in os.listdir(directorio):
        if not fichero.endswith(".txt"):
            continue
        ruta_fichero = os.path.join(directorio, fichero)
        try:
            with open(ruta_fichero, 'r', encoding='utf-8-sig') as f:
                datos = json.load(f)
        except UnicodeDecodeError:
            try:
                with open(ruta_fichero, 'r', encoding='latin1') as f:
                    datos = json.load(f)
            except Exception as e:
                print(f" [!] Fallo al leer {fichero}: {e}")
                continue
        except Exception as e:
            print(f" [!] Error en {fichero}: {e}")
            continue
        
        suma_precip = 0
        indicativo = None
        nombre = ""
        for dia in datos:
            if indicativo is None and 'indicativo' in dia:
                indicativo = dia['indicativo'].strip()
                nombre = dia.get('nombre', '').strip()
            if dia.get('fecha') in fechas:
                val_prec = str(dia.get('prec', '0')).strip().replace(',', '.')
                if val_prec == 'Ip':
                    val_prec = '0.1'
                elif val_prec == '' or val_prec.lower() == 'acum':
                    val_prec = '0'
                try:
                    suma_precip += float(val_prec)
                except ValueError:
                    print(f" [!] Dato inválido en {fichero}: {val_prec}")
        if indicativo in coordenadas_estaciones:
            lat = coordenadas_estaciones[indicativo]['lat']
            lon = coordenadas_estaciones[indicativo]['lon']
            puntos_estaciones.append({
                'lat': lat, 'lon': lon, 'valor': round(suma_precip, 1), 'nombre': nombre
            })
        else:
            print(f" [!] Indicativo '{indicativo}' no registrado")
    return puntos_estaciones


# 3. CARGA DE DATOS DE REJILLA

provincias = gpd.read_file(archivo_geojson)
ds = xr.open_dataset(archivo_nc).set_coords(['lat', 'lon']).squeeze('height', drop=True)
mascara = (ds.lon >= lon_min) & (ds.lon <= lon_max) & (ds.lat >= lat_min) & (ds.lat <= lat_max)
ds_recortado = ds.where(mascara, drop=True)
coords_lon, coords_lat = ds_recortado.lon.values, ds_recortado.lat.values

grid_lon = np.linspace(lon_min, lon_max, 400)
grid_lat = np.linspace(lat_min, lat_max, 400)
glon, glat = np.meshgrid(grid_lon, grid_lat)


# 4. CALCULAR EL MÁXIMO GLOBAL 

print("\nCalculando máximo global de precipitación...")
vmax_global = 0

# Máximo del total acumulado
datos_total = ds_recortado['precipitation'].sel(time=slice('2019-09-11', '2019-09-13')).sum(dim='time', skipna=False).compute()
vmax_global = max(vmax_global, float(datos_total.max().values))

# Máximos de los días individuales
for fecha in fechas_dana:
    datos_dia = ds_recortado['precipitation'].sel(time=fecha).squeeze().compute()
    vmax_global = max(vmax_global, float(datos_dia.max().values))

print(f"Máximo global del episodio: {vmax_global:.1f} mm")


# 5. FUNCIÓN DE MAPA 

def crear_mapa(precip_data, titulo, nombre_archivo, estaciones):
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Interpolación
    m = ~np.isnan(precip_data.values)
    p_lon, p_lat, v = coords_lon[m], coords_lat[m], precip_data.values[m]
    g_suave = griddata((p_lon, p_lat), v, (glon, glat), method='linear')
    g_exp = griddata((p_lon, p_lat), v, (glon, glat), method='nearest')
    grid_interp = np.where(np.isnan(g_suave), g_exp, g_suave)
    
    tree = cKDTree(np.c_[p_lon, p_lat])
    dist, _ = tree.query(np.c_[glon.ravel(), glat.ravel()])
    grid_final = np.where(dist.reshape(glon.shape) < 0.10, grid_interp, np.nan)

    # Niveles fijos basados en el máximo global
    levels = np.linspace(0, vmax_global, 11)
    cf = ax.contourf(glon, glat, grid_final, levels=levels, cmap='Blues', extend='max', alpha=0.8)
    cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.CartoDB.Positron, zoom=8)
    provincias.boundary.plot(ax=ax, color='black', linewidth=1, zorder=3)

    # Añadir estaciones
    for est in estaciones:
        ax.plot(est['lon'], est['lat'], 'ro', markersize=5, zorder=5)
        ax.text(est['lon'], est['lat'] + 0.03, f"{est['valor']}", 
                color='black', fontsize=9, fontweight='bold', ha='center',
                bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

    ax.set_title(titulo, fontsize=16, fontweight='bold')
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.axis('off')
    plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.04, label='Precipitación (mm)')
    plt.savefig(nombre_archivo, dpi=200, bbox_inches='tight')
    plt.close(fig)


# 6. GENERAR MAPAS DIARIOS Y TOTAL

print("\nGenerando mapas...")

# Mapa del total acumulado (11-13 septiembre)
estaciones_total = obtener_datos_estaciones(ruta_estaciones, fechas_dana)
crear_mapa(datos_total, 'Precipitación Total DANA (11-13 Sep 2019)', 
           'Mapa_Total_DANA_Estaciones.png', estaciones_total)

# Mapas diarios (precipitación de un solo día)
for fecha in fechas_dana:
    datos_dia = ds_recortado['precipitation'].sel(time=fecha).squeeze().compute()
    estaciones_dia = obtener_datos_estaciones(ruta_estaciones, [fecha])
    fecha_label = fecha.split('-')[2] + '-' + fecha.split('-')[1]  # ej: "11-09"
    titulo = f'Precipitación {fecha_label} de septiembre de 2019'
    nombre = f'Mapa_Diario_{fecha}.png'
    crear_mapa(datos_dia, titulo, nombre, estaciones_dia)
    print(f"  Guardado: {nombre}")

print(f"\nGuardado: Mapa_Total_DANA_Estaciones.png")