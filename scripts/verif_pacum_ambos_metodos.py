# -*- coding: utf-8 -*-
"""
Mapa de Diferencia Espacial (Bias): WRF (EXP_001 y EXP_002) - AEMET
Acumulado total del episodio DANA (11 al 13 de septiembre)

"""

import os
import glob
import re
import numpy as np
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, to_np
from scipy.interpolate import griddata
import contextily as cx
from dana_verif import config as cfg  # data paths: see config.example.yaml


# 1. CONFIGURACIÓN Y RUTAS

ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)

ruta_base = str(cfg.AEMET_DIR)
ruta_aemet = os.path.join(ruta_base, "sfcan20190101a20191231_rot_mask.nc")
archivo_geojson = os.path.join(ruta_base, "spain-provinces.geojson")
dominio = "d02"

lon_min, lon_max = -3.0, 2.0
lat_min, lat_max = 36.0, 39.5

# 2. CARGA DE LA REJILLA DE AEMET 

print("Cargando y recortando la rejilla de AEMET...")
ds_aemet = xr.open_dataset(ruta_aemet).set_coords(['lat', 'lon']).squeeze('height', drop=True)
mascara = (ds_aemet.lon >= lon_min) & (ds_aemet.lon <= lon_max) & (ds_aemet.lat >= lat_min) & (ds_aemet.lat <= lat_max)
ds_recortado = ds_aemet.where(mascara, drop=True)

glon_aemet = ds_recortado.lon.values
glat_aemet = ds_recortado.lat.values

print("Calculando acumulado total de AEMET (días 11, 12, 13)...")
aemet_total = ds_recortado['precipitation'].sel(time=slice('2019-09-11', '2019-09-13')).sum(dim='time', skipna=False).compute().values


# 3. FUNCIONES AUXILIARES PARA WRF

def obtener_archivos(ruta, dom):
    archivos = glob.glob(os.path.join(ruta, f"wrfout_{dom}*"))
    archivos.sort()
    tiempos = []
    for f in archivos:
        match = re.search(r'(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})', f)
        if match:
            tiempos.append(f"{match.group(1)} {match.group(2)}:{match.group(3)}:{match.group(4)}")
    return archivos, tiempos

def obtener_precip_acum(archivo_path):
    nc = Dataset(archivo_path, 'r')
    precip = getvar(nc, "RAINC") + getvar(nc, "RAINNC")
    nc.close()
    return to_np(precip)

def calcular_diferencia(ruta_exp, nombre_exp):
    print(f"\nProcesando {nombre_exp}...")
    archivos_wrf, tiempos_wrf = obtener_archivos(ruta_exp, dominio)
    
    # Extraer coordenadas WRF
    nc0 = Dataset(archivos_wrf[0], 'r')
    lats_wrf, lons_wrf = to_np(latlon_coords(getvar(nc0, "slp"))[0]), to_np(latlon_coords(getvar(nc0, "slp"))[1])
    nc0.close()
    puntos_wrf = np.c_[lons_wrf.ravel(), lats_wrf.ravel()]
    
    # Restamos el final (día 14 a las 00:00) menos el principio (día 11 a las 00:00)
    idx_start = tiempos_wrf.index("2019-09-11 00:00:00")
    idx_end = tiempos_wrf.index("2019-09-14 00:00:00")
    
    wrf_total = obtener_precip_acum(archivos_wrf[idx_end]) - obtener_precip_acum(archivos_wrf[idx_start])
    
    # Interpolar WRF a la resolución de AEMET
    wrf_regridded = griddata(puntos_wrf, wrf_total.ravel(), (glon_aemet, glat_aemet), method='linear', fill_value=0)
    
    # Diferencia = Modelo - Observación
    diferencia = wrf_regridded - aemet_total
    diferencia = np.where(~np.isnan(aemet_total), diferencia, np.nan)
    
    return diferencia


# 4. CALCULAR DIFERENCIAS Y ESCALA COMÚN

print("\n" + "="*60)
print("CALCULANDO DIFERENCIAS PARA AMBOS EXPERIMENTOS")
print("="*60)

dif_exp1 = calcular_diferencia(ruta_exp1, "EXP_001")
dif_exp2 = calcular_diferencia(ruta_exp2, "EXP_002")

# Calcular el máximo absoluto común para la escala de colores
max_abs = max(np.nanmax(np.abs(dif_exp1)), np.nanmax(np.abs(dif_exp2)))
levels = np.linspace(-max_abs, max_abs, 21)
print(f"\nEscala común: ±{max_abs:.1f} mm")


# 5. GENERAR SUBPLOT CON AMBOS MAPAS

print("Generando subplot con ambos mapas...")
provincias = gpd.read_file(archivo_geojson)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle('Diferencia Precipitación Total (11-13 Sep): WRF - ROCIO', fontsize=16, fontweight='bold')

# Función para dibujar cada submapa
def dibujar_mapa(ax, diferencia, titulo):
    cf = ax.contourf(glon_aemet, glat_aemet, diferencia, levels=levels, cmap='RdBu', extend='both', alpha=0.85)
    cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.CartoDB.Positron, zoom=8)
    provincias.boundary.plot(ax=ax, color='black', linewidth=1, zorder=4)
    ax.set_title(titulo, fontsize=12, fontweight='bold')
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.axis('off')
    return cf

# Dibujar EXP_001
dibujar_mapa(ax1, dif_exp1, 'EXP_001 - ROCIO')

# Dibujar EXP_002
cf2 = dibujar_mapa(ax2, dif_exp2, 'EXP_002 - ROCIO')

# Añadir una única barra de color común
cbar = fig.colorbar(cf2, ax=[ax1, ax2], orientation='horizontal', pad=0.05, fraction=0.046)
cbar.set_label('Diferencia de Precipitación (mm) [Negativo: Subestimación | Positivo: Sobrestimación]', fontweight='bold')

plt.tight_layout()
plt.savefig('Mapa_Diferencia_Ambos_Experimentos.png', dpi=200, bbox_inches='tight')
plt.close()

print("\n¡Proceso terminado con éxito!")
print("Archivo guardado: Mapa_Diferencia_Ambos_Experimentos.png")