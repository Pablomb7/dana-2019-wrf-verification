# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 18:53:48 2026

@author: Pablo
"""


"""
Comparación de mallas (d02 - d01) para EXP_001 y EXP_002
Período: 11-09-2019 00:00 a 15-09-2019 00:00 (incluye día 14 completo)
Precipitación total, humedad específica 850 hPa, humedad relativa y viento 10 m.
"""

import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from mpl_toolkits.basemap import Basemap
from wrf import to_np, getvar, interplevel, latlon_coords
from scipy.interpolate import griddata
import warnings
from dana_verif import config as cfg  # data paths: see config.example.yaml
warnings.filterwarnings("ignore")

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
dominio_fino = "d02"
dominio_grueso = "d01"
start_date = "2019-09-11 00:00:00"
end_date   = "2019-09-15 00:00:00"  
step_hours = 1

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
        print(f" No se encontraron archivos para {dominio} en {ruta}")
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

def filtrar_y_submuestrear(archivos, tiempos, start_date_str, end_date_str, step_hours):
    start_idx = None
    end_idx = None
    for i, t in enumerate(tiempos):
        if t >= start_date_str and start_idx is None:
            start_idx = i
        if t > end_date_str and end_idx is None:
            end_idx = i - 1
            break
    if start_idx is None:
        start_idx = 0
    if end_idx is None:
        end_idx = len(archivos) - 1
    indices = list(range(start_idx, end_idx + 1, step_hours))
    archivos_f = [archivos[i] for i in indices]
    tiempos_f = [tiempos[i] for i in indices]
    print(f"  Periodo {start_date_str} a {end_date_str}: {len(archivos_f)} archivos (cada {step_hours}h)")
    return archivos_f, tiempos_f, indices

def read_variable_simple(archivo_path, var_name):
    nc = Dataset(archivo_path, 'r')
    try:
        if var_name == "precip":
            rainc = getvar(nc, "RAINC")
            rainnc = getvar(nc, "RAINNC")
            data = rainc + rainnc
        elif var_name == "QV850":
            qv = getvar(nc, "QVAPOR")
            p = getvar(nc, "pressure")
            data = interplevel(qv, p, 850) * 1000
        elif var_name == "rh":
            qv = getvar(nc, "QVAPOR")
            tk = getvar(nc, "tk")
            p = getvar(nc, "pressure")
            p_pa = p * 100
            nivel = 15
            qv_n = qv[nivel, :, :]
            tk_n = tk[nivel, :, :]
            p_n = p_pa[nivel, :, :]
            tc_n = tk_n - 273.15
            es = 611.2 * np.exp(17.67 * tc_n / (tc_n + 243.5))
            e = qv_n * p_n / (0.622 + qv_n)
            rh = (e / es) * 100
            rh = np.clip(rh, 0, 100)
            data = rh
        elif var_name == "wind":
            u = getvar(nc, "U10")
            v = getvar(nc, "V10")
            data = np.sqrt(u**2 + v**2)
        else:
            data = None
    except Exception as e:
        print(f"Error leyendo {var_name} en {archivo_path}: {e}")
        data = None
    nc.close()
    return data

def interpolar_d01_a_d02(d01_data, lons_d01, lats_d01, lons_d02, lats_d02):
    d01_flat = d01_data.flatten()
    lons_flat = lons_d01.flatten()
    lats_flat = lats_d01.flatten()
    mask = ~np.isnan(d01_flat)
    points = np.column_stack((lons_flat[mask], lats_flat[mask]))
    values = d01_flat[mask]
    grid_x, grid_y = np.meshgrid(lons_d02[0, :], lats_d02[:, 0])
    interp = griddata(points, values, (grid_x, grid_y), method='linear')
    return interp

def calcular_diferencia_exp(ruta_exp, nombre_exp):
    print(f"\nProcesando {nombre_exp}...")
    archivos_d01_all, tiempos_d01_all = obtener_archivos(ruta_exp, dominio_grueso)
    archivos_d02_all, tiempos_d02_all = obtener_archivos(ruta_exp, dominio_fino)
    if archivos_d01_all is None or archivos_d02_all is None:
        print(f"  Error: no se encontraron archivos para {nombre_exp}")
        return None

    # Filtrar por período y submuestrear
    archivos_d01, tiempos_d01, _ = filtrar_y_submuestrear(archivos_d01_all, tiempos_d01_all, start_date, end_date, step_hours)
    archivos_d02, tiempos_d02, _ = filtrar_y_submuestrear(archivos_d02_all, tiempos_d02_all, start_date, end_date, step_hours)

    if len(archivos_d01) == 0 or len(archivos_d02) == 0:
        print(f"  No hay archivos en el período especificado para {nombre_exp}")
        return None

    # Coordenadas (usar primer archivo del período)
    nc_d01 = Dataset(os.path.join(ruta_exp, archivos_d01[0]), 'r')
    slp_d01 = getvar(nc_d01, "slp")
    lats_d01, lons_d01 = latlon_coords(slp_d01)
    nc_d01.close()
    nc_d02 = Dataset(os.path.join(ruta_exp, archivos_d02[0]), 'r')
    slp_d02 = getvar(nc_d02, "slp")
    lats_d02, lons_d02 = latlon_coords(slp_d02)
    nc_d02.close()
    lats_d02 = to_np(lats_d02)
    lons_d02 = to_np(lons_d02)

    # ---- 1. Precipitación total en el período ----
    print("  Precipitación total...")
    p_start_d01 = read_variable_simple(os.path.join(ruta_exp, archivos_d01[0]), "precip")
    p_end_d01   = read_variable_simple(os.path.join(ruta_exp, archivos_d01[-1]), "precip")
    total_d01 = p_end_d01 - p_start_d01
    p_start_d02 = read_variable_simple(os.path.join(ruta_exp, archivos_d02[0]), "precip")
    p_end_d02   = read_variable_simple(os.path.join(ruta_exp, archivos_d02[-1]), "precip")
    total_d02 = p_end_d02 - p_start_d02
    total_d01_interp = interpolar_d01_a_d02(to_np(total_d01), to_np(lons_d01), to_np(lats_d01), lons_d02, lats_d02)
    diff_precip = to_np(total_d02) - total_d01_interp

    # ---- 2. Humedad específica media ----
    print("  Humedad específica 850 hPa...")
    qv850_d01_list = [to_np(read_variable_simple(os.path.join(ruta_exp, a), "QV850")) for a in archivos_d01 if read_variable_simple(os.path.join(ruta_exp, a), "QV850") is not None]
    qv850_d02_list = [to_np(read_variable_simple(os.path.join(ruta_exp, a), "QV850")) for a in archivos_d02 if read_variable_simple(os.path.join(ruta_exp, a), "QV850") is not None]
    if qv850_d01_list and qv850_d02_list:
        qv850_mean_d01 = np.mean(qv850_d01_list, axis=0)
        qv850_mean_d02 = np.mean(qv850_d02_list, axis=0)
        diff_qv850 = qv850_mean_d02 - interpolar_d01_a_d02(qv850_mean_d01, to_np(lons_d01), to_np(lats_d01), lons_d02, lats_d02)
    else:
        diff_qv850 = None

    # ---- 3. Humedad relativa media ----
    print("  Humedad relativa...")
    rh_d01_list = [to_np(read_variable_simple(os.path.join(ruta_exp, a), "rh")) for a in archivos_d01 if read_variable_simple(os.path.join(ruta_exp, a), "rh") is not None]
    rh_d02_list = [to_np(read_variable_simple(os.path.join(ruta_exp, a), "rh")) for a in archivos_d02 if read_variable_simple(os.path.join(ruta_exp, a), "rh") is not None]
    if rh_d01_list and rh_d02_list:
        rh_mean_d01 = np.mean(rh_d01_list, axis=0)
        rh_mean_d02 = np.mean(rh_d02_list, axis=0)
        diff_rh = rh_mean_d02 - interpolar_d01_a_d02(rh_mean_d01, to_np(lons_d01), to_np(lats_d01), lons_d02, lats_d02)
    else:
        diff_rh = None

    # ---- 4. Velocidad del viento media ----
    print("  Velocidad del viento...")
    wind_d01_list = [to_np(read_variable_simple(os.path.join(ruta_exp, a), "wind")) for a in archivos_d01 if read_variable_simple(os.path.join(ruta_exp, a), "wind") is not None]
    wind_d02_list = [to_np(read_variable_simple(os.path.join(ruta_exp, a), "wind")) for a in archivos_d02 if read_variable_simple(os.path.join(ruta_exp, a), "wind") is not None]
    if wind_d01_list and wind_d02_list:
        wind_mean_d01 = np.mean(wind_d01_list, axis=0)
        wind_mean_d02 = np.mean(wind_d02_list, axis=0)
        diff_wind = wind_mean_d02 - interpolar_d01_a_d02(wind_mean_d01, to_np(lons_d01), to_np(lats_d01), lons_d02, lats_d02)
    else:
        diff_wind = None

    # ========== DIBUJAR MAPAS ==========
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(f"Diferencia (d02 - d01) en {nombre_exp} (11-14 Sep 2019)\nPositivo = más en malla fina", fontsize=12)

    def dibujar_mapa(ax, data, titulo, cmap, levels, label, extend='both'):
        bm = Basemap(projection='cyl',
                     llcrnrlat=lats_d02.min(), urcrnrlat=lats_d02.max(),
                     llcrnrlon=lons_d02.min(), urcrnrlon=lons_d02.max(),
                     resolution='i', ax=ax)
        bm.drawcoastlines(linewidth=0.6)
        bm.drawcountries(linewidth=0.6)
        bm.drawstates(linewidth=0.4)
        x, y = bm(lons_d02, lats_d02)
        cf = bm.contourf(x, y, data, levels=levels, cmap=cmap, extend=extend)
        plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label=label)
        ax.set_title(titulo)

    # Precipitación
    max_abs = max(abs(np.nanmin(diff_precip)), abs(np.nanmax(diff_precip)))
    levels_precip = np.linspace(-max_abs, max_abs, 21)
    dibujar_mapa(axes[0,0], diff_precip, "Precipitación total (mm)", "RdBu_r", levels_precip, "mm")
    # Humedad específica
    if diff_qv850 is not None:
        max_abs = max(abs(np.nanmin(diff_qv850)), abs(np.nanmax(diff_qv850)))
        levels_q = np.linspace(-max_abs, max_abs, 21)
        dibujar_mapa(axes[0,1], diff_qv850, "Humedad específica 850 hPa (g/kg)", "RdBu_r", levels_q, "g/kg")
    else:
        axes[0,1].text(0.5,0.5,"No disponible", ha='center')
    # Humedad relativa
    if diff_rh is not None:
        max_abs = max(abs(np.nanmin(diff_rh)), abs(np.nanmax(diff_rh)))
        levels_rh = np.linspace(-max_abs, max_abs, 21)
        dibujar_mapa(axes[1,0], diff_rh, "Humedad relativa (%)", "RdBu_r", levels_rh, "%")
    else:
        axes[1,0].text(0.5,0.5,"No disponible", ha='center')
    # Viento
    if diff_wind is not None:
        max_abs = max(abs(np.nanmin(diff_wind)), abs(np.nanmax(diff_wind)))
        levels_wind = np.linspace(-max_abs, max_abs, 21)
        dibujar_mapa(axes[1,1], diff_wind, "Velocidad viento 10 m (m/s)", "RdBu_r", levels_wind, "m/s")
    else:
        axes[1,1].text(0.5,0.5,"No disponible", ha='center')

    plt.tight_layout()
    outfile = f"diferencia_mallas_{nombre_exp}_11-14Sep.png"
    plt.savefig(outfile, dpi=150)
    plt.close()
    print(f"  Guardado: {outfile}")

# ==================== EJECUCIÓN ====================
calcular_diferencia_exp(ruta_exp1, "EXP_001")
calcular_diferencia_exp(ruta_exp2, "EXP_002")
print("\nProceso completado.")