# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 18:29:24 2026

@author: Pablo
"""

import os
import glob
import re
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from netCDF4 import Dataset
from mpl_toolkits.basemap import Basemap
from wrf import to_np, getvar, smooth2d, latlon_coords, interplevel
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
dominio = "d02"  # d01 o d02

# ==================== FUNCIONES DE LECTURA ====================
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

# Función para filtrar y submuestrear
def filtrar_y_submuestrear(archivos, tiempos, start_date_str, step_hours):
    """Filtra desde start_date y luego toma cada step_hours frames (asumiendo intervalo de 1 hora)"""
    start_idx = None
    for i, t in enumerate(tiempos):
        if t >= start_date_str:
            start_idx = i
            break
    if start_idx is None:
        print(f"  No se encontró {start_date_str}, usando desde el principio")
        start_idx = 0
    indices = list(range(start_idx, len(archivos), step_hours))
    archivos_f = [archivos[i] for i in indices]
    tiempos_f = [tiempos[i] for i in indices]
    print(f"  Filtrado: {len(archivos)} -> {len(archivos_f)} archivos (desde {tiempos_f[0]})")
    return archivos_f, tiempos_f

# ==================== FUNCIONES DE LECTURA DE VARIABLES ====================
def read_wind_components(archivo_path):
    nc = Dataset(archivo_path, 'r')
    u = getvar(nc, "U10")
    v = getvar(nc, "V10")
    nc.close()
    return u, v

def calcular_vorticidad_850(archivo_path):
    """Vorticidad relativa en 850 hPa (10^-5 s^-1)"""
    try:
        nc = Dataset(archivo_path, 'r')
        avo = getvar(nc, "avo")  # vorticidad absoluta
        p = getvar(nc, "pressure")
        avo_850 = interplevel(avo, p, 850)
        nc.close()
        return avo_850 * 1e5
    except Exception as e:
        print(f"Error en vorticidad: {e}")
        return None

def calcular_geopotencial_500(archivo_path):
    """Altura geopotencial en 500 hPa (m)"""
    try:
        nc = Dataset(archivo_path, 'r')
        z = getvar(nc, "z")
        p = getvar(nc, "pressure")
        z_500 = interplevel(z, p, 500)
        nc.close()
        return z_500
    except Exception as e:
        print(f"Error en geopotencial: {e}")
        return None

def calcular_pwat(archivo_path):
    """Agua precipitable (mm)"""
    try:
        nc = Dataset(archivo_path, 'r')
        pw = getvar(nc, "pw")
        nc.close()
        return pw
    except Exception as e:
        print(f"Error en PWAT: {e}")
        return None

def read_variable(archivo_path, var_name):
    nc = Dataset(archivo_path, 'r')
    try:
        if var_name == "slp":
            data = getvar(nc, "slp")
            data = smooth2d(data, 3, cenweight=4)
        
        elif var_name == "psfc":
            data = getvar(nc, "PSFC")  # presión en superficie (Pa) - convertir a hPa
            data = data / 100  # Pa -> hPa
            
        elif var_name == "T2":
            data = getvar(nc, "T2") - 273.15
        elif var_name == "wind":
            u = getvar(nc, "U10")
            v = getvar(nc, "V10")
            data = np.sqrt(u**2 + v**2)
        elif var_name == "wdir":
            u = getvar(nc, "U10")
            v = getvar(nc, "V10")
            data = (270 - np.arctan2(v, u) * 180 / np.pi) % 360
        elif var_name == "lh":
            data = getvar(nc, "LH")
        elif var_name == "sh":
            data = getvar(nc, "HFX")
        elif var_name == "Q2":
            data = getvar(nc, "Q2") * 1000
        elif var_name == "pblh":
            data = getvar(nc, "PBLH")
        elif var_name == "olr":
            data = getvar(nc, "OLR")
        elif var_name == "th2":
            data = getvar(nc, "TH2")
        elif var_name == "tsk":
            data = getvar(nc, "TSK") - 273.15
        elif var_name == "grdfLX":
            data = getvar(nc, "GRDFLX")
        elif var_name == "cldfra":
            try:
                cld = nc.variables['CLDFRA'][0, :, :, :]
                data = np.max(cld[20:35, :, :], axis=0)
            except Exception as e:
                print(f"Error leyendo CLDFRA: {e}")
                data = None
        elif var_name == "QV850":
            qv = getvar(nc, "QVAPOR")
            try:
                data = qv.sel(level=850) * 1000
            except:
                p = getvar(nc, "pressure")
                data = interplevel(qv, p, 850) * 1000
        elif var_name == "precip":
            rainc = getvar(nc, "RAINC")
            rainnc = getvar(nc, "RAINNC")
            data = rainc + rainnc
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
            
        elif var_name == "Q2":
            # Humedad específica a 2 metros (kg/kg) -> convertir a g/kg
            data = getvar(nc, "Q2") * 1000
            
        elif var_name == "vorticidad":
            data = calcular_vorticidad_850(archivo_path)
        elif var_name == "geopotencial":
            data = calcular_geopotencial_500(archivo_path)
        elif var_name == "pwat":
            data = calcular_pwat(archivo_path)
        else:
            data = None
    except Exception as e:
        print(f"Error en {archivo_path} con {var_name}: {e}")
        data = None
    nc.close()
    return data

def get_basemap_fixed(ax, lats, lons):
    bm = Basemap(projection='cyl',
                 llcrnrlat=lats.min(), urcrnrlat=lats.max(),
                 llcrnrlon=lons.min(), urcrnrlon=lons.max(),
                 resolution='i', ax=ax)
    bm.drawcoastlines(linewidth=0.6)
    bm.drawcountries(linewidth=0.6)
    bm.drawstates(linewidth=0.4)
    return bm

def precalcular_precipitacion(archivos, ruta_base):
    print(f"  Precalculando precipitación para {ruta_base}...")
    precip_acum = []
    for arch in archivos:
        path = os.path.join(ruta_base, arch)
        p = read_variable(path, "precip")
        precip_acum.append(p)
    precip_horaria = [precip_acum[0]]
    for i in range(1, len(archivos)):
        diff = precip_acum[i] - precip_acum[i-1]
        diff = np.maximum(diff, 0)
        precip_horaria.append(diff)
    return precip_horaria, precip_acum

# ==================== PREPARACIÓN DE DATOS ====================
print("=" * 60)
print("COMPARATIVA EXP_001 vs EXP_002")
print("=" * 60)

# Obtener archivos completos
os.chdir(ruta_exp1)
archivos1_all, tiempos1_all = obtener_archivos(ruta_exp1, dominio)
if archivos1_all is None:
    sys.exit()

archivos2_all, tiempos2_all = obtener_archivos(ruta_exp2, dominio)
if archivos2_all is None:
    sys.exit()

# Filtrar desde 2019-09-11 00:00:00 y cada 3 horas
archivos1, tiempos1 = filtrar_y_submuestrear(archivos1_all, tiempos1_all, "2019-09-11 00:00:00", 3)
archivos2, tiempos2 = filtrar_y_submuestrear(archivos2_all, tiempos2_all, "2019-09-11 00:00:00", 3)

if len(archivos1) != len(archivos2):
    n_frames = min(len(archivos1), len(archivos2))
    archivos1 = archivos1[:n_frames]
    archivos2 = archivos2[:n_frames]
    tiempos1 = tiempos1[:n_frames]
    tiempos2 = tiempos2[:n_frames]
else:
    n_frames = len(archivos1)

print(f"\n EXP_001: {len(archivos1)} archivos - Rango: {tiempos1[0]} -> {tiempos1[-1]}")
print(f" EXP_002: {len(archivos2)} archivos - Rango: {tiempos2[0]} -> {tiempos2[-1]}")

# Coordenadas
nc0 = Dataset(os.path.join(ruta_exp1, archivos1[0]), 'r')
slp0 = getvar(nc0, "slp")
lats, lons = latlon_coords(slp0)
nc0.close()

# Precipitación (necesaria para modo hourly)
precip_horaria1, precip_acum1 = precalcular_precipitacion(archivos1, ruta_exp1)
precip_horaria2, precip_acum2 = precalcular_precipitacion(archivos2, ruta_exp2)

# ==================== LISTA DE VARIABLES ====================
variables = [
    # ===== ALTA PRIORIDAD =====
    #{"name": "precip", "label": "Precipitación horaria (mm/h)", "cmap": "Blues", 
     #"levels": np.arange(0, 100, 5), "clabel": "mm/h", "data_type": "hourly"},
     
     #{"name": "psfc", "label": "Presión superficie (hPa)", "cmap": "jet", 
     #"levels": np.arange(950, 1050, 2), "clabel": "hPa", "data_type": "normal"},
    
    #{"name": "wind", "label": "Viento 10 m (m/s)", "cmap": "viridis", 
    # "levels": np.arange(0, 35, 2), "clabel": "m/s", "quiver": True, "data_type": "normal"},
    
    #{"name": "lh", "label": "Calor latente (W/m²)", "cmap": "RdBu_r", 
    # "levels": np.arange(-200, 1400, 100), "clabel": "W/m²", "data_type": "normal"},
    
    {"name": "sh", "label": "Calor sensible (W/m²)", "cmap": "RdBu_r", 
     "levels": np.arange(-200, 700, 50), "clabel": "W/m²", "data_type": "normal"},
    
    #{"name": "QV850", "label": "Humedad específica 850 hPa (g/kg)", "cmap": "YlGnBu", 
     #"levels": np.arange(0, 16, 1), "clabel": "g/kg", "data_type": "normal"},
    
    #{"name": "rh", "label": "Humedad relativa (%)", "cmap": "YlGnBu", 
     #"levels": np.arange(0, 105, 10), "clabel": "%", "data_type": "normal"},
    
    #{"name": "Q2", "label": "Humedad específica a 2 m (g/kg)", "cmap": "YlGnBu", 
    #"levels": np.arange(0, 20, 1), "clabel": "g/kg", "data_type": "normal", "quiver": True},
    
    #{"name": "cldfra", "label": "Nubes de tormenta", "cmap": "Greys", 
    # "levels": np.arange(0, 1.05, 0.1), "clabel": "fracción", "data_type": "normal"},
    
    #{"name": "vorticidad", "label": "Vorticidad 850 hPa (10⁻⁵ s⁻¹)", "cmap": "Reds", 
     #"levels": np.arange(0, 50, 5), "clabel": "10^{-5} s^{-1}", "data_type": "normal"},
    
    #{"name": "geopotencial", "label": "Geopotencial 500 hPa (m)", "cmap": "viridis", 
     #"levels": np.arange(5000, 6200, 25), "clabel": "m", "data_type": "normal"},
    
    #{"name": "pwat", "label": "Agua precipitable (mm)", "cmap": "Blues", 
     #"levels": np.arange(0, 60, 5), "clabel": "mm", "data_type": "normal", "quiver": True},
    
    #{"name": "slp", "label": "Presión nivel del mar (hPa)", "cmap": "jet", 
     #"levels": np.arange(980, 1034, 2), "clabel": "hPa", "data_type": "normal"},
    
    #{"name": "T2", "label": "Temperatura 2 m (°C)", "cmap": "RdBu_r", 
     #"levels": np.arange(-5, 35, 2), "clabel": "°C", "data_type": "normal", "quiver": True},
    
    #{"name": "th2", "label": "Temperatura potencial 2 m (K)", "cmap": "RdBu_r", 
    # "levels": np.arange(280, 320, 2), "clabel": "K", "data_type": "normal"},
    
    #{"name": "tsk", "label": "Temperatura superficie (C)", "cmap": "RdBu_r", 
    # "levels": np.arange(5, 40, 2), "clabel": "C", "data_type": "normal"},
    
    #{"name": "pblh", "label": "Altura capa límite (m)", "cmap": "viridis", 
     #"levels": np.arange(0, 3000, 200), "clabel": "m", "data_type": "normal"},
    
    #{"name": "olr", "label": "Radiación OLR (W/m²)", "cmap": "RdBu_r", 
    # "levels": np.arange(100, 350, 25), "clabel": "W/m²", "data_type": "normal"},
]



# ==================== GENERACIÓN DE GIFs ====================
for v in variables:
    print(f"\n Generando GIF comparativo para {v['label']}...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle(f"Comparativa: EXP_001 (izq) vs EXP_002 (der)\n{v['label']}", fontsize=14)
    
    bm1 = get_basemap_fixed(ax1, lats, lons)
    bm2 = get_basemap_fixed(ax2, lats, lons)
    x, y = bm1(to_np(lons), to_np(lats))
    
    step = 10
    x_q = x[::step, ::step]
    y_q = y[::step, ::step]
    
    # Obtener datos del primer frame
    if v.get("data_type") == "hourly":
        data1_list = precip_horaria1
        data2_list = precip_horaria2
        data1_0 = data1_list[0]
        data2_0 = data2_list[0]
    else:
        path1_0 = os.path.join(ruta_exp1, archivos1[0])
        path2_0 = os.path.join(ruta_exp2, archivos2[0])
        data1_0 = read_variable(path1_0, v["name"])
        data2_0 = read_variable(path2_0, v["name"])
    
    if data1_0 is None or data2_0 is None:
        print(f"   No se pudo leer {v['name']}, omitiendo.")
        plt.close(fig)
        continue
    
    # Gráficos iniciales
    if isinstance(v["levels"], int):
        cf1 = bm1.contourf(x, y, to_np(data1_0), levels=v["levels"], cmap=v["cmap"], extend='both')
        cf2 = bm2.contourf(x, y, to_np(data2_0), levels=v["levels"], cmap=v["cmap"], extend='both')
    else:
        cf1 = bm1.contourf(x, y, to_np(data1_0), levels=v["levels"], cmap=v["cmap"], extend='both')
        cf2 = bm2.contourf(x, y, to_np(data2_0), levels=v["levels"], cmap=v["cmap"], extend='both')
    
    if v.get("quiver", False):
        u1_0, v1_0 = read_wind_components(path1_0)
        u2_0, v2_0 = read_wind_components(path2_0)
        bm1.quiver(x_q, y_q, to_np(u1_0[::step, ::step]), to_np(v1_0[::step, ::step]),
                   scale=300, width=0.003, color='white', alpha=0.7)
        bm2.quiver(x_q, y_q, to_np(u2_0[::step, ::step]), to_np(v2_0[::step, ::step]),
                   scale=300, width=0.003, color='white', alpha=0.7)
    
    cbar = plt.colorbar(cf1, ax=[ax1, ax2], orientation='horizontal', pad=0.05, label=v["clabel"], aspect=50)
    ax1.set_title(f"EXP_001\n{tiempos1[0]}")
    ax2.set_title(f"EXP_002\n{tiempos2[0]}")
    
    def animate(i):
        ax1.clear(); ax2.clear()
        bm1 = get_basemap_fixed(ax1, lats, lons)
        bm2 = get_basemap_fixed(ax2, lats, lons)
        
        if v.get("data_type") == "hourly":
            data1 = data1_list[i]
            data2 = data2_list[i]
        else:
            path1 = os.path.join(ruta_exp1, archivos1[i])
            path2 = os.path.join(ruta_exp2, archivos2[i])
            data1 = read_variable(path1, v["name"])
            data2 = read_variable(path2, v["name"])
        
        if data1 is None or data2 is None:
            return
        
        if isinstance(v["levels"], int):
            cf1_new = bm1.contourf(x, y, to_np(data1), levels=v["levels"], cmap=v["cmap"], extend='both')
            cf2_new = bm2.contourf(x, y, to_np(data2), levels=v["levels"], cmap=v["cmap"], extend='both')
        else:
            cf1_new = bm1.contourf(x, y, to_np(data1), levels=v["levels"], cmap=v["cmap"], extend='both')
            cf2_new = bm2.contourf(x, y, to_np(data2), levels=v["levels"], cmap=v["cmap"], extend='both')
        
        if v.get("quiver", False):
            u1, v1 = read_wind_components(path1)
            u2, v2 = read_wind_components(path2)
            bm1.quiver(x_q, y_q, to_np(u1[::step, ::step]), to_np(v1[::step, ::step]),
                       scale=300, width=0.003, color='white', alpha=0.7)
            bm2.quiver(x_q, y_q, to_np(u2[::step, ::step]), to_np(v2[::step, ::step]),
                       scale=300, width=0.003, color='white', alpha=0.7)
        
        cbar.update_normal(cf1_new)
        ax1.set_title(f"EXP_001\n{tiempos1[i]}")
        ax2.set_title(f"EXP_002\n{tiempos2[i]}")
        return [cf1_new, cf2_new]
    
    anim = animation.FuncAnimation(fig, animate, frames=n_frames, interval=200, repeat=True)

    gif_filename = f"comparativa_{v['name']}_{dominio}.gif"
    anim.save(gif_filename, writer='pillow', fps=2)
    print(f"  Guardado: {gif_filename}")
    plt.close(fig)

print("\n" + "=" * 60)
print(" PROCESO COMPLETADO - GIFs comparativos generados")
print("=" * 60)