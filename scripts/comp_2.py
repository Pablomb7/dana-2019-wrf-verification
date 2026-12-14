# -*- coding: utf-8 -*-
"""
Script completo para TFG: Comparativa EXP_001 vs EXP_002
"""

import os
import glob
import re
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from netCDF4 import Dataset
from mpl_toolkits.basemap import Basemap
from wrf import to_np, getvar, smooth2d, latlon_coords, interplevel
from datetime import datetime
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==================== CONFIGURACIÓN ====================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
dominio = "d02"
dominio_grueso = "d01"

# ==================== FUNCIONES BASE ====================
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

def read_wind_components(archivo_path):
    nc = Dataset(archivo_path, 'r')
    u = getvar(nc, "U10")
    v = getvar(nc, "V10")
    nc.close()
    return u, v

def read_variable(archivo_path, var_name):
    nc = Dataset(archivo_path, 'r')
    try:
        if var_name == "slp":
            data = getvar(nc, "slp")
            data = smooth2d(data, 3, cenweight=4)
            
        elif var_name == "psfc":
            data = getvar(nc, "PSFC") / 100  # convertir Pa a hPa
            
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
            
        elif var_name == "wdir":
            u = getvar(nc, "U10")
            v = getvar(nc, "V10")
            data = (270 - np.arctan2(v, u) * 180 / np.pi) % 360
        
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
            except:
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
        elif var_name == "pwat":
            data = getvar(nc, "pw")
        elif var_name == "geopotencial":
            z = getvar(nc, "z")
            p = getvar(nc, "pressure")
            data = interplevel(z, p, 500)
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

def extraer_coordenadas_punto(lats, lons, lon_target, lat_target):
    dist = (lons - lon_target)**2 + (lats - lat_target)**2
    iy, ix = np.unravel_index(np.argmin(dist), dist.shape)
    return iy, ix

def filtrar_y_submuestrear(archivos, tiempos, start_date_str, step_hours):
    start_idx = None
    for i, t in enumerate(tiempos):
        if t >= start_date_str:
            start_idx = i
            break
    if start_idx is None:
        start_idx = 0
    indices = list(range(start_idx, len(archivos), step_hours))
    archivos_f = [archivos[i] for i in indices]
    tiempos_f = [tiempos[i] for i in indices]
    return archivos_f, tiempos_f, indices

# ==================== FUNCIONES PARA NUEVAS FIGURAS ====================
def calcular_viento_500(archivo_path):
    try:
        nc = Dataset(archivo_path, 'r')
        ua = getvar(nc, "ua")
        va = getvar(nc, "va")
        p = getvar(nc, "pressure")
        u_500 = interplevel(ua, p, 500)
        v_500 = interplevel(va, p, 500)
        nc.close()
        return u_500, v_500
    except:
        return None, None

def extraer_serie_punto(archivos_list, ruta_base, var_name, iy, ix):
    serie = []
    for arch in archivos_list:
        path = os.path.join(ruta_base, arch)
        data = read_variable(path, var_name)
        if data is not None:
            serie.append(data[iy, ix])
        else:
            serie.append(np.nan)
    return np.array(serie)

def obtener_perfil_punto(archivo_path, iy, ix):
    nc = Dataset(archivo_path, 'r')
    p = getvar(nc, "pressure")
    p_col = p[:, iy, ix]
    theta = getvar(nc, "theta")
    theta_col = theta[:, iy, ix]
    qv = getvar(nc, "QVAPOR")
    qv_col = qv[:, iy, ix] * 1000
    u = getvar(nc, "ua")
    v = getvar(nc, "va")
    u_col = u[:, iy, ix]
    v_col = v[:, iy, ix]
    wind_col = np.sqrt(u_col**2 + v_col**2)
    nc.close()
    return p_col, theta_col, qv_col, wind_col

# ==================== PREPARACIÓN DE DATOS COMUNES ====================
print("=" * 60)
print("GENERANDO FIGURAS PARA TFG")
print("=" * 60)

# Obtener archivos completos
os.chdir(ruta_exp1)
archivos1_all, tiempos1_all = obtener_archivos(ruta_exp1, dominio)
archivos2_all, tiempos2_all = obtener_archivos(ruta_exp2, dominio)

# Filtrar desde 2019-09-11 00:00:00 y cada 3 horas para GIFs
archivos1, tiempos1, _ = filtrar_y_submuestrear(archivos1_all, tiempos1_all, "2019-09-11 00:00:00", 3)
archivos2, tiempos2, _ = filtrar_y_submuestrear(archivos2_all, tiempos2_all, "2019-09-11 00:00:00", 3)
n_frames = len(archivos1)
print(f"\nEXP_001 d02: {n_frames} frames (desde {tiempos1[0]} hasta {tiempos1[-1]}, cada 3h)")
print(f"EXP_002 d02: {n_frames} frames")

# Coordenadas d02
nc0 = Dataset(os.path.join(ruta_exp1, archivos1_all[0]), 'r')
slp0 = getvar(nc0, "slp")
lats_d02, lons_d02 = latlon_coords(slp0)
nc0.close()

# Precipitación horaria y acumulada (para figuras 1-5 y 9)
precip_horaria1, precip_acum1 = precalcular_precipitacion(archivos1, ruta_exp1)
precip_horaria2, precip_acum2 = precalcular_precipitacion(archivos2, ruta_exp2)
_, precip_acum1_full = precalcular_precipitacion(archivos1_all, ruta_exp1)
_, precip_acum2_full = precalcular_precipitacion(archivos2_all, ruta_exp2)
tiempos_full = tiempos1_all

# Puntos de interés
lon_orihuela = -0.95; lat_orihuela = 37.98
lon_almeria = -2.46; lat_almeria = 36.84
lon_denia = 0.12; lat_denia = 38.84
iy_orih, ix_orih = extraer_coordenadas_punto(to_np(lats_d02), to_np(lons_d02), lon_orihuela, lat_orihuela)
iy_almer, ix_almer = extraer_coordenadas_punto(to_np(lats_d02), to_np(lons_d02), lon_almeria, lat_almeria)
iy_denia, ix_denia = extraer_coordenadas_punto(to_np(lats_d02), to_np(lons_d02), lon_denia, lat_denia)

# Coordenadas d01 para figura 5
archivos_d01_all, _ = obtener_archivos(ruta_exp1, dominio_grueso)
nc_d01 = Dataset(os.path.join(ruta_exp1, archivos_d01_all[0]), 'r')
slp_d01 = getvar(nc_d01, "slp")
lats_d01, lons_d01 = latlon_coords(slp_d01)
nc_d01.close()



# ==================== FIGURA 1: Precipitación horaria + viento ====================
print("\n[Figura 1] Generando GIF: Precipitación horaria + viento")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("Precipitación horaria (mm/h) y viento a 10 m", fontsize=14)
bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
x, y = bm1(to_np(lons_d02), to_np(lats_d02))
step = 10
x_q = x[::step, ::step]; y_q = y[::step, ::step]
levels_precip = np.arange(0, 100, 5)
cmap_precip = "Blues"

data1_0 = precip_horaria1[0]
data2_0 = precip_horaria2[0]
cf1 = bm1.contourf(x, y, to_np(data1_0), levels=levels_precip, cmap=cmap_precip, extend='max')
cf2 = bm2.contourf(x, y, to_np(data2_0), levels=levels_precip, cmap=cmap_precip, extend='max')
u1_0, v1_0 = read_wind_components(os.path.join(ruta_exp1, archivos1[0]))
u2_0, v2_0 = read_wind_components(os.path.join(ruta_exp2, archivos2[0]))
bm1.quiver(x_q, y_q, to_np(u1_0[::step, ::step]), to_np(v1_0[::step, ::step]),
           scale=300, width=0.003, color='black', alpha=0.6)
bm2.quiver(x_q, y_q, to_np(u2_0[::step, ::step]), to_np(v2_0[::step, ::step]),
           scale=300, width=0.003, color='black', alpha=0.6)
cbar = plt.colorbar(cf1, ax=[ax1, ax2], orientation='horizontal', pad=0.05, label='mm/h', aspect=50)
ax1.set_title(f"EXP_001\n{tiempos1[0]}")
ax2.set_title(f"EXP_002\n{tiempos2[0]}")

def animate1(i):
    ax1.clear(); ax2.clear()
    bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
    bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
    data1 = precip_horaria1[i]
    data2 = precip_horaria2[i]
    cf1 = bm1.contourf(x, y, to_np(data1), levels=levels_precip, cmap=cmap_precip, extend='max')
    cf2 = bm2.contourf(x, y, to_np(data2), levels=levels_precip, cmap=cmap_precip, extend='max')
    u1, v1 = read_wind_components(os.path.join(ruta_exp1, archivos1[i]))
    u2, v2 = read_wind_components(os.path.join(ruta_exp2, archivos2[i]))
    bm1.quiver(x_q, y_q, to_np(u1[::step, ::step]), to_np(v1[::step, ::step]),
               scale=300, width=0.003, color='black', alpha=0.6)
    bm2.quiver(x_q, y_q, to_np(u2[::step, ::step]), to_np(v2[::step, ::step]),
               scale=300, width=0.003, color='black', alpha=0.6)
    cbar.update_normal(cf1)
    ax1.set_title(f"EXP_001\n{tiempos1[i]}")
    ax2.set_title(f"EXP_002\n{tiempos2[i]}")
    return [cf1, cf2]

anim1 = animation.FuncAnimation(fig, animate1, frames=n_frames, interval=200, repeat=True)
anim1.save("Fig1_precip_viento_comparativa.gif", writer='pillow', fps=1)
plt.close(fig)
print("  Guardado: Fig1_precip_viento_comparativa.gif")

# ==================== FIGURA 2: Calor latente + viento ====================
print("\n[Figura 2] Generando GIF: Calor latente + viento")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("Calor latente (W/m²) y viento a 10 m", fontsize=14)
bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
x, y = bm1(to_np(lons_d02), to_np(lats_d02))
levels_lh = np.arange(-200, 1400, 100)
cmap_lh = "RdBu_r"

path1_0 = os.path.join(ruta_exp1, archivos1[0])
path2_0 = os.path.join(ruta_exp2, archivos2[0])
data1_0 = read_variable(path1_0, "lh")
data2_0 = read_variable(path2_0, "lh")
cf1 = bm1.contourf(x, y, to_np(data1_0), levels=levels_lh, cmap=cmap_lh, extend='both')
cf2 = bm2.contourf(x, y, to_np(data2_0), levels=levels_lh, cmap=cmap_lh, extend='both')
u1_0, v1_0 = read_wind_components(path1_0)
u2_0, v2_0 = read_wind_components(path2_0)
bm1.quiver(x_q, y_q, to_np(u1_0[::step, ::step]), to_np(v1_0[::step, ::step]),
           scale=300, width=0.003, color='white', alpha=0.6)
bm2.quiver(x_q, y_q, to_np(u2_0[::step, ::step]), to_np(v2_0[::step, ::step]),
           scale=300, width=0.003, color='white', alpha=0.6)
cbar = plt.colorbar(cf1, ax=[ax1, ax2], orientation='horizontal', pad=0.05, label='W/m²', aspect=50)
ax1.set_title(f"EXP_001\n{tiempos1[0]}")
ax2.set_title(f"EXP_002\n{tiempos2[0]}")

def animate2(i):
    ax1.clear(); ax2.clear()
    bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
    bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
    path1 = os.path.join(ruta_exp1, archivos1[i])
    path2 = os.path.join(ruta_exp2, archivos2[i])
    data1 = read_variable(path1, "lh")
    data2 = read_variable(path2, "lh")
    cf1 = bm1.contourf(x, y, to_np(data1), levels=levels_lh, cmap=cmap_lh, extend='both')
    cf2 = bm2.contourf(x, y, to_np(data2), levels=levels_lh, cmap=cmap_lh, extend='both')
    u1, v1 = read_wind_components(path1)
    u2, v2 = read_wind_components(path2)
    bm1.quiver(x_q, y_q, to_np(u1[::step, ::step]), to_np(v1[::step, ::step]),
               scale=300, width=0.003, color='white', alpha=0.6)
    bm2.quiver(x_q, y_q, to_np(u2[::step, ::step]), to_np(v2[::step, ::step]),
               scale=300, width=0.003, color='white', alpha=0.6)
    cbar.update_normal(cf1)
    ax1.set_title(f"EXP_001\n{tiempos1[i]}")
    ax2.set_title(f"EXP_002\n{tiempos2[i]}")
    return [cf1, cf2]

anim2 = animation.FuncAnimation(fig, animate2, frames=n_frames, interval=200, repeat=True)
anim2.save("Fig2_calor_latente_viento.gif", writer='pillow', fps=1)
plt.close(fig)
print("  Guardado: Fig2_calor_latente_viento.gif")

# ==================== FIGURA 3: Humedad 850 hPa + viento ====================
print("\n[Figura 3] Generando GIF: Humedad 850 hPa + viento")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("Humedad específica a 850 hPa (g/kg) y viento a 10 m", fontsize=14)
bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
x, y = bm1(to_np(lons_d02), to_np(lats_d02))
levels_q = np.arange(0, 16, 1)
cmap_q = "YlGnBu"

path1_0 = os.path.join(ruta_exp1, archivos1[0])
path2_0 = os.path.join(ruta_exp2, archivos2[0])
data1_0 = read_variable(path1_0, "QV850")
data2_0 = read_variable(path2_0, "QV850")
cf1 = bm1.contourf(x, y, to_np(data1_0), levels=levels_q, cmap=cmap_q, extend='max')
cf2 = bm2.contourf(x, y, to_np(data2_0), levels=levels_q, cmap=cmap_q, extend='max')
u1_0, v1_0 = read_wind_components(path1_0)
u2_0, v2_0 = read_wind_components(path2_0)
bm1.quiver(x_q, y_q, to_np(u1_0[::step, ::step]), to_np(v1_0[::step, ::step]),
           scale=300, width=0.003, color='black', alpha=0.6)
bm2.quiver(x_q, y_q, to_np(u2_0[::step, ::step]), to_np(v2_0[::step, ::step]),
           scale=300, width=0.003, color='black', alpha=0.6)
cbar = plt.colorbar(cf1, ax=[ax1, ax2], orientation='horizontal', pad=0.05, label='g/kg', aspect=50)
ax1.set_title(f"EXP_001\n{tiempos1[0]}")
ax2.set_title(f"EXP_002\n{tiempos2[0]}")

def animate3(i):
    ax1.clear(); ax2.clear()
    bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
    bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
    path1 = os.path.join(ruta_exp1, archivos1[i])
    path2 = os.path.join(ruta_exp2, archivos2[i])
    data1 = read_variable(path1, "QV850")
    data2 = read_variable(path2, "QV850")
    cf1 = bm1.contourf(x, y, to_np(data1), levels=levels_q, cmap=cmap_q, extend='max')
    cf2 = bm2.contourf(x, y, to_np(data2), levels=levels_q, cmap=cmap_q, extend='max')
    u1, v1 = read_wind_components(path1)
    u2, v2 = read_wind_components(path2)
    bm1.quiver(x_q, y_q, to_np(u1[::step, ::step]), to_np(v1[::step, ::step]),
               scale=300, width=0.003, color='black', alpha=0.6)
    bm2.quiver(x_q, y_q, to_np(u2[::step, ::step]), to_np(v2[::step, ::step]),
               scale=300, width=0.003, color='black', alpha=0.6)
    cbar.update_normal(cf1)
    ax1.set_title(f"EXP_001\n{tiempos1[i]}")
    ax2.set_title(f"EXP_002\n{tiempos2[i]}")
    return [cf1, cf2]

anim3 = animation.FuncAnimation(fig, animate3, frames=n_frames, interval=200, repeat=True)
anim3.save("Fig3_humedad850_viento.gif", writer='pillow', fps=1)
plt.close(fig)
print("  Guardado: Fig3_humedad850_viento.gif")

# ==================== FIGURA 4: Diferencia de precipitación acumulada ====================
print("\n[Figura 4] Generando GIF: Diferencia de precipitación acumulada")
fig, ax = plt.subplots(figsize=(10, 8))
fig.suptitle("Diferencia de precipitación acumulada (EXP_002 - EXP_001) [mm]", fontsize=14)
bm = get_basemap_fixed(ax, lats_d02, lons_d02)
x, y = bm(to_np(lons_d02), to_np(lats_d02))
max_diff = np.max([np.max(precip_acum2[i] - precip_acum1[i]) for i in range(n_frames)])
min_diff = np.min([np.min(precip_acum2[i] - precip_acum1[i]) for i in range(n_frames)])
bound = max(abs(min_diff), abs(max_diff))
levels_diff = np.linspace(-bound, bound, 21)
cmap_diff = "RdBu_r"

diff0 = precip_acum2[0] - precip_acum1[0]
cf = bm.contourf(x, y, to_np(diff0), levels=levels_diff, cmap=cmap_diff, extend='both')
cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label='mm', aspect=50)
ax.set_title(f"Diferencia (002-001)\n{tiempos1[0]}")

def animate4(i):
    ax.clear()
    bm = get_basemap_fixed(ax, lats_d02, lons_d02)
    diff = precip_acum2[i] - precip_acum1[i]
    cf = bm.contourf(x, y, to_np(diff), levels=levels_diff, cmap=cmap_diff, extend='both')
    cbar.update_normal(cf)
    ax.set_title(f"Diferencia (002-001)\n{tiempos1[i]}")
    return [cf]

anim4 = animation.FuncAnimation(fig, animate4, frames=n_frames, interval=200, repeat=True)
anim4.save("Fig4_diferencia_precip_acum.gif", writer='pillow', fps=1)
plt.close(fig)
print("  Guardado: Fig4_diferencia_precip_acum.gif")

# ==================== FIGURA 5: Comparación d01 vs d02 ====================
print("\n[Figura 5] Generando GIF: Comparación d01 vs d02")
archivos_d01_all, tiempos_d01_all = obtener_archivos(ruta_exp1, dominio_grueso)
archivos_d02_all, tiempos_d02_all = obtener_archivos(ruta_exp1, dominio)
archivos_d01, tiempos_d01, _ = filtrar_y_submuestrear(archivos_d01_all, tiempos_d01_all, "2019-09-11 00:00:00", 3)
archivos_d02, tiempos_d02, _ = filtrar_y_submuestrear(archivos_d02_all, tiempos_d02_all, "2019-09-11 00:00:00", 3)
n_frames_d = len(archivos_d01)
precip_horaria_d01, _ = precalcular_precipitacion(archivos_d01, ruta_exp1)
precip_horaria_d02, _ = precalcular_precipitacion(archivos_d02, ruta_exp1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("Efecto de la resolución: d01 (9 km) vs d02 (3 km) - EXP_001", fontsize=14)
bm1 = get_basemap_fixed(ax1, lats_d01, lons_d01)
x1, y1 = bm1(to_np(lons_d01), to_np(lats_d01))
bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
x2, y2 = bm2(to_np(lons_d02), to_np(lats_d02))
step1 = 15; step2 = 10
x_q1 = x1[::step1, ::step1]; y_q1 = y1[::step1, ::step1]
x_q2 = x2[::step2, ::step2]; y_q2 = y2[::step2, ::step2]
levels_precip = np.arange(0, 100, 5)
cmap_precip = "Blues"

data1_0 = precip_horaria_d01[0]
data2_0 = precip_horaria_d02[0]
cf1 = bm1.contourf(x1, y1, to_np(data1_0), levels=levels_precip, cmap=cmap_precip, extend='max')
cf2 = bm2.contourf(x2, y2, to_np(data2_0), levels=levels_precip, cmap=cmap_precip, extend='max')
u1_0, v1_0 = read_wind_components(os.path.join(ruta_exp1, archivos_d01[0]))
u2_0, v2_0 = read_wind_components(os.path.join(ruta_exp1, archivos_d02[0]))
bm1.quiver(x_q1, y_q1, to_np(u1_0[::step1, ::step1]), to_np(v1_0[::step1, ::step1]),
           scale=500, width=0.003, color='black', alpha=0.6)
bm2.quiver(x_q2, y_q2, to_np(u2_0[::step2, ::step2]), to_np(v2_0[::step2, ::step2]),
           scale=300, width=0.003, color='black', alpha=0.6)
cbar = plt.colorbar(cf1, ax=[ax1, ax2], orientation='horizontal', pad=0.05, label='mm/h', aspect=50)
ax1.set_title(f"d01 (9 km)\n{tiempos_d01[0]}")
ax2.set_title(f"d02 (3 km)\n{tiempos_d02[0]}")

def animate5(i):
    ax1.clear(); ax2.clear()
    bm1 = get_basemap_fixed(ax1, lats_d01, lons_d01)
    bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
    data1 = precip_horaria_d01[i]
    data2 = precip_horaria_d02[i]
    cf1 = bm1.contourf(x1, y1, to_np(data1), levels=levels_precip, cmap=cmap_precip, extend='max')
    cf2 = bm2.contourf(x2, y2, to_np(data2), levels=levels_precip, cmap=cmap_precip, extend='max')
    u1, v1 = read_wind_components(os.path.join(ruta_exp1, archivos_d01[i]))
    u2, v2 = read_wind_components(os.path.join(ruta_exp1, archivos_d02[i]))
    bm1.quiver(x_q1, y_q1, to_np(u1[::step1, ::step1]), to_np(v1[::step1, ::step1]),
               scale=500, width=0.003, color='black', alpha=0.6)
    bm2.quiver(x_q2, y_q2, to_np(u2[::step2, ::step2]), to_np(v2[::step2, ::step2]),
               scale=300, width=0.003, color='black', alpha=0.6)
    cbar.update_normal(cf1)
    ax1.set_title(f"d01 (9 km)\n{tiempos_d01[i]}")
    ax2.set_title(f"d02 (3 km)\n{tiempos_d02[i]}")
    return [cf1, cf2]

anim5 = animation.FuncAnimation(fig, animate5, frames=n_frames_d, interval=200, repeat=True)
anim5.save("Fig5_d01_vs_d02_precip_viento.gif", writer='pillow', fps=1)
plt.close(fig)
print("  Guardado: Fig5_d01_vs_d02_precip_viento.gif")


# ==================== FIGURA 6: Serie temporal de precipitación ====================
print("\n[Figura 6] Generando gráfico de series temporales")
precip_orihuela1 = [p[iy_orih, ix_orih] for p in precip_acum1_full]
precip_almeria1 = [p[iy_almer, ix_almer] for p in precip_acum1_full]
precip_denia1 = [p[iy_denia, ix_denia] for p in precip_acum1_full]
precip_orihuela2 = [p[iy_orih, ix_orih] for p in precip_acum2_full]
precip_almeria2 = [p[iy_almer, ix_almer] for p in precip_acum2_full]
precip_denia2 = [p[iy_denia, ix_denia] for p in precip_acum2_full]


times_dt = [datetime.strptime(t, "%Y-%m-%d %H:%M:%S") for t in tiempos_full]
plt.figure(figsize=(12, 6))
plt.plot(times_dt, precip_orihuela1, 'b-', label='EXP_001 - Orihuela')
plt.plot(times_dt, precip_almeria1, 'r-', label='EXP_001 - Almería')
plt.plot(times_dt, precip_denia1, 'g-', label='EXP_001 - Denia')
plt.plot(times_dt, precip_orihuela2, 'b--', label='EXP_002 - Orihuela')
plt.plot(times_dt, precip_almeria2, 'r--', label='EXP_002 - Almería')
plt.plot(times_dt, precip_denia2, 'g--', label='EXP_002 - Denia')

plt.xlabel('Fecha y hora'); plt.ylabel('Precipitación acumulada (mm)')
plt.title('Evolución de la precipitación acumulada en Orihuela, Almería y Denia')
plt.legend(); plt.grid(True); plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("Fig6_serie_temporal_precip.png", dpi=150)
plt.close()
print("  Guardado: Fig6_serie_temporal_precip.png")


# ==================== MAPAS DIARIOS DE PRECIPITACIÓN ====================
def obtener_precip_diaria(ruta_exp, dominio, start_date_str, end_date_str):
    archivos, tiempos = obtener_archivos(ruta_exp, dominio)
    if archivos is None:
        return None
    idx_start = None; idx_end = None
    for i, t in enumerate(tiempos):
        if t == start_date_str: idx_start = i
        if t == end_date_str: idx_end = i
    if idx_start is None or idx_end is None:
        return None
    path_start = os.path.join(ruta_exp, archivos[idx_start])
    path_end = os.path.join(ruta_exp, archivos[idx_end])
    precip_start = read_variable(path_start, "precip")
    precip_end = read_variable(path_end, "precip")
    if precip_start is None or precip_end is None:
        return None
    return precip_end - precip_start

periodos = [
    ("2019-09-11 00:00:00", "2019-09-12 00:00:00", "11-09"),
    ("2019-09-12 00:00:00", "2019-09-13 00:00:00", "12-09"),
    ("2019-09-13 00:00:00", "2019-09-14 00:00:00", "13-09")
]

print("\nCalculando máximo global de precipitación diaria...")
vmax_global = 0
configs_global = [(ruta_exp1, "d01"), (ruta_exp1, "d02"), (ruta_exp2, "d01"), (ruta_exp2, "d02")]
for start_str, end_str, _ in periodos:
    for ruta, dom in configs_global:
        precip_diaria = obtener_precip_diaria(ruta, dom, start_str, end_str)
        if precip_diaria is not None:
            vmax_global = max(vmax_global, np.max(precip_diaria))
print(f"  Máximo global = {vmax_global:.1f} mm")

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
        precip_diaria = obtener_precip_diaria(ruta, dom, start_str, end_str)
        if precip_diaria is None:
            ax.text(0.5, 0.5, "Datos no disponibles", ha='center', transform=ax.transAxes)
            ax.set_title(titulo)
            continue
        lats_use, lons_use = (lats_d01, lons_d01) if dom == "d01" else (lats_d02, lons_d02)
        bm = get_basemap_fixed(ax, lats_use, lons_use)
        x, y = bm(to_np(lons_use), to_np(lats_use))
        levels = np.linspace(0, vmax_global, 11) if vmax_global > 0 else [0,1]
        cf = bm.contourf(x, y, to_np(precip_diaria), levels=levels, cmap='Blues', extend='max')
        if (ruta, dom) == (ruta_exp1, "d01"):
            plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label='mm')
        ax.set_title(titulo)
    plt.tight_layout()
    plt.savefig(f"Fig_diaria_{label}.png", dpi=150)
    plt.close()
    print(f"  Guardado: Fig_diaria_{label}.png")

# ==================== FIGURA 7: Geopotencial 500 hPa + viento ====================
print("\n[Figura 7] Geopotencial 500 hPa + viento 500 hPa (GIF)")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("Geopotencial a 500 hPa (m) y viento a 500 hPa", fontsize=14)
bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
x, y = bm1(to_np(lons_d02), to_np(lats_d02))
step_q = 15
x_q = x[::step_q, ::step_q]; y_q = y[::step_q, ::step_q]
levels_z = np.arange(5000, 6000, 25)
cmap_z = "viridis"

path1_0 = os.path.join(ruta_exp1, archivos1[0])
path2_0 = os.path.join(ruta_exp2, archivos2[0])
z1_0 = read_variable(path1_0, "geopotencial")
z2_0 = read_variable(path2_0, "geopotencial")
if z1_0 is None or z2_0 is None:
    print("  No se pudo leer geopotencial, figura 7 omitida.")
else:
    cf1 = bm1.contourf(x, y, to_np(z1_0), levels=levels_z, cmap=cmap_z, extend='both')
    cf2 = bm2.contourf(x, y, to_np(z2_0), levels=levels_z, cmap=cmap_z, extend='both')
    u1_0, v1_0 = calcular_viento_500(path1_0)
    u2_0, v2_0 = calcular_viento_500(path2_0)
    if u1_0 is not None:
        bm1.quiver(x_q, y_q, to_np(u1_0[::step_q, ::step_q]), to_np(v1_0[::step_q, ::step_q]),
                   scale=400, width=0.003, color='white', alpha=0.7)
        bm2.quiver(x_q, y_q, to_np(u2_0[::step_q, ::step_q]), to_np(v2_0[::step_q, ::step_q]),
                   scale=400, width=0.003, color='white', alpha=0.7)
    cbar = plt.colorbar(cf1, ax=[ax1, ax2], orientation='horizontal', pad=0.05, label='m', aspect=50)
    ax1.set_title(f"EXP_001\n{tiempos1[0]}")
    ax2.set_title(f"EXP_002\n{tiempos2[0]}")

    def animate7(i):
        ax1.clear(); ax2.clear()
        bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
        bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
        path1 = os.path.join(ruta_exp1, archivos1[i])
        path2 = os.path.join(ruta_exp2, archivos2[i])
        z1 = read_variable(path1, "geopotencial")
        z2 = read_variable(path2, "geopotencial")
        cf1 = bm1.contourf(x, y, to_np(z1), levels=levels_z, cmap=cmap_z, extend='both')
        cf2 = bm2.contourf(x, y, to_np(z2), levels=levels_z, cmap=cmap_z, extend='both')
        u1, v1 = calcular_viento_500(path1)
        u2, v2 = calcular_viento_500(path2)
        if u1 is not None:
            bm1.quiver(x_q, y_q, to_np(u1[::step_q, ::step_q]), to_np(v1[::step_q, ::step_q]),
                       scale=400, width=0.003, color='white', alpha=0.7)
            bm2.quiver(x_q, y_q, to_np(u2[::step_q, ::step_q]), to_np(v2[::step_q, ::step_q]),
                       scale=400, width=0.003, color='white', alpha=0.7)
        cbar.update_normal(cf1)
        ax1.set_title(f"EXP_001\n{tiempos1[i]}")
        ax2.set_title(f"EXP_002\n{tiempos2[i]}")
        return [cf1, cf2]

    anim7 = animation.FuncAnimation(fig, animate7, frames=n_frames, interval=200, repeat=True)
    anim7.save("Fig7_geopotencial_viento_500.gif", writer='pillow', fps=1)
    plt.close(fig)
    print("  Guardado: Fig7_geopotencial_viento_500.gif")

# ==================== FIGURA 8: Serie temporal multipanel ====================
print("\n[Figura 8] Serie temporal multipanel (estática)")

# --- Extracciones existentes (Orihuela, Almería y Denia) ---
# Calor latente
lh1_orih = extraer_serie_punto(archivos1_all, ruta_exp1, "lh", iy_orih, ix_orih)
lh1_almer = extraer_serie_punto(archivos1_all, ruta_exp1, "lh", iy_almer, ix_almer)
lh2_orih = extraer_serie_punto(archivos2_all, ruta_exp2, "lh", iy_orih, ix_orih)
lh2_almer = extraer_serie_punto(archivos2_all, ruta_exp2, "lh", iy_almer, ix_almer)
lh1_denia = extraer_serie_punto(archivos1_all, ruta_exp1, "lh", iy_denia, ix_denia)
lh2_denia = extraer_serie_punto(archivos2_all, ruta_exp2, "lh", iy_denia, ix_denia)

# Agua precipitable
pwat1_orih = extraer_serie_punto(archivos1_all, ruta_exp1, "pwat", iy_orih, ix_orih)
pwat1_almer = extraer_serie_punto(archivos1_all, ruta_exp1, "pwat", iy_almer, ix_almer)
pwat2_orih = extraer_serie_punto(archivos2_all, ruta_exp2, "pwat", iy_orih, ix_orih)
pwat2_almer = extraer_serie_punto(archivos2_all, ruta_exp2, "pwat", iy_almer, ix_almer)
pwat1_denia = extraer_serie_punto(archivos1_all, ruta_exp1, "pwat", iy_denia, ix_denia)
pwat2_denia = extraer_serie_punto(archivos2_all, ruta_exp2, "pwat", iy_denia, ix_denia)

# Geopotencial 500 hPa
z1_orih = extraer_serie_punto(archivos1_all, ruta_exp1, "geopotencial", iy_orih, ix_orih)
z1_almer = extraer_serie_punto(archivos1_all, ruta_exp1, "geopotencial", iy_almer, ix_almer)
z2_orih = extraer_serie_punto(archivos2_all, ruta_exp2, "geopotencial", iy_orih, ix_orih)
z2_almer = extraer_serie_punto(archivos2_all, ruta_exp2, "geopotencial", iy_almer, ix_almer)
z1_denia = extraer_serie_punto(archivos1_all, ruta_exp1, "geopotencial", iy_denia, ix_denia)
z2_denia = extraer_serie_punto(archivos2_all, ruta_exp2, "geopotencial", iy_denia, ix_denia)

# Velocidad del viento (intensidad)
wind1_orih = extraer_serie_punto(archivos1_all, ruta_exp1, "wind", iy_orih, ix_orih)
wind1_almer = extraer_serie_punto(archivos1_all, ruta_exp1, "wind", iy_almer, ix_almer)
wind2_orih = extraer_serie_punto(archivos2_all, ruta_exp2, "wind", iy_orih, ix_orih)
wind2_almer = extraer_serie_punto(archivos2_all, ruta_exp2, "wind", iy_almer, ix_almer)
wind1_denia = extraer_serie_punto(archivos1_all, ruta_exp1, "wind", iy_denia, ix_denia)
wind2_denia = extraer_serie_punto(archivos2_all, ruta_exp2, "wind", iy_denia, ix_denia)

# Dirección del viento (wdir)
wdir1_orih = extraer_serie_punto(archivos1_all, ruta_exp1, "wdir", iy_orih, ix_orih)
wdir1_almer = extraer_serie_punto(archivos1_all, ruta_exp1, "wdir", iy_almer, ix_almer)
wdir2_orih = extraer_serie_punto(archivos2_all, ruta_exp2, "wdir", iy_orih, ix_orih)
wdir2_almer = extraer_serie_punto(archivos2_all, ruta_exp2, "wdir", iy_almer, ix_almer)
wdir1_denia = extraer_serie_punto(archivos1_all, ruta_exp1, "wdir", iy_denia, ix_denia)
wdir2_denia = extraer_serie_punto(archivos2_all, ruta_exp2, "wdir", iy_denia, ix_denia)

# Humedad a 2 m (Q2)
q2_1_orih = extraer_serie_punto(archivos1_all, ruta_exp1, "Q2", iy_orih, ix_orih)
q2_1_almer = extraer_serie_punto(archivos1_all, ruta_exp1, "Q2", iy_almer, ix_almer)
q2_2_orih = extraer_serie_punto(archivos2_all, ruta_exp2, "Q2", iy_orih, ix_orih)
q2_2_almer = extraer_serie_punto(archivos2_all, ruta_exp2, "Q2", iy_almer, ix_almer)
q2_1_denia = extraer_serie_punto(archivos1_all, ruta_exp1, "Q2", iy_denia, ix_denia)
q2_2_denia = extraer_serie_punto(archivos2_all, ruta_exp2, "Q2", iy_denia, ix_denia)

# Crear figura con 3 filas y 2 columnas
fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle("Evolución temporal de variables en Orihuela, Almería y Denia", fontsize=16)

# Colores: Orihuela='r', Almería='b', Denia='g'
# Estilos: EXP_001='-' (continua), EXP_002='--' (discontinua)

# (a) Calor latente
ax = axes[0,0]
ax.plot(times_dt, lh1_orih, 'r-', label='EXP001 Orihuela')
ax.plot(times_dt, lh1_almer, 'b-', label='EXP001 Almería')
ax.plot(times_dt, lh1_denia, 'g-', label='EXP001 Denia')
ax.plot(times_dt, lh2_orih, 'r--', label='EXP002 Orihuela')
ax.plot(times_dt, lh2_almer, 'b--', label='EXP002 Almería')
ax.plot(times_dt, lh2_denia, 'g--', label='EXP002 Denia')
ax.set_ylabel('Calor latente (W/m²)')
ax.legend(loc='upper left', fontsize=7)
ax.grid(True)
ax.set_title('(a) Calor latente')

# (b) Agua precipitable
ax = axes[0,1]
ax.plot(times_dt, pwat1_orih, 'r-', label='EXP001 Orihuela')
ax.plot(times_dt, pwat1_almer, 'b-', label='EXP001 Almería')
ax.plot(times_dt, pwat1_denia, 'g-', label='EXP001 Denia')
ax.plot(times_dt, pwat2_orih, 'r--', label='EXP002 Orihuela')
ax.plot(times_dt, pwat2_almer, 'b--', label='EXP002 Almería')
ax.plot(times_dt, pwat2_denia, 'g--', label='EXP002 Denia')
ax.set_ylabel('Agua precipitable (mm)')
ax.legend(loc='upper left', fontsize=7)
ax.grid(True)
ax.set_title('(b) Agua precipitable')

# (c) Geopotencial 500 hPa
ax = axes[1,0]
ax.plot(times_dt, z1_orih, 'r-', label='EXP001 Orihuela')
ax.plot(times_dt, z1_almer, 'b-', label='EXP001 Almería')
ax.plot(times_dt, z1_denia, 'g-', label='EXP001 Denia')
ax.plot(times_dt, z2_orih, 'r--', label='EXP002 Orihuela')
ax.plot(times_dt, z2_almer, 'b--', label='EXP002 Almería')
ax.plot(times_dt, z2_denia, 'g--', label='EXP002 Denia')
ax.set_ylabel('Geopotencial 500 hPa (m)')
ax.legend(loc='upper left', fontsize=7)
ax.grid(True)
ax.set_title('(c) Geopotencial 500 hPa')

# (d) Velocidad del viento (intensidad)
ax = axes[1,1]
ax.plot(times_dt, wind1_orih, 'r-', label='EXP001 Orihuela')
ax.plot(times_dt, wind1_almer, 'b-', label='EXP001 Almería')
ax.plot(times_dt, wind1_denia, 'g-', label='EXP001 Denia')
ax.plot(times_dt, wind2_orih, 'r--', label='EXP002 Orihuela')
ax.plot(times_dt, wind2_almer, 'b--', label='EXP002 Almería')
ax.plot(times_dt, wind2_denia, 'g--', label='EXP002 Denia')
ax.set_ylabel('Velocidad viento 10 m (m/s)')
ax.legend(loc='upper left', fontsize=7)
ax.grid(True)
ax.set_title('(d) Velocidad del viento')

# (e) Dirección del viento
ax = axes[2,0]
ax.plot(times_dt, wdir1_orih, 'r-', label='EXP001 Orihuela')
ax.plot(times_dt, wdir1_almer, 'b-', label='EXP001 Almería')
ax.plot(times_dt, wdir1_denia, 'g-', label='EXP001 Denia')
ax.plot(times_dt, wdir2_orih, 'r--', label='EXP002 Orihuela')
ax.plot(times_dt, wdir2_almer, 'b--', label='EXP002 Almería')
ax.plot(times_dt, wdir2_denia, 'g--', label='EXP002 Denia')
ax.set_ylabel('Dirección viento (grados)')
ax.set_ylim(0, 360)
ax.set_yticks([0, 90, 180, 270, 360])
ax.set_yticklabels(['N', 'E', 'S', 'O', 'N'])
ax.legend(loc='upper left', fontsize=7)
ax.grid(True)
ax.set_title('(e) Dirección del viento')

# (f) Humedad específica a 2 m (Q2)
ax = axes[2,1]
ax.plot(times_dt, q2_1_orih, 'r-', label='EXP001 Orihuela')
ax.plot(times_dt, q2_1_almer, 'b-', label='EXP001 Almería')
ax.plot(times_dt, q2_1_denia, 'g-', label='EXP001 Denia')
ax.plot(times_dt, q2_2_orih, 'r--', label='EXP002 Orihuela')
ax.plot(times_dt, q2_2_almer, 'b--', label='EXP002 Almería')
ax.plot(times_dt, q2_2_denia, 'g--', label='EXP002 Denia')
ax.set_ylabel('Humedad a 2 m (g/kg)')
ax.legend(loc='upper left', fontsize=7)
ax.grid(True)
ax.set_title('(f) Humedad específica a 2 m')

# Etiquetas de eje X comunes
for ax in axes.flat:
    ax.set_xlabel('Fecha y hora')
    ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig("Fig8_series_temporales_multipanel.png", dpi=150)
plt.close()
print("  Guardado: Fig8_series_temporales_multipanel.png")



# ==================== FIGURA 9: Diferencia de geopotencial ====================
print("\n[Figura 9] Diferencia de geopotencial 500 hPa (EXP_002 - EXP_001) (GIF)")
fig, ax = plt.subplots(figsize=(10, 8))
fig.suptitle("Diferencia de geopotencial a 500 hPa (EXP_002 - EXP_001) [m]", fontsize=14)
bm = get_basemap_fixed(ax, lats_d02, lons_d02)
x, y = bm(to_np(lons_d02), to_np(lats_d02))
dif_z = []
for i in range(n_frames):
    path1 = os.path.join(ruta_exp1, archivos1[i])
    path2 = os.path.join(ruta_exp2, archivos2[i])
    z1 = read_variable(path1, "geopotencial")
    z2 = read_variable(path2, "geopotencial")
    dif_z.append(z2 - z1 if z1 is not None and z2 is not None else None)
max_abs = 0
for d in dif_z:
    if d is not None:
        max_abs = max(max_abs, np.max(np.abs(d)))
levels_diff = np.linspace(-max_abs, max_abs, 21)
cmap_diff = "RdBu_r"
if dif_z[0] is not None:
    cf = bm.contourf(x, y, to_np(dif_z[0]), levels=levels_diff, cmap=cmap_diff, extend='both')
    cbar = plt.colorbar(cf, ax=ax, orientation='horizontal', pad=0.05, label='m', aspect=50)
    ax.set_title(f"Diferencia (002-001)\n{tiempos1[0]}")

    def animate9(i):
        ax.clear()
        bm = get_basemap_fixed(ax, lats_d02, lons_d02)
        if dif_z[i] is not None:
            cf = bm.contourf(x, y, to_np(dif_z[i]), levels=levels_diff, cmap=cmap_diff, extend='both')
            cbar.update_normal(cf)
        ax.set_title(f"Diferencia (002-001)\n{tiempos1[i]}")
        return [cf]

    anim9 = animation.FuncAnimation(fig, animate9, frames=n_frames, interval=200, repeat=True)
    anim9.save("Fig9_diferencia_geopotencial.gif", writer='pillow', fps=1)
    plt.close(fig)
    print("  Guardado: Fig9_diferencia_geopotencial.gif")

# ==================== FIGURA 10: Agua precipitable + viento (CORREGIDA) ====================
print("\n[Figura 10] Agua precipitable + viento 10 m (GIF)")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("Agua precipitable (mm) y viento a 10 m", fontsize=14)
bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
x, y = bm1(to_np(lons_d02), to_np(lats_d02))
step = 10
# Submuestreo de coordenadas (usando el mismo step)
x_q = x[::step, ::step]
y_q = y[::step, ::step]

levels_pwat = np.arange(0, 60, 5)
cmap_pwat = "Blues"

path1_0 = os.path.join(ruta_exp1, archivos1[0])
path2_0 = os.path.join(ruta_exp2, archivos2[0])
pwat1_0 = read_variable(path1_0, "pwat")
pwat2_0 = read_variable(path2_0, "pwat")
if pwat1_0 is None or pwat2_0 is None:
    print("  No se pudo leer pwat, figura 10 omitida.")
else:
    cf1 = bm1.contourf(x, y, to_np(pwat1_0), levels=levels_pwat, cmap=cmap_pwat, extend='max')
    cf2 = bm2.contourf(x, y, to_np(pwat2_0), levels=levels_pwat, cmap=cmap_pwat, extend='max')
    
    # Lectura de viento y conversión a numpy antes de submuestrear
    u1_0, v1_0 = read_wind_components(path1_0)
    u2_0, v2_0 = read_wind_components(path2_0)
    u1_np = to_np(u1_0)
    v1_np = to_np(v1_0)
    u2_np = to_np(u2_0)
    v2_np = to_np(v2_0)
    
    # Submuestreo con el mismo step
    u1_q = u1_np[::step, ::step]
    v1_q = v1_np[::step, ::step]
    u2_q = u2_np[::step, ::step]
    v2_q = v2_np[::step, ::step]
    
    bm1.quiver(x_q, y_q, u1_q, v1_q, scale=300, width=0.003, color='black', alpha=0.6)
    bm2.quiver(x_q, y_q, u2_q, v2_q, scale=300, width=0.003, color='black', alpha=0.6)
    
    cbar = plt.colorbar(cf1, ax=[ax1, ax2], orientation='horizontal', pad=0.05, label='mm', aspect=50)
    ax1.set_title(f"EXP_001\n{tiempos1[0]}")
    ax2.set_title(f"EXP_002\n{tiempos2[0]}")

    def animate10(i):
        ax1.clear(); ax2.clear()
        bm1 = get_basemap_fixed(ax1, lats_d02, lons_d02)
        bm2 = get_basemap_fixed(ax2, lats_d02, lons_d02)
        path1 = os.path.join(ruta_exp1, archivos1[i])
        path2 = os.path.join(ruta_exp2, archivos2[i])
        pwat1 = read_variable(path1, "pwat")
        pwat2 = read_variable(path2, "pwat")
        cf1 = bm1.contourf(x, y, to_np(pwat1), levels=levels_pwat, cmap=cmap_pwat, extend='max')
        cf2 = bm2.contourf(x, y, to_np(pwat2), levels=levels_pwat, cmap=cmap_pwat, extend='max')
        
        u1, v1 = read_wind_components(path1)
        u2, v2 = read_wind_components(path2)
        u1_np = to_np(u1)
        v1_np = to_np(v1)
        u2_np = to_np(u2)
        v2_np = to_np(v2)
        u1_q = u1_np[::step, ::step]
        v1_q = v1_np[::step, ::step]
        u2_q = u2_np[::step, ::step]
        v2_q = v2_np[::step, ::step]
        
        bm1.quiver(x_q, y_q, u1_q, v1_q, scale=300, width=0.003, color='black', alpha=0.6)
        bm2.quiver(x_q, y_q, u2_q, v2_q, scale=300, width=0.003, color='black', alpha=0.6)
        cbar.update_normal(cf1)
        ax1.set_title(f"EXP_001\n{tiempos1[i]}")
        ax2.set_title(f"EXP_002\n{tiempos2[i]}")
        return [cf1, cf2]

    anim10 = animation.FuncAnimation(fig, animate10, frames=n_frames, interval=200, repeat=True)
    anim10.save("Fig10_pwat_viento_superficie.gif", writer='pillow', fps=1)
    plt.close(fig)
    print("  Guardado: Fig10_pwat_viento_superficie.gif")

# ==================== FIGURA 11: Perfil vertical en Orihuela ====================
print("\n[Figura 11] Perfil vertical en Orihuela en momento de máxima precipitación")
serie_precip_orih1 = [p[iy_orih, ix_orih] for p in precip_acum1_full]
idx_max = np.argmax(serie_precip_orih1)
fecha_max = tiempos_full[idx_max]
print(f"  Máxima precipitación en Orihuela (EXP_001): {serie_precip_orih1[idx_max]:.1f} mm en {fecha_max}")
archivo_max1 = os.path.join(ruta_exp1, archivos1_all[idx_max])
archivo_max2 = os.path.join(ruta_exp2, archivos2_all[idx_max])
p1, theta1, qv1, wind1 = obtener_perfil_punto(archivo_max1, iy_orih, ix_orih)
p2, theta2, qv2, wind2 = obtener_perfil_punto(archivo_max2, iy_orih, ix_orih)
p1_hpa = p1 / 100
p2_hpa = p2 / 100

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle(f"Perfil vertical en Orihuela el {fecha_max}", fontsize=14)
axes[0].plot(theta1, p1_hpa, 'b-', label='EXP_001')
axes[0].plot(theta2, p2_hpa, 'r-', label='EXP_002')
axes[0].set_xlabel('Temperatura potencial (K)')
axes[0].set_ylabel('Presión (hPa)')
axes[0].invert_yaxis()
axes[0].grid(True); axes[0].legend(); axes[0].set_title('(a) Temperatura potencial')
axes[1].plot(qv1, p1_hpa, 'b-', label='EXP_001')
axes[1].plot(qv2, p2_hpa, 'r-', label='EXP_002')
axes[1].set_xlabel('Humedad específica (g/kg)')
axes[1].set_ylabel('Presión (hPa)')
axes[1].invert_yaxis()
axes[1].grid(True); axes[1].legend(); axes[1].set_title('(b) Humedad específica')
axes[2].plot(wind1, p1_hpa, 'b-', label='EXP_001')
axes[2].plot(wind2, p2_hpa, 'r-', label='EXP_002')
axes[2].set_xlabel('Velocidad del viento (m/s)')
axes[2].set_ylabel('Presión (hPa)')
axes[2].invert_yaxis()
axes[2].grid(True); axes[2].legend(); axes[2].set_title('(c) Viento horizontal')
plt.tight_layout()
plt.savefig("Fig11_perfil_vertical_orihuela.png", dpi=150)
plt.close()
print("  Guardado: Fig11_perfil_vertical_orihuela.png")



# ==================== FIGURA 12: Geopotencial 500 hPa + Presión nivel del mar suavizada (d01) ====================
print("\n[Figura 12] Geopotencial 500 hPa y Presión nivel del mar (slp suavizada) para d01")

from wrf import smooth2d

# Obtener archivos para d01
archivos1_d01_all, tiempos1_d01_all = obtener_archivos(ruta_exp1, dominio_grueso)
archivos2_d01_all, tiempos2_d01_all = obtener_archivos(ruta_exp2, dominio_grueso)

# Filtrar desde 2019-09-11 00:00:00 cada 3 horas
archivos1_d01, tiempos1_d01, _ = filtrar_y_submuestrear(archivos1_d01_all, tiempos1_d01_all, "2019-09-11 00:00:00", 3)
archivos2_d01, tiempos2_d01, _ = filtrar_y_submuestrear(archivos2_d01_all, tiempos2_d01_all, "2019-09-11 00:00:00", 3)
n_frames_d01 = min(len(archivos1_d01), len(archivos2_d01))
print(f"  d01: {n_frames_d01} frames (cada 3h)")

# Precalcular geopotencial y presión de nivel del mar suavizada
z1_list = []
z2_list = []
slp_smooth1_list = []
slp_smooth2_list = []

for i in range(n_frames_d01):
    path1 = os.path.join(ruta_exp1, archivos1_d01[i])
    path2 = os.path.join(ruta_exp2, archivos2_d01[i])
    
    # Geopotencial a 500 hPa
    z1 = read_variable(path1, "geopotencial")
    z2 = read_variable(path2, "geopotencial")
    z1_list.append(z1)
    z2_list.append(z2)
    
    # Presión a nivel del mar sin suavizar
    slp1 = read_variable(path1, "slp")
    slp2 = read_variable(path2, "slp")
    
    # Aplicar suavizado fuerte para eliminar ruido orográfico
    # radio 7, cenweight=4 (mayor suavizado que el original)
    if slp1 is not None:
        slp1_smooth = smooth2d(slp1, 11, cenweight=4)
        slp2_smooth = smooth2d(slp2, 11, cenweight=4)
    else:
        slp1_smooth = None
        slp2_smooth = None
    
    slp_smooth1_list.append(slp1_smooth)
    slp_smooth2_list.append(slp2_smooth)

# Coordenadas del mapa d01
x_d01, y_d01 = get_basemap_fixed(plt.gca(), lats_d01, lons_d01)(to_np(lons_d01), to_np(lats_d01))

# Crear figura con 2x2 subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("d01: Geopotencial 500 hPa (m) y Presión nivel del mar (hPa) - slp suavizada", fontsize=14)

# Niveles para geopotencial
levels_z = np.arange(5000, 6000, 25)
# Niveles para presión (rango típico de borrascas/anticiclones)
levels_slp = np.arange(980, 1035, 2)

# Configurar mapas base
bm_z1 = get_basemap_fixed(axes[0,0], lats_d01, lons_d01)
bm_z2 = get_basemap_fixed(axes[0,1], lats_d01, lons_d01)
bm_slp1 = get_basemap_fixed(axes[1,0], lats_d01, lons_d01)
bm_slp2 = get_basemap_fixed(axes[1,1], lats_d01, lons_d01)

x, y = bm_z1(to_np(lons_d01), to_np(lats_d01))

# Primer frame
cf_z1 = bm_z1.contourf(x, y, to_np(z1_list[0]), levels=levels_z, cmap='viridis', extend='both')
cf_z2 = bm_z2.contourf(x, y, to_np(z2_list[0]), levels=levels_z, cmap='viridis', extend='both')
cf_slp1 = bm_slp1.contourf(x, y, to_np(slp_smooth1_list[0]), levels=levels_slp, cmap='jet', extend='both')
cf_slp2 = bm_slp2.contourf(x, y, to_np(slp_smooth2_list[0]), levels=levels_slp, cmap='jet', extend='both')

# Barras de color
cbar_z = plt.colorbar(cf_z1, ax=axes[0,:], orientation='horizontal', pad=0.05, label='Geopotencial (m)')
cbar_slp = plt.colorbar(cf_slp1, ax=axes[1,:], orientation='horizontal', pad=0.05, label='Presión (hPa)')

axes[0,0].set_title(f"Geopotencial EXP_001\n{tiempos1_d01[0]}")
axes[0,1].set_title(f"Geopotencial EXP_002\n{tiempos2_d01[0]}")
axes[1,0].set_title(f"Presión SLP suavizada EXP_001\n{tiempos1_d01[0]}")
axes[1,1].set_title(f"Presión SLP suavizada EXP_002\n{tiempos2_d01[0]}")

def animate12(i):
    # Geopotencial
    axes[0,0].clear()
    axes[0,1].clear()
    bm_z1 = get_basemap_fixed(axes[0,0], lats_d01, lons_d01)
    bm_z2 = get_basemap_fixed(axes[0,1], lats_d01, lons_d01)
    cf_z1 = bm_z1.contourf(x, y, to_np(z1_list[i]), levels=levels_z, cmap='viridis', extend='both')
    cf_z2 = bm_z2.contourf(x, y, to_np(z2_list[i]), levels=levels_z, cmap='viridis', extend='both')
    axes[0,0].set_title(f"Geopotencial EXP_001\n{tiempos1_d01[i]}")
    axes[0,1].set_title(f"Geopotencial EXP_002\n{tiempos2_d01[i]}")
    cbar_z.update_normal(cf_z1)
    
    # Presión nivel del mar suavizada
    axes[1,0].clear()
    axes[1,1].clear()
    bm_slp1 = get_basemap_fixed(axes[1,0], lats_d01, lons_d01)
    bm_slp2 = get_basemap_fixed(axes[1,1], lats_d01, lons_d01)
    cf_slp1 = bm_slp1.contourf(x, y, to_np(slp_smooth1_list[i]), levels=levels_slp, cmap='jet', extend='both')
    cf_slp2 = bm_slp2.contourf(x, y, to_np(slp_smooth2_list[i]), levels=levels_slp, cmap='jet', extend='both')
    axes[1,0].set_title(f"Presión SLP suavizada EXP_001\n{tiempos1_d01[i]}")
    axes[1,1].set_title(f"Presión SLP suavizada EXP_002\n{tiempos2_d01[i]}")
    cbar_slp.update_normal(cf_slp1)
    
    return [cf_z1, cf_z2, cf_slp1, cf_slp2]

anim12 = animation.FuncAnimation(fig, animate12, frames=n_frames_d01, interval=200, repeat=True)
anim12.save("Fig12_geopotencial_presion_d01.gif", writer='pillow', fps=2)
plt.close(fig)
print("  Guardado: Fig12_geopotencial_presion_d01.gif")


print("\n" + "="*60)
print("TODAS LAS FIGURAS HAN SIDO GENERADAS")
print("="*60)