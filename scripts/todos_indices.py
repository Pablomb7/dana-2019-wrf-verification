# -*- coding: utf-8 -*-
"""
Created on Wed May 27 11:48:14 2026

@author: Pablo
"""


"""
Comparativa de Verificación Espacial (EXP_001 vs EXP_002)
Calcula índices categóricos para múltiples umbrales y genera
gráficos comparativos por día: FBI, TSS y resto de índices.
"""

import os
import glob
import re
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, to_np
from scipy.interpolate import griddata
from dana_verif import config as cfg  # data paths: see config.example.yaml

# ==========================================
# 1. CONFIGURACIÓN Y RUTAS
# ==========================================
ruta_exp1 = str(cfg.EXP_001)
ruta_exp2 = str(cfg.EXP_002)
ruta_aemet = str(cfg.ROCIO_FILE)
dominio = "d02"

# Límites geográficos
lon_min, lon_max = -3.0, 2.0
lat_min, lat_max = 36.0, 39.5

# Umbrales a evaluar (mm)
umbrales = [1.0, 5.0, 10.0, 20.0, 50.0]
umbrales_etiquetas = ['1 mm', '5 mm', '10 mm', '20 mm', '50 mm']

# Días a analizar
dias = [
    ("2019-09-11 00:00:00", "2019-09-12 00:00:00", "2019-09-11", "11"),
    ("2019-09-12 00:00:00", "2019-09-13 00:00:00", "2019-09-12", "12"),
    ("2019-09-13 00:00:00", "2019-09-14 00:00:00", "2019-09-13", "13")
]

# ==========================================
# 2. CARGA DE DATOS DE AEMET
# ==========================================
print("Cargando y recortando la rejilla de AEMET...")
ds_aemet = xr.open_dataset(ruta_aemet).set_coords(['lat', 'lon']).squeeze('height', drop=True)
mascara = (ds_aemet.lon >= lon_min) & (ds_aemet.lon <= lon_max) & (ds_aemet.lat >= lat_min) & (ds_aemet.lat <= lat_max)
ds_recortado = ds_aemet.where(mascara, drop=True)
glon_aemet = ds_recortado.lon.values
glat_aemet = ds_recortado.lat.values

# ==========================================
# 3. FUNCIONES WRF
# ==========================================
def obtener_archivos_y_tiempos(ruta, dom):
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

def obtener_coordenadas_wrf(archivos_wrf):
    nc0 = Dataset(archivos_wrf[0], 'r')
    lats, lons = to_np(latlon_coords(getvar(nc0, "slp"))[0]), to_np(latlon_coords(getvar(nc0, "slp"))[1])
    nc0.close()
    return lats, lons

# ==========================================
# 4. FUNCIÓN DE CÁLCULO DE ÍNDICES
# ==========================================
def calcular_indices(a, b, c, d):
    """Calcula POD, FAR, FPR, CSI, PC, FBI, TSS a partir de la tabla de contingencia."""
    N = a + b + c + d
    if N == 0:
        return {k: np.nan for k in ['POD','FAR','FPR','CSI','PC','FBI','TSS','a','b','c','d']}
    
    obs_si = a + c
    obs_no = b + d
    fcst_si = a + b
    
    POD = a / obs_si if obs_si > 0 else np.nan
    FAR = b / fcst_si if fcst_si > 0 else np.nan
    FPR = b / obs_no if obs_no > 0 else np.nan
    CSI = a / (a + b + c) if (a + b + c) > 0 else np.nan
    PC  = (a + d) / N
    FBI = fcst_si / obs_si if obs_si > 0 else np.nan
    TSS = POD - FPR if (not np.isnan(POD) and not np.isnan(FPR)) else np.nan
    
    return {'POD': POD, 'FAR': FAR, 'FPR': FPR, 'CSI': CSI,
            'PC': PC, 'FBI': FBI, 'TSS': TSS, 'a': a, 'b': b, 'c': c, 'd': d}

# ==========================================
# 5. PROCESAMIENTO PARA CADA EXPERIMENTO
# ==========================================
# Diccionario para almacenar: resultados[experimento][dia_str][indice] = [val_1, val_5, val_10, val_20, val_50]
resultados = {'EXP_001': {}, 'EXP_002': {}}

for exp_nombre, ruta_exp in [('EXP_001', ruta_exp1), ('EXP_002', ruta_exp2)]:
    print(f"\n{'='*60}")
    print(f"Procesando {exp_nombre}...")
    print('='*60)
    
    archivos_wrf, tiempos_wrf = obtener_archivos_y_tiempos(ruta_exp, dominio)
    lats_wrf, lons_wrf = obtener_coordenadas_wrf(archivos_wrf)
    puntos_wrf = np.c_[lons_wrf.ravel(), lats_wrf.ravel()]
    
    for start, end, fecha_str, dia_str in dias:
        print(f"\n  Día {dia_str} ({fecha_str})...")
        
        # Inicializar diccionario para este día
        if dia_str not in resultados[exp_nombre]:
            resultados[exp_nombre][dia_str] = {k: [] for k in ['POD','FAR','FPR','CSI','PC','FBI','TSS']}
        
        try:
            idx_start = tiempos_wrf.index(start)
            idx_end = tiempos_wrf.index(end)
        except ValueError:
            print(f"    Error: Fechas no encontradas. Rellenando con NaN.")
            for umb in umbrales:
                for k in resultados[exp_nombre][dia_str]:
                    resultados[exp_nombre][dia_str][k].append(np.nan)
            continue
        
        # Precipitación acumulada WRF
        precip_wrf = obtener_precip_acum(archivos_wrf[idx_end]) - obtener_precip_acum(archivos_wrf[idx_start])
        
        # Interpolar a malla AEMET
        wrf_regridded = griddata(puntos_wrf, precip_wrf.ravel(),
                                 (glon_aemet, glat_aemet),
                                 method='linear', fill_value=0)
        
        # Observación AEMET
        precip_aemet = ds_recortado['precipitation'].sel(time=fecha_str).squeeze().compute().values
        
        # Máscara de puntos válidos (tierra)
        mascara_valida = ~np.isnan(precip_aemet)
        obs = precip_aemet[mascara_valida]
        mod = wrf_regridded[mascara_valida]
        
        # Calcular índices para cada umbral
        for umb in umbrales:
            a = np.sum((obs >= umb) & (mod >= umb))
            b = np.sum((obs < umb) & (mod >= umb))
            c = np.sum((obs >= umb) & (mod < umb))
            d = np.sum((obs < umb) & (mod < umb))
            
            indices = calcular_indices(a, b, c, d)
            for k in resultados[exp_nombre][dia_str]:
                resultados[exp_nombre][dia_str][k].append(indices[k])
        
        print(f"    Umbrales procesados: {len(umbrales)}")

# ==========================================
# 6. MOSTRAR TABLA RESUMEN
# ==========================================
print("\n" + "="*80)
print("  RESUMEN DE ÍNDICES CALCULADOS")
print("="*80)

for dia_str in ['11', '12', '13']:
    print(f"\n--- Día {dia_str} ---")
    print(f"{'Índice':<6} {'Umbral':<8} {'EXP_001':<10} {'EXP_002':<10}")
    print("-"*40)
    for indice in ['POD', 'FAR', 'FPR', 'CSI', 'PC', 'FBI', 'TSS']:
        for i, umb in enumerate(umbrales):
            v1 = resultados['EXP_001'][dia_str][indice][i]
            v2 = resultados['EXP_002'][dia_str][indice][i]
            print(f"{indice:<6} {umb:5.1f} mm  {v1:8.4f}   {v2:8.4f}")
        print()

# ==========================================
# 7. GENERACIÓN DE GRÁFICAS (3 por día)
# ==========================================
print("\n" + "="*60)
print("  GENERANDO GRÁFICAS COMPARATIVAS")
print("="*60)

x = np.arange(len(umbrales_etiquetas))

# Colores para cada índice
colores_indices = {
    'POD': '#27ae60',   # verde
    'FAR': '#e74c3c',   # rojo
    'FPR': '#e67e22',   # naranja
    'CSI': '#3498db',   # azul
    'PC':  '#1abc9c',   # turquesa
    'FBI': '#8e44ad',   # morado
    'TSS': '#2c3e50'    # gris oscuro
}

# Nombres legibles para las leyendas
nombres_indices = {
    'POD': 'POD (Probability of Detection)',
    'FAR': 'FAR (False Alarm Ratio)',
    'FPR': 'FPR (False Positive Rate)',
    'CSI': 'CSI (Critical Success Index)',
    'PC':  'PC (Proportion Correct)',
    'FBI': 'FBI (Frequency Bias Index)',
    'TSS': 'TSS (True Skill Statistic)'
}

for start, end, fecha_str, dia_str in dias:
    print(f"\n  Generando gráficas para Día {dia_str}...")
    
    # ==========================================
    # GRÁFICO 1: FBI
    # ==========================================
    fig1, ax1 = plt.subplots(figsize=(9, 6))
    fig1.patch.set_facecolor('white')
    
    ax1.plot(x, resultados['EXP_001'][dia_str]['FBI'], 
             marker='o', markersize=8, color=colores_indices['FBI'],
             linestyle='-', linewidth=2.5, label='FBI (EXP_001)')
    ax1.plot(x, resultados['EXP_002'][dia_str]['FBI'], 
             marker='s', markersize=8, color=colores_indices['FBI'],
             linestyle='--', linewidth=2.5, label='FBI (EXP_002)')
    
    # Línea de referencia (FBI = 1)
    ax1.axhline(y=1.0, color='black', linestyle=':', linewidth=1.5, alpha=0.7, label='FBI perfecto = 1')
    ax1.axhspan(0.8, 1.2, alpha=0.15, color='green', label='Rango aceptable (0.8-1.2)')
    
    ax1.set_title(f'Frequency Bias Index (FBI) - Día {dia_str}', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel('Umbral de Precipitación', fontsize=12, fontweight='bold')
    ax1.set_ylabel('FBI', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(umbrales_etiquetas, fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(fontsize=10, loc='best')
    
    # Anotar valores en los puntos
    for i, (v1, v2) in enumerate(zip(resultados['EXP_001'][dia_str]['FBI'],
                                       resultados['EXP_002'][dia_str]['FBI'])):
        if not np.isnan(v1):
            ax1.annotate(f'{v1:.2f}', (x[i], v1), textcoords="offset points", 
                        xytext=(0, 12), ha='center', fontsize=8, color='blue')
        if not np.isnan(v2):
            ax1.annotate(f'{v2:.2f}', (x[i], v2), textcoords="offset points", 
                        xytext=(0, -18), ha='center', fontsize=8, color='red')
    
    plt.tight_layout()
    fig1.savefig(f'FBI_Dia_{dia_str}.png', dpi=200, bbox_inches='tight')
    plt.close(fig1)
    print(f"    -> Guardado: FBI_Dia_{dia_str}.png")
    
    # ==========================================
    # GRÁFICO 2: TSS
    # ==========================================
    fig2, ax2 = plt.subplots(figsize=(9, 6))
    fig2.patch.set_facecolor('white')
    
    ax2.plot(x, resultados['EXP_001'][dia_str]['TSS'], 
             marker='o', markersize=8, color=colores_indices['TSS'],
             linestyle='-', linewidth=2.5, label='TSS (EXP_001)')
    ax2.plot(x, resultados['EXP_002'][dia_str]['TSS'], 
             marker='s', markersize=8, color=colores_indices['TSS'],
             linestyle='--', linewidth=2.5, label='TSS (EXP_002)')
    
    # Líneas de referencia
    ax2.axhline(y=0.0, color='black', linestyle=':', linewidth=1.5, alpha=0.7, label='Sin skill (TSS=0)')
    ax2.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Perfecto (TSS=1)')
    
    ax2.set_title(f'True Skill Statistic (TSS) - Día {dia_str}', fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlabel('Umbral de Precipitación', fontsize=12, fontweight='bold')
    ax2.set_ylabel('TSS', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(umbrales_etiquetas, fontsize=11)
    ax2.set_ylim(-0.1, 1.1)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(fontsize=10, loc='best')
    
    for i, (v1, v2) in enumerate(zip(resultados['EXP_001'][dia_str]['TSS'],
                                       resultados['EXP_002'][dia_str]['TSS'])):
        if not np.isnan(v1):
            ax2.annotate(f'{v1:.2f}', (x[i], v1), textcoords="offset points", 
                        xytext=(0, 12), ha='center', fontsize=8, color='blue')
        if not np.isnan(v2):
            ax2.annotate(f'{v2:.2f}', (x[i], v2), textcoords="offset points", 
                        xytext=(0, -18), ha='center', fontsize=8, color='red')
    
    plt.tight_layout()
    fig2.savefig(f'TSS_Dia_{dia_str}.png', dpi=200, bbox_inches='tight')
    plt.close(fig2)
    print(f"    -> Guardado: TSS_Dia_{dia_str}.png")
    
    # ==========================================
    # GRÁFICO 3: RESTO DE ÍNDICES (POD, FAR, FPR, CSI, PC)
    # ==========================================
    fig3, ax3 = plt.subplots(figsize=(10, 7))
    fig3.patch.set_facecolor('white')
    
    indices_resto = ['POD', 'FAR', 'FPR', 'CSI', 'PC']
    
    for indice in indices_resto:
        color = colores_indices[indice]
        # EXP_001: línea continua
        ax3.plot(x, resultados['EXP_001'][dia_str][indice], 
                 marker='o', markersize=7, color=color,
                 linestyle='-', linewidth=2.2, label=f'{nombres_indices[indice]} (EXP_001)')
        # EXP_002: línea discontinua
        ax3.plot(x, resultados['EXP_002'][dia_str][indice], 
                 marker='s', markersize=7, color=color,
                 linestyle='--', linewidth=2.2, label=f'{nombres_indices[indice]} (EXP_002)')
    
    ax3.set_title(f'Índices Categóricos - Día {dia_str}', fontsize=14, fontweight='bold', pad=15)
    ax3.set_xlabel('Umbral de Precipitación', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Valor del Índice', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(umbrales_etiquetas, fontsize=11)
    ax3.set_ylim(-0.05, 1.1)
    ax3.grid(True, linestyle='--', alpha=0.5)
    
    # Leyenda compacta
    ax3.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8, 
               title='Índice (___ EXP_001, --- EXP_002)', title_fontsize=9)
    
    plt.tight_layout()
    fig3.savefig(f'Indices_Dia_{dia_str}.png', dpi=200, bbox_inches='tight')
    plt.close(fig3)
    print(f"    -> Guardado: Indices_Dia_{dia_str}.png")

# ==========================================
# 8. EXPORTAR DATOS A CSV
# ==========================================
print("\n" + "="*60)
print("  EXPORTANDO RESULTADOS A CSV")
print("="*60)

filas_csv = []
for dia_str in ['11', '12', '13']:
    for exp in ['EXP_001', 'EXP_002']:
        for i, umb in enumerate(umbrales):
            fila = {'Dia': dia_str, 'Experimento': exp, 'Umbral_mm': umb}
            for indice in ['POD', 'FAR', 'FPR', 'CSI', 'PC', 'FBI', 'TSS']:
                fila[indice] = resultados[exp][dia_str][indice][i]
            filas_csv.append(fila)

df_csv = pd.DataFrame(filas_csv)
csv_filename = 'comparativa_umbrales_EXP001_vs_EXP002.csv'
df_csv.to_csv(csv_filename, index=False, float_format='%.4f')
print(f"  -> Guardado: {csv_filename}")

print(f"\n{'='*60}")
print("¡PROCESO FINALIZADO!")
print(f"  - 9 gráficos generados (3 por día)")
print(f"  - 1 archivo CSV con todos los resultados")
print(f"{'='*60}")