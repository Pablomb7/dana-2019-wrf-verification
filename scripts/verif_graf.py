# -*- coding: utf-8 -*-
"""
Created on Mon May 18 11:11:37 2026

@author: Pablo
"""

"""
Comparativa de Verificación Espacial (EXP_001 vs EXP_002)
Genera gráficos de líneas cruzando umbrales de precipitación por día.
"""

import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. DATOS EXTRAÍDOS DE LAS GRÁFICAS
# ==========================================
umbrales_etiquetas = ['1 mm', '5 mm', '10 mm', '20 mm', '50 mm']
x = np.arange(len(umbrales_etiquetas))

# Estructura: datos[día][métrica][experimento] = [val_1, val_5, val_10, val_20, val_50]
datos = {
    '11': {
        'pod': {'exp1': [0.873, 0.567, 0.310, 0.303, 0.037], 'exp2': [0.879, 0.617, 0.397, 0.326, 0.068]},
        'far': {'exp1': [0.009, 0.026, 0.132, 0.194, 0.611], 'exp2': [0.009, 0.030, 0.164, 0.341, 0.717]},
        'csi': {'exp1': [0.866, 0.558, 0.296, 0.283, 0.035], 'exp2': [0.873, 0.606, 0.368, 0.279, 0.058]}
    },
    '12': {
        'pod': {'exp1': [0.950, 0.914, 0.860, 0.696, 0.557], 'exp2': [0.972, 0.880, 0.795, 0.687, 0.595]},
        'far': {'exp1': [0.046, 0.038, 0.036, 0.057, 0.163], 'exp2': [0.024, 0.021, 0.028, 0.052, 0.109]},
        'csi': {'exp1': [0.909, 0.882, 0.833, 0.668, 0.502], 'exp2': [0.949, 0.863, 0.777, 0.662, 0.555]}
    },
    '13': {
        'pod': {'exp1': [1.000, 0.987, 0.963, 0.904, 0.986], 'exp2': [1.000, 0.993, 0.941, 0.830, 0.830]},
        'far': {'exp1': [0.011, 0.048, 0.093, 0.399, 0.814], 'exp2': [0.011, 0.048, 0.094, 0.411, 0.799]},
        'csi': {'exp1': [0.989, 0.941, 0.876, 0.565, 0.185], 'exp2': [0.989, 0.946, 0.858, 0.526, 0.193]}
    }
}

# Colores consistentes con las gráficas de barras
colores = {'pod': '#55a868', 'far': '#c44e52', 'csi': '#8172b2'}

# ==========================================
# 2. GENERACIÓN DE LAS GRÁFICAS
# ==========================================
print("Generando gráficas comparativas...")

for dia, metricas in datos.items():
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('white')

    # Graficar POD (Verde)
    ax.plot(x, metricas['pod']['exp1'], marker='o', markersize=6, color=colores['pod'], 
            linestyle='-', linewidth=2.5, label='POD (EXP_001)')
    ax.plot(x, metricas['pod']['exp2'], marker='s', markersize=6, color=colores['pod'], 
            linestyle='--', linewidth=2.5, label='POD (EXP_002)')

    # Graficar FAR (Rojo)
    ax.plot(x, metricas['far']['exp1'], marker='o', markersize=6, color=colores['far'], 
            linestyle='-', linewidth=2.5, label='FAR (EXP_001)')
    ax.plot(x, metricas['far']['exp2'], marker='s', markersize=6, color=colores['far'], 
            linestyle='--', linewidth=2.5, label='FAR (EXP_002)')

    # Graficar CSI (Morado)
    ax.plot(x, metricas['csi']['exp1'], marker='o', markersize=6, color=colores['csi'], 
            linestyle='-', linewidth=2.5, label='CSI (EXP_001)')
    ax.plot(x, metricas['csi']['exp2'], marker='s', markersize=6, color=colores['csi'], 
            linestyle='--', linewidth=2.5, label='CSI (EXP_002)')

    # Estética del gráfico
    ax.set_title(f'Sensibilidad del Modelo a la Lluvia Extrema - Día {dia}', fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel('Umbral de Precipitación', fontsize=12, fontweight='bold')
    ax.set_ylabel('Índice Categórico (0 a 1)', fontsize=12, fontweight='bold')
    
    # Ejes y Rejilla
    ax.set_xticks(x)
    ax.set_xticklabels(umbrales_etiquetas, fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, linestyle='--', alpha=0.6)

    # Leyenda situada fuera del gráfico para no tapar las líneas
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10, 
              title='Métricas y Experimentos', title_fontsize=11)

    plt.tight_layout()
    nombre_archivo = f'Comparativa_Umbrales_Dia_{dia}.png'
    plt.savefig(nombre_archivo, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f" -> Guardado: {nombre_archivo}")

print("\n¡Proceso finalizado! Revisa las 3 nuevas imágenes generadas.")