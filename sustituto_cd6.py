"""
Ajusta el sustituto lineal global del arbol explicado (corrida 35) y calcula su fidelidad.
Imprime SOLO tres numeros (a, b, R2).

El sustituto es una recta g(x) = a + b*x ajustada por minimos cuadrados a las PREDICCIONES
del arbol, f(x_i), en los tamanos funcionales x_i de CD6. No se ajusta a las horas reales.
La fidelidad R2 es el R2 entre f y g sobre esos mismos tamanos.

Requiere una copia propia de CD6 con columna 'Functional Size':
    python3 sustituto_cd6.py CD6.xlsx
"""

import sys
import numpy as np
import pandas as pd


def f(t):  # arbol de 15 nodos explicado (corrida 35)
    return (2 * t + 503.542) / np.sqrt(
        1 + (0.674437 * ((t - 399.364) / np.sqrt(1 + t * t))) ** 2
    )


d = pd.read_excel(sys.argv[1] if len(sys.argv) > 1 else "CD6.xlsx")
d.columns = [str(c).strip() for c in d.columns]
x = pd.to_numeric(d["Functional Size"], errors="coerce").dropna().to_numpy(float)

y = f(x)  # predicciones del arbol (no las horas reales)
b, a = np.polyfit(x, y, 1)  # minimiza sum (f(x_i) - g(x_i))^2
g = a + b * x
r2 = 1 - np.sum((y - g) ** 2) / np.sum((y - y.mean()) ** 2)
print(f"n = {len(x)}")
print(f"Sustituto global: E = {a:.0f} + {b:.2f} TF ; R2 = {r2:.3f}")
print(f"Prediccion promedio del arbol sobre CD6 = {y.mean():.1f} h")
