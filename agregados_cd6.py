"""
Calcula SOLO agregados de CD6 (sin filas de proyectos): regresion lineal sobre los
datos, metricas del arbol y de la RL, y errores por cuartil de TF.
Requiere una copia propia de CD6 con columnas 'Functional Size' y 'Effort' (horas):
    python3 agregados_cd6.py CD6.xlsx
"""
import sys
import numpy as np
import pandas as pd

d = pd.read_excel(sys.argv[1] if len(sys.argv) > 1 else "CD6.xlsx")
d.columns = [str(c).strip() for c in d.columns]
x = pd.to_numeric(d["Functional Size"], errors="coerce").to_numpy(float)
y = pd.to_numeric(d["Effort"], errors="coerce").to_numpy(float)
ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]

def arbol35(t):   # arbol de 15 nodos explicado (corrida 35)
    return (2*t + 503.542) / np.sqrt(1 + (0.674437*((t - 399.364)/np.sqrt(1 + t*t)))**2)

b1, b0 = np.polyfit(x, y, 1)            # regresion lineal ajustada a todo CD6
gp, rl = arbol35(x), b0 + b1*x

def met(p):
    e = y - p
    return dict(R2=1 - np.sum(e**2)/np.sum((y - y.mean())**2), RMSE=np.sqrt(np.mean(e**2)),
                MAE=np.mean(np.abs(e)), MdAE=np.median(np.abs(e)))

print(f"N = {len(x)}")
print(f"Regresion lineal sobre todo CD6: Effort = {b0:.1f} + {b1:.3f} TF")
print("OJO: el arbol se entreno con 9/10 de CD6, asi que estas metricas son sobre todo CD6 (no son de validacion).")
for nombre, p in (("Arbol 35", gp), ("Regresion lineal", rl)):
    m = met(p); print(f"{nombre}: " + ", ".join(f"{k}={v:.3f}" for k, v in m.items()))

print(f"\nPrediccion promedio del arbol 35 sobre CD6 = {gp.mean():.1f} h   (el articulo usa 2013)")
print("Percentiles de TF  p5, p25, p50, p75, p95:", np.percentile(x, [5, 25, 50, 75, 95]).round(0))
print(f"% de proyectos con TF < 180: {100*np.mean(x < 180):.1f} ; TF < 500: {100*np.mean(x < 500):.1f} ; TF > 2330: {100*np.mean(x > 2330):.1f}")

q = np.percentile(x, [0, 25, 50, 75, 100]); g = np.digitize(x, q[1:-1], right=True)
print("\nPor cuartil de TF:  n | TF rango | MAE arbol | MAE RL | mediana horas/PF")
for k in range(4):
    m = g == k
    print(f"Q{k+1}: {m.sum():3d} | {x[m].min():.0f}-{x[m].max():.0f} | {np.mean(np.abs(y[m]-gp[m])):7.1f} | "
          f"{np.mean(np.abs(y[m]-rl[m])):7.1f} | {np.median(y[m]/x[m]):.2f}")
m = x < 180
print(f"\nTF < 180 (n={m.sum()}): MAE arbol {np.mean(np.abs(y[m]-gp[m])):.1f}, MAE RL {np.mean(np.abs(y[m]-rl[m])):.1f}, "
      f"mediana horas/PF {np.median(y[m]/x[m]):.2f}")
m = x >= 500
print(f"TF >= 500 (n={m.sum()}): MAE arbol {np.mean(np.abs(y[m]-gp[m])):.1f}, MAE RL {np.mean(np.abs(y[m]-rl[m])):.1f}, "
      f"mediana horas/PF {np.median(y[m]/x[m]):.2f}")
