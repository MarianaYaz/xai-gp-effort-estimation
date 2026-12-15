"""
Errores por cuartil de TF fuera de pliegue (validacion), con IC bootstrap:
modelo de PG multiobjetivo vs regresion lineal (RL). Imprime solo agregados.

Entrada: AR.csv de la corrida de mediana de MAR (CD6, semillas 31-60, eps=0.005),
con columnas TF, Esfuerzo (horas) y Prediccion_GPC (prediccion fuera de pliegue).
Uso:  python3 agregados_oof_cd6.py <ruta al AR.csv>
"""

import sys
import numpy as np
import pandas as pd

# ---------- 1. Datos ----------
d = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
tf = d["TF"].values.astype(float)
y = d["Esfuerzo"].values.astype(float)
p = d["Prediccion_GPC"].values.astype(float)
n = len(tf)

# ---------- 2. Error de la RL fuera de pliegue ----------
# Validacion cruzada de 10 pliegues, repetida con 20 particiones al azar;
# se promedia el error absoluto de cada proyecto.
acc = np.zeros(n)
for s in range(20):
    r = np.random.default_rng(s)
    idx = r.permutation(n)
    pr = np.zeros(n)
    for f in np.array_split(idx, 10):  # pliegue de prueba
        tr = np.setdiff1d(idx, f)  # los otros 9 pliegues
        b = np.polyfit(tf[tr], y[tr], 1)  # recta ajustada sin el pliegue
        pr[f] = np.polyval(b, tf[f])
    acc += abs(y - pr)

ea = abs(y - p)  # error del modelo, por proyecto
er = acc / 20  # error de la RL, por proyecto

# ---------- 3. Grupos ----------
q = np.percentile(tf, [0, 25, 50, 75, 100])
g = np.digitize(tf, q[1:-1], right=True)  # cuartil de TF: 0 a 3
grupos = {f"Q{k+1}": g == k for k in range(4)}
grupos["<180"] = tf < 180
grupos[">=500"] = tf >= 500
grupos["todos"] = np.ones(n, bool)

# ---------- 4. Diferencia de error e IC 95 % (bootstrap pareado) ----------
# dif = 100 * (MAE modelo / MAE RL - 1); negativo = el modelo se equivoca menos.
# 5000 remuestreos de proyectos por grupo, los mismos para ambos modelos.
rng = np.random.default_rng(0)
for k, m in grupos.items():
    ii = np.where(m)[0]
    bs = [
        100 * (ea[s].mean() / er[s].mean() - 1)
        for s in (rng.choice(ii, len(ii)) for _ in range(5000))
    ]
    dif = 100 * (ea[m].mean() / er[m].mean() - 1)
    print(
        f"{k} n={m.sum()} MAE modelo {ea[m].mean():.0f} MAE RL {er[m].mean():.0f} "
        f"dif {dif:+.0f}% IC95 [{np.percentile(bs, 2.5):+.0f},{np.percentile(bs, 97.5):+.0f}]"
    )
