"""Sensibilidad de LIME al ancho del vecindario. Solo usa la formula del modelo (sin datos de ISBSG).
Uso (desde la carpeta de xai_cd6.py):  python3 lime_sensibilidad.py"""
import numpy as np
exec(open('xai_cd6.py').read().split('print("TF   E(h)')[0])
T = [26, 100, 336, 744, 1257, 2330, 3000]
for rel in (0.05, 0.1, 0.2, 0.4):          # desviacion de las perturbaciones (fraccion del TF)
    for kw in (0.25, 0.5, 0.75, 1.5, 3.0):  # ancho del nucleo (en desviaciones)
        dev, sd, r2 = [], [], []
        for x in T:
            L = np.array([lime(x, k, rel=rel, kw=kw) for k in range(30)])
            dev.append(100*abs(L[:, 0].mean() - pend(x))/pend(x)); sd.append(L[:, 0].std(ddof=1)); r2.append(L[:, 1].min())
        print(f"rel={rel:.2f} kw={kw:.2f} | desv. max vs derivada {max(dev):.1f}% (336 PF: {dev[2]:.1f}%) | sd max {max(sd):.3f} h/PF | R2 local min {min(r2):.3f}")
