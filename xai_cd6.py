"""
Explicabilidad post-hoc del arbol de PG multiobjetivo de CD6 (ISBSG).
Reproduce las cifras del articulo SIN usar datos de proyectos: solo la formula del modelo.

Uso:  python3 xai_cd6.py
Requiere: numpy, scipy.
Las 30 formulas (corridas 31-60, eps=0.005) estan en formulas_cd6_mo_semillas31_60.txt (corrida|formula).
El arbol explicado es el de la corrida 35.
"""

import math
import numpy as np
from scipy.optimize import brentq


# ---------- modelo explicado (corrida 35) ----------
def f(x):
    """Arbol de 15 nodos (corrida 35): estimacion de esfuerzo (h) para un TF (PF)."""
    x = np.asarray(x, float)
    return (2 * x + 503.542) / np.sqrt(
        1 + (0.674437 * ((x - 399.364) / np.sqrt(1 + x * x))) ** 2
    )


def pend(x, h=1e-3):
    """Pendiente del modelo (h por PF): derivada numerica por diferencias centrales."""
    return (f(x + h) - f(x - h)) / (2 * h)


# ---------- constantes (resultados de: python3 sustituto_cd6.py CD6.xlsx) ----------
# Sustituto global: recta g(x) = SUST_A + SUST_B * x ajustada por minimos cuadrados
# a las PREDICCIONES del arbol en los TF de CD6 (no a las horas reales). R2 = 0.98.
SUST_A, SUST_B = 403.0, 1.83

# Prediccion promedio del arbol sobre los proyectos de CD6.
# Es la referencia de Shapley: aporte(x) = f(x) - PROM.
PROM = 2013.5

# Tamanos a explicar (PF): percentiles 5, 25, 50, 75 y 95 de CD6 (26, 336, 744,
# 1257, 2330), mas 100 (donde cambia la curva) y 3000 (zona de baja densidad,
# extrapolacion; fuera del 90 % central).
TAMS = [26, 100, 336, 744, 1257, 2330, 3000]


# ---------- LIME (implementacion propia, 1 variable) ----------
def lime(x, semilla, n=5000, rel=0.2, kw=0.75):
    r = np.random.default_rng(semilla)
    z = r.normal(x, rel * x, n)
    z = z[z > 0]
    w = np.exp(-(((z - x) / (rel * x)) ** 2) / kw**2)
    X = np.c_[np.ones_like(z), z - x]
    y = f(z)
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    res = y - X @ beta
    r2 = 1 - np.sum(w * res**2) / np.sum(w * (y - np.average(y, weights=w)) ** 2)
    return beta[1], r2


# ---------- Tabla principal: una fila por cada tamano de TAMS ----------
# Columnas:
#   TF               tamano funcional (PF)
#   E(h)             estimacion del modelo (horas)
#   pend             pendiente exacta del modelo (h por PF), derivada numerica
#   LIME             pendiente de LIME: media +- desviacion en 30 semillas
#   R2loc            fidelidad de la recta local de LIME (1 = identica al modelo)
#   Shapley(h)       aporte del tamano = E(h) - PROM (con una variable, es exacto)
#   err.sustituto%   error relativo de la recta global respecto al modelo:
#                    100 * (sustituto - modelo) / modelo
# En 3000 PF no se calcula LIME (fuera del 90 % central de CD6: extrapolacion).
print("TF   E(h)  pend  LIME(media+-sd, 30 sem.)  R2loc  Shapley(h)  err.sustituto%")
for x in TAMS:
    e = float(f(x))
    s = SUST_A + SUST_B * x  # estimacion de la recta global (sustituto)
    if x <= 2330:
        L = [lime(x, k) for k in range(30)]  # LIME repetido con 30 semillas
        lm = f"{np.mean([a for a,_ in L]):.3f}+-{np.std([a for a,_ in L]):.3f}"
        r2 = f"{np.mean([b for _,b in L]):.3f}"
    else:
        lm, r2 = "---", "---"
    print(
        f"{x:5d} {e:7.1f} {float(pend(x)):5.2f}  {lm:>22}  {r2:>6}  {e-PROM:9.0f}  {100*(s-e)/e:8.1f}"
    )

print("\nEstabilidad: pendiente al desplazar TF -10,-5,+5,+10 %")
for x in [26, 100, 336, 744, 1257]:
    print(x, [round(float(pend(x * (1 + d))), 2) for d in (-0.1, -0.05, 0.05, 0.1)])

print("\nContrafactuales (objetivo h: TF modelo, TF sustituto)")
for E in [500, 1000, 2000, 4000]:
    print(
        E, round(brentq(lambda t: f(t) - E, 1, 2e4), 1), round((E - SUST_A) / SUST_B, 1)
    )
print(
    "+20 % de tamano al proyecto mediano:",
    round(float(f(744)), 1),
    "->",
    round(float(f(744 * 1.2)), 1),
    f"({100*(float(f(744*1.2))/float(f(744))-1):.1f} %)",
)

# ---------- Sustituto por regiones ----------
x = np.linspace(500, 2330, 2000)
y = f(x)
A = np.c_[np.ones_like(x), x]
b = np.linalg.lstsq(A, y, rcond=None)[0]
print(
    "\nSustituto por regiones (500-2330 PF): E = %.1f + %.3f TF ; error rel. max = %.2f %%"
    % (b[0], b[1], (100 * abs(y - A @ b) / y).max())
)
print(
    "Pendiente maxima del modelo: %.2f h/PF en TF=%.0f"
    % (
        max(pend(np.linspace(1, 3000, 30000))),
        np.linspace(1, 3000, 30000)[np.argmax(pend(np.linspace(1, 3000, 30000)))],
    )
)
# ---------- Consistencia entre los 30 arboles (corridas 31-60) ----------
# El analisis anterior (LIME, Shapley, contrafactuales, cuartiles) se hizo solo con
# el arbol explicado (corrida 35). Aqui se repite lo que describe la FORMA de la
# curva en los 30 arboles multiobjetivo, para saber que conclusiones son de la
# familia y cuales son solo de ese arbol:
#   - pendiente del modelo (h por PF) en varios tamanos: mediana, cuartiles y rango;
#   - cuantos arboles son crecientes en [1, 2330] PF;
#   - cuantos tienen mas pendiente a 100 PF que a 744 PF (economias de escala).

add = lambda a, b: a + b
sub = lambda a, b: a - b
mul = lambda a, b: a * b
aq = lambda a, b: a / np.sqrt(1 + b * b)


def ev(s, t):
    with np.errstate(all="ignore"):
        return np.broadcast_to(
            eval(s, {"add": add, "sub": sub, "mul": mul, "aq": aq, "TF": t}), t.shape
        ).astype(float)


arboles = {}
for linea in open("formulas_cd6_mo_semillas31_60.txt"):
    k, s = linea.strip().split("|", 1)
    arboles[int(k)] = s


def pen(s, t):
    return (ev(s, np.array([t + 0.5])) - ev(s, np.array([t - 0.5])))[0]


print("\nPendiente por arbol (30 arboles): TF, mediana, [Q1,Q3], min-max")
for t in [100, 336, 744, 1257, 2000]:
    v = np.array([pen(s, t) for s in arboles.values()])
    print(
        t,
        round(np.median(v), 2),
        np.percentile(v, [25, 75]).round(2),
        v.min().round(2),
        v.max().round(2),
    )
g = np.linspace(1, 2330, 2000)
print(
    "arboles crecientes en [1,2330]:",
    sum((np.diff(ev(s, g)) >= -1e-9).all() for s in arboles.values()),
    "de 30",
)
print(
    "arboles con pendiente(100) > pendiente(744):",
    sum(pen(s, 100) > pen(s, 744) for s in arboles.values()),
    "de 30",
)
print(
    "prediccion a 336 PF: mediana de 30 arboles =",
    round(float(np.median([ev(s, np.array([336.0]))[0] for s in arboles.values()])), 0),
    "; arbol explicado =",
    round(float(f(336)), 0),
)
