# xai-gp-effort-estimation

Post-hoc explainability of a multi-objective genetic programming (GP) model for software construction-effort estimation (ISBSG, dataset CD6).
Explicabilidad post-hoc de un modelo de programación genética multiobjetivo para estimar el esfuerzo de la fase de construcción.

Proyecto final del curso *Inteligencia Artificial Explicable* (Maestría en Inteligencia Artificial, Universidad Veracruzana).
Autora: Mariana Yazmín Vargas Segura.

Se explica un árbol de 15 nodos (corrida 35, semillas 31 a 60, ε = 0.005) con cinco técnicas: sustituto lineal global,
dependencia parcial/ICE, LIME, valores de Shapley y explicaciones contrafactuales. Con una sola variable, la dependencia
parcial coincide con la curva del modelo, así que no requiere un cálculo aparte.

## Contenido

### Scripts que no necesitan datos
Solo usan la fórmula del modelo, así que cualquiera puede ejecutarlos.

| Archivo | Qué hace |
|---|---|
| [`xai_cd6.py`](xai_cd6.py) | Reproduce las cifras de explicabilidad a partir de la fórmula del modelo |
| [`lime_sensibilidad.py`](lime_sensibilidad.py) | Sensibilidad de LIME al ancho de las perturbaciones y del núcleo |
| [`formulas_cd6_mo_semillas31_60.txt`](formulas_cd6_mo_semillas31_60.txt) | Las 30 fórmulas multiobjetivo (formato `corrida\|fórmula`) para la consistencia entre corridas |

### Scripts que necesitan datos de ISBSG
Los datos tienen licencia y **no están incluidos**. Quien tenga acceso a ISBSG puede ejecutarlos con su propia copia.

| Archivo | Qué hace |
|---|---|
| [`sustituto_cd6.py`](sustituto_cd6.py) | Ajusta el sustituto lineal global a las predicciones del árbol en los TF de CD6; imprime solo `a`, `b` y R² |
| [`agregados_cd6.py`](agregados_cd6.py) | Agregados sobre CD6: R², RMSE y MAE por cuartil |
| [`agregados_oof_cd6.py`](agregados_oof_cd6.py) | Errores por cuartil fuera de pliegue con IC bootstrap; imprime solo agregados |

> `agregados_oof_cd6.py` necesita el `AR.csv` de la corrida de mediana de MAR del modelo
> multiobjetivo de CD6, generado por el código de la tesis (no incluido en este repositorio
> por contener predicciones por proyecto).

## Datos
Los datos de ISBSG tienen licencia y no se redistribuyen. Este repositorio no contiene ningún dato de proyectos,
solo fórmulas de modelos y código. Todos los scripts que usan datos imprimen únicamente agregados.

## Uso
```
pip install -r requirements.txt

# Sin datos
python3 xai_cd6.py
python3 lime_sensibilidad.py

# Con una copia propia de CD6 (columnas 'Functional Size' y 'Effort')
python3 sustituto_cd6.py CD6.xlsx
python3 agregados_cd6.py CD6.xlsx
```
Probado con Python 3.9.12.