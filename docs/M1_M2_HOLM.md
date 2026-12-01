# M1 y M2: análisis añadidos y corrección de Holm

Solo cubre M1 y M2; M0 se ejecuta como referencia y su configuración no cambia.

```bash
pytest -q
python -m tfm_lidc.experimentos_m1_m2                  # todo, con permutaciones (cerca de 1 h 30 min en 2 núcleos)
python -m tfm_lidc.experimentos_m1_m2 --sin-controles  # sin permutaciones; la tabla queda sin p de permutación
```

Salidas en `resultados/comparaciones_m1_m2/`: `resumen_modelos.csv`, `comparaciones_holm.csv`, `calibracion_*.csv` e `importancia_*.csv`.

## 1. Qué se añadió

| Análisis | Dónde |
|---|---|
| M1b: metadatos + diámetro (logística y bosque) | `configs/modelos/m1b_*.yaml` |
| Ablaciones: sin sutileza; sin espiculación ni lobulación | `configs/modelos/m2_*_sin_*.yaml` |
| Regla R3a (`R3` del código = R3b de la memoria; R2 ya existía) | `data/nodulos.py` |
| Calibración: ECE, tabla de fiabilidad, temperatura | `evaluation/metricas.py`, `lineas_base.py` (línea 70) |
| F1, precisión, exactitud balanceada, matriz de confusión | `evaluation/metricas.py` |
| Importancia por permutación, por pliegue de prueba | `evaluation/importancia.py` |
| ΔAUC pareado y Holm | `evaluation/comparaciones.py` |
| Orquestador: familias, variantes y permutaciones | `experimentos_m1_m2.py` |
| Pruebas | `tests/test_m1_holm.py` |

(Rutas de código relativas a `src/tfm_lidc/`.)

## 2. Dónde se aplica Holm, paso a paso

**Paso 1 · Familias** — `experimentos_m1_m2.py`, línea 30, `FAMILIAS`:

| Familia | Comparaciones | m |
|---|---|---|
| A | Cinco modelos M2 frente a M0 | 5 |
| B | M1b (logística y bosque) frente a M0 | 2 |
| C | Cuatro ablaciones frente a su M2 completo | 4 |

**Paso 2 · p sin corregir** — `comparaciones.py`, línea 20, `delta_auc_pareado` (se llama en la línea 92 del orquestador). Remuestrea pacientes 2.000 veces y evalúa los dos modelos en la misma remuestra. En la línea 37 calcula el p bilateral: dos veces la fracción de réplicas al otro lado de cero, con corrección +1. Su mínimo es 0,001.

Antes de comparar, el orquestador comprueba que los modelos comparten partición (línea 83), nódulos y etiquetas.

**Paso 3 · Ajuste** — `comparaciones.py`, línea 42, `holm`:

| Línea | Qué hace |
|---|---|
| 57 | Ordena los p de menor a mayor |
| 58 | Multiplica el menor por m, el siguiente por m−1, …, el mayor por 1 |
| 59 | Máximo acumulado (equivale a detenerse en el primer fallo) y tope en 1 |
| 61 | Devuelve cada valor a su posición original |

**Paso 4 · Aplicación** — `comparaciones.py`, línea 65, `corregir_por_familia` (se llama en la línea 95 del orquestador):
- Línea 74, `p_holm`: dentro de cada regla y familia. **Resultado principal.**
- Línea 75, `p_holm_global`: las 11 comparaciones de una regla juntas. Análisis conservador.

Significativa si el p ajustado es ≤ 0,05. Los IC 95 % de la tabla **no** están corregidos.

**Pruebas** — `tests/test_m1_holm.py`: valores conocidos (línea 18), coincidencia con la definición escalonada en 200 casos al azar (línea 25), entradas inválidas (línea 37) y familias (línea 42).

**Dónde no se aplica:** al p de permutación de cada modelo, a los IC 95 % individuales ni entre reglas de etiquetado (cada regla es un análisis de sensibilidad aparte).

## 3. Decisiones que hay que escribir en la memoria

1. **Las familias se definieron después de conocer las diferencias de M2 frente a M0 sin corregir.** La memoria pide familias planificadas y su Tabla 23 no incluye estas. Deben declararse así, no como prerregistradas.
2. El p por percentiles del bootstrap es una aproximación, no una prueba exacta.
3. ECE con 10 intervalos de igual anchura. La temperatura se ajusta en la validación de cada pliegue; las métricas principales y las comparaciones usan la probabilidad **sin** reescalar. El IC del ECE por bootstrap es sesgado y conviene no citarlo.
4. Importancia: 30 repeticiones; grupos espiculación + lobulación y diámetro + volumen.
5. El bosque de M1b usa los hiperparámetros de M2 (500 árboles, 2 muestras por hoja).
6. Permutaciones: 1.000 en M1 y en las logísticas de M2; 200 en bosques y perceptrón.
7. Cada regla de etiquetado genera su propia partición (versionada en `particiones/`). Las cifras entre reglas no son pareadas.

## 4. Pendiente de la memoria para M1 y M2 (no incluido)

SHAP en M2; análisis con lectores disjuntos en M2; agregación de atributos por media; punto de operación con sensibilidad objetivo; rendimiento estratificado y análisis de errores de M2; sensibilidad al mínimo de lectores y a la agregación del diámetro; figura del diagrama de fiabilidad (están los datos).
