"""Comparaciones pareadas de AUC entre modelos y corrección de Holm (apartado 3.3.7.1; RF-M07).

Cadena de cálculo:
  1. `delta_auc_pareado`: los dos modelos se evalúan sobre las MISMAS remuestras de pacientes y se guarda la
     diferencia de AUC de cada una. De ahí salen el IC 95 % y un p-valor bilateral SIN corregir.
  2. `holm`: ajusta los p-valores de una FAMILIA de comparaciones para controlar la probabilidad de declarar
     al menos una diferencia falsa dentro de esa familia (error por familia).
  3. `corregir_por_familia`: aplica el paso 2 a cada familia por separado y, como análisis conservador, también a
     todas las comparaciones de una misma regla de etiquetado juntas.

El IC 95 % NO está corregido por Holm: un IC que excluye el cero puede dejar de ser significativo tras la corrección.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def delta_auc_pareado(y, p_a, p_b, grupos, n_boot: int = 2000, semilla: int = 42) -> dict:
    """ΔAUC = AUC(a) − AUC(b) sobre los mismos nódulos, con bootstrap por paciente.

    p-valor bilateral por percentiles: 2 · min(fracción de réplicas ≤ 0, fracción ≥ 0), con la corrección +1 para
    que nunca valga 0. Su mínimo es 2/(n_boot+1) (≈ 0,001 con 2000 réplicas). Es una aproximación basada en el
    bootstrap, no una prueba exacta."""
    y, p_a, p_b, grupos = map(np.asarray, (y, p_a, p_b, grupos))
    pac = np.unique(grupos)
    idx = {g: np.flatnonzero(grupos == g) for g in pac}
    rng = np.random.default_rng(semilla)
    d = []
    for _ in range(n_boot):
        s = np.concatenate([idx[g] for g in rng.choice(pac, len(pac))])
        if len(np.unique(y[s])) < 2:
            continue
        d.append(roc_auc_score(y[s], p_a[s]) - roc_auc_score(y[s], p_b[s]))
    d = np.array(d)
    p = min(1.0, 2 * min((1 + np.sum(d <= 0)) / (len(d) + 1), (1 + np.sum(d >= 0)) / (len(d) + 1)))
    return dict(delta_auc=float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)),
                ic95_inf=float(np.percentile(d, 2.5)), ic95_sup=float(np.percentile(d, 97.5)), p_sin_corregir=float(p))


def holm(p_valores) -> np.ndarray:
    """p-valores ajustados por el procedimiento escalonado de Holm, en el orden de entrada.

    Con m comparaciones y los p ordenados de menor a mayor, p(1) ≤ … ≤ p(m):
      · el i-ésimo se multiplica por (m − i + 1): el menor por m, el siguiente por m−1, …, el mayor por 1;
      · se toma el máximo acumulado: ningún p ajustado puede ser menor que el anterior (esto equivale a
        «detenerse en la primera comparación que no pasa»);
      · se recorta a 1.
    Una comparación es significativa si su p ajustado ≤ alfa (0,05). Ejemplo: 0,01, 0,03, 0,04 → 0,03, 0,06, 0,06."""
    p = np.asarray(p_valores, dtype=float)
    if p.size == 0:
        return p
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("Los p-valores deben estar en [0, 1] y no tener faltantes")
    m = len(p)
    orden = np.argsort(p, kind="stable")                      # posiciones de menor a mayor p
    escalado = p[orden] * (m - np.arange(m))                  # factores m, m−1, …, 1
    ajustado = np.minimum(np.maximum.accumulate(escalado), 1.0)
    salida = np.empty(m)
    salida[orden] = ajustado                                  # se devuelve al orden original
    return salida


def corregir_por_familia(t: pd.DataFrame, alfa: float = 0.05) -> pd.DataFrame:
    """`t` tiene una fila por comparación, con las columnas `regla`, `familia` y `p_sin_corregir`.

    >>> AQUÍ SE APLICA HOLM <<<
      · `p_holm`: dentro de cada (regla, familia). Es el resultado principal.
      · `p_holm_global`: todas las comparaciones de la misma regla como una sola familia (más conservador);
        sirve para ver si alguna conclusión depende de cómo se agruparon las familias."""
    t = t.copy()
    t["m_familia"] = t.groupby(["regla", "familia"]).p_sin_corregir.transform("size")
    t["p_holm"] = t.groupby(["regla", "familia"]).p_sin_corregir.transform(holm)
    t["p_holm_global"] = t.groupby("regla").p_sin_corregir.transform(holm)
    t["significativa_holm"] = t.p_holm <= alfa
    t["significativa_holm_global"] = t.p_holm_global <= alfa
    return t
