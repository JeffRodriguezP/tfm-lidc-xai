"""Importancia por permutación (Breiman, 2001) calculada solo con los nódulos de prueba de cada pliegue (3.3.7.2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Variables correlacionadas que además se permutan juntas, para interpretarlas como grupo
GRUPOS = {"grupo: espiculación + lobulación": ["spiculation_mediana", "lobulation_mediana"],
          "grupo: diámetro + volumen": ["diametro_mm", "volumen_mm3"]}


def por_permutacion(X: pd.DataFrame, y: np.ndarray, roles: list, modelos: list, repeticiones: int = 30,
                    semilla: int = 42) -> list[dict]:
    """Caída del AUC de cada pliegue de prueba al permutar una variable ORIGINAL (antes de imputar y codificar,
    así una nominal se permuta entera y no columna one-hot a columna). Se promedia entre repeticiones y se resume
    entre pliegues (media y desviación típica). Los modelos no se reentrenan."""
    variables = {c: [c] for c in X.columns}
    variables.update({g: cols for g, cols in GRUPOS.items() if set(cols) <= set(X.columns)})
    rng = np.random.default_rng(semilla)
    salida = []
    for nombre, cols in variables.items():
        caidas = []
        for rol, modelo in zip(roles, modelos):
            te = rol == "prueba"
            Xt, yt = X[te], y[te]
            base = roc_auc_score(yt, modelo.predict_proba(Xt)[:, 1])
            d = []
            for _ in range(repeticiones):
                Xp = Xt.copy()
                Xp[cols] = Xt[cols].values[rng.permutation(len(Xt))]      # misma permutación para todo el grupo
                d.append(base - roc_auc_score(yt, modelo.predict_proba(Xp)[:, 1]))
            caidas.append(np.mean(d))
        salida.append(dict(variable=nombre, caida_auc_media=round(float(np.mean(caidas)), 4),
                           dt_entre_pliegues=round(float(np.std(caidas, ddof=1)), 4)))
    return sorted(salida, key=lambda r: -r["caida_auc_media"])
